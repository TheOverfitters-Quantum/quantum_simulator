"""Model bundles for the registry (FR-15): train, save, load, predict, register.

A **bundle** is one deployable predictor: the twin, the GBM residual on top of it
(``twin_gbm``, the recommended method, KD-05) and the uncertainty model (FR-10). It
is a directory::

    <store>/<bundle_id>/
        model.pkl       # the fitted objects
        metadata.json   # what, from which data, with which code, how good; file hashes

The API keeps one row per registered bundle (``model_versions``) and runs the
publishing flow (draft → published → archived); the bundle itself stays in the
store (a local directory now, an object store later, SS-11).

``model.pkl`` is a pickle, and unpickling runs code. ``load_bundle`` therefore checks
its sha256 against the metadata (and, when given, against the hash the registry
recorded at registration) before loading. Only load bundles this system produced.

Commands::

    python -m app.ml.registry train --data D --store ../../data/models [--cv-folds 3]
    python -m app.ml.registry predict --bundle ../../data/models/<id> --qasm bell.qasm --device fake_manila
    python -m app.ml.registry register --bundle ../../data/models/<id> --api http://localhost:8000 \
        --email manager@example.org   # model_manager; password from API_PASSWORD or prompted
    python -m app.ml.registry adapt --bundle ../../data/models/<id> --device fake_fez \
        --measurements measurements.json --out adaptation.json  # KD-17, offline
    python -m app.ml.registry register-adaptation --adaptation adaptation.json --api http://localhost:8000 \
        --email manager@example.org

``measurements.json``: ``{"measurements": [{"qasm": "...", "counts": {"00": 2010, ...}}, ...]}``
(instead of ``qasm``, ``qasm_file`` can give a path relative to the file). Calibration
circuits must contain two-qubit gates; at least 8 circuits are recommended (KD-17).
"""
from __future__ import annotations

import argparse
import dataclasses
import getpass
import hashlib
import io
import json
import os
import pickle
import platform
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from importlib import metadata as importlib_metadata
from pathlib import Path


from app.ml import uncertainty as U
from app.ml.data import Run, load_dataset
from app.ml.features import build_view, build_views, device_table, rebase_views
from app.ml.models import CorrectionModel
from app.ml.twin import TWIN_FEATURE_SETS, LearnedTwin

BUNDLE_FORMAT_VERSION = "1"
MODEL_KIND = "twin_gbm"


class BundleError(ValueError):
    pass


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def library_versions() -> dict[str, str]:
    out = {"python": platform.python_version()}
    for pkg in ("quant-core", "qiskit", "qiskit-aer", "scikit-learn", "numpy", "scipy"):
        try:
            out[pkg] = importlib_metadata.version(pkg)
        except importlib_metadata.PackageNotFoundError:
            out[pkg] = "unknown"
    return out


def _git_commit() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True,
            cwd=Path(__file__).resolve().parent,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


# --- predictor ---------------------------------------------------------------


@dataclasses.dataclass
class Predictor:
    """The fitted objects of a bundle, and prediction for one (circuit, device)."""

    twin: LearnedTwin
    residual: CorrectionModel
    uncertainty: U.UncertaintyModel
    shots: int                       # shots of the training baselines; inference matches it

    def strip(self) -> "Predictor":
        """Drop training data and caches before saving (the bundle holds no dataset)."""
        t = self.twin
        t.circuits_qasm, t.calibrations, t.history, t.device_shifts = {}, {}, [], {}
        t._tcache, t._nm, t._dev = {}, {}, {}
        return self

    def make_run(self, qasm: str, device_id: str) -> Run:
        """Everything the model sees about a new run, computed as the dataset does."""
        from quant_core import simulation as S
        from quant_core.calibration import get_backend, get_snapshot
        from quant_core.circuits import (
            circuit_hash, extract_features, parse_qasm, physical_ops, require_measurement,
            transpile_for_device,
        )

        qc = parse_qasm(qasm)
        require_measurement(qc)
        tr = transpile_for_device(qc, get_backend(device_id))
        cid = circuit_hash(qasm)
        transpile_info = {k: v for k, v in dataclasses.asdict(tr).items() if k != "circuit"}
        transpile_info["ops"] = physical_ops(tr.circuit)
        baseline = S.run_noisy(
            tr.circuit, S.baseline_noise_model(device_id), qc.num_clbits, self.shots,
            S.derive_seed("baseline", 0, cid, device_id),
        )
        snap = get_snapshot(device_id)
        calib = dataclasses.asdict(snap)
        calib["checksum"] = snap.checksum
        self.twin.circuits_qasm[cid] = qasm
        self.twin.calibrations[device_id] = calib
        return Run(
            run_id=f"{cid}@{device_id}", circuit_id=cid, family="user", device_id=device_id,
            drift_id="", shots=self.shots, transpile=transpile_info,
            circuit_features=dataclasses.asdict(extract_features(qc)),
            ideal=S.ideal_distribution(qc), baseline=baseline, reference=None,
        )

    def adapt(self, device_id: str, measurements: list[tuple[str, dict]], seed: int = 0, max_evals: int | None = None):
        """Few-shot adaptation to one device (KD-17) from circuits measured on it.

        ``measurements``: ``(qasm, counts)`` pairs; counts as the device returned them,
        with the same number of bits as the circuit's classical register. The shift is
        checked on held-out calibration circuits and kept only if it helps there; the
        returned ``DeviceAdaptation`` says which. Later predictions on the device use it.
        """
        from app.ml import adapt as A
        from quant_core.distributions import Distribution

        views, added = [], []
        try:
            for qasm, counts in measurements:
                run = self.make_run(qasm, device_id)
                added.append(run.circuit_id)
                ref = Distribution.from_counts(counts, run.baseline.num_bits)
                run = dataclasses.replace(run, reference=ref)
                views.append(build_view(run, device_table(self.twin.calibrations[device_id])))
            return A.adapt_device(self.twin, views, seed=seed, max_evals=max_evals or A.MAX_EVALS)
        finally:
            for cid in added:
                self.twin.circuits_qasm.pop(cid, None)
            for key in [k for k in self.twin._tcache if k[0] in added]:
                del self.twin._tcache[key]

    def predict(self, qasm: str, device_id: str, domain: dict | None = None) -> dict:
        """Corrected distribution and its uncertainty for one circuit on one device.

        With ``domain`` (``guard.training_domain`` of this bundle's metadata) the run is
        tagged against the training data and the KD-16 guard applies: outside the
        domain the twin alone is served, and for circuits larger than the training
        ones the device-level bound is served as the upper bound.
        """
        from app.ml import guard

        run = self.make_run(qasm, device_id)
        try:
            view = build_view(run, device_table(self.twin.calibrations[device_id]))
            twin_pred = self.twin.predict([view])[0]
            rebased = rebase_views([view], [twin_pred])
            pred = self.residual.predict(rebased)[0]
            sc = U.score(self.uncertainty, [view], rebased, [pred])
        finally:
            # A long-lived worker keeps this object: forget the circuit (per-device
            # caches stay, they are bounded by the number of devices).
            self.twin.circuits_qasm.pop(run.circuit_id, None)
            for key in [k for k in self.twin._tcache if k[0] == run.circuit_id]:
                del self.twin._tcache[key]
        served, upper = pred, float(sc["upper"][0])
        info = None
        if domain is not None:
            tags = guard.classify(device_id, run.circuit_features["num_qubits"], domain)
            adapted = device_id in self.twin.device_shifts
            info = {**tags, **guard.policy(tags, adapted), "adapted": adapted}
            if info["correction"] == "twin":
                served = twin_pred
            if info["bound"] == "device":
                upper = float(sc["upper_device"][0])
        return {
            "device_id": device_id,
            "circuit_hash": run.circuit_id,
            "distribution": served.to_dict(),
            "baseline": run.baseline.to_dict(),
            "ideal": run.ideal.to_dict(),
            "expected_error_tvd": float(sc["expected"][0]),
            "upper_bound_tvd": upper,
            "upper_bound_tvd_device": float(sc["upper_device"][0]),
            "coverage_target": 1 - self.uncertainty.alpha,
            "reliability": float(sc["reliability"][0]),
            "domain": info,
        }


# --- training ----------------------------------------------------------------


def train_predictor(dataset, seed: int = 0, twin_options: dict | None = None, alpha: float = 0.1, log=print) -> Predictor:
    views = build_views(dataset)
    t0 = time.monotonic()
    twin = LearnedTwin(dataset.circuits_qasm, dataset.calibrations, seed=seed, **(twin_options or {})).fit(views)
    log(f"  twin: {time.monotonic() - t0:.1f} s")
    rebased = rebase_views(views, twin.predict(views))
    residual = CorrectionModel(seed=seed).fit(rebased)
    unc = U.fit_from_out_of_fold(views, rebased, lambda: CorrectionModel(seed=seed), seed=seed, alpha=alpha)
    log(f"  residual + uncertainty: {time.monotonic() - t0:.1f} s")
    shots = {r.shots for r in dataset.runs}
    if len(shots) != 1:
        raise BundleError(f"Training runs mix shot counts {sorted(shots)}; a bundle needs one.")
    return Predictor(twin=twin, residual=residual, uncertainty=unc, shots=shots.pop())


def cross_validate(dataset, folds: int, seed: int, twin_options: dict | None, alpha: float, log=print) -> dict:
    """Leave-device-out metrics of the same recipe (KD-05), stored with the bundle."""
    from app.ml.evaluate import evaluate

    context = {"qasm": dataset.circuits_qasm, "calibrations": dataset.calibrations, "twin": twin_options or {}}
    report = evaluate(build_views(dataset), "device", folds, seed, ("twin", MODEL_KIND), log=log,
                      context=context, uncertainty=MODEL_KIND, alpha=alpha)
    o, u = report["overall"], report["uncertainty"]
    return {
        "split": "device",
        "folds": report["folds"],
        "runs": o["runs"],
        "cv_tvd": o["tvd"][MODEL_KIND],
        "tvd": o["tvd"],
        "gap_closed": o["gap_closed"],
        "uncertainty": {
            "spearman": u["overall"]["spearman"],
            "coverage": u["overall"]["coverage"],
            "coverage_device_bound": u["overall"]["coverage_device_bound"],
            "worst_device_coverage_device_bound": u["device_coverage_device_bound"]["min"],
        },
    }


# --- bundle files ------------------------------------------------------------


def save_bundle(predictor: Predictor, store: Path, info: dict) -> Path:
    """Write ``model.pkl`` + ``metadata.json`` into a new directory under ``store``."""
    blob = pickle.dumps(predictor.strip(), protocol=pickle.HIGHEST_PROTOCOL)
    sha = _sha256_bytes(blob)
    created = datetime.now(timezone.utc)
    bundle_id = f"{MODEL_KIND}-{created:%Y%m%dT%H%M%SZ}-{sha[:8]}"
    out = Path(store) / bundle_id
    out.mkdir(parents=True, exist_ok=False)
    (out / "model.pkl").write_bytes(blob)
    meta = {
        "bundle_format_version": BUNDLE_FORMAT_VERSION,
        "bundle_id": bundle_id,
        "name": MODEL_KIND,
        "created_at": created.isoformat(),
        "files": {"model.pkl": {"sha256": sha, "bytes": len(blob)}},
        "versions": library_versions(),
        "code": {"git_commit": _git_commit()},
        **info,
    }
    (out / "metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out


def read_metadata(bundle: Path) -> dict:
    return json.loads((Path(bundle) / "metadata.json").read_text(encoding="utf-8"))


def load_bundle(bundle: Path, expected_sha256: str | None = None) -> tuple[Predictor, dict]:
    """Verify the file hash (metadata, and the registry's record if given), then load."""
    bundle = Path(bundle)
    return _load(read_metadata(bundle), (bundle / "model.pkl").read_bytes(), expected_sha256)


def load_bundle_uri(uri: str, expected_sha256: str, store=None) -> tuple[Predictor, dict]:
    """Load a registered bundle from its ``artifact_uri``.

    ``file://`` is a bundle folder on this machine; ``s3://<bucket>/<prefix>`` is a
    bundle uploaded with ``register --upload`` to the object store (``store``, from
    ``quant_core.storage.open_store()`` if not given).
    """
    from urllib.parse import unquote, urlparse

    parsed = urlparse(uri)
    if parsed.scheme == "file":
        return load_bundle(Path(unquote(parsed.path)), expected_sha256)
    if parsed.scheme == "s3":
        from quant_core.storage import open_store

        store = store or open_store()
        if getattr(store, "bucket", parsed.netloc) != parsed.netloc:
            raise BundleError(f"Bundle is in bucket {parsed.netloc!r}, the store uses {store.bucket!r}.")
        prefix = parsed.path.strip("/")
        meta = json.loads(store.get_bytes(f"{prefix}/metadata.json"))
        return _load(meta, store.get_bytes(f"{prefix}/model.pkl"), expected_sha256)
    raise BundleError(f"Unsupported artifact URI: {uri}")


def upload_bundle(bundle: Path, store) -> str:
    """Copy a bundle to the object store (``models/<bundle_id>/``); returns its URI."""
    bundle = Path(bundle)
    meta = read_metadata(bundle)
    prefix = f"models/{meta['bundle_id']}"
    ref = store.put_bytes(f"{prefix}/model.pkl", (bundle / "model.pkl").read_bytes())
    if ref.sha256 != meta["files"]["model.pkl"]["sha256"]:
        raise BundleError("model.pkl does not match its metadata (sha256).")
    store.put_bytes(f"{prefix}/metadata.json", (bundle / "metadata.json").read_bytes(), "application/json")
    return ref.uri.rsplit("/", 1)[0]  # the bundle's folder / prefix


class _BundleUnpickler(pickle.Unpickler):
    """Bundles trained with ``python -m app.ml.registry`` before the fix below pickled
    the Predictor as ``__main__.Predictor``; resolve that to this module."""

    def find_class(self, module, name):
        if module == "__main__":
            module = __name__ if __name__ != "__main__" else "app.ml.registry"
        return super().find_class(module, name)


def _load(meta: dict, blob: bytes, expected_sha256: str | None) -> tuple[Predictor, dict]:
    if meta.get("bundle_format_version") != BUNDLE_FORMAT_VERSION:
        raise BundleError(f"Unsupported bundle format {meta.get('bundle_format_version')}.")
    sha = _sha256_bytes(blob)
    if sha != meta["files"]["model.pkl"]["sha256"]:
        raise BundleError("model.pkl does not match its metadata (sha256).")
    if expected_sha256 is not None and sha != expected_sha256:
        raise BundleError("model.pkl does not match the registry record (sha256).")
    predictor = _BundleUnpickler(io.BytesIO(blob)).load()  # noqa: S301 — hash-verified, made by this system
    if not isinstance(predictor, Predictor):
        raise BundleError("model.pkl does not contain a Predictor.")
    # Bundles pickled before KD-17 have no per-device shifts (unpickling skips __init__).
    if not hasattr(predictor.twin, "device_shifts"):
        predictor.twin.device_shifts = {}
    return predictor, meta


def registration_payload(bundle: Path, artifact_uri: str | None = None) -> dict:
    """Body of ``POST /models`` for this bundle (by default it stays in its local folder)."""
    meta = read_metadata(bundle)
    return {
        "name": meta["name"],
        "bundle_id": meta["bundle_id"],
        "artifact_uri": artifact_uri or Path(bundle).resolve().as_uri(),
        "artifact_sha256": meta["files"]["model.pkl"]["sha256"],
        "configuration": meta["model"],
        "training": meta["training"],
        "metrics": meta.get("metrics") or {},
        "versions": meta["versions"],
        "code": meta["code"],
    }


# --- CLI ---------------------------------------------------------------------


def _cmd_train(a) -> None:
    dataset = load_dataset(a.data)
    twin_options = {"max_pairs": a.twin_pairs, "max_evals": a.twin_evals, "features": a.twin_features,
                    "saturation": a.twin_saturation, "log_every": 25}
    print(f"{len(dataset.runs)} run, {len(dataset.devices)} cihaz")
    metrics = {}
    if a.cv_folds:
        print(f"Çapraz doğrulama ({a.cv_folds} fold, leave-device-out)…")
        metrics = cross_validate(dataset, a.cv_folds, a.seed, twin_options, a.alpha)
    print("Tüm veriyle eğitim…")
    predictor = train_predictor(dataset, a.seed, twin_options, a.alpha)
    info = {
        "model": {
            "kind": MODEL_KIND,
            "twin": {**twin_options, "features": predictor.twin.features, "saturation": predictor.twin.saturation,
                     "fit_max_qubits": predictor.twin.fit_max_qubits,
                     "learned_law": predictor.twin.learned_law()},
            "residual": {"drop": list(predictor.residual.drop)},
            "uncertainty": {"alpha": a.alpha, "beta": predictor.uncertainty.beta},
            "shots": predictor.shots,
            "seed": a.seed,
        },
        "training": {
            "dataset_path": str(Path(a.data).resolve()),
            "dataset_files": {k: v["sha256"] for k, v in dataset.manifest["files"].items()},
            "dataset_config": dataset.manifest["config"],
            "runs": len(dataset.runs),
            "devices": dataset.devices,
        },
        "metrics": metrics,
    }
    out = save_bundle(predictor, a.store, info)
    print(f"Paket: {out}")
    if metrics:
        print(f"  CV TVD (twin_gbm): {metrics['cv_tvd']:.4f}")


def _cmd_predict(a) -> None:
    predictor, meta = load_bundle(a.bundle)
    qasm = Path(a.qasm).read_text(encoding="utf-8")
    from app.ml.guard import training_domain

    result = predictor.predict(qasm, a.device, domain=training_domain(meta))
    result["bundle_id"] = meta["bundle_id"]
    print(json.dumps(result, indent=2, ensure_ascii=False))


def read_measurements(path: Path) -> list[tuple[str, dict]]:
    """``(qasm, counts)`` pairs from a measurements file (see the module docstring)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    items = data["measurements"] if isinstance(data, dict) else data
    out = []
    for i, m in enumerate(items):
        if "qasm" in m:
            qasm = m["qasm"]
        elif "qasm_file" in m:
            qasm = (Path(path).parent / m["qasm_file"]).read_text(encoding="utf-8")
        else:
            raise BundleError(f"Measurement {i}: needs 'qasm' or 'qasm_file'.")
        counts = m.get("counts")
        if not isinstance(counts, dict) or not counts:
            raise BundleError(f"Measurement {i}: 'counts' must be a non-empty object.")
        out.append((qasm, {str(k): int(v) for k, v in counts.items()}))
    return out


def measurements_sha256(measurements: list[tuple[str, dict]]) -> str:
    canon = json.dumps([[q, dict(sorted(c.items()))] for q, c in measurements], sort_keys=True,
                       separators=(",", ":"), ensure_ascii=False)
    return _sha256_bytes(canon.encode("utf-8"))


def adaptation_payload(predictor: "Predictor", meta: dict, device_id: str, measurements: list[tuple[str, dict]],
                       seed: int = 0, max_evals: int | None = None) -> dict:
    """Fit a device adaptation (KD-17) and build the body of ``POST /models/{id}/adaptations``."""
    from app.ml import adapt as A

    ad = predictor.adapt(device_id, measurements, seed=seed, max_evals=max_evals)
    evidence = {k: v for k, v in ad.to_dict().items() if k not in ("device_id", "shift", "accepted")}
    evidence.update({"folds": A.FOLDS, "ridge": A.RIDGE, "max_evals": max_evals or A.MAX_EVALS, "seed": seed,
                     "code": {"git_commit": _git_commit()}, "versions": library_versions()})
    return {
        "bundle_id": meta["bundle_id"],
        "device_id": device_id,
        "shift": ad.shift,
        "accepted": ad.accepted,
        "evidence": evidence,
        "measurements_sha256": measurements_sha256(measurements),
    }


def _cmd_adapt(a) -> None:
    predictor, meta = load_bundle(a.bundle)
    measurements = read_measurements(a.measurements)
    payload = adaptation_payload(predictor, meta, a.device, measurements, a.seed, a.max_evals)
    chk = payload["evidence"]["check_tvd"]
    verdict = "kabul edildi" if payload["accepted"] else "reddedildi (cihaz yayınlanmış modelle kalır)"
    print(f"{a.device}: {len(measurements)} ölçüm, kayma θ {payload['shift'][0]:+.3f} φ {payload['shift'][1]:+.3f}; "
          f"ayrılan devrelerde TVD {chk['before']:.4f} → {chk['after']:.4f}: {verdict}", file=sys.stderr)
    text = json.dumps(payload, indent=2, ensure_ascii=False)
    if a.out:
        Path(a.out).write_text(text + "\n", encoding="utf-8")
    else:
        print(text)


def _get_json(url: str, token: str | None = None):
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=30) as resp:  # noqa: S310 — URL given by the operator
        return json.loads(resp.read())


def _cmd_register_adaptation(a) -> None:
    from urllib.parse import quote

    payload = json.loads(Path(a.adaptation).read_text(encoding="utf-8"))
    token = api_token(a.api, a.email)
    base = a.api.rstrip("/")
    try:
        found = _get_json(f"{base}/models?bundle_id={quote(payload['bundle_id'])}", token)
        if not found:
            sys.exit(f"Paket registry'de yok: {payload['bundle_id']} (önce register)")
        url = f"{base}/models/{found[0]['id']}/adaptations"
        print(_post_json(url, payload, token).decode("utf-8"))
    except urllib.error.HTTPError as exc:
        sys.exit(f"Kayıt reddedildi (HTTP {exc.code}): {exc.read().decode('utf-8', 'replace')}")


def _post_json(url: str, payload: dict, token: str | None = None) -> bytes:
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), method="POST", headers=headers)
    with urllib.request.urlopen(req, timeout=30) as resp:  # noqa: S310 — URL given by the operator
        return resp.read()


def api_token(api: str, email: str | None) -> str:
    """A token for the registry (model_manager role, SS-03): ``API_TOKEN``, or a login
    with ``--email`` and the password from ``API_PASSWORD`` (asked for when unset)."""
    if token := os.environ.get("API_TOKEN"):
        return token
    if not email:
        sys.exit("Kayıt için kimlik gerekiyor: API_TOKEN ortam değişkeni ya da --email verin.")
    password = os.environ.get("API_PASSWORD") or getpass.getpass(f"{email} şifresi: ")
    try:
        body = _post_json(api.rstrip("/") + "/auth/login", {"email": email, "password": password})
    except urllib.error.HTTPError as exc:
        sys.exit(f"Giriş başarısız (HTTP {exc.code}): {exc.read().decode('utf-8', 'replace')}")
    return json.loads(body)["access_token"]


def _cmd_register(a) -> None:
    token = api_token(a.api, a.email)
    uri = None
    if a.upload:
        from quant_core.storage import open_store

        uri = upload_bundle(a.bundle, open_store())
        print(f"Paket nesne deposuna yüklendi: {uri}", file=sys.stderr)
    try:
        print(_post_json(a.api.rstrip("/") + "/models", registration_payload(a.bundle, uri), token).decode("utf-8"))
    except urllib.error.HTTPError as exc:
        sys.exit(f"Kayıt reddedildi (HTTP {exc.code}): {exc.read().decode('utf-8', 'replace')}")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Model paketleri (FR-15)")
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train", help="twin_gbm + belirsizlik paketini eğit ve kaydet")
    t.add_argument("--data", required=True, type=Path)
    t.add_argument("--store", required=True, type=Path, help="paketlerin yazılacağı klasör")
    t.add_argument("--cv-folds", type=int, default=3, help="0: çapraz doğrulama yapma (metrik olmaz)")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--alpha", type=float, default=0.1)
    t.add_argument("--twin-pairs", type=int, default=400)
    t.add_argument("--twin-evals", type=int, default=250)
    t.add_argument("--twin-features", choices=sorted(TWIN_FEATURE_SETS), default="full",
                   help="twin yasasının özellik kümesi (KD-05 ablation); minimal: θ hata, φ frekans farkı")
    t.add_argument("--twin-saturation", action="store_true",
                   help="twin yasalarına öğrenilen yumuşak üst sınır (KD-05 8. deneme)")
    t.set_defaults(func=_cmd_train)
    pr = sub.add_parser("predict", help="bir devre ve cihaz için tahmin")
    pr.add_argument("--bundle", required=True, type=Path)
    pr.add_argument("--qasm", required=True, type=Path)
    pr.add_argument("--device", required=True)
    pr.set_defaults(func=_cmd_predict)
    r = sub.add_parser("register", help="paketi API'deki registry'ye kaydet (taslak olarak)")
    r.add_argument("--bundle", required=True, type=Path)
    r.add_argument("--api", required=True, help="ör. http://localhost:8000")
    r.add_argument("--email", help="model_manager hesabı; şifre API_PASSWORD'den ya da sorulur "
                                   "(API_TOKEN verilmişse gerekmez)")
    r.add_argument("--upload", action="store_true",
                   help="önce nesne deposuna yükle (OBJECT_STORE_*); worker başka makinedeyse gerekli")
    r.set_defaults(func=_cmd_register)
    ad = sub.add_parser("adapt", help="cihazda ölçülmüş devrelerle az örnekli uyarlama (KD-17)")
    ad.add_argument("--bundle", required=True, type=Path)
    ad.add_argument("--device", required=True)
    ad.add_argument("--measurements", required=True, type=Path, help="ölçüm dosyası (JSON)")
    ad.add_argument("--out", type=Path, help="uyarlama JSON'u (verilmezse ekrana)")
    ad.add_argument("--seed", type=int, default=0)
    ad.add_argument("--max-evals", type=int, default=None)
    ad.set_defaults(func=_cmd_adapt)
    ra = sub.add_parser("register-adaptation", help="uyarlamayı API'ye kaydet (kabul edildiyse etkin olur)")
    ra.add_argument("--adaptation", required=True, type=Path)
    ra.add_argument("--api", required=True)
    ra.add_argument("--email", help="model_manager hesabı (API_TOKEN verilmişse gerekmez)")
    ra.set_defaults(func=_cmd_register_adaptation)
    a = p.parse_args(sys.argv[1:] if argv is None else argv)
    a.func(a)


if __name__ == "__main__":
    # Run the importable module rather than this __main__ copy, so that a pickled
    # Predictor is app.ml.registry.Predictor and loads in any process (the worker).
    from app.ml import registry as _registry

    _registry.main()
