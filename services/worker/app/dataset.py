"""Versioned dataset generator (Phase 2, KD-04, NFR-10).

Produces ideal, baseline and synthetic reference distributions for benchmark pool ×
devices × drift samples and writes them to a directory:

| File | Contents | ML input? |
|---|---|---|
| ``circuits.jsonl`` | circuit QASM, family, parameters, logical features, ideal distribution | yes |
| ``calibrations.jsonl`` | the devices' *reported* calibration (qubits + gates) | yes |
| ``runs.jsonl.gz`` | per (circuit, device, drift): transpile info, baseline and reference distributions, metrics | yes (reference = target) |
| ``drifts.jsonl`` | hidden daily calibration drifts | **no** — analysis only |
| ``systematics.jsonl`` | hidden persistent coherent errors (per device) | **no** — analysis only |
| ``manifest.json`` | versions, configuration, device checksums, file sha256s | — |

Same configuration + same library versions → byte-for-byte identical files.

Every seed is derived from the circuit and device names, never from the order of
the work, so a dataset can be built one device at a time (in parallel, resuming
after an interruption) and merged: the merged directory is byte-for-byte the one a
single run over all devices would write.

Examples::

    python -m app.dataset --out data/v1 --devices fake_manila,fake_lima --max-qubits 5
    python -m app.dataset merge --out data/v1 data/parts/fake_manila data/parts/fake_lima
"""
from __future__ import annotations

import argparse
import dataclasses
import gzip
import hashlib
import io
import json
import sys
import time
from importlib import metadata
from pathlib import Path

from quant_core import benchmarks, metrics, simulation
from quant_core.calibration import get_backend, get_snapshot
from quant_core.circuits import CircuitError, extract_features, physical_ops, transpile_for_device
from quant_core.distributions import FORMAT_VERSION as DISTRIBUTION_FORMAT_VERSION

DATASET_FORMAT_VERSION = "4"  # 2: measured_qubits; 3: sistematik hatalar, edge_counts; 4: ops
DEFAULT_DEVICES = ["fake_manila", "fake_lima", "fake_quito", "fake_jakarta", "fake_lagos"]


@dataclasses.dataclass(frozen=True)
class DatasetConfig:
    devices: tuple[str, ...] = tuple(DEFAULT_DEVICES)
    max_qubits: int = 5
    instances: int = 3
    drifts_per_device: int = 2
    shots: int = simulation.DEFAULT_SHOTS
    seed: int = 0
    families: tuple[str, ...] | None = None
    drift_spec: simulation.DriftSpec = simulation.DriftSpec()
    systematic_spec: simulation.SystematicSpec = simulation.SystematicSpec()
    min_qubits: int = 1  # > 1: test-only sets of larger circuits (domain of validity)


def _dumps(obj) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _versions() -> dict[str, str]:
    out = {}
    for pkg in ["quant-core", "qiskit", "qiskit-aer", "qiskit-ibm-runtime"]:
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            out[pkg] = "unknown"
    return out


class _JsonlWriter:
    """JSONL writer that counts rows; deterministic gzip (mtime=0) for ``.gz`` paths."""

    def __init__(self, path: Path):
        self.path = path
        self.rows = 0
        raw = path.open("wb")
        if path.suffix == ".gz":
            self._raw = raw
            gz = gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0)
            self._fh = io.TextIOWrapper(gz, encoding="utf-8", newline="\n")
        else:
            self._raw = None
            self._fh = io.TextIOWrapper(raw, encoding="utf-8", newline="\n")

    def write(self, obj) -> None:
        self.write_line(_dumps(obj))

    def write_line(self, line: str) -> None:
        """Write one already serialized row (no trailing newline)."""
        self._fh.write(line + "\n")
        self.rows += 1

    def close(self) -> None:
        self._fh.close()
        if self._raw is not None:
            self._raw.close()


def build_dataset(config: DatasetConfig, out_dir: Path, log=print) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()

    suite = benchmarks.generate_suite(
        config.max_qubits,
        instances=config.instances,
        seed=config.seed,
        families=list(config.families) if config.families else None,
        min_qubits=config.min_qubits,
    )
    log(f"{len(suite)} benchmark devresi, {len(config.devices)} cihaz, cihaz başına {config.drifts_per_device} drift")

    writers = {
        name: _JsonlWriter(out_dir / name)
        for name in ["circuits.jsonl", "calibrations.jsonl", "drifts.jsonl", "systematics.jsonl", "runs.jsonl.gz"]
    }
    devices_info: dict[str, dict] = {}
    skipped: list[dict] = []
    try:
        circuits = {}
        for bench in suite:
            qc = bench.circuit
            ideal = simulation.ideal_distribution(qc)
            circuits[bench.name] = (bench, qc, ideal)
            writers["circuits.jsonl"].write(
                {
                    "circuit_id": bench.name,
                    "family": bench.family,
                    "num_qubits": bench.num_qubits,
                    "instance": bench.instance,
                    "seed": bench.seed,
                    "params": bench.params,
                    "qasm": bench.qasm,
                    "features": dataclasses.asdict(extract_features(qc)),
                    "ideal": ideal.to_dict(),
                }
            )

        for device_id in config.devices:
            backend = get_backend(device_id)
            snap = get_snapshot(device_id)
            devices_info[device_id] = {
                "num_qubits": snap.num_qubits,
                "calibrated_at": snap.calibrated_at,
                "checksum": snap.checksum,
            }
            calib = dataclasses.asdict(snap)
            calib["checksum"] = snap.checksum
            writers["calibrations.jsonl"].write(calib)

            drifts = [
                simulation.sample_drift(device_id, d, config.drift_spec)
                for d in range(config.drifts_per_device)
            ]
            for drift in drifts:
                writers["drifts.jsonl"].write(drift.to_dict())
            systematic = simulation.systematic_realization(device_id, config.systematic_spec)
            writers["systematics.jsonl"].write(systematic.to_dict())

            baseline_nm = simulation.baseline_noise_model(device_id)
            device_started = time.monotonic()
            for name, (bench, qc, ideal) in circuits.items():
                if bench.num_qubits > snap.num_qubits:
                    skipped.append({"circuit_id": name, "device_id": device_id, "reason": "capacity"})
                    continue
                try:
                    tr = transpile_for_device(qc, backend)
                except CircuitError as exc:
                    skipped.append({"circuit_id": name, "device_id": device_id, "reason": exc.code})
                    continue

                base_seed = simulation.derive_seed("baseline", config.seed, name, device_id)
                baseline = simulation.run_noisy(tr.circuit, baseline_nm, qc.num_clbits, config.shots, base_seed)
                transpile_info = {
                    k: v for k, v in dataclasses.asdict(tr).items() if k != "circuit"
                }
                transpile_info["ops"] = physical_ops(tr.circuit)
                ref_circuit = simulation.inject_systematic(tr.circuit, systematic)
                for drift in drifts:
                    ref_seed = simulation.derive_seed("reference", config.seed, name, drift.drift_id)
                    reference = simulation.run_noisy(
                        ref_circuit, simulation.reference_noise_model(drift), qc.num_clbits, config.shots, ref_seed
                    )
                    writers["runs.jsonl.gz"].write(
                        {
                            "run_id": f"{name}@{drift.drift_id}",
                            "circuit_id": name,
                            "device_id": device_id,
                            "calibration_checksum": snap.checksum,
                            "drift_id": drift.drift_id,
                            "transpile": transpile_info,
                            "shots": config.shots,
                            "seeds": {"baseline": base_seed, "reference": ref_seed},
                            "baseline": baseline.to_dict(),
                            "reference": reference.to_dict(),
                            "metrics": {
                                "ideal_vs_baseline": metrics.compare(ideal, baseline),
                                "ideal_vs_reference": metrics.compare(ideal, reference),
                                "baseline_vs_reference": metrics.compare(baseline, reference),
                            },
                        }
                    )
            log(f"  {device_id}: {time.monotonic() - device_started:.1f} s")
    finally:
        for w in writers.values():
            w.close()

    config_dict = dataclasses.asdict(config)
    manifest = {
        "dataset_format_version": DATASET_FORMAT_VERSION,
        "distribution_format_version": DISTRIBUTION_FORMAT_VERSION,
        "versions": _versions(),
        "config": config_dict,
        "devices": devices_info,
        "skipped": skipped,
        "files": {
            name: {"rows": w.rows, "sha256": _sha256(w.path)} for name, w in sorted(writers.items())
        },
        "hidden_files": ["drifts.jsonl", "systematics.jsonl"],  # never used in ML training
    }
    (out_dir / "manifest.json").write_text(_dumps(manifest) + "\n", encoding="utf-8")
    log(f"Bitti: {writers['runs.jsonl.gz'].rows} run, {time.monotonic() - started:.1f} s → {out_dir}")
    return manifest


_PER_DEVICE_FILES = ["calibrations.jsonl", "drifts.jsonl", "systematics.jsonl", "runs.jsonl.gz"]


class DatasetMergeError(ValueError):
    pass


def _read_lines(path: Path) -> list[str]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", newline="\n") as fh:
        return [line.rstrip("\n") for line in fh if line.strip()]


def merge_datasets(parts: list[Path], out_dir: Path, log=print) -> dict:
    """Merge datasets that differ only in their devices, in the order given.

    The parts must share the format, library versions, configuration (apart from
    ``devices``) and therefore the circuits; every file is checked against its
    manifest first. The result equals a single ``build_dataset`` run over the
    concatenated device lists.
    """
    if not parts:
        raise DatasetMergeError("Birleştirilecek veri seti verilmedi.")
    manifests = []
    for part in parts:
        manifest = json.loads((part / "manifest.json").read_text(encoding="utf-8"))
        for name, info in manifest["files"].items():
            if _sha256(part / name) != info["sha256"]:
                raise DatasetMergeError(f"{part / name} manifest ile uyuşmuyor (sha256).")
        manifests.append(manifest)

    def shared(m: dict) -> dict:
        return {
            "dataset_format_version": m["dataset_format_version"],
            "distribution_format_version": m["distribution_format_version"],
            "versions": m["versions"],
            "config": {k: v for k, v in m["config"].items() if k != "devices"},
            "circuits": m["files"]["circuits.jsonl"]["sha256"],
            "hidden_files": m["hidden_files"],
        }

    first = manifests[0]
    for part, manifest in zip(parts[1:], manifests[1:]):
        a, b = shared(first), shared(manifest)
        if a != b:
            diff = sorted(k for k in a if a[k] != b[k])
            raise DatasetMergeError(f"{part} {parts[0]} ile birleştirilemez; farklı alanlar: {', '.join(diff)}")
    devices = [d for m in manifests for d in m["config"]["devices"]]
    duplicates = sorted({d for d in devices if devices.count(d) > 1})
    if duplicates:
        raise DatasetMergeError(f"Aynı cihaz birden fazla parçada var: {', '.join(duplicates)}")

    out_dir.mkdir(parents=True, exist_ok=True)
    writers = {name: _JsonlWriter(out_dir / name) for name in ["circuits.jsonl", *_PER_DEVICE_FILES]}
    try:
        for line in _read_lines(parts[0] / "circuits.jsonl"):
            writers["circuits.jsonl"].write_line(line)
        for part in parts:
            for name in _PER_DEVICE_FILES:
                for line in _read_lines(part / name):
                    writers[name].write_line(line)
    finally:
        for w in writers.values():
            w.close()

    manifest = {
        "dataset_format_version": first["dataset_format_version"],
        "distribution_format_version": first["distribution_format_version"],
        "versions": first["versions"],
        "config": {**first["config"], "devices": devices},
        "devices": {d: info for m in manifests for d, info in m["devices"].items()},
        "skipped": [s for m in manifests for s in m["skipped"]],
        "files": {
            name: {"rows": w.rows, "sha256": _sha256(w.path)} for name, w in sorted(writers.items())
        },
        "hidden_files": first["hidden_files"],
    }
    (out_dir / "manifest.json").write_text(_dumps(manifest) + "\n", encoding="utf-8")
    log(f"Birleştirildi: {len(parts)} parça, {len(devices)} cihaz, {writers['runs.jsonl.gz'].rows} run → {out_dir}")
    return manifest


def _scaled_spec(
    spec: simulation.SystematicSpec, scale: float = 1.0, sigma: float | None = None
) -> simulation.SystematicSpec:
    """Sensitivity analysis (KD-05): scale the coherent error strengths and/or change the
    spread of the hidden per-device multipliers. Caps (``overrotation_max``, ``zz_max``)
    are kept, so large scales saturate."""
    if scale < 0:
        raise ValueError("--systematic-scale must be >= 0")
    if scale == 0:
        return dataclasses.replace(spec, enabled=False)
    changes = {}
    if scale != 1.0:
        changes.update(
            cx_overrotation=spec.cx_overrotation * scale,
            zz_strength=spec.zz_strength * scale,
            incoherent_depol=spec.incoherent_depol * scale,
        )
    if sigma is not None:
        changes["persistent_sigma"] = sigma
    return dataclasses.replace(spec, **changes) if changes else spec


def _parse_args(argv: list[str]) -> tuple[DatasetConfig, Path]:
    p = argparse.ArgumentParser(description="Sentetik referans veri seti üretici")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--devices", default=",".join(DEFAULT_DEVICES), help="virgülle ayrılmış fake backend adları")
    p.add_argument("--max-qubits", type=int, default=5)
    p.add_argument("--min-qubits", type=int, default=1, help="en küçük devre boyutu (yalnızca test setleri için)")
    p.add_argument("--instances", type=int, default=3)
    p.add_argument("--drifts", type=int, default=2, help="cihaz başına drift örneği")
    p.add_argument("--shots", type=int, default=simulation.DEFAULT_SHOTS)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--families", default=None, help="virgülle ayrılmış aile adları (varsayılan: hepsi)")
    p.add_argument(
        "--scenario", default="specified", choices=sorted(simulation.SCENARIOS),
        help="sistematik hata yasası (yanlış tanımlanmış aile testleri için, KD-05)",
    )
    p.add_argument(
        "--systematic-scale", type=float, default=1.0,
        help="sistematik hata büyüklüğü çarpanı (CX aşırı dönmesi ve ZZ birlikte); 0 → sistematik hata yok",
    )
    p.add_argument(
        "--persistent-sigma", type=float, default=None,
        help="cihaz başına gizli çarpanın log-normal σ'sı (varsayılan: senaryonunki)",
    )
    a = p.parse_args(argv)
    if not 1 <= a.min_qubits <= a.max_qubits:
        p.error("--min-qubits 1 ile --max-qubits arasında olmalı")
    config = DatasetConfig(
        devices=tuple(d.strip() for d in a.devices.split(",") if d.strip()),
        max_qubits=a.max_qubits,
        min_qubits=a.min_qubits,
        instances=a.instances,
        drifts_per_device=a.drifts,
        shots=a.shots,
        seed=a.seed,
        families=tuple(a.families.split(",")) if a.families else None,
        systematic_spec=_scaled_spec(simulation.SCENARIOS[a.scenario], a.systematic_scale, a.persistent_sigma),
    )
    return config, a.out


def _merge_main(argv: list[str]) -> None:
    p = argparse.ArgumentParser(prog="python -m app.dataset merge",
                                description="Yalnızca cihazları farklı veri setlerini birleştirir")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("parts", nargs="+", type=Path, help="veri seti klasörleri (bu sırayla)")
    a = p.parse_args(argv)
    try:
        merge_datasets(a.parts, a.out)
    except DatasetMergeError as exc:
        p.exit(2, f"Hata: {exc}\n")


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["merge"]:
        _merge_main(argv[1:])
        return
    config, out = _parse_args(argv)
    build_dataset(config, out)


if __name__ == "__main__":
    main()
