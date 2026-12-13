"""Few-shot device adaptation (KD-17).

The twin predicts a device's coherent errors from its reported calibration with a
law learned on the training devices (KD-05). On a device unlike them (KD-15: most of
all Heron, with another two-qubit gate) the law's *level* can be off while its shape
still holds. A handful of circuits measured on that device is enough to fix the
level: the two intercepts of the law, i.e. the log of the typical over-rotation θ
and of the typical ZZ angle φ on the device, get a device-specific shift fitted on
those runs. Everything else (the law's slopes, the GBM residual, the uncertainty
model) stays as published. Two parameters cannot memorise the calibration circuits,
and fitting them takes a few dozen simulations of those circuits.

A shift fitted on very few, noisy measurements can still make things worse. It is
therefore checked before it is used: the calibration circuits are split in two, a
shift fitted on each half is scored on the other half, and the shift (fitted on all
of them) is kept only if it beat the unadapted twin there. Otherwise the device
keeps the published model.

``evaluate`` measures this on the KD-15 datasets: for each device, ``k`` circuits
of at most the training size are drawn as calibration runs (both drifts of each),
and every other run of the device is the test set.

Example::

    python -m app.ml.adapt --bundle ../../data/models/<id> \\
        --data ../../data/datasets/dom_heron --k 4 8 16 --reps 2 \\
        --oracle-from ../../reports/domain/report.json --out ../../reports/adapt/report.json
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import random
import sys
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from app.ml import uncertainty as U
from app.ml.data import load_dataset
from app.ml.features import RunView, build_views, rebase_views
from app.ml.guard import classify, device_profile, policy, training_domain
from app.ml.twin import LearnedTwin
from app.ml.uncertainty import shot_noise_floor
from quant_core.distributions import Distribution
from quant_core.metrics import tvd

# log-shift bounds: -6 switches a term practically off (×0.0025), +3 is ×20.
SHIFT_BOUNDS = ((-6.0, 3.0), (-6.0, 3.0))
MAX_EVALS = 40
FOLDS = 4
RIDGE = 0.005


@dataclass
class DeviceAdaptation:
    device_id: str
    shift: list[float]               # [θ, φ] log-intercept shift fitted on all calibration runs
    accepted: bool                   # the held-out check confirmed it; else the device is not shifted
    calibration_circuits: list[str]
    runs: int
    fit_tvd: dict                    # on the calibration runs: before / after (in-sample)
    check_tvd: dict                  # each half scored with the shift fitted on the other half

    def to_dict(self) -> dict:
        return asdict(self)


def _references(views: list[RunView]) -> dict[str, list[Distribution]]:
    refs: dict[str, list[Distribution]] = defaultdict(list)
    for v in views:
        refs[v.run.circuit_id].append(v.run.reference)
    return refs


def _mean_tvd(twin: LearnedTwin, device_id: str, refs: dict, circuits: list[str], shift) -> float:
    """Mean TVD of the twin's exact predictions on ``circuits`` with ``shift`` (or none)."""
    saved = twin.device_shifts.pop(device_id, None)
    try:
        if shift is not None:
            twin.device_shifts[device_id] = tuple(float(s) for s in shift)
        preds = twin._simulate({device_id: circuits}, twin.params_)
    finally:
        twin.device_shifts.pop(device_id, None)
        if saved is not None:
            twin.device_shifts[device_id] = saved
    return float(np.mean([np.mean([tvd(preds[(c, device_id)], r) for r in refs[c]]) for c in circuits]))


def fit_shift(twin: LearnedTwin, device_id: str, refs: dict, circuits: list[str],
              max_evals: int = MAX_EVALS, ridge: float = RIDGE) -> tuple[np.ndarray, float]:
    """The intercept shift that minimises the mean TVD on ``circuits`` plus
    ``ridge · |shift|²`` (Powell, as KD-05). Returns the shift and its mean TVD."""
    from scipy.optimize import minimize

    res = minimize(
        lambda x: _mean_tvd(twin, device_id, refs, circuits, x) + ridge * float(np.dot(x, x)),
        np.zeros(2), method="Powell", bounds=SHIFT_BOUNDS,
        options={"maxfev": max_evals, "xtol": 1e-2, "ftol": 1e-4},
    )
    shift = np.asarray(res.x, dtype=float)
    return shift, float(res.fun) - ridge * float(np.dot(shift, shift))


def adapt_device(twin: LearnedTwin, views: list[RunView], seed: int = 0, max_evals: int = MAX_EVALS,
                 folds: int = FOLDS, ridge: float = RIDGE) -> DeviceAdaptation:
    """Fit, check and (if confirmed) apply a device's shift from its measured runs.

    ``views``: runs of one device whose ``reference`` is the measured distribution;
    the twin must know their circuits and the device's calibration."""
    devices = {v.run.device_id for v in views}
    if len(devices) != 1:
        raise ValueError(f"Calibration runs must come from one device, got {sorted(devices)}.")
    device_id = devices.pop()
    for v in views:
        twin._device(v)
    refs = _references(views)
    circuits = sorted(refs)
    if len(circuits) < 2:
        raise ValueError("At least two distinct calibration circuits are needed to check the shift.")
    twin.device_shifts.pop(device_id, None)

    order = circuits[:]
    random.Random(f"adapt:{device_id}:{seed}").shuffle(order)
    n = max(2, min(folds, len(circuits)))
    before = after = 0.0
    for i in range(n):
        held = sorted(order[i::n])
        fit_on = sorted(c for c in circuits if c not in held)
        s, _ = fit_shift(twin, device_id, refs, fit_on, max_evals, ridge)
        before += _mean_tvd(twin, device_id, refs, held, None) * len(held)
        after += _mean_tvd(twin, device_id, refs, held, s) * len(held)
    check = {"before": before / len(circuits), "after": after / len(circuits), "folds": n}

    shift, fit_after = fit_shift(twin, device_id, refs, circuits, max_evals, ridge)
    accepted = check["after"] < check["before"]
    if accepted:
        twin.device_shifts[device_id] = (float(shift[0]), float(shift[1]))
    return DeviceAdaptation(
        device_id=device_id,
        shift=[float(shift[0]), float(shift[1])],
        accepted=bool(accepted),
        calibration_circuits=circuits,
        runs=len(views),
        fit_tvd={"before": _mean_tvd(twin, device_id, refs, circuits, None), "after": fit_after},
        check_tvd=check,
    )


# --- evaluation --------------------------------------------------------------


def _predict(predictor, views: list[RunView]):
    """Twin, twin_gbm and uncertainty for runs of one device, with the twin's current shifts."""
    twin_preds = predictor.twin.predict(views)
    rebased = rebase_views(views, twin_preds)
    preds = predictor.residual.predict(rebased)
    sc = U.score(predictor.uncertainty, views, rebased, preds)
    return twin_preds, preds, sc


def evaluate(predictor, meta: dict, dataset, ks=(4, 8, 16), reps: int = 2, oracle: dict | None = None,
             max_evals: int = MAX_EVALS, folds: int = FOLDS, ridge: float = RIDGE,
             entangling_only: bool = True, log=print) -> tuple[list[dict], list[dict]]:
    """Rows (one per test run, k and repetition) and the adaptations made.

    Calibration circuits are drawn among those of at most the training size and, with
    ``entangling_only``, with at least one two-qubit gate after transpilation (the
    shift only acts through two-qubit gates)."""
    if {r.shots for r in dataset.runs} != {predictor.shots}:
        raise ValueError(f"The bundle predicts {predictor.shots}-shot baselines; the dataset differs.")
    domain = training_domain(meta)
    twin = predictor.twin
    twin.circuits_qasm = dict(dataset.circuits_qasm)
    twin.calibrations = dict(dataset.calibrations)
    twin._tcache, twin._nm, twin._dev, twin.device_shifts = {}, {}, {}, {}
    views = build_views(dataset)
    by_device: dict[str, list[RunView]] = defaultdict(list)
    for v in views:
        by_device[v.run.device_id].append(v)

    rows, adaptations = [], []
    for device_id, dv in sorted(by_device.items()):
        t0 = time.monotonic()
        profile = device_profile(device_id)
        base_twin, base_gbm, base_sc = _predict(predictor, dv)
        small = sorted({v.run.circuit_id for v in dv
                        if v.run.circuit_features["num_qubits"] <= domain["max_circuit_qubits"]
                        and (not entangling_only or v.run.transpile["two_qubit_gate_count"] > 0)})
        for k in ks:
            if k > len(small):
                log(f"  {device_id}: k={k} > {len(small)} small circuits, skipped")
                continue
            for rep in range(reps):
                cal = set(random.Random(f"cal:{device_id}:{k}:{rep}").sample(small, k))
                cal_views = [v for v in dv if v.run.circuit_id in cal]
                ad = adapt_device(twin, cal_views, seed=rep, max_evals=max_evals, folds=folds, ridge=ridge)
                test = [i for i, v in enumerate(dv) if v.run.circuit_id not in cal]
                test_views = [dv[i] for i in test]
                if ad.accepted:
                    a_twin, a_gbm, a_sc = _predict(predictor, test_views)
                else:
                    a_twin = [base_twin[i] for i in test]
                    a_gbm = [base_gbm[i] for i in test]
                    a_sc = {key: np.asarray(val)[test] for key, val in base_sc.items()}
                twin.device_shifts.pop(device_id, None)
                adaptations.append({"k": k, "rep": rep, **ad.to_dict()})
                for j, i in enumerate(test):
                    r = dv[i].run
                    n = r.circuit_features["num_qubits"]
                    tags = classify(device_id, n, domain, profile)
                    pol = policy(tags)
                    guarded = base_gbm[i] if pol["correction"] == "twin_gbm" else base_twin[i]
                    a_pol = policy(tags, adapted=ad.accepted)
                    a_guarded = a_gbm[j] if a_pol["correction"] == "twin_gbm" else a_twin[j]
                    up = "upper" if pol["bound"] == "run" else "upper_device"
                    dists = {"baseline": r.baseline, "twin": base_twin[i], "twin_gbm": base_gbm[i],
                             "guarded": guarded, "adapted": a_twin[j], "adapted_gbm": a_gbm[j],
                             "adapted_guarded": a_guarded}
                    tv = {m: tvd(d, r.reference) for m, d in dists.items()}
                    if oracle is not None and r.run_id in oracle:
                        tv["oracle"] = oracle[r.run_id]
                    rows.append({
                        "run_id": r.run_id, "device_id": device_id, "k": k, "rep": rep,
                        "device_group": f"{'/'.join(profile['two_qubit_gates'])} {profile['num_qubits']}q",
                        "num_qubits": n, "domain": tags, "accepted": ad.accepted,
                        "floor": shot_noise_floor(r.reference, r.shots), "tvd": tv,
                        "uncertainty": {
                            "upper_guarded": float(base_sc[up][i]),
                            "upper_adapted": float(a_sc[up][j]),
                            "expected_adapted": float(a_sc["expected"][j]),
                        },
                    })
                log(f"  {device_id} k={k} rep={rep}: shift θ {ad.shift[0]:+.2f} φ {ad.shift[1]:+.2f}, "
                    f"check {ad.check_tvd['before']:.4f}→{ad.check_tvd['after']:.4f}, "
                    f"{'kabul' if ad.accepted else 'ret'}")
        twin._tcache = {}
        log(f"  {device_id}: {time.monotonic() - t0:.0f} s")
    return rows, adaptations


def summary(rows: list[dict]) -> dict:
    if not rows:
        return {}
    methods = [m for m in rows[0]["tvd"] if all(m in r["tvd"] for r in rows)]
    tv = {m: float(np.mean([r["tvd"][m] for r in rows])) for m in methods}
    floor = float(np.mean([r["floor"] for r in rows]))
    gap = tv["baseline"] - floor
    return {
        "runs": len(rows),
        "floor": floor,
        "accepted": float(np.mean([r["accepted"] for r in rows])),
        "tvd": tv,
        "gap_closed": {m: (tv["baseline"] - tv[m]) / gap if gap > 0 else 0.0 for m in methods},
        "coverage_guarded": float(np.mean(
            [r["tvd"]["guarded"] <= r["uncertainty"]["upper_guarded"] for r in rows])),
        "coverage_adapted_guarded": float(np.mean(
            [r["tvd"]["adapted_guarded"] <= r["uncertainty"]["upper_adapted"] for r in rows])),
        "mean_upper_guarded": float(np.mean([r["uncertainty"]["upper_guarded"] for r in rows])),
        "mean_upper_adapted": float(np.mean([r["uncertainty"]["upper_adapted"] for r in rows])),
    }


def _grouped(rows, key) -> dict:
    groups: dict = defaultdict(list)
    for r in rows:
        groups[key(r)].append(r)
    return {k: summary(v) for k, v in sorted(groups.items())}


def report(rows: list[dict], adaptations: list[dict], meta: dict) -> dict:
    acc: dict = defaultdict(list)
    for a in adaptations:
        acc[a["k"]].append(a["accepted"])
    return {
        "bundle_id": meta["bundle_id"],
        "by_k": _grouped(rows, lambda r: f"k={r['k']:02d}"),
        "by_group_k": _grouped(rows, lambda r: f"{r['device_group']} k={r['k']:02d}"),
        "by_device_k": _grouped(rows, lambda r: f"{r['device_id']} k={r['k']:02d}"),
        "by_circuit_k": _grouped(rows, lambda r: f"{r['domain']['circuit']} k={r['k']:02d}"),
        "acceptance_by_k": {k: float(np.mean(v)) for k, v in sorted(acc.items())},
    }


def format_report(rep: dict) -> str:
    first = next(iter(rep["by_k"].values()))
    methods = list(first["tvd"])
    head = f"{'':30}{'run':>6}{'kabul':>7}" + "".join(f"{m:>17}" for m in methods) + f"{'kapsama':>9}{'uyarl.':>8}"
    lines = [f"Paket: {rep['bundle_id']}", "TVD (parantezde kapatılan açık)", head]

    def row(name, b):
        cells = "".join(f"{b['tvd'][m]:>9.4f} ({b['gap_closed'][m]:>4.0%})" for m in methods if m in b["tvd"])
        lines.append(f"{str(name)[:30]:30}{b['runs']:>6}{b['accepted']:>7.0%}{cells}"
                     f"{b['coverage_guarded']:>9.0%}{b['coverage_adapted_guarded']:>8.0%}")

    for title, key in (("k", "by_k"), ("cihaz grubu", "by_group_k"), ("devre", "by_circuit_k"),
                       ("cihaz", "by_device_k")):
        lines.append(f"-- {title}")
        for k, b in rep[key].items():
            row(f"  {k}", b)
    lines.append("kabul: uyarlamanın ayrılan yarıda doğrulandığı run oranı; kapsama: korumalı tahminin "
                 "%90 sınır kapsaması (uyarlamasız / uyarlamalı)")
    return "\n".join(lines)


def _merge(paths: list[Path], out: Path | None) -> dict:
    parts = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
    if len({json.dumps(x.get("options"), sort_keys=True) for x in parts}) != 1:
        raise SystemExit("Birleştirilen raporlar aynı seçeneklerle koşulmalı.")
    rows = [r for x in parts for r in x["runs"]]
    adaptations = [a for x in parts for a in x["adaptations"]]
    rep = report(rows, adaptations, {"bundle_id": parts[0]["bundle_id"]})
    rep["options"] = parts[0]["options"]
    rep["datasets"] = sorted({d for x in parts for d in x.get("datasets", [])})
    print(format_report(rep))
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({**rep, "adaptations": adaptations, "runs": rows}, indent=2,
                                  ensure_ascii=False) + "\n", encoding="utf-8")
    return rep


def main(argv: list[str] | None = None) -> dict:
    from app.ml.registry import load_bundle

    p = argparse.ArgumentParser(description="Az örnekle cihaz uyarlaması (KD-17)")
    p.add_argument("--bundle", type=Path)
    p.add_argument("--data", type=Path, nargs="+")
    p.add_argument("--devices", nargs="+", default=None, help="yalnızca bu cihazlar")
    p.add_argument("--merge", type=Path, nargs="+", default=None,
                   help="ayrı koşulmuş raporları (--out JSON) birleştir; ölçüm yapmaz")
    p.add_argument("--k", type=int, nargs="+", default=[4, 8, 16], help="kalibrasyon devresi sayıları")
    p.add_argument("--reps", type=int, default=2, help="her k için rastgele kalibrasyon seçimi sayısı")
    p.add_argument("--max-evals", type=int, default=MAX_EVALS)
    p.add_argument("--folds", type=int, default=FOLDS, help="doğrulama katı (k'dan büyükse k)")
    p.add_argument("--ridge", type=float, default=RIDGE, help="kayma büyüklüğü cezası")
    p.add_argument("--any-circuit", action="store_true",
                   help="kalibrasyona iki-qubit kapısız devreleri de al")
    p.add_argument("--oracle-from", type=Path, default=None,
                   help="oracle TVD'lerini run_id ile almak için KD-15 domain raporu (JSON)")
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args(sys.argv[1:] if argv is None else argv)
    if any(k < 2 for k in a.k) or a.reps < 1 or a.folds < 2 or a.ridge < 0:
        p.error("--k ve --folds en az 2, --reps en az 1, --ridge negatif olmamalı")
    if a.merge:
        return _merge(a.merge, a.out)
    if not (a.bundle and a.data):
        p.error("--bundle ve --data gerekli (ya da --merge)")

    oracle = None
    if a.oracle_from:
        data = json.loads(a.oracle_from.read_text(encoding="utf-8"))
        oracle = {r["run_id"]: r["tvd"]["oracle"] for r in data["runs"] if "oracle" in r["tvd"]}
    predictor, meta = load_bundle(a.bundle)
    rows, adaptations = [], []
    for path in a.data:
        dataset = load_dataset(path)
        if a.devices:
            dataset = dataclasses.replace(dataset, runs=[r for r in dataset.runs if r.device_id in a.devices])
            if not dataset.runs:
                continue
        print(f"{path}: {len(dataset.runs)} run, {len({r.device_id for r in dataset.runs})} cihaz")
        r, ad = evaluate(predictor, meta, dataset, a.k, a.reps, oracle, a.max_evals, a.folds, a.ridge,
                         not a.any_circuit)
        rows += r
        adaptations += ad
    rep = report(rows, adaptations, meta)
    rep["datasets"] = [str(x) for x in a.data]
    rep["options"] = {"k": a.k, "reps": a.reps, "max_evals": a.max_evals, "folds": a.folds,
                      "ridge": a.ridge, "entangling_only": not a.any_circuit}
    print(format_report(rep))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps({**rep, "adaptations": adaptations, "runs": rows}, indent=2,
                                    ensure_ascii=False) + "\n", encoding="utf-8")
    return rep


if __name__ == "__main__":
    main()
