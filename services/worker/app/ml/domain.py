"""Domain of validity of a frozen model bundle (KD-15).

The cross-validation stored with a bundle (KD-08) holds devices out, but every test
device still comes from the training distribution: the same generation of small
devices and circuits of at most ``max_qubits`` qubits. The platform, however, accepts
any fake backend (up to 156 qubits) and any circuit that fits. This module measures
how a bundle does *outside* that range, without retraining it:

* larger circuits than it was trained on (``--min-qubits`` datasets);
* larger devices of the same generation (27-qubit Falcon);
* new generations with another native two-qubit gate (Eagle: ECR, Heron: CZ).

Every run is tagged with where it falls relative to the training data (circuit size
in or out of range; device seen, same gate family, or new gate family), and the
report is broken down by those tags, by circuit size and by device. Besides the
error of each method, it reports how the uncertainty (FR-10) holds up: if the
expected error and the 90% bound still track the real error out of range, the
platform can warn instead of refusing.

Example::

    python -m app.ml.domain --bundle ../../data/models/<id> \\
        --data ../../data/datasets/dom_small ../../data/datasets/dom_falcon27 \\
        --oracle --out ../../reports/domain/report.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from app.ml import uncertainty as U
from app.ml.data import load_dataset
from app.ml.features import build_views, rebase_views
from app.ml.registry import Predictor, load_bundle
from app.ml.uncertainty import shot_noise_floor
from quant_core.metrics import tvd

METHODS = ("baseline", "readout_fix", "twin", "twin_gbm")
TWO_Q_GATES = ("cx", "ecr", "cz")


# --- training domain ---------------------------------------------------------


def device_profile(device_id: str) -> dict:
    """Size and native two-qubit gate(s) of a device, from its backend."""
    from quant_core.calibration import get_backend

    backend = get_backend(device_id)
    gates = sorted(g for g in backend.target.operation_names if g in TWO_Q_GATES)
    return {"num_qubits": backend.num_qubits, "two_qubit_gates": gates}


def training_domain(meta: dict) -> dict:
    """What a bundle was trained on, from its metadata (no dataset needed)."""
    devices = list(meta["training"]["devices"])
    profiles = {d: device_profile(d) for d in devices}
    sizes = [p["num_qubits"] for p in profiles.values()]
    return {
        "devices": devices,
        "max_circuit_qubits": int(meta["training"]["dataset_config"]["max_qubits"]),
        "device_qubits": [min(sizes), max(sizes)],
        "two_qubit_gates": sorted({g for p in profiles.values() for g in p["two_qubit_gates"]}),
    }


def classify(device_id: str, num_qubits: int, domain: dict, profile: dict) -> dict:
    """Where one (circuit, device) falls relative to the training data."""
    if device_id in domain["devices"]:
        device = "seen"
    elif not set(profile["two_qubit_gates"]) <= set(domain["two_qubit_gates"]):
        device = "new_gate"
    elif profile["num_qubits"] > domain["device_qubits"][1]:
        device = "larger"
    else:
        device = "unseen"
    circuit = "in_range" if num_qubits <= domain["max_circuit_qubits"] else "larger"
    return {"device": device, "circuit": circuit}


# --- evaluation --------------------------------------------------------------


def predict_dataset(predictor: Predictor, dataset, log=print):
    """Twin and twin_gbm predictions plus uncertainty for every run, as the worker
    would compute them (the bundle is not refitted)."""
    views = build_views(dataset)
    twin = predictor.twin
    # The bundle was stripped of its training circuits; give it this dataset's.
    twin.circuits_qasm = dict(dataset.circuits_qasm)
    twin.calibrations = dict(dataset.calibrations)
    twin._tcache, twin._nm, twin._dev = {}, {}, {}
    t0 = time.monotonic()
    by_device: dict[str, list[int]] = defaultdict(list)
    for i, v in enumerate(views):
        by_device[v.run.device_id].append(i)
    twin_preds = [None] * len(views)
    for device_id, idx in by_device.items():
        d0 = time.monotonic()
        for i, p in zip(idx, twin.predict([views[i] for i in idx])):
            twin_preds[i] = p
        twin._tcache = {}  # transpiled circuits are per device; free them
        log(f"    twin {device_id}: {len(idx)} run, {time.monotonic() - d0:.1f} s")
    rebased = rebase_views(views, twin_preds)
    preds = predictor.residual.predict(rebased)
    sc = U.score(predictor.uncertainty, views, rebased, preds)
    log(f"  tahmin: {time.monotonic() - t0:.1f} s")
    return views, twin_preds, preds, sc


def evaluate_bundle(predictor: Predictor, meta: dict, dataset, oracle=None, log=print) -> list[dict]:
    domain = training_domain(meta)
    if {r.shots for r in dataset.runs} != {predictor.shots}:
        raise ValueError(
            f"The bundle predicts {predictor.shots}-shot baselines; the dataset has "
            f"{sorted({r.shots for r in dataset.runs})}."
        )
    profiles = {d: device_profile(d) for d in dataset.devices}
    views, twin_preds, preds, sc = predict_dataset(predictor, dataset, log=log)
    rows = []
    for i, v in enumerate(views):
        r = v.run
        n = r.circuit_features["num_qubits"]
        dists = {"baseline": r.baseline, "readout_fix": v.fix, "twin": twin_preds[i], "twin_gbm": preds[i]}
        if oracle is not None:
            dists["oracle"] = oracle.predict(r)
        true = tvd(preds[i], r.reference)
        rows.append({
            "run_id": r.run_id,
            "device_id": r.device_id,
            "device_qubits": profiles[r.device_id]["num_qubits"],
            "device_gate": "/".join(profiles[r.device_id]["two_qubit_gates"]),
            "family": r.family,
            "num_qubits": n,
            "active_qubits": len(r.transpile["active_qubits"]),
            "two_qubit_gates": r.transpile["two_qubit_gate_count"],
            "domain": classify(r.device_id, n, domain, profiles[r.device_id]),
            "floor": shot_noise_floor(r.reference, r.shots),
            "tvd": {m: tvd(d, r.reference) for m, d in dists.items()},
            "uncertainty": {
                "expected": float(sc["expected"][i]),
                "upper": float(sc["upper"][i]),
                "upper_device": float(sc["upper_device"][i]),
                "true": true,
            },
        })
    return rows


# --- summaries ---------------------------------------------------------------


def summary(rows: list[dict]) -> dict:
    if not rows:
        return {}
    methods = list(rows[0]["tvd"])
    tv = {m: float(np.mean([r["tvd"][m] for r in rows])) for m in methods}
    floor = float(np.mean([r["floor"] for r in rows]))
    base = tv["baseline"]
    gap = base - floor
    true = np.array([r["uncertainty"]["true"] for r in rows])
    exp = np.array([r["uncertainty"]["expected"] for r in rows])
    return {
        "runs": len(rows),
        "floor": floor,
        "tvd": tv,
        "improvement_vs_baseline": {m: (1 - tv[m] / base) if base > 0 else 0.0 for m in methods},
        "gap_closed": {m: (base - tv[m]) / gap if gap > 0 else 0.0 for m in methods},
        "wins_vs_baseline": float(np.mean([r["tvd"]["twin_gbm"] < r["tvd"]["baseline"] for r in rows])),
        "uncertainty": {
            "mean_expected": float(exp.mean()),
            "mean_true": float(true.mean()),
            "spearman": U.spearman(exp, true),
            "coverage": float(np.mean([r["uncertainty"]["true"] <= r["uncertainty"]["upper"] for r in rows])),
            "coverage_device_bound": float(np.mean(
                [r["uncertainty"]["true"] <= r["uncertainty"]["upper_device"] for r in rows]
            )),
        },
    }


def _grouped(rows: list[dict], key) -> dict:
    groups: dict = defaultdict(list)
    for r in rows:
        groups[key(r)].append(r)
    return {k: summary(v) for k, v in sorted(groups.items())}


def report(rows: list[dict], meta: dict) -> dict:
    return {
        "bundle_id": meta["bundle_id"],
        "training_domain": training_domain(meta),
        "overall": summary(rows),
        "by_domain": _grouped(rows, lambda r: f"device={r['domain']['device']}, circuit={r['domain']['circuit']}"),
        "by_num_qubits": _grouped(rows, lambda r: r["num_qubits"]),
        "by_device": _grouped(rows, lambda r: r["device_id"]),
        "by_family": _grouped(rows, lambda r: r["family"]),
        "by_device_group": _grouped(rows, lambda r: f"{r['device_gate']} {r['device_qubits']}q"),
    }


def format_report(rep: dict) -> str:
    methods = list(rep["overall"]["tvd"])
    head = f"{'':34}{'run':>6}{'floor':>8}" + "".join(f"{m:>12}" for m in methods) + f"{'kazanç':>9}{'kapsama':>9}{'ρ':>6}"
    lines = [f"Paket: {rep['bundle_id']}", f"Eğitim alanı: {json.dumps(rep['training_domain'], ensure_ascii=False)}", head]

    def row(name, b):
        t = b["tvd"]
        u = b["uncertainty"]
        rho = u["spearman"]
        lines.append(
            f"{str(name)[:34]:34}{b['runs']:>6}{b['floor']:>8.4f}" + "".join(f"{t[m]:>12.4f}" for m in methods)
            + f"{b['improvement_vs_baseline']['twin_gbm']:>9.0%}{u['coverage']:>9.0%}"
            + (f"{rho:>6.2f}" if rho == rho else f"{'—':>6}")
        )

    row("TOPLAM", rep["overall"])
    for title, key in (("alan", "by_domain"), ("cihaz grubu", "by_device_group"), ("qubit", "by_num_qubits"),
                       ("cihaz", "by_device"), ("aile", "by_family")):
        lines.append(f"-- {title}")
        for k, b in rep[key].items():
            row(f"  {k}", b)
    lines.append("kazanç: twin_gbm'in baseline'a göre TVD azalması; kapsama: %90 run düzeyi sınır; ρ: Spearman")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description="Donmuş model paketinin geçerlilik alanı (KD-15)")
    p.add_argument("--bundle", required=True, type=Path)
    p.add_argument("--data", required=True, type=Path, nargs="+", help="yalnızca test için veri setleri")
    p.add_argument("--oracle", action="store_true", help="bilinebilir tavanı da hesapla (yavaş)")
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args(sys.argv[1:] if argv is None else argv)

    predictor, meta = load_bundle(a.bundle)
    rows: list[dict] = []
    sources = {}
    for path in a.data:
        dataset = load_dataset(path)
        print(f"{path}: {len(dataset.runs)} run, {len(dataset.devices)} cihaz")
        oracle = None
        if a.oracle:
            from app.ml.oracle import Oracle

            oracle = Oracle(dataset.manifest, dataset.circuits_qasm)
        rows += evaluate_bundle(predictor, meta, dataset, oracle=oracle)
        sources[str(path)] = {
            "files": {k: v["sha256"] for k, v in dataset.manifest["files"].items()},
            "config": dataset.manifest["config"],
        }
    rep = report(rows, meta)
    rep["datasets"] = sources
    print(format_report(rep))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps({**rep, "runs": rows}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return rep


if __name__ == "__main__":
    main()
