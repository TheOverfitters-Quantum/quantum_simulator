"""Ablation study (KD-05): what does each part of the design contribute?

Two axes, both evaluated leave-device-out on the same folds:

1. **Correction features.** One feature group at a time is left out of the GBM, both
   standalone (``gbm``) and as the residual on top of the twin (``twin_gbm``). The
   twin itself is fitted once per fold, so only the residual model changes.
2. **Twin law.** The twin's log-linear law uses three feature sets (``twin.py``,
   ``TWIN_FEATURE_SETS``): ``const`` (ignores the calibration), ``minimal`` (only the
   physically expected driver: gate error for θ, detuning for φ) and ``full``.

Example::

    python -m app.ml.ablation --data ../../data/datasets/v1 --folds 3 --out ablation.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from app.ml.data import load_dataset
from app.ml.evaluate import folds
from app.ml.features import OUTCOME_FEATURES, RUN_FEATURES, build_views, rebase_views
from app.ml.models import CorrectionModel
from app.ml.twin import TWIN_FEATURE_SETS, LearnedTwin
from quant_core.metrics import tvd

FEATURE_GROUPS: dict[str, tuple[str, ...]] = {
    "structure": (
        "num_qubits", "num_bits", "logical_depth", "logical_2q", "depth", "gates_1q",
        "gates_2q", "active_qubits", "routing_overhead", "edge_max_count",
    ),
    "readout_calibration": ("ro_err_mean", "ro_err_max", "ro_asym_mean", "ro_p10_mean", "ro_p01_mean"),
    "gate_calibration": (
        "g1_err_mean", "g2_err_mean", "g2_err_max", "t1_min", "t1_mean", "t2_min", "t2_mean",
        "est_gate_fidelity", "est_readout_fidelity",
    ),
    "coherent_proxies": ("coh_sum", "coh_sq", "zz_sum"),
    "prior_summary": ("baseline_tvd_ideal", "fix_tvd_baseline", "ideal_entropy", "ideal_support"),
    "outcome_probabilities": (
        "log_base", "log_fix", "log_ideal", "in_ideal", "base_minus_fix", "weight_frac", "dist_to_ideal",
    ),
    "outcome_qubit_calibration": ("ones_p10_sum", "zeros_p01_sum", "ones_inv_t1_sum"),
}

# every feature belongs to exactly one group
assert sorted(sum(FEATURE_GROUPS.values(), ())) == sorted(RUN_FEATURES + OUTCOME_FEATURES)


def _mean_tvd(preds, views) -> float:
    return float(np.mean([tvd(p, v.run.reference) for p, v in zip(preds, views)]))


def run_ablation(
    views,
    circuits_qasm: dict,
    calibrations: dict,
    n_folds: int = 3,
    seed: int = 0,
    twin_options: dict | None = None,
    groups: dict[str, tuple[str, ...]] | None = None,
    twin_sets: tuple[str, ...] = tuple(TWIN_FEATURE_SETS),
    log=print,
) -> dict:
    groups = FEATURE_GROUPS if groups is None else groups
    variants = ["all"] + [f"-{g}" for g in groups]
    sums = {"gbm": dict.fromkeys(variants, 0.0), "twin_gbm": dict.fromkeys(variants, 0.0)}
    twin_sums = dict.fromkeys(twin_sets, 0.0)
    laws: dict[str, list] = {k: [] for k in twin_sets}
    n_total = 0
    split_iter, k = folds(views, "device", n_folds)
    for fold, (tr, te) in enumerate(split_iter):
        started = time.monotonic()
        train, test = [views[i] for i in tr], [views[i] for i in te]
        n_total += len(test)
        twins = {}
        for name in twin_sets:
            t0 = time.monotonic()
            twin = LearnedTwin(circuits_qasm, calibrations, seed=seed, features=name, **(twin_options or {}))
            twin.fit(train)
            twins[name] = twin
            twin_sums[name] += _mean_tvd(twin.predict(test), test) * len(test)
            laws[name].append({"fold": fold, **twin.learned_law()})
            log(f"    twin[{name}]: {time.monotonic() - t0:.1f} s")
        base = twins.get("full") or next(iter(twins.values()))
        train_r = rebase_views(train, base.predict(train))
        test_r = rebase_views(test, base.predict(test))
        for variant in variants:
            drop = () if variant == "all" else groups[variant[1:]]
            for model, (tr_v, te_v) in (("gbm", (train, test)), ("twin_gbm", (train_r, test_r))):
                m = CorrectionModel(seed=seed, drop=drop).fit(tr_v)
                sums[model][variant] += _mean_tvd(m.predict(te_v), te_v) * len(te_v)
        log(f"  fold {fold + 1}/{k}: {time.monotonic() - started:.1f} s")
    tvds = {m: {v: s / n_total for v, s in d.items()} for m, d in sums.items()}
    return {
        "folds": k,
        "runs": n_total,
        "feature_groups": {g: list(f) for g, f in groups.items()},
        "correction_tvd": tvds,
        # positive = the group helps (leaving it out makes the error larger)
        "correction_delta": {m: {v: d[v] - d["all"] for v in variants[1:]} for m, d in tvds.items()},
        "twin_tvd": {n: s / n_total for n, s in twin_sums.items()},
        "twin_laws": laws,
    }


def format_ablation(report: dict) -> str:
    lines = ["Düzeltme özellikleri (ortalama TVD; Δ = grup çıkarılınca artış):"]
    t, d = report["correction_tvd"], report["correction_delta"]
    lines.append(f"  {'':28}{'gbm':>10}{'Δ':>10}{'twin_gbm':>10}{'Δ':>10}")
    lines.append(f"  {'hepsi':28}{t['gbm']['all']:>10.4f}{'':>10}{t['twin_gbm']['all']:>10.4f}")
    for v in d["gbm"]:
        lines.append(
            f"  {v:28}{t['gbm'][v]:>10.4f}{d['gbm'][v]:>+10.4f}{t['twin_gbm'][v]:>10.4f}{d['twin_gbm'][v]:>+10.4f}"
        )
    lines.append("Twin yasası: " + ", ".join(f"{n} {v:.4f}" for n, v in report["twin_tvd"].items()))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description="Ablation: özellik grupları ve twin yasası (KD-05)")
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--folds", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--twin-pairs", type=int, default=400)
    p.add_argument("--twin-evals", type=int, default=250)
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args(sys.argv[1:] if argv is None else argv)
    dataset = load_dataset(a.data)
    views = build_views(dataset)
    print(f"{len(views)} run, {len(dataset.devices)} cihaz")
    report = run_ablation(
        views, dataset.circuits_qasm, dataset.calibrations, a.folds, a.seed,
        twin_options={"max_pairs": a.twin_pairs, "max_evals": a.twin_evals},
    )
    report["dataset"] = {"path": str(a.data), "config": dataset.manifest["config"]}
    print(format_ablation(report))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    main()
