"""Feature extraction (KD-05).

Two levels:

* **Run features** — circuit structure, the transpile result and summaries of the
  *reported* calibration over the qubits the circuit uses. The hidden drift is never
  used.
* **Output (bitstring) features** — for each candidate bitstring, the baseline,
  analytic readout correction and ideal probabilities; which bits are 1, and the
  error/T1 values of the qubits those bits are measured on.

For each (run, bitstring) row the model learns the target ``log((ref + a) / (fix + a))``:
the gap left on top of the analytic correction (e.g. calibration worse than reported).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from app.ml.data import Run
from app.ml.readout import readout_corrected
from quant_core.distributions import Distribution
from quant_core.metrics import tvd

_TWO_Q_GATES = {"cx", "ecr", "cz"}
_ONE_Q_GATES = {"sx", "x"}


@dataclass(frozen=True)
class DeviceTable:
    qubits: dict[int, dict]
    gate_1q: dict[int, float]
    edges: dict[tuple[int, int], float]
    neighbours: dict[int, frozenset]

    def inv_detuning(self, x: int, c: int) -> float:
        fx, fc = self.qubits.get(x, {}).get("frequency_ghz"), self.qubits.get(c, {}).get("frequency_ghz")
        if fx is None or fc is None:
            return 0.0
        return 1.0 / max(abs(fx - fc), 0.02)


def device_table(calib: dict) -> DeviceTable:
    qubits = {q["qubit"]: q for q in calib["qubits"]}
    one: dict[int, list[float]] = {}
    two: dict[tuple[int, int], list[float]] = {}
    for g in calib["gates"]:
        if g["error"] is None:
            continue
        if g["gate"] in _ONE_Q_GATES:
            one.setdefault(g["qubits"][0], []).append(g["error"])
        elif g["gate"] in _TWO_Q_GATES:
            two.setdefault(tuple(sorted(g["qubits"])), []).append(g["error"])
    nb: dict[int, set] = {}
    for a, b in calib["coupling_map"]:
        nb.setdefault(a, set()).add(b)
        nb.setdefault(b, set()).add(a)
    return DeviceTable(
        qubits=qubits,
        gate_1q={q: float(np.mean(v)) for q, v in one.items()},
        edges={e: float(np.mean(v)) for e, v in two.items()},
        neighbours={q: frozenset(v) for q, v in nb.items()},
    )


def coherent_proxies(edge_counts: dict[str, int], table: DeviceTable) -> dict[str, float]:
    """Coherent-error proxies from the reported calibration (hidden values are not used).

    * ``coh_sum``: Σ_coupler n·√error — total expected over-rotation
    * ``coh_sq``: Σ (n·√error)² — coherent error piling up on the same coupler (grows quadratically)
    * ``zz_sum``: Σ_coupler n·Σ_neighbour 1/|Δf| — crosstalk exposure
    """
    coh_sum = coh_sq = zz_sum = 0.0
    max_count = 0
    for key, n in edge_counts.items():
        a, b = (int(x) for x in key.split("-"))
        r = n * math.sqrt(table.edges.get((a, b), 0.0))
        coh_sum += r
        coh_sq += r * r
        max_count = max(max_count, n)
        for x in (a, b):
            for c in table.neighbours.get(x, ()):
                if c not in (a, b):
                    zz_sum += n * table.inv_detuning(x, c)
    return {"coh_sum": coh_sum, "coh_sq": coh_sq, "zz_sum": zz_sum, "edge_max_count": max_count}


def _stat(values, fn, default=0.0) -> float:
    values = [v for v in values if v is not None and math.isfinite(v)]
    return float(fn(values)) if values else default


RUN_FEATURES = [
    "num_qubits", "num_bits", "logical_depth", "logical_2q",
    "depth", "gates_1q", "gates_2q", "active_qubits", "routing_overhead",
    "ro_err_mean", "ro_err_max", "ro_asym_mean", "ro_p10_mean", "ro_p01_mean",
    "g1_err_mean", "g2_err_mean", "g2_err_max",
    "t1_min", "t1_mean", "t2_min", "t2_mean",
    "est_gate_fidelity", "est_readout_fidelity",
    "baseline_tvd_ideal", "fix_tvd_baseline", "ideal_entropy", "ideal_support",
    "coh_sum", "coh_sq", "zz_sum", "edge_max_count",
]

OUTCOME_FEATURES = [
    "log_base", "log_fix", "log_ideal", "in_ideal", "base_minus_fix",
    "weight_frac", "dist_to_ideal", "ones_p10_sum", "zeros_p01_sum", "ones_inv_t1_sum",
]


@dataclass
class RunView:
    """Everything computed for one run: features, candidates and the analytic correction."""

    run: Run
    fix: Distribution
    run_features: np.ndarray
    candidates: list[str]
    outcome_features: np.ndarray  # (len(candidates), len(OUTCOME_FEATURES))
    smoothing: float
    table: "DeviceTable | None" = None

    def target(self) -> np.ndarray:
        a = self.smoothing
        ref, fix = self.run.reference, self.fix
        return np.array([math.log((ref.get(k) + a) / (fix.get(k) + a)) for k in self.candidates])

    def distribution_from_log_ratio(self, log_ratio: np.ndarray) -> Distribution:
        a = self.smoothing
        probs = {}
        for k, lr in zip(self.candidates, log_ratio):
            p = (self.fix.get(k) + a) * math.exp(float(lr)) - a
            if p > 0:
                probs[k] = p
        if not probs:
            return self.fix
        return Distribution.from_probabilities(probs, self.run.baseline.num_bits)


def _entropy(d: Distribution) -> float:
    return -sum(p * math.log2(p) for p in d.probs.values() if p > 0)


def build_view(run: Run, table: DeviceTable, max_candidates: int = 4096, prior: Distribution | None = None) -> RunView:
    """If ``prior`` is given, that distribution is the starting point (``fix``) instead of
    the analytic readout correction; models learn the gap left on top of it (e.g. the
    learned noise model's prediction)."""
    tr = run.transpile
    measured = tr.get("measured_qubits") or []
    active = tr["active_qubits"]
    q = table.qubits
    fix = prior if prior is not None else readout_corrected(run.baseline, measured, q)

    meas_cal = [q.get(m) for m in measured if m is not None and q.get(m)]
    active_set = set(active)
    used_edges = [e for (a, b), e in table.edges.items() if a in active_set and b in active_set]
    g1 = [table.gate_1q.get(a) for a in active]
    gates_2q = tr["two_qubit_gate_count"]
    gates_1q = tr["gate_count_total"] - gates_2q
    g1_mean, g2_mean = _stat(g1, np.mean), _stat(used_edges, np.mean)
    ro_mean = _stat([c["readout_error"] for c in meas_cal], np.mean)
    cf = run.circuit_features

    run_values = {
        "num_qubits": cf["num_qubits"],
        "num_bits": run.baseline.num_bits,
        "logical_depth": cf["depth"],
        "logical_2q": cf["two_qubit_gate_count"] + cf["multi_qubit_gate_count"],
        "depth": tr["depth"],
        "gates_1q": gates_1q,
        "gates_2q": gates_2q,
        "active_qubits": len(active),
        "routing_overhead": len(active) - cf["num_qubits"],
        "ro_err_mean": ro_mean,
        "ro_err_max": _stat([c["readout_error"] for c in meas_cal], np.max),
        "ro_asym_mean": _stat([c["prob_meas0_prep1"] - c["prob_meas1_prep0"] for c in meas_cal
                               if c.get("prob_meas0_prep1") is not None], np.mean),
        "ro_p10_mean": _stat([c.get("prob_meas0_prep1") for c in meas_cal], np.mean),
        "ro_p01_mean": _stat([c.get("prob_meas1_prep0") for c in meas_cal], np.mean),
        "g1_err_mean": g1_mean,
        "g2_err_mean": g2_mean,
        "g2_err_max": _stat(used_edges, np.max),
        "t1_min": _stat([q[a]["t1_us"] for a in active if a in q], np.min),
        "t1_mean": _stat([q[a]["t1_us"] for a in active if a in q], np.mean),
        "t2_min": _stat([q[a]["t2_us"] for a in active if a in q], np.min),
        "t2_mean": _stat([q[a]["t2_us"] for a in active if a in q], np.mean),
        "est_gate_fidelity": (1 - g1_mean) ** gates_1q * (1 - g2_mean) ** gates_2q,
        "est_readout_fidelity": (1 - ro_mean) ** len(meas_cal),
        "baseline_tvd_ideal": tvd(run.ideal, run.baseline),
        "fix_tvd_baseline": tvd(fix, run.baseline),
        "ideal_entropy": _entropy(run.ideal),
        "ideal_support": len(run.ideal.probs),
        **coherent_proxies(tr.get("edge_counts", {}), table),
    }
    run_vec = np.array([run_values[k] for k in RUN_FEATURES], dtype=float)

    # Candidates: baseline ∪ ideal ∪ the (significant) support of the analytic correction.
    cands = set(run.baseline.probs) | set(run.ideal.probs)
    cands |= {k for k, p in fix.probs.items() if p > 1e-4}
    candidates = sorted(cands, key=lambda k: -fix.get(k))[:max_candidates]

    a = 0.5 / run.shots
    ideal_keys = [k for k, _ in sorted(run.ideal.probs.items(), key=lambda kv: -kv[1])[:64]]
    n = run.baseline.num_bits
    rows = []
    for k in candidates:
        bits = [k[n - 1 - c] == "1" for c in range(n)]  # bits[c] = klasik bit c
        p10 = p01 = inv_t1 = 0.0
        for c, one in enumerate(bits):
            cal = q.get(measured[c]) if c < len(measured) and measured[c] is not None else None
            if not cal:
                continue
            if one:
                p10 += cal.get("prob_meas0_prep1") or cal["readout_error"]
                inv_t1 += 1.0 / cal["t1_us"] if cal.get("t1_us") else 0.0
            else:
                p01 += cal.get("prob_meas1_prep0") or cal["readout_error"]
        dist = min(sum(x != y for x, y in zip(k, ik)) for ik in ideal_keys) / max(n, 1)
        b, f, i = run.baseline.get(k), fix.get(k), run.ideal.get(k)
        rows.append([
            math.log(b + a), math.log(f + a), math.log(i + 1e-6), float(i > 0), b - f,
            sum(bits) / max(n, 1), dist, p10, p01, inv_t1,
        ])
    return RunView(
        run=run,
        fix=fix,
        run_features=run_vec,
        candidates=candidates,
        outcome_features=np.array(rows, dtype=float).reshape(len(candidates), len(OUTCOME_FEATURES)),
        smoothing=a,
        table=table,
    )


def rebase_views(views: list[RunView], priors: list[Distribution]) -> list[RunView]:
    """The same runs, rebuilt with ``priors`` as the starting point."""
    return [build_view(v.run, v.table, prior=p) for v, p in zip(views, priors)]


def build_views(dataset) -> list[RunView]:
    tables = {d: device_table(c) for d, c in dataset.calibrations.items()}
    return [build_view(r, tables[r.device_id]) for r in dataset.runs]


def outcome_matrix(views: list[RunView], with_target: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Row = (run, candidate bitstring). Returns X, y and the view index of each row.

    ``with_target=False`` at prediction time: there is no reference, y is zeros."""
    xs, ys, idx = [], [], []
    for i, v in enumerate(views):
        m = len(v.candidates)
        xs.append(np.hstack([np.repeat(v.run_features[None, :], m, axis=0), v.outcome_features]))
        ys.append(v.target() if with_target else np.zeros(m))
        idx.append(np.full(m, i))
    return np.vstack(xs), np.concatenate(ys), np.concatenate(idx)


FEATURE_NAMES = RUN_FEATURES + OUTCOME_FEATURES
