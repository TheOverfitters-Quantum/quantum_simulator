"""Learned noise model — simulation in the loop (KD-05, "close the gap").

Instead of predicting the output distribution directly, it predicts the **error
parameters** and Qiskit Aer computes the distribution. So interference (how coherent
error changes the output) does not have to be learned; the simulator already knows it.

Default error family (added to Aer's baseline with the reported calibration):

* ``RZX(θ_e)`` after the two-qubit gate on each coupler e
* ``RZZ(φ_xc)`` for each neighbouring pair (x, c) (``RZ`` on x if c is not in the circuit)

The parameters come from the reported calibration through log-linear models:

    log θ_e  = w · [1, log error_e, log duration_e, log T1_e, log T2_e, log |Δf|_e]
    log φ_xc = v · [1, log 1/|Δf|_xc, log T1_x, log T2_c]

``w`` and ``v`` are found on the training devices by minimising the mean TVD between
Aer's sampling-free (exact) simulation output and the reference (derivative-free
Powell method). On a new device only its reported calibration is used.

Optional saturation (``saturation=True``): real coherent errors cannot grow without
bound, so each law gets a learnable soft cap, ``θ = cap · tanh(raw / cap)`` with
``cap = exp(s)`` (likewise for φ). This is a generic saturation, not the reference's
hard ``min``; with a large cap it reduces to the plain law.

Few-shot device adaptation (KD-17, ``app.ml.adapt``): a device can get its own shift
of the two intercepts (``device_shifts``), fitted on a few runs measured on it. The
law's slopes stay those learned on the training devices.

This family is known to have the same form as the process that produces the
synthetic reference (a well-specified model). Whether the learned weights recover the
hidden law (θ ∝ √error, φ ∝ 1/|Δf|) is reported; robustness to a misspecified family
is tested separately.
"""
from __future__ import annotations

import math
import random
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from app.ml.features import RUN_FEATURES, DeviceTable, RunView
from quant_core.distributions import Distribution
from quant_core.metrics import tvd

EDGE_FEATURES = ["bias", "log_err", "log_duration", "log_t1", "log_t2", "log_detuning"]
PAIR_FEATURES = ["bias", "log_inv_detuning", "log_t1_x", "log_t2_c"]
# Named subsets for the ablation study (KD-05): "const" ignores the calibration,
# "minimal" keeps only the physically expected driver of each error.
TWIN_FEATURE_SETS = {
    "full": (tuple(EDGE_FEATURES), tuple(PAIR_FEATURES)),
    "minimal": (("bias", "log_err"), ("bias", "log_inv_detuning")),
    "const": (("bias",), ("bias",)),
}
THETA_MAX = 1.0
PHI_MAX = 0.5
_ACTIVE = RUN_FEATURES.index("active_qubits")


def _log(x: float | None, default: float = 1.0) -> float:
    return math.log(x if x and x > 0 else default)


def edge_features(table: DeviceTable, durations: dict, edge: tuple[int, int]) -> list[float]:
    a, b = edge
    qa, qb = table.qubits.get(a, {}), table.qubits.get(b, {})
    fa, fb = qa.get("frequency_ghz"), qb.get("frequency_ghz")
    det = abs(fa - fb) if fa is not None and fb is not None else 0.1
    return [
        1.0,
        _log(table.edges.get(edge), 1e-2),
        _log(durations.get(edge), 300.0),
        _log(np.mean([qa.get("t1_us") or 100, qb.get("t1_us") or 100])),
        _log(np.mean([qa.get("t2_us") or 100, qb.get("t2_us") or 100])),
        _log(max(det, 0.02)),
    ]


def pair_features(table: DeviceTable, x: int, c: int) -> list[float]:
    inv = table.inv_detuning(x, c) or 1.0
    return [
        1.0,
        math.log(inv),
        _log(table.qubits.get(x, {}).get("t1_us"), 100.0),
        _log(table.qubits.get(c, {}).get("t2_us"), 100.0),
    ]


@dataclass
class _DeviceData:
    device_id: str
    edges: list[tuple[int, int]]
    edge_x: np.ndarray
    pairs: list[tuple[int, int]]
    pair_x: np.ndarray


def _device_data(device_id: str, table: DeviceTable, calib: dict) -> _DeviceData:
    durations: dict[tuple[int, int], list[float]] = defaultdict(list)
    for g in calib["gates"]:
        if len(g["qubits"]) == 2 and g.get("duration_ns"):
            durations[tuple(sorted(g["qubits"]))].append(g["duration_ns"])
    dur = {e: float(np.mean(v)) for e, v in durations.items()}
    edges = sorted(table.edges)
    pairs = sorted((x, c) for x, ns in table.neighbours.items() for c in ns)
    return _DeviceData(
        device_id=device_id,
        edges=edges,
        edge_x=np.array([edge_features(table, dur, e) for e in edges], dtype=float).reshape(len(edges), len(EDGE_FEATURES)),
        pairs=pairs,
        pair_x=np.array([pair_features(table, x, c) for x, c in pairs], dtype=float).reshape(len(pairs), len(PAIR_FEATURES)),
    )


@dataclass
class LearnedTwin:
    """``fit(views)`` / ``predict(views)``: the same interface as CorrectionModel."""

    circuits_qasm: dict[str, str]
    calibrations: dict[str, dict]
    seed: int = 0
    max_pairs: int = 1200          # (circuit, device) pairs used in optimisation
    max_evals: int = 600
    asymmetric_readout: bool = True
    saturation: bool = False
    features: str = "full"         # key of TWIN_FEATURE_SETS
    cap_evals: int = 60            # saturation: stage 2, caps only
    polish_evals: int = 100        # saturation: stage 3, all parameters
    fit_max_qubits: int = 10       # larger circuits (active qubits) stay out of the fit
    log_every: int = 0             # print progress every this many objective evaluations
    history: list = field(default_factory=list)
    # device_id -> (θ, φ) intercept shifts fitted on a few measured runs (KD-17).
    device_shifts: dict = field(default_factory=dict)

    # --- helpers -----------------------------------------------------------

    def _transpiled(self, circuit_id: str, device_id: str):
        key = (circuit_id, device_id)
        if key not in self._tcache:
            from quant_core.calibration import get_backend
            from quant_core.circuits import parse_qasm, transpile_for_device

            qc = parse_qasm(self.circuits_qasm[circuit_id])  # OpenQASM 3 or 2
            self._tcache[key] = transpile_for_device(qc, get_backend(device_id)).circuit
        return self._tcache[key]

    def _noise_model(self, device_id: str):
        from quant_core import simulation as S

        if device_id not in self._nm:
            spec = S.no_drift_spec(S.DriftSpec(asymmetric_readout=self.asymmetric_readout))
            self._nm[device_id] = S.reference_noise_model(S.sample_drift(device_id, 0, spec))
        return self._nm[device_id]

    def _device(self, view: RunView) -> _DeviceData:
        d = view.run.device_id
        if d not in self._dev:
            data = _device_data(d, view.table, self.calibrations[d])
            edge_names, pair_names = self._feature_names()
            data.edge_x = data.edge_x[:, [EDGE_FEATURES.index(n) for n in edge_names]]
            data.pair_x = data.pair_x[:, [PAIR_FEATURES.index(n) for n in pair_names]]
            self._dev[d] = data
        return self._dev[d]

    def _feature_names(self) -> tuple[tuple[str, ...], tuple[str, ...]]:
        edge_names, pair_names = TWIN_FEATURE_SETS[self.features]
        assert edge_names[0] == "bias" and pair_names[0] == "bias"
        return edge_names, pair_names

    def _unpack(self, params: np.ndarray):
        """-> (w, v, log θ cap, log φ cap); caps are None without saturation."""
        nw, nv = (len(n) for n in self._feature_names())
        w, v = params[:nw], params[nw:nw + nv]
        if self.saturation:
            return w, v, params[nw + nv], params[nw + nv + 1]
        return w, v, None, None

    def device_params(self, device_id: str, params: np.ndarray) -> np.ndarray:
        """``params`` with the device's few-shot shift (KD-17) added to the two
        intercepts: the log of the typical θ and of the typical φ on that device."""
        shift = getattr(self, "device_shifts", {}).get(device_id)  # older pickles lack it
        if shift is None:
            return params
        p = np.array(params, dtype=float)
        p[0] += shift[0]
        p[len(self._feature_names()[0])] += shift[1]
        return p

    @staticmethod
    def _law(raw: np.ndarray, hard_max: float, log_cap) -> np.ndarray:
        if log_cap is None:
            return np.minimum(hard_max, raw)
        cap = min(hard_max, float(np.exp(np.clip(log_cap, -10, 5))))
        return cap * np.tanh(raw / cap)

    def _realization(self, dev: _DeviceData, w: np.ndarray, v: np.ndarray, cap_t=None, cap_p=None):
        from quant_core import simulation as S

        ex = (dev.edge_x - self.x_center_e) if len(dev.edges) else dev.edge_x
        px = (dev.pair_x - self.x_center_p) if len(dev.pairs) else dev.pair_x
        theta = self._law(np.exp(np.clip(ex @ w, -20, 5)), THETA_MAX, cap_t) if len(dev.edges) else []
        phi = self._law(np.exp(np.clip(px @ v, -20, 5)), PHI_MAX, cap_p) if len(dev.pairs) else []
        return S.SystematicRealization(
            device_id=dev.device_id,
            spec=S.SystematicSpec(),
            overrotation={e: float(t) for e, t in zip(dev.edges, theta)},
            zz={p: float(f) for p, f in zip(dev.pairs, phi)},
        )

    def _simulate(self, groups: dict[str, list[str]], params: np.ndarray) -> dict[tuple[str, str], Distribution]:
        """groups: device_id → list of circuits. Returns (circuit, device) → exact distribution."""
        from quant_core import simulation as S

        out = {}
        for device_id, circuit_ids in groups.items():
            w, v, cap_t, cap_p = self._unpack(self.device_params(device_id, params))
            real = self._realization(self._dev[device_id], w, v, cap_t, cap_p)
            circuits = [S.inject_systematic(self._transpiled(c, device_id), real) for c in circuit_ids]
            dists = S.exact_noisy_distributions(
                circuits, device_id, self._noise_model(device_id), self.asymmetric_readout
            )
            out.update({(c, device_id): d for c, d in zip(circuit_ids, dists)})
        return out

    # --- training ----------------------------------------------------------

    def fit(self, views: list[RunView]) -> "LearnedTwin":
        from scipy.optimize import minimize

        self._tcache, self._nm, self._dev = {}, {}, {}
        for v in views:
            self._device(v)
        all_e = np.vstack([d.edge_x for d in self._dev.values() if len(d.edges)])
        all_p = np.vstack([d.pair_x for d in self._dev.values() if len(d.pairs)])
        # Centring: the bias term stands for a "typical coupler/pair".
        self.x_center_e = np.r_[0.0, all_e[:, 1:].mean(0)]
        self.x_center_p = np.r_[0.0, all_p[:, 1:].mean(0)]

        # (circuit, device) → that pair's references (one per drift).
        # Only circuits up to fit_max_qubits active qubits: the objective must be smooth
        # and affordable (a 12-qubit density matrix takes ~6 s per evaluation); larger
        # ones are still predicted with the fitted law.
        refs: dict[tuple[str, str], list[Distribution]] = defaultdict(list)
        for v in views:
            if v.run_features[_ACTIVE] <= self.fit_max_qubits:
                refs[(v.run.circuit_id, v.run.device_id)].append(v.run.reference)
        keys = sorted(refs)
        random.Random(self.seed).shuffle(keys)
        keys = sorted(keys[: self.max_pairs])
        groups: dict[str, list[str]] = defaultdict(list)
        for c, d in keys:
            groups[d].append(c)

        def objective(params):
            preds = self._simulate(groups, params)
            loss = float(np.mean([np.mean([tvd(preds[k], r) for r in refs[k]]) for k in keys]))
            self.history.append(loss)
            if self.log_every and len(self.history) % self.log_every == 0:
                print(f"    twin: {len(self.history)} adım, en iyi TVD {min(self.history):.4f}", flush=True)
            return loss

        edge_names, pair_names = self._feature_names()
        x0 = np.zeros(len(edge_names) + len(pair_names))
        x0[0] = math.log(0.05)                       # tipik θ
        x0[len(edge_names)] = math.log(0.01)         # tipik φ

        def powell(f, x, budget):
            return minimize(f, x, method="Powell", options={"maxfev": budget, "xtol": 1e-3, "ftol": 1e-5})

        if not self.saturation:
            res = powell(objective, x0, self.max_evals)
            self.params_, self.train_tvd_ = res.x, float(res.fun)
            self.stages_ = [self.train_tvd_]
            return self
        # Fitting all 12 parameters at once spends the whole budget on the law weights
        # before Powell reaches the caps. Stage them instead:
        # 1) law weights with caps at the hard limits (≈ plain law),
        # 2) caps only, 3) everything together, from there.
        caps0 = np.array([math.log(THETA_MAX), math.log(PHI_MAX)])
        r1 = powell(lambda wv: objective(np.r_[wv, caps0]), x0, self.max_evals)
        r2 = powell(lambda c: objective(np.r_[r1.x, c]), caps0, self.cap_evals)
        r3 = powell(objective, np.r_[r1.x, r2.x], self.polish_evals)
        self.params_, self.train_tvd_ = r3.x, float(r3.fun)
        self.stages_ = [float(r1.fun), float(r2.fun), float(r3.fun)]
        return self

    def predict(self, views: list[RunView]) -> list[Distribution]:
        for v in views:
            self._device(v)
        groups: dict[str, list[str]] = defaultdict(list)
        for v in views:
            key = v.run.circuit_id
            if key not in groups[v.run.device_id]:
                groups[v.run.device_id].append(key)
        preds = self._simulate(groups, self.params_)
        return [preds[(v.run.circuit_id, v.run.device_id)] for v in views]

    def learned_law(self) -> dict:
        """Learned weights (log-log slopes). Hidden law: θ ∝ error^0.5, φ ∝ (1/|Δf|)^1."""
        w, v, cap_t, cap_p = self._unpack(self.params_)
        caps = {}
        if self.saturation:
            caps = {
                "theta_cap": min(THETA_MAX, float(np.exp(cap_t))),
                "phi_cap": min(PHI_MAX, float(np.exp(cap_p))),
            }
        return {
            "theta": dict(zip(self._feature_names()[0], map(float, w))),
            "phi": dict(zip(self._feature_names()[1], map(float, v))),
            **caps,
            "objective_evals": len(self.history),
            "train_tvd": getattr(self, "train_tvd_", None),
            "train_tvd_by_stage": getattr(self, "stages_", None),
        }
