"""Knowable ceiling (the "oracle") — to measure how far the models have come.

The oracle knows the *form* of the process that produces the reference and the
reported calibration: the formulas of asymmetric readout and the systematic errors.
It does not know two things: the hidden device-specific factors (``persistent_sigma``)
and the daily drift. So it approximates the best prediction possible from observable
information alone.

The oracle is not a model; it uses the synthetic world's secret and is reported for
analysis only. The gap between a model and the oracle is the "learnable but not yet
learned" part; the gap between the oracle and the shot-noise floor is the price of the
hidden information.
"""
from __future__ import annotations

from dataclasses import fields

from app.ml.data import Run
from quant_core.distributions import Distribution

ORACLE_SHOTS = 65_536


def _spec(cls, data: dict):
    names = {f.name for f in fields(cls)}
    return cls(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in data.items() if k in names})


class Oracle:
    def __init__(self, manifest: dict, circuits_qasm: dict[str, str], shots: int = ORACLE_SHOTS):
        from quant_core import simulation as S

        self._S = S
        cfg = manifest["config"]
        drift_spec = _spec(S.DriftSpec, cfg["drift_spec"])
        self.drift_spec = S.DriftSpec(
            readout_fraction=0.0, gate_1q_fraction=0.0, gate_2q_fraction=0.0, coherence_fraction=0.0,
            asymmetric_readout=drift_spec.asymmetric_readout,
        )
        sys_spec = _spec(S.SystematicSpec, cfg["systematic_spec"])
        self.systematic_spec = S.SystematicSpec(**{**sys_spec.__dict__, "persistent_sigma": 0.0})
        self.qasm = circuits_qasm
        self.shots = shots
        self._cache: dict[tuple[str, str], Distribution] = {}

    def predict(self, run: Run) -> Distribution:
        key = (run.circuit_id, run.device_id)
        if key not in self._cache:
            from qiskit import qasm3

            from quant_core.calibration import get_backend
            from quant_core.circuits import transpile_for_device

            S = self._S
            qc = qasm3.loads(self.qasm[run.circuit_id])
            tr = transpile_for_device(qc, get_backend(run.device_id))
            nm = S.reference_noise_model(S.sample_drift(run.device_id, 0, self.drift_spec))
            circuit = S.inject_systematic(tr.circuit, S.systematic_realization(run.device_id, self.systematic_spec))
            seed = S.derive_seed("oracle", run.circuit_id, run.device_id)
            self._cache[key] = S.run_noisy(circuit, nm, qc.num_clbits, self.shots, seed)
        return self._cache[key]
