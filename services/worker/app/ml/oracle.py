"""Bilinebilir tavan ("kâhin") — modellerin ne kadar yol aldığını ölçmek için.

Kâhin, referansı üreten sürecin *formunu* ve bildirilen kalibrasyonu bilir: asimetrik
readout ve sistematik hataların formülü. Bilmediği iki şey vardır: cihaza özgü gizli
çarpanlar (``persistent_sigma``) ve günlük drift. Yani yalnızca gözlenebilir bilgiyle
yapılabilecek en iyi tahminin bir yaklaşığıdır.

Kâhin bir model değildir, sentetik dünyanın sırrını kullanır; yalnızca analiz için
raporlanır. Model ile kâhin arasındaki fark "öğrenilebilir ama öğrenilmemiş" kısımdır,
kâhin ile shot gürültüsü tabanı arasındaki fark ise gizli bilginin bedelidir.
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
