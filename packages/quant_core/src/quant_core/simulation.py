"""SS-06 İdeal, baseline ve sentetik referans simülasyonu (FR-07, FR-08, KD-04).

Üç çıktı aynı devre için:

| | Gürültü modeli | Anlamı |
|---|---|---|
| **ideal** | yok (statevector, kesin olasılık) | gürültüsüz beklenen sonuç |
| **baseline** | ``NoiseModel.from_backend`` — cihazın *bildirdiği* kalibrasyon | belgelerdeki Qiskit Aer baseline |
| **referans** | bildirilen kalibrasyonun gizli, rastgele *kaydırılmış* hâli + asimetrik readout | ML'in tahmin etmeye çalıştığı "gerçek cihaz" |

Referans ile baseline arasındaki farkın iki kaynağı vardır (ikisi de fizik yazmadan,
yalnızca Qiskit parametreleriyle üretilir):

1. **Kalibrasyon sapması (drift):** bazı qubitlerde readout, bazı kapılarda hata ve
   bazı qubitlerde T1/T2 değerleri bildirilenden farklıdır. Hangileri ve ne kadar,
   seed'li rastgele örneklenir ve ``DriftRealization`` olarak kaydedilir.
2. **Asimetrik readout:** baseline readout hatasını simetrik kabul eder; gerçek
   cihazlarda 1→0 hatası genelde 0→1'den büyüktür. Fake backend'ler bu iki olasılığı
   ayrı ayrı taşır (prob_meas0_prep1 / prob_meas1_prep0); referans bunları kullanır.

ML modeli yalnızca bildirilen kalibrasyonu ve devreyi görür, drift'i görmez.
"""
from __future__ import annotations

import copy
import hashlib
import math
import random
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from typing import Optional

from qiskit import QuantumCircuit

from quant_core.calibration import get_backend, get_snapshot
from quant_core.distributions import Distribution

DEFAULT_SHOTS = 4096


def derive_seed(*parts) -> int:
    """Parçalardan kararlı 31-bit seed (NFR-10: aynı girdi → aynı seed)."""
    digest = hashlib.sha256(":".join(map(str, parts)).encode()).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


# --- ideal -----------------------------------------------------------------


def _final_measurements(qc: QuantumCircuit) -> Optional[dict[int, int]]:
    """Tüm ölçümler devrenin sonundaysa {clbit: qubit}; değilse None."""
    mapping: dict[int, int] = {}
    measured_qubits: set[int] = set()
    for instruction in qc.data:
        name = instruction.operation.name
        qubits = [qc.find_bit(q).index for q in instruction.qubits]
        if name == "measure":
            mapping[qc.find_bit(instruction.clbits[0]).index] = qubits[0]
            measured_qubits.add(qubits[0])
        elif name != "barrier" and measured_qubits.intersection(qubits):
            return None  # ölçülmüş qubit üzerinde sonradan işlem var
    return mapping


def ideal_distribution(qc: QuantumCircuit, fallback_shots: int = 100_000, seed: int = 0) -> Distribution:
    """FR-07: gürültüsüz çıktı dağılımı.

    Ölçümler devre sonundaysa kesin olasılıklar (statevector) döner. Ara ölçüm
    varsa gürültüsüz Aer örneklemesine düşülür (``shots`` alanı dolu olur).
    """
    mapping = _final_measurements(qc)
    if mapping is None:
        from qiskit_aer import AerSimulator

        counts = AerSimulator(method="statevector").run(
            qc, shots=fallback_shots, seed_simulator=seed
        ).result().get_counts()
        return Distribution.from_counts(counts, qc.num_clbits)

    from qiskit.quantum_info import Statevector

    clbits = sorted(mapping)
    state = Statevector(qc.remove_final_measurements(inplace=False))
    marginal = state.probabilities_dict(qargs=[mapping[c] for c in clbits])
    probs: dict[str, float] = {}
    for key, value in marginal.items():
        bits = ["0"] * qc.num_clbits  # ölçülmeyen klasik bitler 0 kalır
        for pos, clbit in enumerate(clbits):
            bits[qc.num_clbits - 1 - clbit] = key[len(key) - 1 - pos]
        bitstring = "".join(bits)
        probs[bitstring] = probs.get(bitstring, 0.0) + value
    return Distribution.from_probabilities(probs, qc.num_clbits)


# --- gürültü modelleri ------------------------------------------------------


@lru_cache(maxsize=None)
def baseline_noise_model(device_id: str):
    """FR-08: cihazın bildirdiği kalibrasyondan Qiskit Aer gürültü modeli."""
    from qiskit_aer.noise import NoiseModel

    return NoiseModel.from_backend(get_backend(device_id))


@dataclass(frozen=True)
class DriftSpec:
    """Sentetik referansın ne kadar "yanıltıcı" kalibrasyona sahip olacağı (KD-04).

    Her ``*_fraction`` etkilenen qubit/kuplör oranı, ``*_range`` çarpan aralığıdır.
    Çarpanlar log-uniform örneklenir (×0.5 ile ×2 eşit olasılıklı).
    """

    readout_fraction: float = 0.3
    readout_range: tuple[float, float] = (0.5, 3.0)
    gate_1q_fraction: float = 0.2
    gate_1q_range: tuple[float, float] = (0.7, 3.0)
    gate_2q_fraction: float = 0.3
    gate_2q_range: tuple[float, float] = (0.7, 3.0)
    coherence_fraction: float = 0.3
    coherence_range: tuple[float, float] = (0.5, 1.0)  # T1/T2 yalnızca kısalır
    asymmetric_readout: bool = True


@dataclass(frozen=True)
class DriftRealization:
    """Bir cihaz için örneklenmiş gizli sapma. ML girdisi değildir; analiz için saklanır."""

    device_id: str
    seed: int
    spec: DriftSpec
    readout: dict[int, float] = field(default_factory=dict)
    gate_1q: dict[int, float] = field(default_factory=dict)
    gate_2q: dict[tuple[int, int], float] = field(default_factory=dict)  # yönsüz kuplör
    coherence: dict[int, float] = field(default_factory=dict)

    @property
    def drift_id(self) -> str:
        return f"{self.device_id}-d{self.seed}"

    def to_dict(self) -> dict:
        data = asdict(self)
        data["gate_2q"] = {f"{a}-{b}": v for (a, b), v in self.gate_2q.items()}
        data["drift_id"] = self.drift_id
        return data


def _log_uniform(rng: random.Random, lo: float, hi: float) -> float:
    return math.exp(rng.uniform(math.log(lo), math.log(hi)))


def sample_drift(device_id: str, seed: int, spec: DriftSpec = DriftSpec()) -> DriftRealization:
    snap = get_snapshot(device_id)
    rng = random.Random(derive_seed("drift", device_id, seed))

    def _pick(items, fraction, value_range, uniform=False):
        out = {}
        for item in items:
            if rng.random() < fraction:
                out[item] = rng.uniform(*value_range) if uniform else _log_uniform(rng, *value_range)
        return out

    qubits = range(snap.num_qubits)
    couplers = sorted({tuple(sorted(edge)) for edge in snap.coupling_map})
    return DriftRealization(
        device_id=device_id,
        seed=seed,
        spec=spec,
        readout=_pick(qubits, spec.readout_fraction, spec.readout_range),
        gate_1q=_pick(qubits, spec.gate_1q_fraction, spec.gate_1q_range),
        gate_2q=_pick(couplers, spec.gate_2q_fraction, spec.gate_2q_range),
        coherence=_pick(qubits, spec.coherence_fraction, spec.coherence_range, uniform=True),
    )


_MAX_GATE_ERROR = 0.5
_MAX_READOUT_ERROR = 0.5


def drifted_backend(drift: DriftRealization):
    """Bildirilen kalibrasyonun sapmış kopyası. Orijinal backend değişmez."""
    from qiskit.providers import QubitProperties
    from qiskit.transpiler import InstructionProperties

    backend = copy.deepcopy(get_backend(drift.device_id))
    target = backend.target

    for op_name in target.operation_names:
        for qargs, props in list((target[op_name] or {}).items()):
            if qargs is None or props is None or props.error is None:
                continue
            if op_name == "measure":
                factor, cap = drift.readout.get(qargs[0], 1.0), _MAX_READOUT_ERROR
            elif len(qargs) == 1:
                factor, cap = drift.gate_1q.get(qargs[0], 1.0), _MAX_GATE_ERROR
            elif len(qargs) == 2:
                factor, cap = drift.gate_2q.get(tuple(sorted(qargs)), 1.0), _MAX_GATE_ERROR
            else:
                continue
            if factor != 1.0:
                target.update_instruction_properties(
                    op_name,
                    qargs,
                    InstructionProperties(duration=props.duration, error=min(cap, props.error * factor)),
                )

    if drift.coherence and target.qubit_properties:
        updated = []
        for q, qp in enumerate(target.qubit_properties):
            factor = drift.coherence.get(q)
            if factor is None or qp is None or qp.t1 is None:
                updated.append(qp)
                continue
            t1 = qp.t1 * factor
            t2 = min(qp.t2 * factor, 2 * t1) if qp.t2 is not None else None
            updated.append(QubitProperties(t1=t1, t2=t2, frequency=qp.frequency))
        target.qubit_properties = updated  # liste bütün olarak atanmalı
    return backend


@lru_cache(maxsize=64)
def _reference_noise_model_cached(device_id: str, seed: int, spec: DriftSpec):
    return _build_reference_noise_model(sample_drift(device_id, seed, spec))


def reference_noise_model(drift: DriftRealization):
    """Sentetik referans cihazın gürültü modeli (KD-04)."""
    return _reference_noise_model_cached(drift.device_id, drift.seed, drift.spec)


def _build_reference_noise_model(drift: DriftRealization):
    from qiskit_aer.noise import NoiseModel, ReadoutError

    backend = drifted_backend(drift)
    if not drift.spec.asymmetric_readout:
        return NoiseModel.from_backend(backend)

    noise = NoiseModel.from_backend(backend, readout_error=False)
    snap = get_snapshot(drift.device_id)
    measure = backend.target["measure"] if "measure" in backend.target.operation_names else {}
    for q in snap.qubits:
        factor = drift.readout.get(q.qubit, 1.0)
        if q.prob_meas1_prep0 is not None and q.prob_meas0_prep1 is not None:
            p01 = min(_MAX_READOUT_ERROR, q.prob_meas1_prep0 * factor)  # 0 hazırlandı, 1 okundu
            p10 = min(_MAX_READOUT_ERROR, q.prob_meas0_prep1 * factor)  # 1 hazırlandı, 0 okundu
        else:  # asimetrik değer yoksa (sapmış) simetrik değere düş
            props = measure.get((q.qubit,)) if measure else None
            if props is None or props.error is None:
                continue
            p01 = p10 = props.error
        if p01 == 0 and p10 == 0:
            continue
        noise.add_readout_error(ReadoutError([[1 - p01, p01], [p10, 1 - p10]]), [q.qubit])
    return noise


# --- gürültülü çalıştırma ---------------------------------------------------


def run_noisy(
    transpiled: QuantumCircuit, noise_model, num_clbits: int, shots: int = DEFAULT_SHOTS, seed: int = 0
) -> Distribution:
    """Cihaza transpile edilmiş devreyi gürültü modeliyle örnekler.

    Aer, devrede kullanılmayan qubitleri simülasyondan çıkarır; 127 qubitlik bir
    cihazda 5 qubitlik devre 5 qubit olarak simüle edilir.
    """
    from qiskit_aer import AerSimulator

    result = AerSimulator(noise_model=noise_model).run(
        transpiled, shots=shots, seed_simulator=seed
    ).result()
    return Distribution.from_counts(result.get_counts(), num_clbits)
