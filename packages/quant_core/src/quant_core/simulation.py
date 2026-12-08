"""SS-06 İdeal, baseline ve sentetik referans simülasyonu (FR-07, FR-08, KD-04).

Üç çıktı aynı devre için:

| | Gürültü modeli | Anlamı |
|---|---|---|
| **ideal** | yok (statevector, kesin olasılık) | gürültüsüz beklenen sonuç |
| **baseline** | ``NoiseModel.from_backend`` — cihazın *bildirdiği* kalibrasyon | belgelerdeki Qiskit Aer baseline |
| **referans** | bildirilen kalibrasyonun gizli, rastgele *kaydırılmış* hâli + asimetrik readout | ML'in tahmin etmeye çalıştığı "gerçek cihaz" |

Referans ile baseline arasındaki farkın üç kaynağı vardır (hepsi fizik yazmadan,
yalnızca Qiskit parametreleri ve standart kapılarla üretilir):

1. **Kalibrasyon sapması (drift):** bazı qubitlerde readout, bazı kapılarda hata ve
   bazı qubitlerde T1/T2 değerleri bildirilenden farklıdır. Hangileri ve ne kadar,
   seed'li rastgele örneklenir ve ``DriftRealization`` olarak kaydedilir.
2. **Asimetrik readout:** baseline readout hatasını simetrik kabul eder; gerçek
   cihazlarda 1→0 hatası genelde 0→1'den büyüktür. Fake backend'ler bu iki olasılığı
   ayrı ayrı taşır (prob_meas0_prep1 / prob_meas1_prep0); referans bunları kullanır.
3. **Sistematik hatalar** (``SystematicSpec``): her cihazda *kalıcı*, devre yapısına
   bağlı koherent hatalar — CX aşırı dönmesi ve komşu qubitlere ZZ crosstalk.
   Büyüklükleri bildirilen kalibrasyondan (CX hatası, qubit frekansları) ve cihaza
   özgü gizli bir çarpandan gelir. Baseline bunları içermez; ML'in öğrenebileceği
   asıl sinyal budur.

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


# --- sistematik (kalıcı, koherent) hatalar ---------------------------------

_TWO_Q = {"cx", "ecr", "cz"}


@dataclass(frozen=True)
class SystematicSpec:
    """Cihaz başına kalıcı koherent hatalar (KD-04, 3. kaynak).

    * CX aşırı dönmesi: her iki-qubit kapıdan sonra ``RZX(θ)``,
      ``θ = min(overrotation_max, cx_overrotation · √(bildirilen hata) · gizli_çarpan)``.
    * ZZ crosstalk: iki-qubit kapı sırasında kapı qubiti x'in komşusu c için
      ``RZZ(φ)`` (c devrede değilse, |0⟩ olduğundan ``RZ(φ)`` x üzerinde),
      ``φ = zz_strength / max(|f_x − f_c|, zz_min_detuning_ghz) · gizli_çarpan``.

    Gizli çarpanlar log-normal (``persistent_sigma``) ve yalnızca cihaza bağlıdır:
    aynı cihazın bütün drift'lerinde aynıdır.

    Yanlış tanımlanmış aile testleri (KD-05) için yasa değiştirilebilir:

    * ``coherent_gate``: ``"rzx"`` (varsayılan), ``"rx_target"`` (hedef qubitte
      ``RX(θ)``) ya da ``"none"``.
    * ``incoherent_depol``: > 0 ise her iki-qubit kapıdan sonra iki-qubit
      depolarizasyon, ``p = min(depol_max, incoherent_depol · hata · gizli_çarpan)``.
    * ``zz_hops``: 2 ise crosstalk iki adım ötedeki qubitlere de uzanır
      (``zz_hop2_factor`` ile zayıflatılmış).

    Hazır senaryolar: ``SCENARIOS``.
    """

    enabled: bool = True
    cx_overrotation: float = 2.0
    overrotation_max: float = 0.5
    zz_strength: float = 0.015
    zz_min_detuning_ghz: float = 0.02
    zz_max: float = 0.3
    persistent_sigma: float = 0.3
    coherent_gate: str = "rzx"
    incoherent_depol: float = 0.0
    depol_max: float = 0.2
    zz_hops: int = 1
    zz_hop2_factor: float = 0.5


@dataclass(frozen=True)
class SystematicRealization:
    device_id: str
    spec: SystematicSpec
    overrotation: dict[tuple[int, int], float] = field(default_factory=dict)  # yönsüz kuplör → θ
    zz: dict[tuple[int, int], float] = field(default_factory=dict)  # (kapı qubiti, komşu) → φ
    depolarizing: dict[tuple[int, int], float] = field(default_factory=dict)  # yönsüz kuplör → p

    def to_dict(self) -> dict:
        return {
            "depolarizing": {f"{a}-{b}": v for (a, b), v in self.depolarizing.items()},
            "device_id": self.device_id,
            "spec": asdict(self.spec),
            "overrotation": {f"{a}-{b}": v for (a, b), v in self.overrotation.items()},
            "zz": {f"{a}>{b}": v for (a, b), v in self.zz.items()},
        }


@lru_cache(maxsize=None)
def systematic_realization(device_id: str, spec: SystematicSpec = SystematicSpec()) -> SystematicRealization:
    snap = get_snapshot(device_id)
    if not spec.enabled:
        return SystematicRealization(device_id, spec)
    rng = random.Random(derive_seed("systematic", device_id))

    def _hidden() -> float:
        return math.exp(rng.gauss(0.0, spec.persistent_sigma))

    edge_error: dict[tuple[int, int], list[float]] = {}
    for g in snap.gates:
        if g.gate in _TWO_Q and g.error is not None and len(g.qubits) == 2:
            edge_error.setdefault(tuple(sorted(g.qubits)), []).append(g.error)
    overrotation = {
        edge: min(spec.overrotation_max, spec.cx_overrotation * math.sqrt(sum(errs) / len(errs)) * _hidden())
        for edge, errs in sorted(edge_error.items())
    }

    freq = {q.qubit: q.frequency_ghz for q in snap.qubits}
    neighbours: dict[int, set[int]] = {}
    for a, b in snap.coupling_map:
        neighbours.setdefault(a, set()).add(b)
        neighbours.setdefault(b, set()).add(a)
    zz = {}
    for x in sorted(neighbours):
        for c in sorted(neighbours[x]):
            hidden = _hidden()
            if freq.get(x) is None or freq.get(c) is None:
                continue
            detuning = max(abs(freq[x] - freq[c]), spec.zz_min_detuning_ghz)
            zz[(x, c)] = min(spec.zz_max, spec.zz_strength / detuning * hidden)

    # Ek yasalar: varsayılan senaryoda rastgele sayı çekilmez, böylece eski veri
    # setleri bayt bayt aynı kalır.
    if spec.zz_hops >= 2:
        for x in sorted(neighbours):
            second = sorted({c for n in neighbours[x] for c in neighbours[n]} - neighbours[x] - {x})
            for c in second:
                hidden = _hidden()
                if freq.get(x) is None or freq.get(c) is None:
                    continue
                detuning = max(abs(freq[x] - freq[c]), spec.zz_min_detuning_ghz)
                zz[(x, c)] = min(spec.zz_max, spec.zz_hop2_factor * spec.zz_strength / detuning * hidden)
    depolarizing = {}
    if spec.incoherent_depol > 0:
        depolarizing = {
            edge: min(spec.depol_max, spec.incoherent_depol * (sum(errs) / len(errs)) * _hidden())
            for edge, errs in sorted(edge_error.items())
        }
    if spec.coherent_gate == "none":
        overrotation = {}
    return SystematicRealization(device_id, spec, overrotation, zz, depolarizing)


SCENARIOS: dict[str, SystematicSpec] = {
    # Öğrenilmiş gürültü modelinin varsaydığı aileyle aynı (iyi tanımlanmış).
    "specified": SystematicSpec(),
    # Koherent hata farklı eksende: RZX yerine hedef qubitte RX.
    "axis": SystematicSpec(coherent_gate="rx_target"),
    # Koherent hata yok; yerine CX sonrası ek depolarizasyon (hatayla orantılı).
    "incoherent": SystematicSpec(coherent_gate="none", incoherent_depol=3.0),
    # RZX + ZZ crosstalk iki adım ötedeki qubitlere de uzanıyor.
    "nonlocal": SystematicSpec(zz_hops=2),
}


def inject_systematic(transpiled: QuantumCircuit, real: SystematicRealization) -> QuantumCircuit:
    """Transpile edilmiş devreye kalıcı koherent hata kapılarını ekler.

    Eklenen kapılar (rzx, rzz, rz) gürültü modelinde tanımlı olmadığından Aer onları
    gürültüsüz, saf hata olarak uygular. Yalnızca devrenin zaten kullandığı
    qubitlere dokunulur; böylece Aer'in simüle ettiği qubit sayısı artmaz.
    """
    if not real.overrotation and not real.zz and not real.depolarizing:
        return transpiled
    coherent_gate = real.spec.coherent_gate
    active = {
        transpiled.find_bit(q).index
        for inst in transpiled.data
        if inst.operation.name not in {"barrier", "delay"}
        for q in inst.qubits
    }
    neighbours: dict[int, list[int]] = {}
    for x, c in real.zz:
        neighbours.setdefault(x, []).append(c)

    out = transpiled.copy_empty_like()
    for inst in transpiled.data:
        out.append(inst)
        if inst.operation.name not in _TWO_Q or len(inst.qubits) != 2:
            continue
        a, b = (transpiled.find_bit(q).index for q in inst.qubits)
        edge = tuple(sorted((a, b)))
        theta = real.overrotation.get(edge, 0.0)
        if theta:
            if coherent_gate == "rx_target":
                out.rx(theta, b)
            else:
                out.rzx(theta, a, b)
        p = real.depolarizing.get(edge, 0.0)
        if p:
            from qiskit_aer.noise import depolarizing_error

            out.append(depolarizing_error(p, 2).to_instruction(), [a, b])
        for x in (a, b):
            for c in neighbours.get(x, []):
                if c in (a, b):
                    continue
                phi = real.zz.get((x, c), 0.0)
                if not phi:
                    continue
                if c in active:
                    out.rzz(phi, x, c)
                else:
                    out.rz(phi, x)
    return out


# --- gürültülü çalıştırma ---------------------------------------------------


# Above this many active qubits the density matrix (16·4^n bytes: 256 MB at 12, 64 GB
# at 16) is never used; Aer's automatic choice would pick it whenever shots > 2^n.
DENSITY_MATRIX_MAX_QUBITS = 12


class SimulationTooLarge(Exception):
    """The simulator cannot hold this circuit in memory; retrying will not help."""

    code = "SIMULATION_TOO_LARGE"


def active_qubit_count(circuit: QuantumCircuit) -> int:
    return len({
        circuit.find_bit(q).index
        for instruction in circuit.data
        if instruction.operation.name not in {"barrier", "delay"}
        for q in instruction.qubits
    })


def aer_method(active_qubits: int) -> str:
    return "automatic" if active_qubits <= DENSITY_MATRIX_MAX_QUBITS else "statevector"


def run_noisy(
    transpiled: QuantumCircuit, noise_model, num_clbits: int, shots: int = DEFAULT_SHOTS, seed: int = 0
) -> Distribution:
    """Cihaza transpile edilmiş devreyi gürültü modeliyle örnekler.

    Aer, devrede kullanılmayan qubitleri simülasyondan çıkarır; 127 qubitlik bir
    cihazda 5 qubitlik devre 5 qubit olarak simüle edilir. Up to
    ``DENSITY_MATRIX_MAX_QUBITS`` active qubits Aer chooses the method itself (as
    when the datasets were made); above that it samples state-vector trajectories.
    """
    from qiskit.exceptions import QiskitError
    from qiskit_aer import AerSimulator

    active = active_qubit_count(transpiled)
    method = aer_method(active)
    result = AerSimulator(method=method, noise_model=noise_model).run(
        transpiled, shots=shots, seed_simulator=seed
    ).result()
    try:
        counts = result.get_counts()
    except QiskitError as exc:
        if "Insufficient memory" in str(exc):
            raise SimulationTooLarge(
                f"{active} active qubits do not fit in the simulator's memory ({method})."
            ) from exc
        raise
    return Distribution.from_counts(counts, num_clbits)


# --- kesin (örneklemesiz) gürültülü dağılım ---------------------------------


def no_drift_spec(spec: DriftSpec = DriftSpec()) -> DriftSpec:
    """Yalnızca bildirilen kalibrasyon + (varsa) asimetrik readout; sapma yok."""
    return DriftSpec(
        readout_fraction=0.0, gate_1q_fraction=0.0, gate_2q_fraction=0.0, coherence_fraction=0.0,
        asymmetric_readout=spec.asymmetric_readout,
    )


def _readout_matrices(device_id: str, qubits: list[int], asymmetric: bool) -> list:
    import numpy as np

    cal = {q.qubit: q for q in get_snapshot(device_id).qubits}
    mats = []
    for q in qubits:
        c = cal.get(q)
        if c is None:
            mats.append(np.eye(2))
            continue
        if asymmetric and c.prob_meas1_prep0 is not None and c.prob_meas0_prep1 is not None:
            p01, p10 = c.prob_meas1_prep0, c.prob_meas0_prep1
        else:
            p01 = p10 = c.readout_error or 0.0
        p01, p10 = min(p01, _MAX_READOUT_ERROR), min(p10, _MAX_READOUT_ERROR)
        mats.append(np.array([[1 - p01, p10], [p01, 1 - p10]]))  # sütun: gerçek, satır: okunan
    return mats


def exact_noisy_distributions(
    circuits: list[QuantumCircuit], device_id: str, noise_model, asymmetric_readout: bool = True
) -> list[Distribution]:
    """Transpile edilmiş devrelerin gürültülü çıktı dağılımı, shot gürültüsü olmadan.

    Aer density-matrix yöntemiyle ölçümden hemen önceki kesin olasılıklar alınır,
    readout hatası bildirilen kalibrasyondan analitik olarak uygulanır. Sonuç
    parametrelere göre pürüzsüzdür; bu yüzden öğrenilmiş gürültü modelinin
    optimizasyonunda kullanılır. Ölçümlerin devre sonunda olması gerekir.
    """
    import numpy as np
    from qiskit_aer import AerSimulator

    prepared, layouts = [], []
    for qc in circuits:
        mapping = _final_measurements(qc)
        if mapping is None:
            raise ValueError("Kesin dağılım için ölçümler devre sonunda olmalı.")
        clbits = sorted(mapping)
        qubits = [mapping[c] for c in clbits]
        body = qc.remove_final_measurements(inplace=False)
        body.save_probabilities(qubits, label="p")
        prepared.append(body)
        layouts.append((qc.num_clbits, clbits, qubits))

    sim = AerSimulator(method="density_matrix", noise_model=noise_model)
    result = sim.run(prepared, shots=1, seed_simulator=0).result()
    out = []
    for i, (num_clbits, clbits, qubits) in enumerate(layouts):
        probs = np.asarray(result.data(i)["p"], dtype=float)
        k = len(qubits)
        tensor = probs.reshape([2] * k) if k else probs
        for pos, mat in enumerate(_readout_matrices(device_id, qubits, asymmetric_readout)):
            axis = k - 1 - pos
            tensor = np.moveaxis(np.tensordot(mat, tensor, axes=([1], [axis])), 0, axis)
        flat = np.clip(tensor.reshape(-1), 0, None)
        dist = {}
        for idx, p in enumerate(flat):
            if p <= 1e-12:
                continue
            bits = ["0"] * num_clbits
            for pos, c in enumerate(clbits):
                bits[num_clbits - 1 - c] = "1" if (idx >> pos) & 1 else "0"
            key = "".join(bits)
            dist[key] = dist.get(key, 0.0) + float(p)
        out.append(Distribution.from_probabilities(dist, num_clbits))
    return out
