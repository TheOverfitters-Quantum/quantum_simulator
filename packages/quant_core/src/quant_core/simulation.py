"""SS-06 Ideal, baseline and synthetic reference simulation (FR-07, FR-08, KD-04).

Three outputs for the same circuit:

| | Noise model | Meaning |
|---|---|---|
| **ideal** | none (statevector, exact probabilities) | noiseless expected result |
| **baseline** | ``NoiseModel.from_backend`` — the device's *reported* calibration | the Qiskit Aer baseline in the docs |
| **reference** | a hidden, randomly *shifted* copy of the reported calibration + asymmetric readout | the "real device" ML tries to predict |

The difference between reference and baseline has three sources (all produced
without writing physics, using only Qiskit parameters and standard gates):

1. **Calibration drift:** readout on some qubits, error on some gates and T1/T2 on
   some qubits differ from the reported values. Which ones and by how much is sampled
   at random from a seed and recorded as a ``DriftRealization``.
2. **Asymmetric readout:** the baseline treats readout error as symmetric; on real
   devices the 1→0 error is usually larger than 0→1. Fake backends carry the two
   probabilities separately (prob_meas0_prep1 / prob_meas1_prep0); the reference uses them.
3. **Systematic errors** (``SystematicSpec``): coherent errors that are *persistent* on
   each device and depend on circuit structure — CX over-rotation and ZZ crosstalk to
   neighbouring qubits. Their size comes from the reported calibration (CX error, qubit
   frequencies) and a hidden device-specific factor. The baseline does not include them;
   they are the main signal ML can learn.

The ML model sees only the reported calibration and the circuit, never the drift.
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
    """Stable 31-bit seed from parts (NFR-10: same input → same seed)."""
    digest = hashlib.sha256(":".join(map(str, parts)).encode()).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


# --- ideal -----------------------------------------------------------------


def _final_measurements(qc: QuantumCircuit) -> Optional[dict[int, int]]:
    """{clbit: qubit} if every measurement is at the end of the circuit, otherwise None."""
    mapping: dict[int, int] = {}
    measured_qubits: set[int] = set()
    for instruction in qc.data:
        name = instruction.operation.name
        qubits = [qc.find_bit(q).index for q in instruction.qubits]
        if name == "measure":
            mapping[qc.find_bit(instruction.clbits[0]).index] = qubits[0]
            measured_qubits.add(qubits[0])
        elif name != "barrier" and measured_qubits.intersection(qubits):
            return None  # an operation follows on a measured qubit
    return mapping


def ideal_distribution(qc: QuantumCircuit, fallback_shots: int = 100_000, seed: int = 0) -> Distribution:
    """FR-07: noiseless output distribution.

    If measurements are at the end of the circuit, exact probabilities (statevector) are
    returned. With mid-circuit measurements it falls back to noiseless Aer sampling (the
    ``shots`` field is set).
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
        bits = ["0"] * qc.num_clbits  # unmeasured classical bits stay 0
        for pos, clbit in enumerate(clbits):
            bits[qc.num_clbits - 1 - clbit] = key[len(key) - 1 - pos]
        bitstring = "".join(bits)
        probs[bitstring] = probs.get(bitstring, 0.0) + value
    return Distribution.from_probabilities(probs, qc.num_clbits)


# --- noise models -----------------------------------------------------------


@lru_cache(maxsize=None)
def baseline_noise_model(device_id: str):
    """FR-08: Qiskit Aer noise model from the device's reported calibration."""
    from qiskit_aer.noise import NoiseModel

    return NoiseModel.from_backend(get_backend(device_id))


@dataclass(frozen=True)
class DriftSpec:
    """How "misleading" the synthetic reference's calibration is (KD-04).

    Each ``*_fraction`` is the share of affected qubits/couplers and each ``*_range`` is
    the factor range. Factors are sampled log-uniformly (×0.5 and ×2 equally likely).
    """

    readout_fraction: float = 0.3
    readout_range: tuple[float, float] = (0.5, 3.0)
    gate_1q_fraction: float = 0.2
    gate_1q_range: tuple[float, float] = (0.7, 3.0)
    gate_2q_fraction: float = 0.3
    gate_2q_range: tuple[float, float] = (0.7, 3.0)
    coherence_fraction: float = 0.3
    coherence_range: tuple[float, float] = (0.5, 1.0)  # T1/T2 only get shorter
    asymmetric_readout: bool = True


@dataclass(frozen=True)
class DriftRealization:
    """Hidden drift sampled for one device. Not an ML input; kept for analysis."""

    device_id: str
    seed: int
    spec: DriftSpec
    readout: dict[int, float] = field(default_factory=dict)
    gate_1q: dict[int, float] = field(default_factory=dict)
    gate_2q: dict[tuple[int, int], float] = field(default_factory=dict)  # undirected coupler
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
    """Drifted copy of the reported calibration. The original backend is unchanged."""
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
        target.qubit_properties = updated  # the list must be assigned as a whole
    return backend


@lru_cache(maxsize=64)
def _reference_noise_model_cached(device_id: str, seed: int, spec: DriftSpec):
    return _build_reference_noise_model(sample_drift(device_id, seed, spec))


def reference_noise_model(drift: DriftRealization):
    """Noise model of the synthetic reference device (KD-04)."""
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
            p01 = min(_MAX_READOUT_ERROR, q.prob_meas1_prep0 * factor)  # prepared 0, read 1
            p10 = min(_MAX_READOUT_ERROR, q.prob_meas0_prep1 * factor)  # prepared 1, read 0
        else:  # without asymmetric values, fall back to the (drifted) symmetric one
            props = measure.get((q.qubit,)) if measure else None
            if props is None or props.error is None:
                continue
            p01 = p10 = props.error
        if p01 == 0 and p10 == 0:
            continue
        noise.add_readout_error(ReadoutError([[1 - p01, p01], [p10, 1 - p10]]), [q.qubit])
    return noise


# --- systematic (persistent, coherent) errors ------------------------------

_TWO_Q = {"cx", "ecr", "cz"}


@dataclass(frozen=True)
class SystematicSpec:
    """Persistent coherent errors per device (KD-04, source 3).

    * CX over-rotation: ``RZX(θ)`` after every two-qubit gate,
      ``θ = min(overrotation_max, cx_overrotation · √(reported error) · hidden_factor)``.
    * ZZ crosstalk: during a two-qubit gate, for neighbour c of gate qubit x,
      ``RZZ(φ)`` (if c is not in the circuit it is |0⟩, so ``RZ(φ)`` on x),
      ``φ = zz_strength / max(|f_x − f_c|, zz_min_detuning_ghz) · hidden_factor``.

    Hidden factors are log-normal (``persistent_sigma``) and depend only on the device:
    they are the same in every drift of that device.

    For misspecified-family tests (KD-05) the law can be changed:

    * ``coherent_gate``: ``"rzx"`` (default), ``"rx_target"`` (on the target qubit
      ``RX(θ)``) ya da ``"none"``.
    * ``incoherent_depol``: if > 0, two-qubit depolarisation after every two-qubit
      gate, ``p = min(depol_max, incoherent_depol · error · hidden_factor)``.
    * ``zz_hops``: if 2, crosstalk also reaches qubits two hops away
      (attenuated by ``zz_hop2_factor``).

    Ready-made scenarios: ``SCENARIOS``.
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
    overrotation: dict[tuple[int, int], float] = field(default_factory=dict)  # undirected coupler → θ
    zz: dict[tuple[int, int], float] = field(default_factory=dict)  # (gate qubit, neighbour) → φ
    depolarizing: dict[tuple[int, int], float] = field(default_factory=dict)  # undirected coupler → p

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

    # Extra laws: the default scenario draws no random numbers, so old datasets
    # stay byte-for-byte identical.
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
    # Same family the learned noise model assumes (well specified).
    "specified": SystematicSpec(),
    # Coherent error on a different axis: RX on the target qubit instead of RZX.
    "axis": SystematicSpec(coherent_gate="rx_target"),
    # No coherent error; extra depolarisation after CX instead (proportional to the error).
    "incoherent": SystematicSpec(coherent_gate="none", incoherent_depol=3.0),
    # RZX + ZZ crosstalk that also reaches qubits two hops away.
    "nonlocal": SystematicSpec(zz_hops=2),
}


def inject_systematic(transpiled: QuantumCircuit, real: SystematicRealization) -> QuantumCircuit:
    """Add the persistent coherent error gates to a transpiled circuit.

    The added gates (rzx, rzz, rz) are not defined in the noise model, so Aer applies
    them noiselessly, as pure error. Only qubits the circuit already uses are touched,
    so the number of qubits Aer simulates does not grow.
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


# --- noisy execution --------------------------------------------------------


# Above this many active qubits the density matrix (16·4^n bytes: 256 MB at 12, 64 GB
# at 16) is never used; Aer's automatic choice would pick it whenever shots > 2^n.
DENSITY_MATRIX_MAX_QUBITS = 12
# exact_noisy_distributions above that limit: state-vector trajectories averaged.
EXACT_TRAJECTORIES = 256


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
    """Sample a device-transpiled circuit with a noise model.

    Aer drops qubits the circuit does not use, so a 5-qubit circuit on a 127-qubit
    device is simulated as 5 qubits. Up to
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


# --- exact (sampling-free) noisy distribution ------------------------------


def no_drift_spec(spec: DriftSpec = DriftSpec()) -> DriftSpec:
    """Reported calibration only + asymmetric readout (if any); no drift."""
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
        mats.append(np.array([[1 - p01, p10], [p01, 1 - p10]]))  # column: true, row: read
    return mats


_COMPACT_CACHE: dict = {}


def _compact(body: QuantumCircuit, noise_model, keep: list[int] = ()):
    """``body`` moved onto its active qubits, with the noise model restricted to them.

    Returns (circuit, noise model, physical → compact index), or None when the circuit
    cannot be moved (delays: the noise model's relaxation pass works on physical
    qubits). ``keep``: qubits to carry over even without gates (measured ones).
    Readout errors are left out: the caller applies readout analytically.
    """
    from qiskit_aer.noise import NoiseModel

    if any(ins.operation.name == "delay" for ins in body.data):
        return None
    active = sorted({
        body.find_bit(q).index for ins in body.data if ins.operation.name != "barrier" for q in ins.qubits
    } | set(keep))
    index = {q: i for i, q in enumerate(active)}
    packed = QuantumCircuit(max(len(active), 1), body.num_clbits)
    for ins in body.data:
        if ins.operation.name == "barrier":
            continue
        packed.append(ins.operation, [index[body.find_bit(q).index] for q in ins.qubits],
                      [body.find_bit(c).index for c in ins.clbits])
    key = (id(noise_model), tuple(active))
    hit = _COMPACT_CACHE.get(key)
    if hit is None or hit[0] is not noise_model:
        model = NoiseModel(basis_gates=sorted(noise_model.basis_gates))
        for name, error in noise_model._default_quantum_errors.items():
            model.add_all_qubit_quantum_error(error, name, warnings=False)
        for name, by_qubits in noise_model._local_quantum_errors.items():
            for qs, error in by_qubits.items():
                if all(q in index for q in qs):
                    model.add_quantum_error(error, name, [index[q] for q in qs], warnings=False)
        if len(_COMPACT_CACHE) > 50_000:
            _COMPACT_CACHE.clear()
        hit = _COMPACT_CACHE[key] = (noise_model, model)
    return packed, hit[1], index


def exact_noisy_distributions(
    circuits: list[QuantumCircuit], device_id: str, noise_model, asymmetric_readout: bool = True,
    compact: bool = True,
) -> list[Distribution]:
    """Noisy output distribution of transpiled circuits, without shot noise.

    Exact probabilities just before measurement come from Aer's density-matrix method,
    and readout error is applied analytically from the reported calibration. The result
    is smooth in the parameters, which is why the learned noise model is optimised with
    it. Measurements must be at the end of the circuit.

    Above ``DENSITY_MATRIX_MAX_QUBITS`` active qubits the density matrix does not fit
    (64 GB at 16), so those circuits get the mean probabilities of
    ``EXACT_TRAJECTORIES`` state-vector trajectories instead (fixed seed, so the same
    input gives the same output). That is an estimate, not exact.

    ``compact``: each circuit is simulated on its active qubits only, with the noise
    model cut down to them (``_compact``). The result is the same; on a 127/156-qubit
    device it is much faster, because Aer otherwise handles the whole device's noise
    model for every circuit.
    """
    import numpy as np
    from qiskit_aer import AerSimulator

    out = []
    for qc in circuits:
        mapping = _final_measurements(qc)
        if mapping is None:
            raise ValueError("Kesin dağılım için ölçümler devre sonunda olmalı.")
        clbits = sorted(mapping)
        qubits = [mapping[c] for c in clbits]
        num_clbits = qc.num_clbits
        body = qc.remove_final_measurements(inplace=False)
        model, measured = noise_model, qubits
        if compact:
            packed = _compact(body, noise_model, qubits)
            if packed is not None:
                body, model, index = packed
                measured = [index[q] for q in qubits]
        body.save_probabilities(measured, label="p")
        large = active_qubit_count(body) > DENSITY_MATRIX_MAX_QUBITS
        method, shots = ("statevector", EXACT_TRAJECTORIES) if large else ("density_matrix", 1)
        result = AerSimulator(method=method, noise_model=model).run(body, shots=shots, seed_simulator=0).result()
        probs = np.asarray(result.data(0)["p"], dtype=float)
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
