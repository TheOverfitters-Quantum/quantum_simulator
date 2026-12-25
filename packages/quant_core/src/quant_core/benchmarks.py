"""SS-08 Benchmark circuit pool (FR-14).

Families (the groups in Specification FR-8):

| Family | Group | Ideal output | Why it is useful |
|---|---|---|---|
| basis | calibration / single-qubit | single bitstring | pure readout error |
| superposition | calibration / single-qubit | uniform | single-qubit gate + readout |
| bell, ghz | entanglement | 0…0 and 1…1 | two-qubit error accumulation |
| clifford | random Clifford | varies | diversity |
| mirror | random, U·U⁻¹ | 0…0 | depth ↔ error relation, known ideal result |
| hea | low-depth parametric | varies | VQE-like circuits |
| bv | small algorithm (Bernstein–Vazirani) | hidden string | algorithmic structure |
| grover | small algorithm | weighted to the marked state | multi-controlled gates |

Generation is deterministic: same (family, n, instance, seed) → same circuit and same QASM.
Circuits are reduced to standard gates and written as OpenQASM 3 (PR-03), so the pool
can be stored as versionable text files.
"""
from __future__ import annotations

import hashlib
import math
import random
from dataclasses import dataclass, field
from typing import Callable

from qiskit import QuantumCircuit, qasm3, transpile

# Gates defined in stdgates.inc; the QASM 3 export uses only these.
_STD_BASIS = ["id", "x", "y", "z", "h", "s", "sdg", "t", "tdg", "sx", "rx", "ry", "rz", "cx", "cz", "swap", "ccx"]


@dataclass(frozen=True)
class BenchmarkCircuit:
    name: str
    family: str
    num_qubits: int
    instance: int
    seed: int
    qasm: str
    params: dict = field(default_factory=dict)

    @property
    def circuit(self) -> QuantumCircuit:
        return qasm3.loads(self.qasm)


def _measure_all(qc: QuantumCircuit) -> QuantumCircuit:
    qc.measure(range(qc.num_qubits), range(qc.num_qubits))
    return qc


def _basis(n: int, rng: random.Random) -> tuple[QuantumCircuit, dict]:
    bits = [rng.randint(0, 1) for _ in range(n)]
    qc = QuantumCircuit(n, n)
    for i, b in enumerate(bits):
        if b:
            qc.x(i)
    return _measure_all(qc), {"state": "".join(map(str, reversed(bits)))}


def _superposition(n: int, rng: random.Random) -> tuple[QuantumCircuit, dict]:
    qc = QuantumCircuit(n, n)
    qc.h(range(n))
    return _measure_all(qc), {}


def _bell(n: int, rng: random.Random) -> tuple[QuantumCircuit, dict]:
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    return _measure_all(qc), {}


def _ghz(n: int, rng: random.Random) -> tuple[QuantumCircuit, dict]:
    qc = QuantumCircuit(n, n)
    qc.h(0)
    for i in range(n - 1):
        qc.cx(i, i + 1)
    return _measure_all(qc), {}


def _clifford(n: int, rng: random.Random) -> tuple[QuantumCircuit, dict]:
    from qiskit.quantum_info import random_clifford

    seed = rng.randrange(2**31)
    qc = QuantumCircuit(n, n)
    qc.compose(random_clifford(n, seed=seed).to_circuit(), inplace=True)
    return _measure_all(qc), {"clifford_seed": seed}


def _random_layer(qc: QuantumCircuit, rng: random.Random) -> None:
    n = qc.num_qubits
    for q in range(n):
        qc.rx(rng.uniform(0, 2 * math.pi), q)
        qc.rz(rng.uniform(0, 2 * math.pi), q)
    order = list(range(n))
    rng.shuffle(order)
    for a, b in zip(order[::2], order[1::2]):
        qc.cx(a, b)


def _mirror(n: int, rng: random.Random) -> tuple[QuantumCircuit, dict]:
    layers = rng.randint(1, 4)
    half = QuantumCircuit(n)
    for _ in range(layers):
        _random_layer(half, rng)
    qc = QuantumCircuit(n, n)
    qc.compose(half, inplace=True)
    qc.barrier()  # keeps the transpiler from cancelling U·U⁻¹ away
    qc.compose(half.inverse(), inplace=True)
    return _measure_all(qc), {"layers": layers}


def _hea(n: int, rng: random.Random) -> tuple[QuantumCircuit, dict]:
    layers = rng.randint(1, 3)
    qc = QuantumCircuit(n, n)
    for _ in range(layers):
        for q in range(n):
            qc.ry(rng.uniform(0, 2 * math.pi), q)
            qc.rz(rng.uniform(0, 2 * math.pi), q)
        for q in range(n - 1):
            qc.cx(q, q + 1)
    for q in range(n):
        qc.ry(rng.uniform(0, 2 * math.pi), q)
    return _measure_all(qc), {"layers": layers}


def _bv(n: int, rng: random.Random) -> tuple[QuantumCircuit, dict]:
    """n qubits: n−1 data qubits + 1 ancilla. Only the data qubits are measured."""
    data = n - 1
    secret = [rng.randint(0, 1) for _ in range(data)]
    if not any(secret):
        secret[rng.randrange(data)] = 1
    qc = QuantumCircuit(n, data)
    qc.x(data)
    qc.h(range(n))
    for i, bit in enumerate(secret):
        if bit:
            qc.cx(i, data)
    qc.h(range(data))
    qc.measure(range(data), range(data))
    return qc, {"secret": "".join(map(str, reversed(secret)))}


def _grover(n: int, rng: random.Random) -> tuple[QuantumCircuit, dict]:
    """2 or 3 qubits, one marked state, one iteration."""
    marked = [rng.randint(0, 1) for _ in range(n)]
    qc = QuantumCircuit(n, n)
    qc.h(range(n))

    def _flip_marked():
        for i, bit in enumerate(marked):
            if not bit:
                qc.x(i)

    def _cz_all():
        qc.h(n - 1)
        if n == 2:
            qc.cx(0, 1)
        else:
            qc.ccx(0, 1, 2)
        qc.h(n - 1)

    _flip_marked()
    _cz_all()
    _flip_marked()
    qc.h(range(n))
    qc.x(range(n))
    _cz_all()
    qc.x(range(n))
    qc.h(range(n))
    return _measure_all(qc), {"marked": "".join(map(str, reversed(marked)))}


@dataclass(frozen=True)
class Family:
    name: str
    builder: Callable[[int, random.Random], tuple[QuantumCircuit, dict]]
    min_qubits: int
    max_qubits: int | None = None  # None: unlimited
    deterministic: bool = False  # True: one instance per n is enough


FAMILIES: dict[str, Family] = {
    f.name: f
    for f in [
        Family("basis", _basis, 1),
        Family("superposition", _superposition, 1, deterministic=True),
        Family("bell", _bell, 2, 2, deterministic=True),
        Family("ghz", _ghz, 3, deterministic=True),
        Family("clifford", _clifford, 1),
        Family("mirror", _mirror, 2),
        Family("hea", _hea, 2),
        Family("bv", _bv, 2),
        Family("grover", _grover, 2, 3),
    ]
}


def _instance_seed(seed: int, family: str, n: int, instance: int) -> int:
    digest = hashlib.sha256(f"{seed}:{family}:{n}:{instance}".encode()).digest()
    return int.from_bytes(digest[:4], "big")


def build(family: str, num_qubits: int, instance: int = 0, seed: int = 0) -> BenchmarkCircuit:
    fam = FAMILIES[family]
    if num_qubits < fam.min_qubits or (fam.max_qubits and num_qubits > fam.max_qubits):
        raise ValueError(f"{family} ailesi {num_qubits} qubit desteklemiyor.")
    inst_seed = _instance_seed(seed, family, num_qubits, instance)
    qc, params = fam.builder(num_qubits, random.Random(inst_seed))
    qc.name = f"{family}_n{num_qubits}_i{instance}"
    std = transpile(qc, basis_gates=_STD_BASIS, optimization_level=0)
    return BenchmarkCircuit(
        name=qc.name,
        family=family,
        num_qubits=num_qubits,
        instance=instance,
        seed=inst_seed,
        qasm=qasm3.dumps(std),
        params=params,
    )


def generate_suite(
    max_qubits: int,
    instances: int = 3,
    seed: int = 0,
    families: list[str] | None = None,
    min_qubits: int = 1,
) -> list[BenchmarkCircuit]:
    """``instances`` circuits for each family × qubit count (1 for deterministic families)."""
    suite = []
    for name in families or list(FAMILIES):
        fam = FAMILIES[name]
        hi = min(max_qubits, fam.max_qubits or max_qubits)
        for n in range(max(min_qubits, fam.min_qubits), hi + 1):
            for i in range(1 if fam.deterministic else instances):
                suite.append(build(name, n, i, seed))
    return suite
