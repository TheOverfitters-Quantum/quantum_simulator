"""SS-04 Circuit processing — parsing, validation, feature extraction, transpiling to a device.

There is no fixed qubit limit (KD-01): the circuit must fit the chosen device and be
mappable onto its coupling map. A circuit is never rejected for simulation cost; only a
``simulation_risk`` note is produced.

Errors are reported as ``CircuitError`` with a fixed ``code`` and, where possible, a
line number (FR-02, NFR-03).
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import re
from dataclasses import dataclass, field
from typing import Optional

from qiskit import QuantumCircuit

# Error codes — part of the API contract, do not change.
PARSE_ERROR = "PARSE_ERROR"
NO_MEASUREMENT = "NO_MEASUREMENT"
UNKNOWN_DEVICE = "UNKNOWN_DEVICE"
CAPACITY_EXCEEDED = "CAPACITY_EXCEEDED"
MAPPING_ERROR = "MAPPING_ERROR"

# Measurements, barriers etc. are not counted as gates.
_NON_GATE_OPS = {"measure", "barrier", "reset", "delay"}
_CX_NAMES = {"cx", "cnot"}

# Simulation cost thresholds (KD-01). For noisy simulation every extra qubit
# multiplies density-matrix memory by ~4.
SIM_RISK_LOW_MAX = 15
SIM_RISK_MEDIUM_MAX = 25

DEFAULT_OPTIMIZATION_LEVEL = 1
DEFAULT_SEED_TRANSPILER = 1234

_VERSION_RE = re.compile(r"^\s*OPENQASM\s+(\d+)(?:\.(\d+))?\s*;", re.MULTILINE)
# Line information in the forms "line 5:0 ...", "<input>:5,0: ..." or "4,0: ...".
_LINE_RES = (
    re.compile(r"line (\d+):\d+"),
    re.compile(r"(?:^|:)(\d+),\d+:"),
)


class CircuitError(Exception):
    def __init__(self, code: str, message: str, line: Optional[int] = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.line = line


@dataclass(frozen=True)
class LogicalFeatures:
    """FR-04: features of the circuit as the user wrote it (before transpiling)."""

    num_qubits: int
    num_clbits: int
    depth: int
    gate_count_total: int
    single_qubit_gate_count: int
    two_qubit_gate_count: int
    multi_qubit_gate_count: int
    cx_count: int
    measurement_count: int


@dataclass(frozen=True)
class TranspileResult:
    """FR-04/FR-05: the circuit adapted to the device and its physical qubit mapping."""

    device_id: str
    optimization_level: int
    seed_transpiler: int
    depth: int
    gate_count_total: int
    two_qubit_gate_count: int
    # initial_layout[i]: the physical qubit logical qubit i is initially placed on.
    initial_layout: list[int]
    # final_layout[i]: the physical qubit holding logical qubit i after routing (SWAPs).
    final_layout: list[int]
    # Physical qubits touched by any operation (including routing intermediates).
    active_qubits: list[int]
    circuit: QuantumCircuit = field(repr=False, compare=False)
    # measured_qubits[c]: the physical qubit measured into classical bit c (None if unmeasured).
    measured_qubits: list[Optional[int]] = field(default_factory=list)
    # Two-qubit gate count per undirected coupler ("a-b", a<b).
    edge_counts: dict[str, int] = field(default_factory=dict)


def _find_line(text: str) -> Optional[int]:
    for pattern in _LINE_RES:
        match = pattern.search(text)
        if match:
            return int(match.group(1))
    return None


def parse_qasm(qasm_text: str) -> QuantumCircuit:
    """Parse OpenQASM 3.0 (primary, PR-03) or 2.0 text.

    The parser is chosen from the version header; trying the wrong parser would hide
    the real error behind an unrelated message.
    """
    match = _VERSION_RE.search(qasm_text)
    if match is None:
        raise CircuitError(
            PARSE_ERROR,
            "OPENQASM sürüm başlığı bulunamadı (ör. 'OPENQASM 3.0;' veya 'OPENQASM 2.0;').",
            line=1,
        )
    major = int(match.group(1))

    # qasm3 syntax errors are written to stderr by ANTLR and the exception only says
    # "parse failed"; we capture stderr so the line information is not lost.
    captured = io.StringIO()
    try:
        with contextlib.redirect_stderr(captured):
            if major == 3:
                from qiskit import qasm3

                return qasm3.loads(qasm_text)
            if major == 2:
                return QuantumCircuit.from_qasm_str(qasm_text)
    except Exception as exc:  # noqa: BLE001 — user input, any parser error
        detail = captured.getvalue().strip() or str(exc)
        detail = detail.strip().strip('"')
        raise CircuitError(
            PARSE_ERROR, f"Devre ayrıştırılamadı: {detail}", line=_find_line(detail)
        ) from exc
    raise CircuitError(PARSE_ERROR, f"Desteklenmeyen OpenQASM sürümü: {major}.", line=1)


def circuit_hash(qasm_text: str) -> str:
    """FR-01: same circuit text (ignoring whitespace differences) → same hash."""
    normalized = "\n".join(
        line.strip() for line in qasm_text.strip().splitlines() if line.strip()
    )
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _gate_arity_counts(qc: QuantumCircuit) -> tuple[int, int, int]:
    single = two = multi = 0
    for instruction in qc.data:
        if instruction.operation.name in _NON_GATE_OPS:
            continue
        arity = len(instruction.qubits)
        if arity == 1:
            single += 1
        elif arity == 2:
            two += 1
        elif arity > 2:
            multi += 1
    return single, two, multi


def extract_features(qc: QuantumCircuit) -> LogicalFeatures:
    """FR-04: logical circuit features.

    Two-qubit gates are counted per instruction; there is no shortcut that counts every
    instance of a gate name because one instance acts on 2 qubits.
    """
    single, two, multi = _gate_arity_counts(qc)
    ops = qc.count_ops()
    return LogicalFeatures(
        num_qubits=qc.num_qubits,
        num_clbits=qc.num_clbits,
        depth=qc.depth(),
        gate_count_total=single + two + multi,
        single_qubit_gate_count=single,
        two_qubit_gate_count=two,
        multi_qubit_gate_count=multi,
        cx_count=sum(ops.get(name, 0) for name in _CX_NAMES),
        measurement_count=ops.get("measure", 0),
    )


def require_measurement(qc: QuantumCircuit) -> None:
    if qc.count_ops().get("measure", 0) == 0:
        raise CircuitError(
            NO_MEASUREMENT,
            "Devrede ölçüm (measure) yok; analiz için en az bir ölçüm gerekir.",
        )


def transpile_for_device(
    qc: QuantumCircuit,
    backend,
    optimization_level: int = DEFAULT_OPTIMIZATION_LEVEL,
    seed_transpiler: int = DEFAULT_SEED_TRANSPILER,
) -> TranspileResult:
    """FR-03 + FR-05: check that the circuit fits and maps onto the device, then transpile.

    With a fixed seed, same circuit + same device → same mapping (NFR-10).
    """
    from qiskit import transpile

    if qc.num_qubits > backend.num_qubits:
        raise CircuitError(
            CAPACITY_EXCEEDED,
            f"Devre {qc.num_qubits} qubit gerektiriyor; '{backend.name}' cihazında "
            f"{backend.num_qubits} qubit var. Daha büyük bir cihaz seçin.",
        )
    try:
        transpiled = transpile(
            qc,
            backend,
            optimization_level=optimization_level,
            seed_transpiler=seed_transpiler,
        )
    except Exception as exc:  # noqa: BLE001 — Qiskit transpiler errors are a broad family
        raise CircuitError(
            MAPPING_ERROR,
            f"Devre '{backend.name}' cihazının bağlantı yapısına eşlenemedi: {exc}",
        ) from exc

    single, two, multi = _gate_arity_counts(transpiled)
    active = sorted(
        {
            transpiled.find_bit(q).index
            for instruction in transpiled.data
            if instruction.operation.name not in {"barrier", "delay"}
            for q in instruction.qubits
        }
    )
    measured: list[Optional[int]] = [None] * transpiled.num_clbits
    edge_counts: dict[str, int] = {}
    for instruction in transpiled.data:
        if instruction.operation.name == "measure":
            clbit = transpiled.find_bit(instruction.clbits[0]).index
            measured[clbit] = transpiled.find_bit(instruction.qubits[0]).index
        elif len(instruction.qubits) == 2 and instruction.operation.name not in {"barrier", "delay"}:
            a, b = sorted(transpiled.find_bit(q).index for q in instruction.qubits)
            edge_counts[f"{a}-{b}"] = edge_counts.get(f"{a}-{b}", 0) + 1
    layout = transpiled.layout
    return TranspileResult(
        device_id=backend.name,
        optimization_level=optimization_level,
        seed_transpiler=seed_transpiler,
        depth=transpiled.depth(),
        gate_count_total=single + two + multi,
        two_qubit_gate_count=two,
        initial_layout=list(layout.initial_index_layout(filter_ancillas=True)) if layout else list(range(qc.num_qubits)),
        final_layout=list(layout.final_index_layout(filter_ancillas=True)) if layout else list(range(qc.num_qubits)),
        active_qubits=active,
        measured_qubits=measured,
        edge_counts=dict(sorted(edge_counts.items())),
        circuit=transpiled,
    )


def physical_ops(transpiled: QuantumCircuit) -> list[list]:
    """Gate list of the transpiled circuit: ``[name, [physical qubits], [parameters]]``.

    Barriers and delays are skipped; a measurement carries its classical bit instead of
    parameters (``["measure", [q], [clbit]]``). Qiskit-free ML code (the GNN) builds the
    circuit graph from this.
    """
    ops = []
    for inst in transpiled.data:
        name = inst.operation.name
        if name in {"barrier", "delay"}:
            continue
        qubits = [transpiled.find_bit(q).index for q in inst.qubits]
        if name == "measure":
            extra = [transpiled.find_bit(inst.clbits[0]).index]
        else:
            extra = []
            for p in inst.operation.params:
                try:
                    extra.append(round(float(p), 10))
                except (TypeError, ValueError):
                    extra.append(0.0)
        ops.append([name, qubits, extra])
    return ops


def simulation_risk(num_qubits: int) -> str:
    """Informational cost note; the circuit is not rejected because of it (KD-01)."""
    if num_qubits <= SIM_RISK_LOW_MAX:
        return "low"
    if num_qubits <= SIM_RISK_MEDIUM_MAX:
        return "medium"
    return "high"
