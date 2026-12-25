import pytest
from qiskit import QuantumCircuit

from quant_core import circuits as C
from quant_core.calibration import get_backend

BELL_QASM3 = """OPENQASM 3.0;
include "stdgates.inc";
qubit[2] q;
bit[2] c;
h q[0];
cx q[0], q[1];
c = measure q;
"""

BELL_QASM2 = """OPENQASM 2.0;
include "qelib1.inc";
qreg q[2];
creg c[2];
h q[0];
cx q[0],q[1];
measure q -> c;
"""


def _ghz(n: int) -> QuantumCircuit:
    qc = QuantumCircuit(n, n)
    qc.h(0)
    for i in range(1, n):
        qc.cx(0, i)
    qc.measure(range(n), range(n))
    return qc


# --- parsing ----------------------------------------------------------------


@pytest.mark.parametrize("text", [BELL_QASM3, BELL_QASM2])
def test_parse_both_versions(text):
    qc = C.parse_qasm(text)
    assert qc.num_qubits == 2
    assert qc.count_ops()["cx"] == 1


def test_parse_header_after_comment():
    qc = C.parse_qasm("// Bell devresi\n" + BELL_QASM3)
    assert qc.num_qubits == 2


def test_parse_missing_header():
    with pytest.raises(C.CircuitError) as err:
        C.parse_qasm("qubit[2] q;\nh q[0];\n")
    assert err.value.code == C.PARSE_ERROR


@pytest.mark.parametrize(
    "text, line",
    [
        # qasm3 syntax error: missing semicolon (FR-02 acceptance criterion)
        ('OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[2] q;\nh q[0]\nbit[2] c;\n', 5),
        # qasm3 semantic error: undefined gate
        ('OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[2] q;\nfoo q[0];\n', 4),
        # qasm2 syntax error
        ('OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[2];\nh q[0]\ncx q[0],q[1];\n', 5),
    ],
)
def test_parse_errors_report_line(text, line):
    with pytest.raises(C.CircuitError) as err:
        C.parse_qasm(text)
    assert err.value.code == C.PARSE_ERROR
    assert err.value.line == line


def test_unsupported_version():
    with pytest.raises(C.CircuitError) as err:
        C.parse_qasm("OPENQASM 4.0;\n")
    assert err.value.code == C.PARSE_ERROR


def test_require_measurement():
    with pytest.raises(C.CircuitError) as err:
        C.require_measurement(QuantumCircuit(2))
    assert err.value.code == C.NO_MEASUREMENT
    C.require_measurement(_ghz(2))  # no error


# --- hash -------------------------------------------------------------------


def test_hash_stable_under_whitespace():
    noisy = "\n\n" + "\n".join("   " + line + "  " for line in BELL_QASM3.splitlines()) + "\n\n"
    assert C.circuit_hash(noisy) == C.circuit_hash(BELL_QASM3)


def test_hash_differs_for_different_circuits():
    assert C.circuit_hash(BELL_QASM3) != C.circuit_hash(BELL_QASM2)


# --- feature extraction -----------------------------------------------------


def test_features_ghz():
    f = C.extract_features(_ghz(4))
    assert (f.num_qubits, f.num_clbits) == (4, 4)
    assert f.single_qubit_gate_count == 1
    assert f.two_qubit_gate_count == 3
    assert f.cx_count == 3
    assert f.measurement_count == 4
    assert f.gate_count_total == 4  # measurements are not counted as gates
    assert f.depth == _ghz(4).depth()


def test_two_qubit_count_regression():
    """Old code counted every instance of a gate name if one instance acted on 2 qubits.

    Here there is a 1-qubit and a 2-qubit gate both named 'unitary'; the right count is 1.
    """
    import numpy as np

    qc = QuantumCircuit(2, 2)
    qc.unitary(np.eye(2), [0])
    qc.unitary(np.eye(2), [1])
    qc.unitary(np.eye(4), [0, 1])
    qc.measure([0, 1], [0, 1])
    f = C.extract_features(qc)
    assert f.two_qubit_gate_count == 1
    assert f.single_qubit_gate_count == 2


def test_multi_qubit_gates():
    qc = QuantumCircuit(3, 3)
    qc.ccx(0, 1, 2)
    qc.measure(range(3), range(3))
    f = C.extract_features(qc)
    assert f.multi_qubit_gate_count == 1
    assert f.two_qubit_gate_count == 0


# --- transpile and mapping --------------------------------------------------


def test_transpile_reports_mapping():
    backend = get_backend("fake_manila")
    result = C.transpile_for_device(_ghz(4), backend)
    assert result.device_id == "fake_manila"
    assert len(result.initial_layout) == 4
    assert len(set(result.initial_layout)) == 4
    assert set(result.initial_layout) <= set(range(backend.num_qubits))
    assert set(result.final_layout) <= set(result.active_qubits)
    # fake_manila is linear; CX from qubit 0 to 3 needs SWAPs → at least 3 two-qubit gates
    assert result.two_qubit_gate_count >= 3


def test_transpile_deterministic():
    backend = get_backend("fake_kolkata")
    a = C.transpile_for_device(_ghz(5), backend)
    b = C.transpile_for_device(_ghz(5), backend)
    assert (a.initial_layout, a.depth) == (b.initial_layout, b.depth)


def test_capacity_exceeded_depends_on_device():
    six = _ghz(6)
    with pytest.raises(C.CircuitError) as err:
        C.transpile_for_device(six, get_backend("fake_manila"))
    assert err.value.code == C.CAPACITY_EXCEEDED
    # The same circuit fits a 27-qubit device (KD-01: no fixed 5-qubit limit).
    C.transpile_for_device(six, get_backend("fake_kolkata"))


@pytest.mark.parametrize("n, risk", [(5, "low"), (15, "low"), (16, "medium"), (26, "high")])
def test_simulation_risk(n, risk):
    assert C.simulation_risk(n) == risk


def test_transpile_reports_measured_physical_qubits():
    qc = QuantumCircuit(3, 2)
    qc.x(2)
    qc.measure(2, 0)
    qc.measure(0, 1)
    result = C.transpile_for_device(qc, get_backend("fake_manila"))
    assert len(result.measured_qubits) == 2
    assert result.measured_qubits[0] == result.final_layout[2]
    assert result.measured_qubits[1] == result.final_layout[0]


def test_physical_ops_lists_gates_with_physical_qubits():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.barrier()
    qc.measure([0, 1], [0, 1])
    tr = C.transpile_for_device(qc, get_backend("fake_manila"))
    ops = C.physical_ops(tr.circuit)
    assert all(name != "barrier" for name, _, _ in ops)
    measures = [(q[0], extra[0]) for name, q, extra in ops if name == "measure"]
    assert sorted(measures, key=lambda m: m[1]) == [(tr.measured_qubits[0], 0), (tr.measured_qubits[1], 1)]
    assert sum(1 for name, q, _ in ops if len(q) == 2) == tr.two_qubit_gate_count
    assert any(name == "rz" and len(extra) == 1 for name, _, extra in ops)
