from collections import Counter

import pytest
from qiskit import qasm3

from quant_core import benchmarks as B
from quant_core.simulation import ideal_distribution


def test_build_is_deterministic():
    for fam in B.FAMILIES:
        n = B.FAMILIES[fam].min_qubits + (1 if fam not in ("bell",) else 0)
        n = min(n, B.FAMILIES[fam].max_qubits or n)
        a, b = B.build(fam, n, 1, seed=7), B.build(fam, n, 1, seed=7)
        assert a == b


def test_different_seed_or_instance_changes_random_families():
    assert B.build("clifford", 3, 0).qasm != B.build("clifford", 3, 1).qasm
    assert B.build("hea", 3, 0, seed=0).qasm != B.build("hea", 3, 0, seed=1).qasm


def test_qubit_limits():
    with pytest.raises(ValueError):
        B.build("bell", 3)
    with pytest.raises(ValueError):
        B.build("grover", 4)
    with pytest.raises(ValueError):
        B.build("ghz", 2)


def test_suite_counts_and_round_trip():
    suite = B.generate_suite(5, instances=3)
    assert len(suite) == 81
    assert len({c.name for c in suite}) == len(suite)
    fams = Counter(c.family for c in suite)
    assert fams["superposition"] == 5 and fams["bell"] == 1 and fams["ghz"] == 3 and fams["grover"] == 6
    for c in suite:
        qc = qasm3.loads(c.qasm)
        assert qc.num_qubits == c.num_qubits
        assert any(i.operation.name == "measure" for i in qc.data)


def test_suite_family_filter_and_min_qubits():
    suite = B.generate_suite(4, instances=1, families=["ghz", "bv"], min_qubits=3)
    assert {(c.family, c.num_qubits) for c in suite} == {("ghz", 3), ("ghz", 4), ("bv", 3), ("bv", 4)}


@pytest.mark.parametrize("n", [1, 3])
def test_basis_ideal_matches_state(n):
    c = B.build("basis", n, 2)
    assert ideal_distribution(c.circuit).probs == pytest.approx({c.params["state"]: 1.0})


def test_ghz_and_bell_ideal():
    assert ideal_distribution(B.build("ghz", 4).circuit).probs == pytest.approx({"0000": 0.5, "1111": 0.5})
    assert ideal_distribution(B.build("bell", 2).circuit).probs == pytest.approx({"00": 0.5, "11": 0.5})


@pytest.mark.parametrize("n", [2, 4])
def test_bv_recovers_secret(n):
    c = B.build("bv", n, 1)
    assert ideal_distribution(c.circuit).probs == pytest.approx({c.params["secret"]: 1.0})


def test_mirror_returns_to_zero():
    c = B.build("mirror", 3, 0)
    assert ideal_distribution(c.circuit).probs == pytest.approx({"000": 1.0})


@pytest.mark.parametrize("n,expected", [(2, 1.0), (3, 0.78125)])
def test_grover_amplifies_marked(n, expected):
    c = B.build("grover", n, 0)
    assert ideal_distribution(c.circuit).get(c.params["marked"]) == pytest.approx(expected)
