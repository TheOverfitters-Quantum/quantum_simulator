import pytest
from qiskit import QuantumCircuit

from quant_core import benchmarks as B
from quant_core import metrics as M
from quant_core import simulation as S
from quant_core.calibration import get_backend
from quant_core.circuits import transpile_for_device

DEV = "fake_manila"


def test_derive_seed_stable_and_bounded():
    assert S.derive_seed("a", 1) == S.derive_seed("a", 1)
    assert S.derive_seed("a", 1) != S.derive_seed("a", 2)
    assert 0 <= S.derive_seed("x") < 2**31


def test_ideal_partial_measurement_and_bit_order():
    qc = QuantumCircuit(3, 2)
    qc.x(2)
    qc.measure(2, 0)  # c0 = 1
    qc.measure(0, 1)  # c1 = 0
    assert S.ideal_distribution(qc).probs == {"01": 1.0}


def test_ideal_mid_circuit_measurement_falls_back_to_sampling():
    qc = QuantumCircuit(1, 1)
    qc.h(0)
    qc.measure(0, 0)
    qc.h(0)
    d = S.ideal_distribution(qc, fallback_shots=2000)
    assert d.shots == 2000
    assert d.get("0") == pytest.approx(0.5, abs=0.05)


def test_drift_is_deterministic_and_respects_bounds():
    spec = S.DriftSpec(readout_fraction=1.0, gate_2q_fraction=1.0, coherence_fraction=1.0)
    a, b = S.sample_drift(DEV, 3, spec), S.sample_drift(DEV, 3, spec)
    assert a == b
    assert S.sample_drift(DEV, 4, spec) != a
    assert set(a.readout) == set(range(5))
    assert all(0.5 <= v <= 3.0 for v in a.readout.values())
    assert all(0.5 <= v <= 1.0 for v in a.coherence.values())
    assert all(x < y for x, y in a.gate_2q)  # undirected coupler key
    assert a.to_dict()["drift_id"] == f"{DEV}-d3"


def test_drifted_backend_changes_copy_only():
    spec = S.DriftSpec(readout_fraction=1.0, readout_range=(2.0, 2.0), coherence_fraction=1.0, coherence_range=(0.5, 0.5))
    drift = S.sample_drift(DEV, 0, spec)
    original = get_backend(DEV)
    before = original.target["measure"][(0,)].error
    t1_before = original.target.qubit_properties[0].t1
    drifted = S.drifted_backend(drift)
    assert drifted.target["measure"][(0,)].error == pytest.approx(min(0.5, before * 2))
    assert drifted.target.qubit_properties[0].t1 == pytest.approx(t1_before * 0.5)
    qp = drifted.target.qubit_properties[0]
    assert qp.t2 <= 2 * qp.t1 + 1e-12
    assert original.target["measure"][(0,)].error == before
    assert original.target.qubit_properties[0].t1 == t1_before


def _run(bench, nm, seed):
    qc = bench.circuit
    tr = transpile_for_device(qc, get_backend(DEV))
    return S.run_noisy(tr.circuit, nm, qc.num_clbits, 4096, seed)


def test_noisy_runs_are_reproducible_and_noisy():
    bench = B.build("ghz", 3)
    nm = S.baseline_noise_model(DEV)
    a, b = _run(bench, nm, 5), _run(bench, nm, 5)
    assert a == b and a.shots == 4096
    assert M.tvd(S.ideal_distribution(bench.circuit), a) > 0.01


def test_reference_differs_from_baseline_beyond_shot_noise():
    """With strong readout drift the reference must differ from the baseline by clearly more than shot noise."""
    bench = B.build("basis", 5, 0)
    spec = S.DriftSpec(readout_fraction=1.0, readout_range=(3.0, 3.0))
    nm_base = S.baseline_noise_model(DEV)
    floor = M.tvd(_run(bench, nm_base, 1), _run(bench, nm_base, 2))
    gap = M.tvd(_run(bench, nm_base, 1), _run(bench, S.reference_noise_model(S.sample_drift(DEV, 0, spec)), 3))
    assert gap > 3 * floor


def test_reference_model_is_cached():
    d = S.sample_drift(DEV, 0)
    assert S.reference_noise_model(d) is S.reference_noise_model(S.sample_drift(DEV, 0))


# --- sistematik hatalar -----------------------------------------------------


def test_systematic_is_deterministic_and_drift_independent():
    a = S.systematic_realization(DEV)
    b = S.systematic_realization(DEV, S.SystematicSpec())
    assert a == b
    assert set(a.overrotation) == {(0, 1), (1, 2), (2, 3), (3, 4)}  # fake_manila is linear
    assert all(0 < t <= a.spec.overrotation_max for t in a.overrotation.values())
    assert all(0 < p <= a.spec.zz_max for p in a.zz.values())
    assert a.to_dict()["device_id"] == DEV


def test_systematic_disabled_is_identity():
    real = S.systematic_realization(DEV, S.SystematicSpec(enabled=False))
    tr = transpile_for_device(B.build("ghz", 3).circuit, get_backend(DEV))
    assert S.inject_systematic(tr.circuit, real) is tr.circuit


def test_inject_systematic_only_touches_active_qubits():
    tr = transpile_for_device(B.build("ghz", 3).circuit, get_backend(DEV))
    out = S.inject_systematic(tr.circuit, S.systematic_realization(DEV))
    ops = out.count_ops()
    assert ops.get("rzx", 0) == tr.two_qubit_gate_count
    touched = {out.find_bit(q).index for i in out.data if i.operation.name != "barrier" for q in i.qubits}
    assert touched == set(tr.active_qubits)
    # The ideal (noiseless) output must change: coherent error is independent of the noise model.
    assert M.tvd(S.ideal_distribution(tr.circuit), S.ideal_distribution(out)) > 1e-4


def test_transpile_edge_counts_match_two_qubit_count():
    tr = transpile_for_device(B.build("ghz", 4).circuit, get_backend(DEV))
    assert sum(tr.edge_counts.values()) == tr.two_qubit_gate_count
    assert all(int(k.split("-")[0]) < int(k.split("-")[1]) for k in tr.edge_counts)


# --- exact noisy distribution ----------------------------------------------


def test_exact_noisy_matches_sampling():
    nm = S.reference_noise_model(S.sample_drift(DEV, 0, S.no_drift_spec()))
    real = S.systematic_realization(DEV)
    circuits = []
    for fam, n in [("ghz", 3), ("bv", 4), ("clifford", 2)]:
        tr = transpile_for_device(B.build(fam, n).circuit, get_backend(DEV))
        circuits.append(S.inject_systematic(tr.circuit, real))
    exact = S.exact_noisy_distributions(circuits, DEV, nm)
    for qc, d in zip(circuits, exact):
        assert d.shots is None and d.num_bits == qc.num_clbits
        sampled = S.run_noisy(qc, nm, qc.num_clbits, 100_000, 11)
        assert M.tvd(d, sampled) < 0.01


def test_exact_noisy_uses_trajectories_above_density_matrix_limit(monkeypatch):
    """Circuits too large for the density matrix get averaged trajectories, in input order."""
    nm = S.reference_noise_model(S.sample_drift(DEV, 0, S.no_drift_spec()))
    real = S.systematic_realization(DEV)
    circuits = [S.inject_systematic(transpile_for_device(B.build(f, n).circuit, get_backend(DEV)).circuit, real)
                for f, n in [("ghz", 4), ("bv", 2), ("clifford", 3)]]
    exact = S.exact_noisy_distributions(circuits, DEV, nm)
    monkeypatch.setattr(S, "DENSITY_MATRIX_MAX_QUBITS", 2)   # bv-2 stays exact, the others not
    mixed = S.exact_noisy_distributions(circuits, DEV, nm)
    assert mixed == S.exact_noisy_distributions(circuits, DEV, nm)   # fixed seed
    assert M.tvd(mixed[1], exact[1]) < 1e-9
    assert M.tvd(mixed[0], exact[0]) > 1e-6   # ghz-4 really went through trajectories
    for a, b in zip(mixed, exact):
        assert a.shots is None and a.num_bits == b.num_bits
        assert M.tvd(a, b) < 0.05


@pytest.mark.parametrize("device", [DEV, "fake_kingston"])
def test_exact_noisy_compact_matches_full_device(device):
    """Simulating on the active qubits with the cut-down noise model changes nothing."""
    nm = S.reference_noise_model(S.sample_drift(device, 0, S.no_drift_spec()))
    real = S.systematic_realization(device)
    circuits = [S.inject_systematic(transpile_for_device(B.build(f, n).circuit, get_backend(device)).circuit, real)
                for f, n in [("ghz", 4), ("bv", 3), ("clifford", 2), ("hea", 3), ("grover", 3)]]
    idle = QuantumCircuit(2, 2)
    idle.x(0)
    idle.measure([0, 1], [0, 1])                       # qubit 1 is measured without any gate
    circuits.append(transpile_for_device(idle, get_backend(device)).circuit)
    full = S.exact_noisy_distributions(circuits, device, nm, compact=False)
    packed = S.exact_noisy_distributions(circuits, device, nm)
    for a, b in zip(packed, full):
        assert M.tvd(a, b) < 1e-9


def test_exact_noisy_readout_asymmetry_on_basis_state():
    """Preparing |1⟩ and measuring must read 0 with the reported prob_meas0_prep1."""
    qc = QuantumCircuit(1, 1)
    qc.x(0)
    qc.measure(0, 0)
    tr = transpile_for_device(qc, get_backend(DEV))
    nm = S.reference_noise_model(S.sample_drift(DEV, 0, S.no_drift_spec()))
    d = S.exact_noisy_distributions([tr.circuit], DEV, nm)[0]
    from quant_core.calibration import get_snapshot

    q = get_snapshot(DEV).qubits[tr.measured_qubits[0]]
    assert d.get("0") == pytest.approx(q.prob_meas0_prep1, abs=0.01)


def test_exact_noisy_rejects_mid_circuit_measurement():
    qc = QuantumCircuit(1, 1)
    qc.measure(0, 0)
    qc.x(0)
    with pytest.raises(ValueError):
        S.exact_noisy_distributions([qc], DEV, S.baseline_noise_model(DEV))


# --- misspecified-family scenarios ------------------------------------------


def test_default_scenario_unchanged_by_new_options():
    """New options draw no random numbers in the default scenario: old datasets stay identical."""
    a = S.systematic_realization(DEV, S.SCENARIOS["specified"])
    assert a == S.systematic_realization(DEV)
    assert a.depolarizing == {} and all(c in {x - 1, x + 1} for x, c in a.zz)


def _ops(spec, fam="ghz", n=3):
    tr = transpile_for_device(B.build(fam, n).circuit, get_backend(DEV))
    out = S.inject_systematic(tr.circuit, S.systematic_realization(DEV, spec))
    return tr, out.count_ops()


def test_axis_scenario_uses_rx_instead_of_rzx():
    tr, ops = _ops(S.SCENARIOS["axis"])
    assert ops.get("rzx", 0) == 0
    assert ops.get("rx", 0) >= tr.two_qubit_gate_count


def test_incoherent_scenario_has_no_coherent_error():
    real = S.systematic_realization(DEV, S.SCENARIOS["incoherent"])
    assert real.overrotation == {}
    assert set(real.depolarizing) == {(0, 1), (1, 2), (2, 3), (3, 4)}
    assert all(0 < p <= real.spec.depol_max for p in real.depolarizing.values())
    tr, ops = _ops(S.SCENARIOS["incoherent"])
    assert ops.get("rzx", 0) == 0 and sum(ops.values()) > sum(tr.circuit.count_ops().values())


def test_nonlocal_scenario_adds_two_hop_pairs():
    near = S.systematic_realization(DEV, S.SCENARIOS["specified"])
    far = S.systematic_realization(DEV, S.SCENARIOS["nonlocal"])
    extra = set(far.zz) - set(near.zz)
    assert extra and all(abs(x - c) == 2 for x, c in extra)  # fake_manila is linear


@pytest.mark.parametrize("name", ["axis", "incoherent", "nonlocal"])
def test_misspecified_scenarios_change_reference(name):
    nm = S.reference_noise_model(S.sample_drift(DEV, 0, S.no_drift_spec()))
    tr = transpile_for_device(B.build("clifford", 3, 1).circuit, get_backend(DEV))
    a, b = S.exact_noisy_distributions(
        [S.inject_systematic(tr.circuit, S.systematic_realization(DEV, S.SCENARIOS[s])) for s in ("specified", name)],
        DEV, nm,
    )
    assert M.tvd(a, b) > 1e-3


def test_large_circuits_sample_state_vectors():
    """Aer alone picks a density matrix whenever shots > 2^n: 64 GB at 16 qubits."""
    from quant_core.calibration import get_backend
    from quant_core.circuits import parse_qasm, transpile_for_device

    assert S.aer_method(S.DENSITY_MATRIX_MAX_QUBITS) == "automatic"
    assert S.aer_method(S.DENSITY_MATRIX_MAX_QUBITS + 1) == "statevector"
    n = 14
    q = ["OPENQASM 3.0;", 'include "stdgates.inc";', f"qubit[{n}] q;", f"bit[{n}] c;", "h q[0];"]
    q += [f"cx q[{i-1}], q[{i}];" for i in range(1, n)] + ["c = measure q;"]
    tr = transpile_for_device(parse_qasm("\n".join(q)), get_backend("fake_kolkata"))
    assert S.active_qubit_count(tr.circuit) == n
    dist = S.run_noisy(tr.circuit, S.baseline_noise_model("fake_kolkata"), n, shots=200, seed=3)
    assert dist.shots == 200 and dist.get("0" * n) + dist.get("1" * n) > 0.3
