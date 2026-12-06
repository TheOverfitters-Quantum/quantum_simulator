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
    assert all(x < y for x, y in a.gate_2q)  # yönsüz kuplör anahtarı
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
    """Güçlü readout sapmasıyla referans, baseline'dan atış gürültüsünden belirgin şekilde ayrılmalı."""
    bench = B.build("basis", 5, 0)
    spec = S.DriftSpec(readout_fraction=1.0, readout_range=(3.0, 3.0))
    nm_base = S.baseline_noise_model(DEV)
    floor = M.tvd(_run(bench, nm_base, 1), _run(bench, nm_base, 2))
    gap = M.tvd(_run(bench, nm_base, 1), _run(bench, S.reference_noise_model(S.sample_drift(DEV, 0, spec)), 3))
    assert gap > 3 * floor


def test_reference_model_is_cached():
    d = S.sample_drift(DEV, 0)
    assert S.reference_noise_model(d) is S.reference_noise_model(S.sample_drift(DEV, 0))
