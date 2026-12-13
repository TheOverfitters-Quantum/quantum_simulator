import pytest

from app.ml import guard as G
from app.ml import registry as R

BELL = """OPENQASM 2.0;
include "qelib1.inc";
qreg q[2];
creg c[2];
h q[0];
cx q[0], q[1];
measure q -> c;
"""
GHZ4 = """OPENQASM 2.0;
include "qelib1.inc";
qreg q[4];
creg c[4];
h q[0];
cx q[0], q[1];
cx q[1], q[2];
cx q[2], q[3];
measure q -> c;
"""


@pytest.mark.parametrize("device, circuit, served, bound", [
    ("seen", "in_range", "twin_gbm", "run"),
    ("unseen", "in_range", "twin_gbm", "run"),
    ("larger", "in_range", "twin", "run"),
    ("new_gate", "in_range", "twin", "run"),
    ("seen", "larger", "twin", "device"),
    ("new_gate", "larger", "twin", "device"),
])
def test_policy(device, circuit, served, bound):
    p = G.policy({"device": device, "circuit": circuit})
    assert (p["correction"], p["bound"]) == (served, bound)
    assert p["in_domain"] == (served == "twin_gbm")


@pytest.mark.parametrize("device, circuit", [("seen", "in_range"), ("unseen", "in_range"),
                                             ("new_gate", "in_range"), ("unseen", "larger")])
def test_adapted_device_serves_the_twin(device, circuit):
    p = G.policy({"device": device, "circuit": circuit}, adapted=True)
    assert p["correction"] == "twin"
    assert p["bound"] == G.policy({"device": device, "circuit": circuit})["bound"]


@pytest.fixture(scope="module")
def guarded(bundle):
    predictor, meta = R.load_bundle(bundle)  # trained on fake_lima/manila/quito, circuits <= 3 qubits
    return predictor, G.training_domain(meta)


def test_inside_the_domain_nothing_changes(guarded):
    predictor, domain = guarded
    plain = predictor.predict(BELL, "fake_belem")
    out = predictor.predict(BELL, "fake_belem", domain=domain)
    assert plain["domain"] is None
    assert out["domain"] == {"device": "unseen", "circuit": "in_range", "in_domain": True,
                             "correction": "twin_gbm", "bound": "run", "adapted": False}
    assert out["distribution"] == plain["distribution"] and out["upper_bound_tvd"] == plain["upper_bound_tvd"]


def test_new_gate_device_serves_the_twin(guarded):
    predictor, domain = guarded
    plain = predictor.predict(BELL, "fake_fez")
    out = predictor.predict(BELL, "fake_fez", domain=domain)
    assert out["domain"]["device"] == "new_gate" and out["domain"]["correction"] == "twin"
    assert out["domain"]["bound"] == "run" and out["upper_bound_tvd"] == plain["upper_bound_tvd"]
    assert out["distribution"] != plain["distribution"]  # the GBM residual is dropped
    # the uncertainty is still that of the full model (what it was calibrated on)
    assert out["expected_error_tvd"] == plain["expected_error_tvd"]


def test_larger_circuit_serves_the_device_bound(guarded):
    predictor, domain = guarded
    out = predictor.predict(GHZ4, "fake_belem", domain=domain)
    assert out["domain"]["circuit"] == "larger" and out["domain"]["bound"] == "device"
    assert out["upper_bound_tvd"] == out["upper_bound_tvd_device"]
    assert not out["domain"]["in_domain"]
