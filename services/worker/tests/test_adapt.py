import numpy as np
import pytest

from app.dataset import DatasetConfig, build_dataset
from app.ml import adapt as A
from app.ml import guard as G
from app.ml import registry as R
from app.ml.data import load_dataset
from quant_core.metrics import tvd

GHZ3 = """OPENQASM 2.0;
include "qelib1.inc";
qreg q[3];
creg c[3];
h q[0];
cx q[0], q[1];
cx q[1], q[2];
measure q -> c;
"""
# Entangling circuits whose outputs depend on the coherent-error angles.
CALIBRATION = [
    GHZ3,
    GHZ3.replace("h q[0];", "h q[0];\nrx(0.7) q[2];"),
    GHZ3.replace("cx q[1], q[2];", "cx q[1], q[2];\ncx q[0], q[1];\nh q[1];"),
    GHZ3.replace("h q[0];", "h q[0];\nh q[2];\ncx q[2], q[1];"),
]
SHIFT = (0.8, -1.5)


def _counts(dist, total=200_000) -> dict:
    return {b: int(round(p * total)) for b, p in dist.probs.items() if round(p * total) > 0}


@pytest.fixture()
def predictor(bundle):
    p, _ = R.load_bundle(bundle)
    return p


def test_shift_moves_only_the_intercepts(predictor):
    twin = predictor.twin
    base = twin.params_
    assert twin.device_params("fake_belem", base) is base
    twin.device_shifts["fake_belem"] = SHIFT
    p = twin.device_params("fake_belem", base)
    nw = len(twin._feature_names()[0])
    assert p[0] == pytest.approx(base[0] + SHIFT[0]) and p[nw] == pytest.approx(base[nw] + SHIFT[1])
    rest = [i for i in range(len(base)) if i not in (0, nw)]
    assert np.array_equal(p[rest], base[rest])
    assert twin.device_params("fake_manila", base) is base  # other devices keep the law


def _twin_dist(predictor, qasm, device_id="fake_belem"):
    from app.ml.features import build_view, device_table

    run = predictor.make_run(qasm, device_id)
    view = build_view(run, device_table(predictor.twin.calibrations[device_id]))
    try:
        return predictor.twin.predict([view])[0]
    finally:
        predictor.twin.circuits_qasm.pop(run.circuit_id, None)


def test_adapt_recovers_a_known_shift(predictor):
    """'Measurements' made by the twin itself with a known shift: adaptation finds it."""
    twin = predictor.twin
    twin.device_shifts["fake_belem"] = SHIFT
    truth = [_twin_dist(predictor, q) for q in CALIBRATION]
    twin.device_shifts.clear()
    before = [_twin_dist(predictor, q) for q in CALIBRATION]

    ad = predictor.adapt("fake_belem", [(q, _counts(t)) for q, t in zip(CALIBRATION, truth)], max_evals=40)
    assert ad.accepted and ad.device_id == "fake_belem" and ad.runs == len(CALIBRATION)
    assert ad.check_tvd["after"] < ad.check_tvd["before"]
    assert ad.fit_tvd["after"] < ad.fit_tvd["before"]
    assert ad.shift[0] == pytest.approx(SHIFT[0], abs=0.3)
    assert twin.device_shifts["fake_belem"] == tuple(ad.shift)
    assert not set(ad.calibration_circuits) & set(twin.circuits_qasm)  # calibration circuits forgotten
    after = [_twin_dist(predictor, q) for q in CALIBRATION]
    assert np.mean([tvd(a, t) for a, t in zip(after, truth)]) < 0.5 * np.mean(
        [tvd(b, t) for b, t in zip(before, truth)])


def test_adapted_device_is_marked(predictor, bundle):
    _, meta = R.load_bundle(bundle)
    domain = G.training_domain(meta)
    assert predictor.predict(GHZ3, "fake_belem", domain=domain)["domain"]["adapted"] is False
    twin_only = predictor.predict(GHZ3, "fake_belem")  # no domain: twin_gbm, unshifted
    predictor.twin.device_shifts["fake_belem"] = SHIFT
    out = predictor.predict(GHZ3, "fake_belem", domain=domain)
    assert out["domain"]["adapted"] is True and out["domain"]["correction"] == "twin"
    assert out["distribution"] != twin_only["distribution"]


def test_calibration_needs_two_circuits_of_one_device(predictor):
    with pytest.raises(ValueError, match="two distinct"):
        predictor.adapt("fake_belem", [(GHZ3, {"000": 10, "111": 10})])
    assert "fake_belem" not in predictor.twin.device_shifts


def test_rejected_shift_leaves_the_device_alone(predictor):
    """Measurements that no shift explains (here: uniform noise) are not trusted."""
    uniform = {format(i, "03b"): 100 for i in range(8)}
    rng = np.random.default_rng(0)
    measured = [(q, {b: int(c + rng.integers(0, 400)) for b, c in uniform.items()}) for q in CALIBRATION]
    ad = predictor.adapt("fake_belem", measured, max_evals=15)
    assert ad.accepted == (ad.check_tvd["after"] < ad.check_tvd["before"])
    assert ("fake_belem" in predictor.twin.device_shifts) == ad.accepted


@pytest.fixture(scope="module")
def small_set(tmp_path_factory):
    path = tmp_path_factory.mktemp("adapt")
    config = DatasetConfig(devices=("fake_belem", "fake_fez"), max_qubits=4, instances=1,
                           drifts_per_device=1, shots=1024, families=("ghz", "basis", "bell"))
    build_dataset(config, path, log=lambda *_: None)
    return path


def test_evaluation_report(bundle, small_set, tmp_path):
    out = tmp_path / "adapt.json"
    rep = A.main(["--bundle", str(bundle), "--data", str(small_set), "--k", "2", "--reps", "1",
                  "--max-evals", "6", "--out", str(out)])
    import json

    saved = json.loads(out.read_text())
    runs, ads = saved["runs"], saved["adaptations"]
    assert {a["device_id"] for a in ads} == {"fake_belem", "fake_fez"} and all(a["k"] == 2 for a in ads)
    cal = {(a["device_id"], c) for a in ads for c in a["calibration_circuits"]}
    data = load_dataset(small_set)
    by_id = {r.run_id: r for r in data.runs}
    # the test set is every other run of the device
    assert not any((r["device_id"], by_id[r["run_id"]].circuit_id) in cal for r in runs)
    assert len(runs) == len(data.runs) - len(cal)
    for r in runs:
        if not r["accepted"]:
            assert r["tvd"]["adapted"] == r["tvd"]["twin"] and r["tvd"]["adapted_gbm"] == r["tvd"]["twin_gbm"]
    o = rep["by_k"]["k=02"]
    assert {"baseline", "twin", "twin_gbm", "guarded", "adapted", "adapted_gbm", "adapted_guarded"} <= set(o["tvd"])
    assert 0 <= o["accepted"] <= 1 and 0 <= o["coverage_adapted_guarded"] <= 1
    assert "kabul" in A.format_report(rep)


def test_evaluation_rejects_k_below_two(bundle, small_set):
    with pytest.raises(SystemExit):
        A.main(["--bundle", str(bundle), "--data", str(small_set), "--k", "1"])


def test_adapt_command_writes_the_registration(bundle, predictor, tmp_path):
    import json

    predictor.twin.device_shifts["fake_belem"] = SHIFT
    truth = [_twin_dist(predictor, q) for q in CALIBRATION]
    (tmp_path / "ghz.qasm").write_text(CALIBRATION[0], encoding="utf-8")
    items = [{"qasm_file": "ghz.qasm", "counts": _counts(truth[0])}]
    items += [{"qasm": q, "counts": _counts(t)} for q, t in zip(CALIBRATION[1:], truth[1:])]
    m = tmp_path / "olcumler.json"
    m.write_text(json.dumps({"measurements": items}), encoding="utf-8")
    out = tmp_path / "uyarlama.json"
    R.main(["adapt", "--bundle", str(bundle), "--device", "fake_belem", "--measurements", str(m),
            "--out", str(out), "--max-evals", "30"])
    body = json.loads(out.read_text())
    meta = R.read_metadata(bundle)
    assert body["bundle_id"] == meta["bundle_id"] and body["device_id"] == "fake_belem"
    assert body["accepted"] is True and len(body["shift"]) == 2
    assert body["evidence"]["runs"] == len(CALIBRATION) and body["evidence"]["ridge"] == A.RIDGE
    assert body["measurements_sha256"] == R.measurements_sha256(R.read_measurements(m))
    assert len(body["measurements_sha256"]) == 64


def test_measurement_file_errors(tmp_path):
    import json

    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps([{"counts": {"0": 1}}]), encoding="utf-8")
    with pytest.raises(R.BundleError, match="qasm"):
        R.read_measurements(bad)
    bad.write_text(json.dumps([{"qasm": GHZ3, "counts": {}}]), encoding="utf-8")
    with pytest.raises(R.BundleError, match="counts"):
        R.read_measurements(bad)
