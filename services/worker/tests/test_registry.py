import json

import pytest

from app.dataset import DatasetConfig, build_dataset
from app.ml import registry as R

BELL_QASM2 = """OPENQASM 2.0;
include "qelib1.inc";
qreg q[2];
creg c[2];
h q[0];
cx q[0], q[1];
measure q -> c;
"""


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    data = tmp_path_factory.mktemp("ds")
    config = DatasetConfig(
        devices=("fake_lima", "fake_manila", "fake_quito"),
        max_qubits=3, instances=1, drifts_per_device=1, shots=1024,
        families=("bell", "ghz", "superposition"),
    )
    build_dataset(config, data, log=lambda *_: None)
    store = tmp_path_factory.mktemp("models")
    R.main(["train", "--data", str(data), "--store", str(store), "--cv-folds", "3",
            "--twin-pairs", "15", "--twin-evals", "15"])
    (path,) = list(store.iterdir())
    return path


def test_bundle_files_and_metadata(bundle):
    meta = R.read_metadata(bundle)
    assert meta["name"] == "twin_gbm" and meta["bundle_id"] == bundle.name
    assert set(meta["files"]) == {"model.pkl"}
    assert meta["training"]["devices"] == ["fake_lima", "fake_manila", "fake_quito"]
    assert len(meta["training"]["dataset_files"]) >= 5
    assert meta["model"]["shots"] == 1024 and meta["model"]["uncertainty"]["alpha"] == 0.1
    m = meta["metrics"]
    assert m["split"] == "device" and m["cv_tvd"] == m["tvd"]["twin_gbm"] > 0
    assert 0 <= m["uncertainty"]["coverage"] <= 1


def test_bundle_holds_no_training_data(bundle):
    predictor, _ = R.load_bundle(bundle)
    assert predictor.twin.circuits_qasm == {} and predictor.twin.calibrations == {}


def test_predict_new_circuit_on_any_device(bundle):
    predictor, _ = R.load_bundle(bundle)
    out = predictor.predict(BELL_QASM2, "fake_belem")   # QASM 2, device not in training
    probs = out["distribution"]["probs"] if "probs" in out["distribution"] else out["distribution"]
    assert out["device_id"] == "fake_belem"
    assert 0 < out["expected_error_tvd"] <= out["upper_bound_tvd"] <= out["upper_bound_tvd_device"] <= 1
    assert 0 <= out["reliability"] <= 1 and out["coverage_target"] == pytest.approx(0.9)
    total = sum(probs.values()) if isinstance(probs, dict) else None
    assert total is None or total == pytest.approx(1.0, abs=1e-6)
    # deterministic: same inputs, same answer
    assert predictor.predict(BELL_QASM2, "fake_belem")["distribution"] == out["distribution"]


def test_tampered_bundle_is_rejected(bundle, tmp_path):
    import shutil

    copy = tmp_path / bundle.name
    shutil.copytree(bundle, copy)
    blob = bytearray((copy / "model.pkl").read_bytes())
    blob[-2] ^= 0xFF
    (copy / "model.pkl").write_bytes(bytes(blob))
    with pytest.raises(R.BundleError):
        R.load_bundle(copy)
    with pytest.raises(R.BundleError):
        R.load_bundle(bundle, expected_sha256="0" * 64)


def test_registration_payload(bundle):
    body = R.registration_payload(bundle)
    meta = R.read_metadata(bundle)
    assert body["artifact_sha256"] == meta["files"]["model.pkl"]["sha256"]
    assert body["artifact_uri"].startswith("file://") and body["metrics"]["cv_tvd"] > 0
    json.dumps(body)  # serialisable
