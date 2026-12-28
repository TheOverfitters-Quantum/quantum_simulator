import json

import pytest

from app.ml import registry as R

BELL_QASM2 = """OPENQASM 2.0;
include "qelib1.inc";
qreg q[2];
creg c[2];
h q[0];
cx q[0], q[1];
measure q -> c;
"""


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


def test_train_with_minimal_saturated_twin(small_dataset, tmp_path):
    R.main(["train", "--data", str(small_dataset), "--store", str(tmp_path), "--cv-folds", "0",
            "--twin-pairs", "10", "--twin-evals", "10", "--twin-features", "minimal", "--twin-saturation"])
    (path,) = list(tmp_path.iterdir())
    twin = R.read_metadata(path)["model"]["twin"]
    assert twin["features"] == "minimal" and twin["saturation"] is True
    assert 0 < twin["learned_law"]["theta_cap"] <= 1.0 and 0 < twin["learned_law"]["phi_cap"] <= 0.5
    assert set(twin["learned_law"]["theta"]) == {"bias", "log_err"}
    assert set(twin["learned_law"]["phi"]) == {"bias", "log_inv_detuning"}
    predictor, _ = R.load_bundle(path)
    assert predictor.twin.features == "minimal" and predictor.twin.saturation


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


def test_predict_forgets_the_circuit(bundle):
    """A worker keeps the predictor for many jobs: per-circuit caches must not grow."""
    predictor, _ = R.load_bundle(bundle)
    predictor.predict(BELL_QASM2, "fake_manila")
    assert predictor.twin.circuits_qasm == {} and predictor.twin._tcache == {}


def test_bundle_in_the_object_store(bundle, tmp_path):
    from quant_core.storage import LocalObjectStore, S3ObjectStore

    meta = R.read_metadata(bundle)
    sha = meta["files"]["model.pkl"]["sha256"]
    uri = R.upload_bundle(bundle, LocalObjectStore(tmp_path))
    assert uri.startswith("file://") and uri.endswith(meta["bundle_id"])
    assert R.load_bundle_uri(uri, sha)[1]["bundle_id"] == meta["bundle_id"]
    assert R.registration_payload(bundle, uri)["artifact_uri"] == uri

    moto = pytest.importorskip("moto")
    with moto.mock_aws():
        s3 = S3ObjectStore("artifacts", access_key="k", secret_key="s")
        uri = R.upload_bundle(bundle, s3)
        assert uri == f"s3://artifacts/models/{meta['bundle_id']}"
        predictor, _ = R.load_bundle_uri(uri, sha, s3)
        assert predictor.shots == 1024
        with pytest.raises(R.BundleError):
            R.load_bundle_uri(uri, "0" * 64, s3)
        with pytest.raises(R.BundleError):
            R.load_bundle_uri("https://example.org/x", sha, s3)


def test_bundles_pickled_from_the_cli_load_anywhere(bundle, monkeypatch):
    """``python -m app.ml.registry train`` runs as __main__; its bundles must still load."""
    import pickle
    import sys

    predictor, meta = R.load_bundle(bundle)
    main = sys.modules["__main__"]
    monkeypatch.setattr(main, "Predictor", R.Predictor, raising=False)
    monkeypatch.setattr(R.Predictor, "__module__", "__main__")
    blob = pickle.dumps(predictor)
    monkeypatch.undo()
    assert b"__main__" in blob
    meta = {**meta, "files": {"model.pkl": {"sha256": R._sha256_bytes(blob)}}}
    loaded, _ = R._load(meta, blob, None)
    assert isinstance(loaded, R.Predictor)
