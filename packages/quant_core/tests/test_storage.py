import pytest

from quant_core import storage as S


def _roundtrip(store):
    obj = {"b": [1, 2], "a": {"x": 0.5}}
    ref = S.put_json(store, "simulations/j1/ideal.json.gz", obj)
    assert S.get_json(store, ref.key, expected_sha256=ref.sha256) == obj
    assert store.exists(ref.key) and not store.exists("simulations/j1/none.json.gz")
    # canonical bytes: the same object always gets the same hash
    assert S.put_json(store, "other.json.gz", {"a": {"x": 0.5}, "b": [1, 2]}).sha256 == ref.sha256
    with pytest.raises(S.IntegrityError):
        S.get_json(store, ref.key, expected_sha256="0" * 64)
    store.delete(ref.key)
    with pytest.raises(S.ObjectNotFound):
        store.get_bytes(ref.key)
    return ref


def test_local_store(tmp_path):
    ref = _roundtrip(S.LocalObjectStore(tmp_path))
    assert ref.uri.startswith("file://")
    for bad in ("", "/abs", "../escape", "a/../../b", "dir/"):
        with pytest.raises(ValueError):
            S.LocalObjectStore(tmp_path).put_bytes(bad, b"x")


def test_s3_store():
    moto = pytest.importorskip("moto")
    with moto.mock_aws():
        ref = _roundtrip(S.S3ObjectStore("artifacts", access_key="k", secret_key="s"))
        assert ref.uri == "s3://artifacts/simulations/j1/ideal.json.gz"


def test_open_store_picks_backend(tmp_path):
    assert isinstance(S.open_store({"OBJECT_STORE_DIR": str(tmp_path)}), S.LocalObjectStore)
