import json

import pytest

from app.dataset import DatasetConfig, build_dataset
from app.ml import domain as D
from app.ml.data import load_dataset
from app.ml.registry import load_bundle


@pytest.fixture(scope="module")
def outside(tmp_path_factory):
    """Larger circuits than the bundle saw (it was trained on n <= 3, CX devices),
    on an unseen CX device and on a CZ (Heron) device."""
    path = tmp_path_factory.mktemp("dom")
    config = DatasetConfig(
        devices=("fake_casablanca", "fake_fez"), min_qubits=3, max_qubits=4,
        instances=1, drifts_per_device=1, shots=1024, families=("ghz", "basis"),
    )
    build_dataset(config, path, log=lambda *_: None)
    return path


def test_min_qubits_limits_the_suite(outside):
    sizes = {r.circuit_features["num_qubits"] for r in load_dataset(outside).runs}
    assert sizes == {3, 4}


def test_training_domain_and_classification(bundle):
    _, meta = load_bundle(bundle)
    dom = D.training_domain(meta)
    assert dom == {
        "devices": ["fake_lima", "fake_manila", "fake_quito"],
        "max_circuit_qubits": 3,
        "device_qubits": [5, 5],
        "two_qubit_gates": ["cx"],
    }
    assert D.classify("fake_lima", 3, dom, D.device_profile("fake_lima")) == {"device": "seen", "circuit": "in_range"}
    assert D.classify("fake_belem", 2, dom, D.device_profile("fake_belem"))["device"] == "unseen"
    assert D.classify("fake_casablanca", 4, dom, D.device_profile("fake_casablanca")) == {
        "device": "larger", "circuit": "larger"}
    assert D.classify("fake_fez", 4, dom, D.device_profile("fake_fez"))["device"] == "new_gate"


def test_frozen_bundle_report(bundle, outside, tmp_path):
    out = tmp_path / "rep.json"
    rep = D.main(["--bundle", str(bundle), "--data", str(outside), "--out", str(out)])
    saved = json.loads(out.read_text())
    runs = saved["runs"]
    assert len(runs) == rep["overall"]["runs"] == len(load_dataset(outside).runs)
    assert {r["domain"]["device"] for r in runs} == {"larger", "new_gate"}
    assert {r["domain"]["circuit"] for r in runs} == {"in_range", "larger"}
    assert {r["device_gate"] for r in runs} == {"cx", "cz"}
    o = rep["overall"]
    assert set(o["tvd"]) == {"baseline", "readout_fix", "twin", "twin_gbm", "guarded"}
    # every run is outside the domain here (larger CX device, or CZ): the twin is served
    assert all(r["tvd"]["guarded"] == r["tvd"]["twin"] for r in runs)
    assert all(r["uncertainty"]["upper_guarded"] == r["uncertainty"]["upper_device"]
               for r in runs if r["domain"]["circuit"] == "larger")
    assert 0 <= o["uncertainty"]["coverage_guarded"] <= 1
    assert all(0 <= v <= 1 for v in o["tvd"].values())
    assert 0 <= o["uncertainty"]["coverage"] <= 1
    assert set(rep["by_num_qubits"]) == {3, 4}
    assert "device=new_gate, circuit=larger" in rep["by_domain"]
    assert "TOPLAM" in D.format_report(rep)


def test_shot_count_must_match(bundle, tmp_path):
    config = DatasetConfig(devices=("fake_lima",), max_qubits=2, instances=1, drifts_per_device=1,
                           shots=512, families=("bell",))
    build_dataset(config, tmp_path, log=lambda *_: None)
    predictor, meta = load_bundle(bundle)
    with pytest.raises(ValueError, match="1024-shot"):
        D.evaluate_bundle(predictor, meta, load_dataset(tmp_path))


def test_min_qubits_must_not_exceed_max_qubits(tmp_path):
    from app.dataset import _parse_args

    with pytest.raises(SystemExit):
        _parse_args(["--out", str(tmp_path), "--min-qubits", "6", "--max-qubits", "5"])
    config, _ = _parse_args(["--out", str(tmp_path), "--min-qubits", "3", "--max-qubits", "5"])
    assert config.min_qubits == 3
