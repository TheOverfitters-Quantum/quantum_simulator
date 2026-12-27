import json

import numpy as np
import pytest

from app.dataset import DatasetConfig, build_dataset
from app.ml.data import DatasetError, load_dataset
from app.ml.evaluate import evaluate, folds, group_key, shot_noise_floor
from app.ml.features import FEATURE_NAMES, build_views, outcome_matrix
from app.ml.models import CorrectionModel
from app.ml.readout import readout_corrected
from quant_core.distributions import Distribution
from quant_core.metrics import tvd


@pytest.fixture(scope="module")
def dataset_dir(tmp_path_factory):
    out = tmp_path_factory.mktemp("ds")
    config = DatasetConfig(
        devices=("fake_lima", "fake_manila", "fake_quito"),
        max_qubits=3,
        instances=1,
        drifts_per_device=2,
        shots=1024,
        families=("basis", "bell", "ghz", "superposition"),
    )
    build_dataset(config, out, log=lambda *_: None)
    return out


def test_readout_fix_single_bit():
    e, p01, p10 = 0.04, 0.01, 0.07
    qubits = {3: {"readout_error": e, "prob_meas1_prep0": p01, "prob_meas0_prep1": p10}}
    baseline = Distribution(num_bits=1, probs={"1": 1 - e, "0": e})  # |1⟩, symmetric readout error
    fixed = readout_corrected(baseline, [3], qubits)
    assert fixed.get("0") == pytest.approx(p10)
    assert fixed.get("1") == pytest.approx(1 - p10)


def test_readout_fix_respects_bit_order_and_unmeasured():
    qubits = {0: {"readout_error": 0.1, "prob_meas1_prep0": 0.0, "prob_meas0_prep1": 0.2}}
    # c0 ← qubit 0 (corrected), c1 unmeasured (left alone)
    baseline = Distribution(num_bits=2, probs={"01": 0.9, "00": 0.1})
    fixed = readout_corrected(baseline, [0, None], qubits)
    assert fixed.get("00") == pytest.approx(0.2)
    assert fixed.get("01") == pytest.approx(0.8)
    assert fixed.get("10") == 0 and fixed.get("11") == 0


@pytest.mark.parametrize("e", [0.5, 0.505, 0.495])
def test_readout_fix_leaves_dead_qubits_alone(e):
    # fake_cusco reports readout_error 0.5 (prob_meas1_prep0 = 1, prob_meas0_prep1 = 0) on
    # dead qubits; the symmetric matrix is singular there.
    qubits = {0: {"readout_error": e, "prob_meas1_prep0": 1.0, "prob_meas0_prep1": 0.0},
              1: {"readout_error": 0.1, "prob_meas1_prep0": 0.0, "prob_meas0_prep1": 0.2}}
    # c0 ← dead qubit 0 (50/50), c1 ← qubit 1 holding |1⟩ under symmetric error 0.1
    baseline = Distribution(num_bits=2, probs={"10": 0.45, "11": 0.45, "00": 0.05, "01": 0.05})
    fixed = readout_corrected(baseline, [0, 1], qubits)
    # c0 keeps the baseline's 50/50; c1 is corrected to the asymmetric 0.8/0.2
    assert fixed.get("10") == pytest.approx(0.4)
    assert fixed.get("11") == pytest.approx(0.4)
    assert fixed.get("00") == pytest.approx(0.1)
    assert fixed.get("01") == pytest.approx(0.1)


def test_load_dataset_checks_integrity(dataset_dir, tmp_path):
    ds = load_dataset(dataset_dir)
    assert len(ds.devices) == 3 and len(ds.runs) == 3 * 2 * 8  # basis×3, superposition×3, bell, ghz
    bad = tmp_path / "bad"
    bad.mkdir()
    for f in dataset_dir.iterdir():
        (bad / f.name).write_bytes(f.read_bytes())
    (bad / "circuits.jsonl").write_text("{}\n")
    with pytest.raises(DatasetError):
        load_dataset(bad)
    manifest = json.loads((dataset_dir / "manifest.json").read_text())
    manifest["dataset_format_version"] = "3"
    (bad / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(DatasetError):
        load_dataset(bad, verify=False)


def test_features_never_use_hidden_drift(dataset_dir):
    views = build_views(load_dataset(dataset_dir))
    X, y, idx = outcome_matrix(views)
    assert X.shape[1] == len(FEATURE_NAMES)
    assert np.isfinite(X).all() and np.isfinite(y).all()
    assert len(set(idx)) == len(views)
    assert not any("drift" in name for name in FEATURE_NAMES)


def test_zero_log_ratio_reproduces_readout_fix(dataset_dir):
    v = build_views(load_dataset(dataset_dir))[0]
    rebuilt = v.distribution_from_log_ratio(np.zeros(len(v.candidates)))
    assert tvd(rebuilt, v.fix) < 1e-9


@pytest.mark.parametrize("by", ["device", "circuit", "drift", "family"])
def test_group_folds_do_not_leak(dataset_dir, by):
    views = build_views(load_dataset(dataset_dir))
    split, k = folds(views, by, 3)
    for train, test in split:
        assert {group_key(views[i], by) for i in train}.isdisjoint({group_key(views[i], by) for i in test})


def test_correction_model_outputs_valid_distributions(dataset_dir):
    views = build_views(load_dataset(dataset_dir))
    preds = CorrectionModel(params={"max_iter": 20}).fit(views[:20]).predict(views[20:])
    for v, p in zip(views[20:], preds):
        assert p.num_bits == v.run.baseline.num_bits
        assert sum(p.probs.values()) == pytest.approx(1.0)


def test_evaluate_report_shape(dataset_dir):
    views = build_views(load_dataset(dataset_dir))
    report = evaluate(views, "device", 3, log=lambda *_: None)
    o = report["overall"]
    assert report["folds"] == 3 and o["runs"] == len(views)
    assert set(o["tvd"]) == {"baseline", "readout_fix", "gbm"}
    assert 0 <= o["floor"] < o["tvd"]["baseline"]
    # The analytic readout correction must beat the baseline (the reference has asymmetric readout).
    assert o["tvd"]["readout_fix"] < o["tvd"]["baseline"]


def test_shot_noise_floor_monotone():
    d = Distribution(num_bits=1, probs={"0": 0.5, "1": 0.5})
    assert shot_noise_floor(d, 100) > shot_noise_floor(d, 10_000) > 0
    assert shot_noise_floor(Distribution(num_bits=1, probs={"0": 1.0}), 100) == 0


def test_coherent_proxies_use_reported_calibration_only(dataset_dir):
    from app.ml.features import coherent_proxies, device_table

    ds = load_dataset(dataset_dir)
    table = device_table(ds.calibrations["fake_manila"])
    assert coherent_proxies({}, table) == {"coh_sum": 0.0, "coh_sq": 0.0, "zz_sum": 0.0, "edge_max_count": 0}
    one = coherent_proxies({"0-1": 1}, table)
    two = coherent_proxies({"0-1": 2}, table)
    assert two["coh_sum"] == pytest.approx(2 * one["coh_sum"])
    assert two["coh_sq"] == pytest.approx(4 * one["coh_sq"])
    assert one["zz_sum"] > 0  # coupler 0-1 has neighbour 2
