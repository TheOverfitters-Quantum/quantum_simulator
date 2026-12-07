import numpy as np
import pytest

from app.dataset import DatasetConfig, build_dataset
from app.ml import uncertainty as U
from app.ml.data import load_dataset
from app.ml.evaluate import evaluate, format_report
from app.ml.features import build_views
from app.ml.models import CorrectionModel


@pytest.fixture(scope="module")
def views(tmp_path_factory):
    out = tmp_path_factory.mktemp("ds")
    config = DatasetConfig(
        devices=("fake_lima", "fake_manila", "fake_quito"),
        max_qubits=3, instances=1, drifts_per_device=2, shots=1024,
        families=("basis", "bell", "ghz", "superposition"),
    )
    build_dataset(config, out, log=lambda *_: None)
    return build_views(load_dataset(out))


def test_conformal_bound_covers_exchangeable_data():
    rng = np.random.default_rng(0)
    n = 3000
    X = rng.uniform(0, 1, size=(n, 3))
    scale = 0.01 + 0.1 * X[:, 0]
    errors = scale * rng.gamma(4.0, 0.25, size=n)
    groups = np.repeat(np.arange(30), n // 30)
    train, test = slice(0, 2000), slice(2000, None)
    model = U.UncertaintyModel(alpha=0.1).fit(X[train], errors[train], groups[train])
    expected, upper = model.predict(X[test])
    coverage = float((errors[test] <= upper).mean())
    assert 0.85 <= coverage <= 0.95
    assert U.spearman(expected, errors[test]) > 0.5      # learns the scale from X[:, 0]
    assert np.all(upper >= expected)


def test_reliability_is_one_at_floor_and_falls_with_error():
    rel = U.reliability(np.array([0.01, 0.02, 0.1]), np.array([0.01, 0.01, 0.01]))
    assert rel[0] == pytest.approx(1.0) and rel[1] == pytest.approx(0.5) and rel[2] < rel[1]


def test_out_of_fold_never_sees_the_device(views):
    seen = []

    class Spy(CorrectionModel):
        def fit(self, vs):
            seen.append({v.run.device_id for v in vs})
            return super().fit(vs)

        def predict(self, vs):
            assert not seen[-1] & {v.run.device_id for v in vs}
            return super().predict(vs)

    preds = U.out_of_fold(views, Spy, n_folds=3)
    assert len(preds) == len(views) and all(p is not None for p in preds)
    assert len(seen) == 3


def test_features_have_documented_width(views):
    v = views[0]
    assert U.features(v, v.fix, v.fix).shape == (len(U.FEATURE_NAMES),)


def test_evaluate_reports_uncertainty(views):
    report = evaluate(views, "device", 3, models=("gbm",), log=lambda *_: None, uncertainty="gbm")
    u = report["uncertainty"]
    o = u["overall"]
    assert u["model"] == "gbm" and o["runs"] == len(views)
    assert 0.0 <= o["coverage"] <= 1.0 and o["mean_upper"] >= o["mean_expected"]
    assert set(o["spearman_naive"]) == {"floor", "noise_level", "disagreement"}
    assert o["mean_upper_device_bound"] >= o["mean_upper"]
    assert 0.0 <= u["device_coverage_device_bound"]["share_of_devices_ok"] <= 1.0
    assert set(u["by_device"]) == {"fake_lima", "fake_manila", "fake_quito"}
    assert "Belirsizlik (gbm)" in format_report(report)


def test_uncertainty_requires_an_evaluated_model(views):
    with pytest.raises(ValueError):
        evaluate(views, "device", 3, models=("gbm",), log=lambda *_: None, uncertainty="twin_gbm")


def test_device_bound_covers_every_device():
    rng = np.random.default_rng(1)
    n_dev, per = 24, 200
    groups = np.repeat(np.arange(n_dev), per)
    X = rng.uniform(0, 1, size=(n_dev * per, 2))
    device_shift = np.exp(rng.normal(0, 0.4, size=n_dev))[groups]   # hidden, not in X
    errors = (0.01 + 0.1 * X[:, 0]) * device_shift * rng.gamma(4.0, 0.25, size=len(groups))
    train = groups < 16
    model = U.UncertaintyModel(alpha=0.1, beta=0.1).fit(X[train], errors[train], groups[train])
    expected, upper, upper_dev = model.predict_bounds(X[~train])
    assert model.quantile_device_ >= model.quantile_ and np.all(upper_dev >= upper)
    cov_run = [(errors[~train][groups[~train] == g] <= upper[groups[~train] == g]).mean() for g in range(16, n_dev)]
    cov_dev = [(errors[~train][groups[~train] == g] <= upper_dev[groups[~train] == g]).mean() for g in range(16, n_dev)]
    assert min(cov_dev) > min(cov_run)
    assert np.mean(np.array(cov_dev) >= 0.85) >= 0.75
