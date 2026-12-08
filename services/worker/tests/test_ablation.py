import pytest

from app.dataset import DatasetConfig, build_dataset
from app.ml.ablation import FEATURE_GROUPS, format_ablation, run_ablation
from app.ml.data import load_dataset
from app.ml.features import FEATURE_NAMES, build_views
from app.ml.models import CorrectionModel
from app.ml.twin import TWIN_FEATURE_SETS, LearnedTwin


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    out = tmp_path_factory.mktemp("ds")
    config = DatasetConfig(
        devices=("fake_lima", "fake_manila", "fake_quito"),
        max_qubits=3, instances=1, drifts_per_device=1, shots=1024,
        families=("bell", "ghz"),
    )
    build_dataset(config, out, log=lambda *_: None)
    return load_dataset(out)


@pytest.fixture(scope="module")
def views(dataset):
    return build_views(dataset)


def test_groups_partition_the_features():
    names = [f for g in FEATURE_GROUPS.values() for f in g]
    assert sorted(names) == sorted(FEATURE_NAMES) and len(names) == len(set(names))


def test_correction_model_drops_features(views):
    drop = FEATURE_GROUPS["structure"]
    m = CorrectionModel(drop=drop).fit(views)
    assert m.model_.n_features_in_ == len(FEATURE_NAMES) - len(drop)
    assert len(m.predict(views[:2])) == 2
    with pytest.raises(ValueError):
        CorrectionModel(drop=("no_such_feature",)).fit(views)


@pytest.mark.parametrize("name", list(TWIN_FEATURE_SETS))
def test_twin_feature_sets(dataset, views, name):
    twin = LearnedTwin(dataset.circuits_qasm, dataset.calibrations, max_pairs=10, max_evals=10, features=name)
    twin.fit(views)
    edge, pair = TWIN_FEATURE_SETS[name]
    law = twin.learned_law()
    assert len(twin.params_) == len(edge) + len(pair)
    assert list(law["theta"]) == list(edge) and list(law["phi"]) == list(pair)


def test_run_ablation_report(dataset, views):
    report = run_ablation(
        views, dataset.circuits_qasm, dataset.calibrations, n_folds=3,
        twin_options={"max_pairs": 10, "max_evals": 10},
        groups={"structure": FEATURE_GROUPS["structure"], "coherent_proxies": FEATURE_GROUPS["coherent_proxies"]},
        twin_sets=("const", "full"), log=lambda *_: None,
    )
    assert report["runs"] == len(views)
    assert set(report["correction_tvd"]["twin_gbm"]) == {"all", "-structure", "-coherent_proxies"}
    assert set(report["twin_tvd"]) == {"const", "full"}
    assert "Twin yasası" in format_ablation(report)
