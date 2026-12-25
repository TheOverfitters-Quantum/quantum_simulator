import numpy as np
import pytest
import torch

from app.dataset import DatasetConfig, build_dataset
from app.ml.data import load_dataset
from app.ml.evaluate import evaluate
from app.ml.features import build_views
from app.ml.gnn import NeuralCorrectionModel, _group_log_softmax, _scatter_mean
from app.ml.graph import NODE_FEATURES, build_graph
from quant_core.metrics import tvd


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    out = tmp_path_factory.mktemp("ds")
    config = DatasetConfig(
        devices=("fake_lima", "fake_manila", "fake_quito"),
        max_qubits=3,
        instances=1,
        drifts_per_device=1,
        shots=1024,
        families=("basis", "ghz", "clifford", "bv"),
    )
    build_dataset(config, out, log=lambda *_: None)
    return load_dataset(out)


@pytest.fixture(scope="module")
def views(dataset):
    return build_views(dataset)


def test_graph_matches_ops(views):
    for v in views:
        g = build_graph(v)
        ops = v.run.transpile["ops"]
        assert g.x.shape == (len(ops), len(NODE_FEATURES))
        assert np.isfinite(g.x).all()
        assert (g.edge_src < g.edge_dst).all()  # DAG: edges point forward
        assert g.num_wires == len({q for _, qs, _ in ops for q in qs})
        measured = [m for m in v.run.transpile["measured_qubits"] if m is not None]
        assert (g.clbit_wire >= 0).sum() == len(measured)


def test_graph_counts_edge_occurrences(views):
    v = next(v for v in views if v.run.family == "ghz")
    g = build_graph(v)
    occ = g.x[:, NODE_FEATURES.index("edge_occurrence")]
    two_q = g.x[:, NODE_FEATURES.index("is_2q")] == 1
    assert (occ[two_q] > 0).all() and (occ[~two_q] == 0).all()


def test_scatter_helpers():
    src = torch.tensor([[1.0], [3.0], [5.0]])
    assert _scatter_mean(src, torch.tensor([0, 0, 2]), 3).squeeze().tolist() == [2.0, 0.0, 5.0]
    logp = _group_log_softmax(torch.tensor([0.0, 0.0, 1.0]), torch.tensor([0, 0, 1]), 2)
    assert logp.exp().tolist() == pytest.approx([0.5, 0.5, 1.0])


@pytest.mark.parametrize("use_graph", [True, False])
def test_untrained_model_reproduces_prior(views, use_graph):
    model = NeuralCorrectionModel(use_graph=use_graph, epochs=0).fit(views)
    for v, p in zip(views, model.predict(views)):
        assert tvd(p, v.fix) < 0.01  # differs only by the candidate-set truncation


def test_training_is_deterministic_and_reduces_loss(views):
    a = NeuralCorrectionModel(epochs=8, patience=100, val_fraction=0.0).fit(views)
    b = NeuralCorrectionModel(epochs=8, patience=100, val_fraction=0.0).fit(views)
    assert [h["train_loss"] for h in a.history] == pytest.approx([h["train_loss"] for h in b.history])
    assert a.history[-1]["train_loss"] < a.history[0]["train_loss"]
    preds = a.predict(views)
    assert all(abs(sum(p.probs.values()) - 1) < 1e-6 for p in preds)


def test_hybrid_prior_and_evaluate_with_neural_models(views):
    report = evaluate(
        views, "device", 3, models=("gnn", "gnn_gbm"), log=lambda *_: None,
        neural_overrides={"epochs": 3},
    )
    assert set(report["overall"]["tvd"]) == {"baseline", "readout_fix", "gnn", "gnn_gbm"}


def test_oracle_beats_readout_fix_on_average(dataset, views):
    from app.ml.oracle import Oracle

    oracle = Oracle(dataset.manifest, dataset.circuits_qasm, shots=8192)
    coherent = [v for v in views if v.run.family in ("ghz", "clifford") and v.run.transpile["two_qubit_gate_count"] > 0]
    fix = np.mean([tvd(v.fix, v.run.reference) for v in coherent])
    orc = np.mean([tvd(oracle.predict(v.run), v.run.reference) for v in coherent])
    assert orc < fix
    assert oracle.predict(coherent[0].run) is oracle.predict(coherent[0].run)  # cached


def test_learned_twin_fits_and_predicts(dataset, views):
    from app.ml.twin import EDGE_FEATURES, PAIR_FEATURES, LearnedTwin

    train = [v for v in views if v.run.device_id != "fake_quito"]
    test = [v for v in views if v.run.device_id == "fake_quito"]
    twin = LearnedTwin(dataset.circuits_qasm, dataset.calibrations, max_pairs=40, max_evals=40).fit(train)
    law = twin.learned_law()
    assert set(law["theta"]) == set(EDGE_FEATURES) and set(law["phi"]) == set(PAIR_FEATURES)
    assert law["train_tvd"] <= twin.history[0] + 1e-12  # cannot be worse than the start
    preds = twin.predict(test)
    assert len(preds) == len(test)
    for v, p in zip(test, preds):
        assert p.num_bits == v.run.baseline.num_bits and p.shots is None


def test_rebase_views_uses_prior_as_starting_point(views):
    from app.ml.features import rebase_views

    priors = [v.run.baseline for v in views]
    rebased = rebase_views(views, priors)
    for v, r in zip(views, rebased):
        assert r.fix is v.run.baseline and r.run is v.run
        assert set(v.run.baseline.probs) <= set(r.candidates)


def test_twin_residual_models_in_evaluate(dataset, views):
    context = {
        "qasm": dataset.circuits_qasm,
        "calibrations": dataset.calibrations,
        "twin": {"max_pairs": 30, "max_evals": 20},
    }
    report = evaluate(
        views, "device", 3, models=("twin", "twin_gbm"), log=lambda *_: None, context=context,
    )
    assert set(report["overall"]["tvd"]) == {"baseline", "readout_fix", "twin", "twin_gbm"}
    assert len(report["twin_learned_law"]) == 3  # the twin is trained once per fold


def test_twin_saturation_law():
    from app.ml.twin import THETA_MAX, LearnedTwin

    raw = np.array([1e-3, 0.1, 10.0])
    plain = LearnedTwin._law(raw, THETA_MAX, None)
    soft = LearnedTwin._law(raw, THETA_MAX, np.log(0.3))
    assert plain[-1] == THETA_MAX
    assert soft[0] == pytest.approx(raw[0], rel=1e-4)       # linear for small errors
    assert soft[-1] == pytest.approx(0.3, rel=1e-6)          # saturates at the cap
    assert np.all(np.diff(soft) > 0)
    # caps above the hard limit are clipped to it
    assert LearnedTwin._law(raw, THETA_MAX, np.log(50.0))[-1] <= THETA_MAX


def test_twin_with_saturation_fits_and_reports_caps(dataset, views):
    from app.ml.twin import LearnedTwin

    train = [v for v in views if v.run.device_id != "fake_quito"]
    twin = LearnedTwin(dataset.circuits_qasm, dataset.calibrations, max_pairs=30, max_evals=30,
                       saturation=True, cap_evals=10, polish_evals=10).fit(train)
    law = twin.learned_law()
    assert len(twin.params_) == 12 and 0 < law["theta_cap"] <= 1.0 and 0 < law["phi_cap"] <= 0.5
    stages = law["train_tvd_by_stage"]
    assert len(stages) == 3 and stages[2] <= stages[1] <= stages[0] <= twin.history[0] + 1e-12
