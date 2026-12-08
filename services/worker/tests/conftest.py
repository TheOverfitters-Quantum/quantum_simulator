import pytest


@pytest.fixture(scope="session")
def bundle(tmp_path_factory):
    """A small trained twin_gbm bundle (3 devices), shared by the registry and job tests."""
    from app.dataset import DatasetConfig, build_dataset
    from app.ml import registry as R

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
