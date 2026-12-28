import pytest


@pytest.fixture(scope="session")
def small_dataset(tmp_path_factory):
    """A tiny dataset (3 devices, up to 3 qubits) for training tests."""
    from app.dataset import DatasetConfig, build_dataset

    data = tmp_path_factory.mktemp("ds")
    config = DatasetConfig(
        devices=("fake_lima", "fake_manila", "fake_quito"),
        max_qubits=3, instances=1, drifts_per_device=1, shots=1024,
        families=("bell", "ghz", "superposition"),
    )
    build_dataset(config, data, log=lambda *_: None)
    return data


@pytest.fixture(scope="session")
def bundle(small_dataset, tmp_path_factory):
    """A small trained twin_gbm bundle (3 devices), shared by the registry and job tests."""
    from app.ml import registry as R

    store = tmp_path_factory.mktemp("models")
    R.main(["train", "--data", str(small_dataset), "--store", str(store), "--cv-folds", "3",
            "--twin-pairs", "15", "--twin-evals", "15"])
    (path,) = list(store.iterdir())
    return path
