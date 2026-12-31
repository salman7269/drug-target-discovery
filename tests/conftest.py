import pytest

from drug_target.synthesis import build_dataset


@pytest.fixture(scope="session")
def small_data():
    """A small network, built once. Large enough to train on, quick to generate."""
    return build_dataset(protein_count=240, indication_count=10, seed=4242)


@pytest.fixture(scope="session")
def tiny_data():
    return build_dataset(protein_count=90, indication_count=4, seed=99)
