import numpy as np
import pytest
from numpy.testing import assert_array_equal

from drnb.embed.context import EmbedContext
from drnb.triplets import TripletsRequest, find_precomputed_triplets, write_triplets

X = np.array([[0.0], [1.0], [3.0]])
IDX = np.array([[[1, 2]], [[0, 2]], [[1, 0]]])


def distances(x, idx):
    return np.abs(x[:, None, :] - x[idx, 0])


@pytest.fixture
def ctx(tmp_path, monkeypatch):
    monkeypatch.setenv("DRNB_HOME", str(tmp_path))
    return EmbedContext("toy", "pca", drnb_home=tmp_path, experiment_name="run")


def test_triplet_reader_keeps_indices_and_distances_in_the_same_format(ctx):
    write_triplets(IDX, "toy", 1, 42, file_type="pkl", dist=distances(X, IDX))
    write_triplets(IDX[:, :, ::-1], "toy", 1, 42, file_type="npy")

    idx, dist = find_precomputed_triplets("toy", "triplets", 1)
    assert_array_equal(idx, IDX)
    assert_array_equal(dist, distances(X, IDX))


def test_csv_triplets_restore_the_sampled_pairs(ctx):
    request = TripletsRequest(n_triplets_per_point=3, seed=17, file_types=["csv"])
    request.create_triplets(X, "toy", "triplets")
    idx, dist = find_precomputed_triplets("toy", "triplets", 3)
    expected = np.random.default_rng(17).choice(3, size=(3, 3, 2))
    assert_array_equal(idx, expected)
    assert_array_equal(dist, distances(X, expected))
