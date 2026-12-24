"""Check geometry and randomness before optimization."""

import numpy as np
import pytest
from scipy.spatial.distance import pdist

from drnb.embed.umap import Umap
from drnb.graph import neighbor_graph
from drnb.neighbors.compute import calculate_neighbors
from drnb.yinit import landmark_isomap_init, noisy_scale_coords, standard_neighbor_init


def test_landmark_isomap_extends_weighted_shortest_paths():
    # The seed starts at 0, then farthest-first picks 2 and 1. They form a
    # 3-4-5 triangle with the length 3 going through point 3. Its distances
    # to 0, 1, 2 are 1, 2, 5, so the squared-distance differences place it
    # at (1, -1). Point 4 is linked to 3 by a zero-length edge.
    idx = np.array([[3], [2], [0], [1], [3]])
    graph = neighbor_graph(idx, np.array([[1], [5], [4], [2], [0]]))
    y = landmark_isomap_init(graph, n_landmarks=3, random_state=42)
    expected = np.array([[0, 0], [3, 0], [0, 4], [1, -1], [1, -1]])

    assert y.dtype == np.float32
    np.testing.assert_allclose(y.mean(axis=0), 0, atol=1e-6)
    np.testing.assert_allclose(pdist(y), pdist(expected), atol=1e-6)
    with pytest.raises(ValueError, match="distinct"):
        landmark_isomap_init(graph, n_landmarks=5)


@pytest.mark.parametrize("count", [2, 5])
def test_landmark_isomap_rejects_invalid_counts(count):
    idx = np.array([[1], [2], [3], [0]])
    with pytest.raises(ValueError, match="n_landmarks"):
        landmark_isomap_init(neighbor_graph(idx), n_landmarks=count)


def test_zero_noise_only_rescales():
    coords = np.array([[1, 0], [-2, 3]], dtype=np.float32)
    scaled = noisy_scale_coords(coords, max_coord=12, noise=0)
    np.testing.assert_allclose(scaled, [[4, 0], [-8, 12]])


def test_scaled_pca_repeats_the_jitter_for_a_fixed_umap_seed():
    x = np.random.default_rng(74).normal(size=(30, 5)).astype(np.float32)
    umap = Umap(drnb_init="spca", use_precomputed_knn=False)

    def start(seed):
        return umap.update_params(x, {"random_state": seed})["init"]

    np.testing.assert_allclose(start(7), start(7))
    assert not np.allclose(start(7), start(8))


@pytest.mark.parametrize("init", ["spectral", "gspectral"])
def test_neighbor_initialization_uses_the_requested_seed(init):
    x = np.random.default_rng(32).normal(size=(32, 4)).astype(np.float32)
    idx = calculate_neighbors(x, 6, method="sklearn", include_self=False).idx

    def start(seed):
        return standard_neighbor_init(init, len(x), random_state=seed, knn_idx=idx, X=x)

    np.testing.assert_allclose(start(7), start(7), atol=1e-5)
    assert not np.allclose(start(7), start(8))
