"""Check geometry and randomness before optimization."""

import numpy as np
import pytest

from drnb.embed.umap import Umap
from drnb.neighbors.compute import calculate_neighbors
from drnb.yinit import noisy_scale_coords, standard_neighbor_init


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
