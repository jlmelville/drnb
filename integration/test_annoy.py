"""Exercise the Annoy runner through the host and the on-disk graph cache."""

import numpy as np
import pytest
from sklearn.metrics import pairwise_distances

from drnb.neighbors.compute import get_neighbors


@pytest.mark.parametrize("metric", ["cosine", "euclidean"])
def test_annoy_distance_units_survive_cache_reuse(tmp_path, metric):
    x = np.random.default_rng(7).normal(size=(96, 12)).astype(np.float32)
    fresh = get_neighbors(
        "toy",
        15,
        metric=metric,
        method="annoy",
        data=x,
        method_kwds={"n_jobs": 1},
        drnb_home=tmp_path,
    )
    # Annoy is approximate. Check the distances to the points it actually chose.
    direct = pairwise_distances(x.astype(np.float64), metric=metric)
    expected = np.take_along_axis(direct, fresh.idx, axis=1)
    np.testing.assert_allclose(
        fresh.require_distances(), expected, rtol=1e-6, atol=1e-6
    )

    # Without features the host must reuse the stored graph, including a prefix.
    cached = get_neighbors("toy", 9, metric=metric, method="annoy", drnb_home=tmp_path)
    assert cached.info and cached.info.method == "annoy"
    np.testing.assert_array_equal(cached.idx, fresh.idx[:, :9])
    np.testing.assert_array_equal(cached.dist, fresh.require_distances()[:, :9])
