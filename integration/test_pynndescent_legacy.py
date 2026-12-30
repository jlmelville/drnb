"""Exercise the frozen PyNNDescent runner through the ordinary host API."""

import sys

import numpy as np
import pytest
from scipy.spatial.distance import cdist


@pytest.mark.parametrize(
    "metric, include_self", [("euclidean", True), ("cosine", False)]
)
def test_pynndescent_legacy(metric, include_self):
    loaded = set(sys.modules)
    from drnb.neighbors.compute import calculate_neighbors

    x = np.random.default_rng(42).normal(size=(16, 5)).astype(np.float32)
    if metric == "cosine":
        # The native cosine search ties all nonpositive similarities at distance 1.
        x = np.abs(x)
    graph = calculate_neighbors(
        x,
        7,
        method="pynndescent0.7.0",
        metric=metric,
        include_self=include_self,
        method_kwds={"n_jobs": 1, "random_state": 720},
    )
    assert not ({"numba", "pynndescent"} & (set(sys.modules) - loaded))
    assert graph.info and graph.info.method == "pynndescent0.7.0"
    assert graph.info.n_nbrs == 7 and not graph.info.exact
    distances = cdist(x, x, metric)
    start = 0 if include_self else 1
    expected = distances.argsort(axis=1)[:, start : start + 7]
    np.testing.assert_array_equal(graph.idx, expected)
    np.testing.assert_allclose(
        graph.require_distances(),
        np.take_along_axis(distances, expected, axis=1),
        atol=1e-6,
    )
