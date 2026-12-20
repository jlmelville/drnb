"""Run this host-to-runner test explicitly with the root environment."""

import numpy as np
import pytest

from drnb.neighbors.compute import calculate_neighbors


@pytest.mark.parametrize(
    "metric, width, include_self", [("euclidean", 2, False), ("l2", 4, True)]
)
def test_hnsw_neighbors(tmp_path, metric, width, include_self):
    x = np.array([[0], [2], [5], [12]], dtype=np.float32)
    (tmp_path / "data").mkdir()
    np.save(tmp_path / "data/toy-data.npy", x[::-1])
    neighbors = calculate_neighbors(
        x,
        width,
        name="toy",
        drnb_home=tmp_path,
        metric=metric,
        method="hnsw",
        include_self=include_self,
        method_kwds={"n_jobs": 1},
    )
    # Each row has a distinct distance to every other point.
    distances = np.abs(x - x.T)
    start = 0 if include_self else 1
    expected = distances.argsort(axis=1)[:, start : start + width]
    np.testing.assert_array_equal(neighbors.idx, expected)
    assert neighbors.dist is not None
    np.testing.assert_allclose(
        neighbors.dist, np.take_along_axis(distances, expected, axis=1)
    )
