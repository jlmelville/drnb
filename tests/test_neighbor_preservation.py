"""Check individual points as well as averages at each neighborhood size."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from drnb.eval.nbrpres import nbr_pres, nbr_presv
from drnb.eval.unbrpres import unbr_pres, unbr_presv, unn_accv
from drnb.neighbors.nbrinfo import NearestNeighbors

X = np.array([[0.0], [1.0], [3.0], [7.0], [15.0]])
Y = np.roll(X, -1, axis=0)


def neighbors(points):
    # Only the two nearest other points and self are available.
    return NearestNeighbors(idx=np.argsort(np.abs(points - points.T), axis=1)[:, :3])


@pytest.mark.parametrize(
    ("pointwise", "scalar", "one", "two"),
    [
        # Both directed means are 0.6, although the first two points change.
        (nbr_presv, nbr_pres, [0, 1, 1, 1, 0], [0.5, 0.5, 1, 1, 0]),
        (unbr_presv, unbr_pres, [0.5, 1, 1, 0.5, 0], [2 / 3, 3 / 4, 3 / 4, 2 / 3, 0]),
    ],
)
def test_each_scale_uses_its_own_neighbors(pointwise, scalar, one, two):
    args = (X, Y, [2, 1, 2], neighbors(X), neighbors(Y))
    values = pointwise(*args)
    assert_allclose(values, [two, one, two])
    assert_allclose(np.mean(values, axis=1), scalar(*args))


def test_raw_overlaps_and_self_inclusion():
    args = (X, Y, [1, 2], neighbors(X), neighbors(Y))
    assert_allclose(
        nbr_presv(*args, normalize=False), [[0, 1, 1, 1, 0], [1, 1, 2, 2, 0]]
    )
    assert_allclose(nbr_presv(*args, include_self=True), [[1] * 5, [0.5, 1, 1, 1, 0.5]])


@pytest.mark.parametrize(
    ("pointwise", "scalar"), [(nbr_presv, nbr_pres), (unbr_presv, unbr_pres)]
)
def test_impossible_scales_keep_one_nan_per_point(pointwise, scalar):
    args = (X, Y, [5, 6])
    assert_allclose(pointwise(*args), np.full((2, len(Y)), np.nan))
    assert_allclose(scalar(*args), [np.nan, np.nan])


@pytest.mark.parametrize("sizes", [[], [0], [-1, 1]])
def test_invalid_sizes_raise(sizes):
    with pytest.raises(ValueError, match="positive"):
        nbr_presv(X, Y, sizes, neighbors(X), neighbors(Y))


def test_undirected_overlap_counts_zero_distance_edges():
    # The common edge 0-1 connects two coincident points.
    distances = np.array([[0.0], [0.0], [1.0]])
    a = (np.array([[1], [0], [0]]), distances)
    b = NearestNeighbors(idx=np.array([[1], [0], [1]]), dist=distances)
    assert_allclose(unn_accv(a, b), [0.5, 0.5, 0])
