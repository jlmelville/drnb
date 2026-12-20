"""Neighbor identities determine which distances and forces exist."""

import numpy as np
import pytest

from drnb.embed.ivhd import ivhd
from drnb.embed.skmmds import symmetrize_nn
from drnb.graph import neighbor_graph
from drnb.neighbors.hubness import nn_to_sparse


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        ("or", {(0, 1): 4, (1, 2): 0, (2, 3): 1, (0, 3): 0}),
        ("and", {(0, 1): 2, (1, 2): 0}),
        ("mean", {(0, 1): 3, (1, 2): 0, (2, 3): 1, (0, 3): 0}),
    ],
)
def test_symmetrize_observed_distances(mode, expected):
    # Rows 0 and 3 each repeat a neighbor. Only 2 lists 3 and only 3 lists 0.
    idx = np.array([[1, 1], [0, 2], [1, 3], [0, 0]])
    dist = np.array([[2, 2], [4, 0], [0, 1], [0, 0]])
    graph = nn_to_sparse((idx, dist), symmetrize=mode)
    # A dense comparison cannot distinguish a missing edge from a stored zero.
    edges = {
        (i, j): d for i, j, d in zip(graph.row, graph.col, graph.data, strict=True)
    }
    assert graph.nnz == 2 * len(expected)
    assert edges == expected | {(j, i): d for (i, j), d in expected.items()}


def test_binary_mean_counts_directions_once():
    idx = np.array([[1, 1], [0, 2], [2, 2]])
    graph = nn_to_sparse(idx, symmetrize="mean")
    np.testing.assert_array_equal(
        graph.toarray(), [[0, 1, 0], [1, 0, 0.5], [0, 0.5, 1]]
    )


def test_repeated_distances_must_agree_within_a_direction():
    idx = np.array([[1, 1], [0, 0]])
    dist = np.array([[2, 3], [4, 4]])
    with pytest.raises(ValueError, match="conflicting distances"):
        neighbor_graph(idx, dist, symmetrize="mean")


def test_directed_mds_excludes_only_self_and_counts_each_neighbor_once():
    idx = np.array([[0, 1, 1], [1, 0, 2], [2, 0, 0]])
    dist = np.array([[0, 0, 0], [0, 0, 1], [0, 2, 2]])
    graph = symmetrize_nn(idx, dist, symmetrize=None)
    np.testing.assert_array_equal(graph.indptr, [0, 1, 3, 4])
    np.testing.assert_array_equal(graph.indices, [1, 0, 2, 0])
    np.testing.assert_array_equal(graph.data, [0, 0, 1, 2])


def test_ivhd_repeated_neighbor_does_not_shift_later_rows():
    idx = np.array([[1, 1], [0, 2], [3, 0], [2, 1]])
    init = np.array([[0, 0], [1, 0], [2, 0], [3, 0]], dtype=np.float32)
    coords = ivhd(
        idx,
        init=init,
        symmetrize=None,
        n_epochs=1,
        n_random=0,
        opt="steepd",
        learning_rate=0.25,
    )
    # Sum of displacements to distinct neighbors, before the small eps correction.
    expected = init[:, 0] + 0.25 * np.array([1, 0, -1, -3])
    np.testing.assert_allclose(coords[:, 0], expected - expected.mean(), atol=1e-5)
