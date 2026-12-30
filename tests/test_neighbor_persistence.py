"""Round trips for cached neighbor views and their source graphs."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from drnb.neighbors import compute, nbrinfo


@pytest.fixture
def rows():
    return np.array([[0.0], [1.0], [3.0], [7.0]])


@pytest.mark.parametrize("fmt", ["npy", "npz", "pkl", "csv"])
def test_saving_a_slice_preserves_the_wider_pair(tmp_path, rows, fmt):
    original = compute.calculate_neighbors(rows, 3, name="toy.v1", method="sklearn")
    nbrinfo.write_neighbors(tmp_path, original, file_types=[fmt])

    def read(width):
        graph = nbrinfo.read_neighbors(
            tmp_path, "toy.v1", n_neighbors=width, metric="euclidean"
        )
        assert graph is not None
        assert_array_equal(graph.idx, original.idx[:, :width])
        assert_allclose(
            graph.require_distances(), original.require_distances()[:, :width]
        )
        return graph

    narrow = read(2)
    assert narrow.info is not None
    source = narrow.info.idx_path
    indices, distances = nbrinfo.write_neighbors(tmp_path, narrow, file_types=[fmt])
    assert narrow.info.idx_path == source
    assert indices == [tmp_path / f"toy.v1.2.euclidean.exact.sklearn.idx.{fmt}"]
    assert distances == [nbrinfo.idx_to_dist(indices[0])]
    read(3)
    read(2)


def test_index_only_slice_keeps_the_legacy_annoy_tag(tmp_path):
    path = tmp_path / "toy.2.cosine.approximate.annoy.idx.npy"
    np.save(path, [[0, 1], [1, 0]])
    ids = nbrinfo.read_neighbors(
        tmp_path, "toy", n_neighbors=1, metric="cosine", require_distance=False
    )
    assert ids is not None
    indices, distances = nbrinfo.write_neighbors(tmp_path, ids)
    assert indices == [tmp_path / "toy.1.cosine.approximate.annoy.idx.npy"]
    assert distances == []
    assert_array_equal(np.load(path), [[0, 1], [1, 0]])


def test_peer_only_write_leaves_existing_embedding_untouched(tmp_path, rows):
    graph = compute.calculate_neighbors(rows, 2, name="toy", method="sklearn")
    nbrinfo.write_neighbors(tmp_path, graph, embedding_coords=rows)
    before = {path: path.read_bytes() for path in tmp_path.iterdir()}
    peers = compute.calculate_neighbors(
        rows, 2, name="toy", method="sklearn", include_self=False
    )
    with pytest.raises(ValueError, match="include_self=True"):
        nbrinfo.write_neighbors(tmp_path, peers, embedding_coords=rows)
    assert {path: path.read_bytes() for path in tmp_path.iterdir()} == before


def test_mismatched_distances_fail_before_creating_files(tmp_path, rows):
    graph = compute.calculate_neighbors(rows, 3, name="toy", method="sklearn")
    graph.dist = graph.require_distances()[:, :2]
    with pytest.raises(ValueError, match="same shape"):
        nbrinfo.write_neighbors(tmp_path, graph)
    assert not list(tmp_path.iterdir())


def test_dot_product_cache_keeps_rank_order(tmp_path):
    info = nbrinfo.NbrInfo("toy", 2, "dot", True, "pynndescentbf", True, None, None)
    idx = np.array([[1, 0], [1, 0]])
    dist = np.array([[0.5, 0.75], [0.0, 0.5]])
    nbrinfo.write_neighbors(tmp_path, nbrinfo.NearestNeighbors(idx, info, dist))
    graph = nbrinfo.read_neighbors(tmp_path, "toy", n_neighbors=2, metric="dot")
    assert graph is not None
    assert_array_equal(graph.idx, idx)
    assert_allclose(graph.require_distances(), dist)
