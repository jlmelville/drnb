"""Graph filtering, candidate contacts and minimum-distance reconnection."""

from itertools import combinations

import numpy as np
import pandas as pd
import pytest
from scipy.spatial.distance import cdist

from drnb.neighbors.components import (
    component_forest,
    component_links,
    knn_components,
    mutual_mask,
)
from drnb.neighbors.nbrinfo import NearestNeighbors


def test_restore_by_rank_only_when_mutual_neighbors_are_insufficient():
    # 0 lists 2 first but already has a reciprocal edge to 1 in its last slot.
    idx = np.array([[2, 0, 1], [0, 1, 1], [2, 1, 3], [3, 3, 3]], dtype=np.int32)
    strict = mutual_mask(idx)
    assert strict.dtype == bool
    np.testing.assert_array_equal(strict, [[0, 0, 1], [1, 0, 0], [0, 0, 0], [0, 0, 0]])
    filled = mutual_mask(idx, min_neighbors=1)
    np.testing.assert_array_equal(filled, [[0, 0, 1], [1, 0, 0], [0, 1, 0], [0, 0, 0]])
    np.testing.assert_array_equal(mutual_mask(idx, 5).sum(axis=1), [2, 1, 2, 0])
    np.testing.assert_array_equal(knn_components(idx, strict).sizes, [2, 1, 1])
    np.testing.assert_array_equal(knn_components(idx, filled).labels, [0, 0, 0, 1])


def test_recover_only_the_original_components_without_modifying_lists():
    # Two coincident observations are connected. The last row has no peers.
    idx = np.array([[1, 0, 2], [0, 1, 1], [3, 1, 2], [2, 3, 3], [4, 4, 4]])
    dist = np.array([[0, 0, 4], [0, 0, 0], [1, 3, 0], [1, 0, 0], [0, 0, 0]])
    idx.flags.writeable = dist.flags.writeable = False
    graph = NearestNeighbors(idx, dist=dist)
    groups = knn_components(graph, mutual_mask(graph))
    np.testing.assert_array_equal(groups.sizes, [2, 2, 1])
    links = component_links(groups.labels, neighbors=graph)
    assert links.to_dict("records") == [
        {
            "from": 2,
            "to": 1,
            "distance": 3,
            "rank": 2,
            "group_from": 1,
            "group_to": 0,
            "method": "listed",
        }
    ]
    forest = component_forest(links, groups.labels)
    pd.testing.assert_frame_equal(forest.edges, links)
    assert forest.n_components == 2
    np.testing.assert_array_equal(forest.labels, knn_components(graph).labels)
    np.testing.assert_array_equal(forest.sizes, [4, 1])


def test_wider_lists_can_bridge_gaps_in_an_unfiltered_graph():
    idx = np.array([[0, 1, 2], [1, 0, 2], [2, 3, 1], [3, 2, 1]])
    dist = np.array([[0, 1, 4], [0, 1, 3], [0, 1, 3], [0, 1, 4]], dtype=np.float16)
    wide = NearestNeighbors(idx, dist=dist)
    narrow = wide.peers(1)
    labels = knn_components(narrow).labels
    assert component_links(labels, neighbors=narrow).empty
    forest = component_forest(component_links(labels, neighbors=wide), labels)
    # Same rank and distance in both directions. Prefer the lower source ID.
    np.testing.assert_array_equal(forest.edges[["from", "to", "rank"]], [[1, 2, 2]])
    assert forest.n_components == 1


def test_listed_zero_distance_ties_use_ids_then_nonself_rank():
    labels = ["b", "b", "a", "a"]
    idx = np.array([[3, 0, 2], [3, 1, 1], [2, 0, 2], [0, 1, 3]])
    dist = np.zeros_like(idx, dtype=float)
    dist[idx == np.arange(4)[:, None]] = np.nan
    links = component_links(labels, (idx, dist))
    # 0-2 beats 0-3 on IDs. The reverse listing of 0-2 has a better rank.
    assert links.to_dict("records") == [
        {
            "from": 2,
            "to": 0,
            "distance": 0,
            "rank": 1,
            "group_from": "a",
            "group_to": "b",
            "method": "listed",
        }
    ]
    assert component_forest(links, labels).n_components == 1


def test_forest_skips_cycles_preserves_isolates_and_breaks_ties_by_observation():
    labels = np.array([8, -1, 5, 20, 9, 8])
    idx = np.array([[2, 1], [2, 1], [3, 2], [3, 3], [4, 4], [5, 5]])
    dist = np.array([[1, 1], [1, 0], [4, 0], [0, 0], [0, 0], [0, 0]])
    links = component_links(labels, (idx, dist)).iloc[::-1]
    before = links.copy()
    forest = component_forest(links, labels)
    np.testing.assert_array_equal(
        forest.edges[["from", "to"]], [[0, 1], [0, 2], [2, 3]]
    )
    np.testing.assert_array_equal(forest.labels, [0, 0, 0, 0, 1, 0])
    np.testing.assert_array_equal(forest.sizes, [5, 1])
    assert component_forest(links[links["distance"] < 4], labels).n_components == 3
    pd.testing.assert_frame_equal(links, before)


def test_zero_width_keeps_singletons_and_empty_link_schema():
    idx = np.empty((4, 0), dtype=int)
    groups = knn_components(idx, mutual_mask(idx))
    assert groups.n_components == 4
    links = component_links(groups.labels, (idx, np.empty(idx.shape)))
    assert links.empty
    forest = component_forest(links, groups.labels)
    np.testing.assert_array_equal(forest.labels, np.arange(4))
    pd.testing.assert_frame_equal(forest.edges, links)


@pytest.mark.parametrize(
    ("metric", "reference"),
    [
        (None, "euclidean"),
        ("sqeuclidean", "sqeuclidean"),
        ("l1", "cityblock"),
        ("cosine", "cosine"),
    ],
)
def test_exhaustive_contacts_match_all_cross_group_distances(metric, reference):
    x = np.array([[1, 1], [4, 1], [9, 8], [3, 3], [3, 3]], dtype=np.float32)
    labels = np.array([0, 7, 11, 7, 11])
    links = component_links(labels, data=x, metric=metric)
    assert links["rank"].isna().all()
    assert links["method"].tolist() == ["exhaustive"] * 3

    distances = cdist(x, x, metric=reference)
    expected = []
    for a, b in combinations(np.unique(labels), 2):
        expected.append(
            min(
                (distances[i, j], min(i, j), max(i, j))
                for i in np.flatnonzero(labels == a)
                for j in np.flatnonzero(labels == b)
            )
        )
    np.testing.assert_allclose(
        links[["distance", "from", "to"]], sorted(expected), atol=1e-7, rtol=1e-6
    )
    np.testing.assert_array_equal(links["group_from"], labels[links["from"]])
    np.testing.assert_array_equal(links["group_to"], labels[links["to"]])


def test_exhaustive_ties_and_single_group():
    x = np.array([[1], [0], [3], [2]], dtype=np.uint8)
    labels = [8, 4, 4, 8]
    links = component_links(labels, data=x)
    np.testing.assert_array_equal(links[["from", "to", "distance"]], [[0, 1, 1]])
    assert component_links(np.ones(4), data=x).empty


def test_forest_minimizes_length_across_groups_of_different_sizes():
    # Along the line, groups occur in the order B, A, D, C. Connecting
    # consecutive groups yields distances 2, 1 and 4 respectively.
    labels = ["A", "B", "C", "A", "D", "B"]
    x = np.array([[5], [2], [10], [4], [6], [0]])
    links = component_links(labels, data=x)
    forest = component_forest(links.iloc[::-1], labels)
    np.testing.assert_array_equal(
        forest.edges[["from", "to", "distance"]], [[0, 4, 1], [1, 3, 2], [2, 4, 4]]
    )
    np.testing.assert_array_equal(forest.sizes, [6])


def test_validate_ids_and_mask_before_indexing():
    idx = np.array([[1], [0]])
    for bad in (-1, 2):
        with pytest.raises(ValueError, match="indices"):
            knn_components(np.array([[bad], [0]]))
    for mask in (idx, np.ones((2, 2), dtype=bool)):
        with pytest.raises(ValueError, match="mask"):
            knn_components(idx, mask)
    with pytest.raises(ValueError, match="Repeated"):
        mutual_mask(np.array([[1, 1], [0, 1]]))
    with pytest.raises(ValueError, match="min_neighbors"):
        mutual_mask(idx, -1)


def test_link_sources_and_partition_must_match():
    idx = np.array([[1], [0]])
    labels = [0, 1]
    graph = (idx, np.ones_like(idx, dtype=float))
    with pytest.raises(ValueError, match="exactly one"):
        component_links(labels)
    with pytest.raises(ValueError, match="exactly one"):
        component_links(labels, graph, data=idx)
    with pytest.raises(ValueError, match="only"):
        component_links(labels, graph, metric="cosine")
    with pytest.raises(ValueError, match="distances"):
        component_links(labels, idx)
    for missing in ([0, np.nan], ["a", np.nan]):
        with pytest.raises(ValueError, match="label"):
            component_links(missing, graph)
    with pytest.raises(ValueError, match="row"):
        component_links([0], graph)
    with pytest.raises(ValueError, match="row"):
        component_links([0], data=idx)
    with pytest.raises(ValueError, match="metric"):
        component_links(labels, data=idx, metric="unavailable")
    with pytest.raises(ValueError, match="parameters"):
        component_links(labels, data=idx, metric="seuclidean")


def test_invalid_distances_and_inconsistent_endpoints():
    labels = [0, 1]
    graph = (np.array([[1], [0]]), np.ones((2, 1)))
    links = component_links(labels, graph)
    with pytest.raises(ValueError, match="labels"):
        component_forest(links, [1, 1])
    with pytest.raises(ValueError, match="labels"):
        component_forest(links.assign(to=-1), labels)
    graph[1][0, 0] = np.inf
    with pytest.raises(ValueError, match="finite"):
        component_links(labels, graph)
    for value in (np.inf, 1e200):  # Even finite features can overflow when squared.
        with pytest.raises(ValueError, match="finite"):
            component_links(labels, data=np.array([[0.0], [value]]))
    with pytest.raises(ValueError, match="finite"):
        component_forest(links.assign(distance=-1), labels)
