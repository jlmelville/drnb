"""Binary spectral edges depend on neighbor identities, including coincident points."""

import numpy as np

from drnb.graph import umap_graph_binary
from drnb.neighbors.nbrinfo import NearestNeighbors


def test_binary_spectral_graph_uses_membership_and_excludes_self():
    # 0 and 1 coincide, 1 and 2 are mutual at distance 2, and only 3 lists 2.
    idx = np.array([[0, 1], [0, 2], [2, 1], [3, 2]])
    dist = np.array([[1e-7, 0], [0, 2], [0, 2], [0, 1]], dtype=np.float32)
    expected = np.array([[0, 1, 0, 0], [1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0]])
    for knn in ([idx, dist], idx, (idx, dist * 2), NearestNeighbors(idx, dist=dist)):
        graph = umap_graph_binary(knn, edge_weight=0.25)
        np.testing.assert_array_equal(graph.toarray(), 0.25 * expected)
        assert graph.nnz == 6
