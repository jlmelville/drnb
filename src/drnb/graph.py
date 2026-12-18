import numpy as np
import scipy.sparse

from drnb.neighbors.hubness import nn_to_sparse
from drnb.neighbors.nbrinfo import NearestNeighbors


def undirected_neighbors(
    knn: np.ndarray | list[np.ndarray] | tuple | NearestNeighbors,
) -> scipy.sparse.csr_matrix:
    """Take the union of neighbor lists, retaining any supplied self edges."""
    if isinstance(knn, NearestNeighbors):
        idx = knn.idx
    elif isinstance(knn, (list, tuple)):
        idx = knn[0]
    else:
        idx = knn

    # Neighbor distances are not fuzzy memberships. In particular, two
    # distinct points at distance zero still share an edge.
    graph = nn_to_sparse(idx, symmetrize="or").tocsr()
    graph.data.fill(1.0)  # Repeated neighbors count once.
    return graph


def umap_graph_binary(knn, edge_weight: float = 1.0) -> scipy.sparse.csr_matrix:
    """Give every undirected edge between distinct points the same weight."""
    graph = undirected_neighbors(knn)
    graph.data.fill(edge_weight)
    graph.setdiag(0)
    graph.eliminate_zeros()
    return graph


def umap_symmetrize(
    graph: scipy.sparse.coo_matrix, set_op_mix_ratio: float = 1.0
) -> scipy.sparse.coo_matrix:
    """Symmetrize a weighted adjacency matrix in the UMAP style."""
    transpose = graph.transpose()

    prod_matrix = graph.multiply(transpose)

    graph = (
        set_op_mix_ratio * (graph + transpose - prod_matrix)
        + (1.0 - set_op_mix_ratio) * prod_matrix
    )

    graph.eliminate_zeros()
    return graph
