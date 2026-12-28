"""Sparse neighbor graphs for embedding and evaluation."""

from typing import Literal

import numpy as np
import scipy.sparse

from drnb.neighbors.nbrinfo import NearestNeighbors, validate_neighbor_indices

type Symmetrize = Literal["or", "and", "mean"] | None
type NeighborInput = np.ndarray | list[np.ndarray] | tuple | NearestNeighbors


def neighbor_arrays(nbrs: NeighborInput) -> tuple[np.ndarray, np.ndarray | None]:
    """Unpack neighbor IDs and optional distances without changing row or rank order."""
    if isinstance(nbrs, np.ndarray):
        return nbrs, None
    if isinstance(nbrs, NearestNeighbors):
        return nbrs.idx, nbrs.dist
    return nbrs[0], nbrs[1] if len(nbrs) > 1 else None


def _entries(idx: np.ndarray, dist: np.ndarray | None) -> scipy.sparse.coo_matrix:
    validate_neighbor_indices(idx)
    if dist is not None and dist.shape != idx.shape:
        raise ValueError("Neighbor indices and distances must have the same shape")

    # Keep the input order and make graph edits independent of the neighbor lists.
    n_items, width = idx.shape
    rows = np.repeat(np.arange(n_items, dtype=np.int32), width)
    cols = idx.astype(np.int32, order="C").ravel()
    vals = (
        np.ones(idx.size, dtype=np.float32)
        if dist is None
        else dist.astype(np.float32, order="C").ravel()
    )
    return scipy.sparse.coo_matrix((vals, (rows, cols)), shape=(n_items, n_items))


def nn_to_sparse(
    nbrs: NeighborInput, symmetrize: Symmetrize = None
) -> scipy.sparse.coo_matrix:
    """Return neighbor entries in COO format.

    With no symmetrization, retain the order, repetitions and explicit zeros
    of the supplied lists. See `neighbor_graph` for the symmetrization rules.
    """
    idx, dist = neighbor_arrays(nbrs)
    if symmetrize is None:
        return _entries(idx, dist)
    return neighbor_graph(idx, dist, symmetrize).tocoo()


def _directed_graph(
    idx: np.ndarray, dist: np.ndarray | None, exclude_self: bool
) -> scipy.sparse.csr_matrix:
    """Collapse repeated targets within each row before combining directions."""
    entries = _entries(idx, dist)
    if exclude_self:
        keep = entries.row != entries.col
        if not keep.all():
            entries = scipy.sparse.coo_matrix(
                (entries.data[keep], (entries.row[keep], entries.col[keep])),
                shape=entries.shape,
            )

    graph = entries.tocsr()
    if dist is None:
        graph.data.fill(1)
    elif graph.nnz != entries.nnz:
        # COO to CSR sums duplicates. Recover one value per directed edge in
        # the same row-major order as the canonical CSR.
        keys = entries.row.astype(np.int64) * len(idx) + entries.col
        _, first, inverse = np.unique(keys, return_index=True, return_inverse=True)
        values = entries.data[first]
        if not np.array_equal(values[inverse], entries.data):
            raise ValueError("Repeated neighbor has conflicting distances")
        graph.data[:] = values
    return graph


def neighbor_graph(
    idx: np.ndarray,
    dist: np.ndarray | None = None,
    symmetrize: Symmetrize = None,
    *,
    exclude_self: bool = False,
) -> scipy.sparse.csr_matrix:
    """Build a CSR graph with one entry per neighbor, including zero distances.

    Keep directed edges by default. "or" takes the union and larger distance,
    "and" takes mutual edges and the smaller distance. "mean" averages the
    observed distances, keeping a one-sided distance unchanged. Without
    distances, "mean" gives mutual edges weight 1 and one-sided edges 0.5.
    Repeated IDs within a row must agree on distance. Optimizers using only
    the row pointers and indices see the same edges for "mean" as for "or".
    """
    graph = _directed_graph(idx, dist, exclude_self)
    if symmetrize is None:
        return graph
    if symmetrize not in ("or", "and", "mean"):
        raise ValueError(f"Unknown symmetrization '{symmetrize}'")

    # Sparse max/min only distinguish absence from an edge when weights
    # are positive. This covers binary graphs and most distance graphs.
    if dist is None or np.all(graph.data > 0):
        if symmetrize == "or":
            return graph.maximum(graph.T)
        if symmetrize == "and":
            return graph.minimum(graph.T)
        if dist is None:
            return (graph + graph.T) * 0.5

    # Count directions separately from values, including explicit zeros.
    membership = graph.copy()
    membership.data.fill(1)
    result = membership + membership.T
    if symmetrize == "and":
        result.data[result.data < 2] = 0
        result.eliminate_zeros()
    if not result.nnz:
        return result

    edges = result.tocoo(copy=False)
    forward = np.asarray(graph[edges.row, edges.col]).ravel()
    reverse = np.asarray(graph[edges.col, edges.row]).ravel()
    if symmetrize == "mean":
        result.data = forward / result.data + reverse / result.data
    elif symmetrize == "and":
        result.data = np.minimum(forward, reverse)
    else:
        result.data = np.where(
            result.data == 1, forward + reverse, np.maximum(forward, reverse)
        )
    return result


def undirected_neighbors(knn: NeighborInput) -> scipy.sparse.csr_matrix:
    """Take the union of neighbor lists, retaining any supplied self edges."""
    idx, _ = neighbor_arrays(knn)
    return neighbor_graph(idx, symmetrize="or")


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
