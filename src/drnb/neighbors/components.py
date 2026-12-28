"""Find connected groups in neighbor lists and choose edges between them.

Observation IDs are zero-based row positions. For example, to reconnect groups
split by mutual filtering using only the original distances::

    groups = knn_components(knn, mask=mutual_mask(knn))
    links = component_links(groups.labels, neighbors=knn)
    forest = component_forest(links, groups.labels)

To bridge gaps in the original lists, supply wider lists or use
`component_links(groups.labels, data=x, metric="euclidean")`.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numba import njit
from numpy.typing import ArrayLike

from drnb.graph import NeighborInput, neighbor_arrays
from drnb.neighbors.nbrinfo import validate_neighbor_indices
from drnb.types import DistanceFunc


@dataclass
class Components:
    """Component IDs in order of first appearance and counts indexed by ID."""

    labels: np.ndarray
    sizes: np.ndarray

    @property
    def n_components(self) -> int:
        return len(self.sizes)


@dataclass
class ComponentForest(Components):
    """Components after joining the groups with the selected observation pairs."""

    edges: pd.DataFrame


@njit(cache=True)
def _root(parent, i):
    while parent[i] >= 0:
        if parent[parent[i]] >= 0:
            parent[i] = parent[parent[i]]
        i = parent[i]
    return i


@njit(cache=True)
def _join(parent, i, j):
    # Roots store the negative size of their tree. Attach the smaller tree.
    a, b = _root(parent, i), _root(parent, j)
    if a == b:
        return False
    if parent[a] > parent[b]:
        a, b = b, a
    parent[a] += parent[b]
    parent[b] = a
    return True


@njit(cache=True)
def _roots(parent):
    return np.array([_root(parent, i) for i in range(len(parent))])


@njit(cache=True)
def _knn_roots(idx, mask):
    parent = np.full(len(idx), -1, dtype=np.int64)
    for i in range(len(idx)):
        for k in range(idx.shape[1]):
            if mask is None or mask[i, k]:
                _join(parent, i, np.int64(idx[i, k]))
    return _roots(parent)


def _components(roots: np.ndarray) -> Components:
    labels, _ = pd.factorize(roots)
    return Components(labels, np.bincount(labels))


def knn_components(graph: NeighborInput, mask: np.ndarray | None = None) -> Components:
    """Label observations connected by paths of retained edges in either direction.

    Supply neighbor indices, a pair of index and distance arrays or a
    NearestNeighbors object. Only IDs matter, including for coincident points.
    A boolean mask selects individual entries before taking the undirected union.
    Isolated rows form singleton components. Labels start at zero.
    """
    idx, _ = neighbor_arrays(graph)
    validate_neighbor_indices(idx)
    if mask is not None:
        mask = np.asarray(mask)
        if mask.dtype != bool or mask.shape != idx.shape:
            raise ValueError(
                "mask must be a boolean array matching the neighbor indices"
            )
    return _components(_knn_roots(idx, mask))


def mutual_mask(graph: NeighborInput, min_neighbors: int = 0) -> np.ndarray:
    """Select reciprocal neighbors, restoring a minimum per row in rank order.

    The boolean result has the same shape and order as the index array. Self
    entries are always false. Each other ID may occur at most once per row.
    Restored edges can be one-way. A short row keeps all available neighbors.
    """
    idx, _ = neighbor_arrays(graph)
    validate_neighbor_indices(idx)
    if (
        isinstance(min_neighbors, bool)
        or not isinstance(min_neighbors, (int, np.integer))
        or min_neighbors < 0
    ):
        raise ValueError("min_neighbors must be a nonnegative integer")
    # Search a sorted copy for the reverse edge, retaining the original ranks.
    return _mutual_mask(idx, np.sort(idx, axis=1), min_neighbors)


@njit(cache=True)
def _mutual_mask(idx, sorted_idx, minimum):
    keep = np.zeros(idx.shape, dtype=np.bool_)
    for i in range(len(idx)):
        count = 0
        for k in range(idx.shape[1]):
            if k and sorted_idx[i, k] == sorted_idx[i, k - 1] != i:
                raise ValueError("Repeated nonself neighbor in a row")
            j = idx[i, k]
            if j == i:
                continue
            pos = np.searchsorted(sorted_idx[j], i)
            if pos < idx.shape[1] and sorted_idx[j, pos] == i:
                keep[i, k] = True
                count += 1
        for k in range(idx.shape[1]):
            if count >= minimum:
                break
            if idx[i, k] != i and not keep[i, k]:
                keep[i, k] = True
                count += 1
    return keep


def _groups(labels: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    # Preserve missing values in sequences of strings through factorization.
    if not isinstance(labels, np.ndarray):
        labels = pd.Series(labels).to_numpy()
    if labels.ndim != 1 or (
        labels.dtype.kind in "fc" and not np.isfinite(labels).all()
    ):
        raise ValueError("Expected one finite group label per observation")
    group, _ = pd.factorize(labels)
    if np.any(group < 0):
        raise ValueError("Missing group label")
    return labels, group


@njit(cache=True)
def _contact(i, j, d):
    if not np.isfinite(d) or d < 0:
        raise ValueError("Link distances must be finite and nonnegative")
    return d, min(i, j), max(i, j)


@njit(cache=True)
def _listed_links(group, idx, dist):
    # Store only represented pairs. Mutual filtering can leave almost as many
    # groups as observations, making a dense group-by-group table impractical.
    best = {}
    for i in range(len(idx)):
        rank = 0
        for k in range(idx.shape[1]):
            j = np.int64(idx[i, k])
            if i == j:
                continue
            rank += 1
            a, b = group[i], group[j]
            if a == b:
                continue
            pair = min(a, b), max(a, b)
            candidate = _contact(i, j, dist[i, k]), rank, i, j
            if pair not in best or candidate < best[pair]:
                best[pair] = candidate

    source = np.empty(len(best), dtype=np.int64)
    target = np.empty_like(source)
    ranks = np.empty_like(source)
    distances = np.empty(len(best))
    for k, (contact, rank, i, j) in enumerate(best.values()):
        source[k], target[k], ranks[k], distances[k] = i, j, rank, contact[0]
    return source, target, distances, ranks


@njit
def _exhaustive_links(data, ids, starts, distance: DistanceFunc):
    # Group the row IDs once so no within-group distances are computed.
    n = len(starts) - 1
    size = n * (n - 1) // 2
    source = np.empty(size, dtype=np.int64)
    target = np.empty_like(source)
    distances = np.empty(size)
    k = 0
    for a in range(n):
        for b in range(a + 1, n):
            best = (np.inf, -1, -1)
            for i in ids[starts[a] : starts[a + 1]]:
                for j in ids[starts[b] : starts[b + 1]]:
                    candidate = _contact(i, j, distance(data[i], data[j]))
                    if candidate < best:
                        best = candidate
            distances[k], source[k], target[k] = best
            k += 1
    return source, target, distances


def _data_links(group: np.ndarray, data: np.ndarray | pd.DataFrame, metric: str | None):
    from pynndescent import distances

    x = np.asarray(data)
    if x.ndim != 2 or len(x) != len(group) or x.dtype.kind not in "buif":
        raise ValueError("Expected a numeric data matrix with one row per label")
    name = "euclidean" if metric is None else metric
    distance = distances.named_distances.get(name)
    if distance is None:
        raise ValueError(f"Unknown PyNNDescent metric '{name}'")
    # These kernels require feature weights or a cost matrix.
    if distance in (
        distances.standardised_euclidean,
        distances.weighted_minkowski,
        distances.mahalanobis,
        distances.kantorovich,
        distances.sinkhorn,
    ):
        raise ValueError(f"Metric '{name}' requires additional parameters")
    if name.startswith("bit_"):
        if x.dtype != np.uint8:
            raise ValueError("Bit distances require packed uint8 data")
    else:
        x = np.ascontiguousarray(x, dtype=np.result_type(x.dtype, np.float32))
    # PyNNDescent uses fastmath for many kernels. Check finiteness outside
    # compiled code too, including overflow from otherwise finite features.
    if name != "nan_euclidean" and not np.isfinite(x).all():
        raise ValueError("Expected finite feature values")
    starts = np.r_[0, np.cumsum(np.bincount(group))]
    i, j, d = _exhaustive_links(x, np.argsort(group), starts, distance)
    if not np.isfinite(d).all():
        raise ValueError("Link distances must be finite and nonnegative")
    return i, j, d


def _link_order(i: np.ndarray, j: np.ndarray, d: np.ndarray) -> np.ndarray:
    return np.lexsort((np.maximum(i, j), np.minimum(i, j), d))


def component_links(
    labels: ArrayLike,
    neighbors: NeighborInput | None = None,
    *,
    data: np.ndarray | pd.DataFrame | None = None,
    metric: str | None = None,
) -> pd.DataFrame:
    """Find the closest available contact per unordered pair of groups.

    Supply one label per observation and exactly one source of distances.
    With neighbors, consider entries in either direction, omitting pairs with
    no listed contact. With dense data, compare all cross-group observations
    using a named symmetric PyNNDescent metric requiring no extra parameters
    (default Euclidean). Distances must be finite and nonnegative. Exhaustive
    search can take quadratic work and returns one row per pair of groups.

    Rows are ordered by distance, then by the smaller and larger observation
    IDs. Tied listings of the same pair prefer the better rank, then the lower
    source ID. The columns are from, to, distance, rank (one-based excluding
    self, missing for exhaustive search), group_from, group_to and method.
    """
    labels, group = _groups(labels)
    if neighbors is not None and data is None:
        if metric is not None:
            raise ValueError("metric applies only to data")
        idx, dist = neighbor_arrays(neighbors)
        validate_neighbor_indices(idx, len(labels))
        if dist is None or dist.shape != idx.shape or dist.dtype.kind not in "iuf":
            raise ValueError("Expected numeric distances matching the neighbor indices")
        dist = dist.astype(np.result_type(dist.dtype, np.float32), copy=False)
        i, j, d, rank = _listed_links(group, idx, dist)
        method = "listed"
    elif data is not None and neighbors is None:
        i, j, d = _data_links(group, data, metric)
        rank = None
        method = "exhaustive"
    else:
        raise ValueError("Supply exactly one of neighbors and data")

    order = _link_order(i, j, d)
    i, j = i[order], j[order]
    return pd.DataFrame(
        {
            "from": i,
            "to": j,
            "distance": d[order],
            "rank": pd.Series(
                pd.NA if rank is None else rank[order],
                index=range(len(i)),
                dtype="Int64",
            ),
            "group_from": labels[i],
            "group_to": labels[j],
            "method": method,
        }
    )


@njit(cache=True)
def _kruskal(n_groups, source, target):
    parent = np.full(n_groups, -1, dtype=np.int64)
    keep = np.zeros(len(source), dtype=np.bool_)
    for k in range(len(source)):
        keep[k] = _join(parent, source[k], target[k])
    return _roots(parent), keep


def component_forest(links: pd.DataFrame, labels: ArrayLike) -> ComponentForest:
    """Choose a minimum spanning forest of the supplied component links.

    Pass the table from component_links (or a subset) and the original labels.
    Kruskal's algorithm joins as many groups as the candidates allow. The
    result contains the selected edges and the new labels and sizes for all
    observations, including groups with no candidate edges. Inputs stay intact.
    """
    labels, group = _groups(labels)
    required = {"from", "to", "distance", "group_from", "group_to"}
    if not isinstance(links, pd.DataFrame) or not required.issubset(links.columns):
        raise ValueError("Expected a table from component_links")
    for col in ("from", "to"):
        ids = links[col].to_numpy()
        if (
            ids.dtype.kind not in "iu"
            or np.any(ids < 0)
            or np.any(ids >= len(labels))
            or not np.array_equal(labels[ids], links[f"group_{col}"])
        ):
            raise ValueError("Link endpoints must match the supplied labels")
    d = links["distance"].to_numpy()
    if d.dtype.kind not in "iuf" or not np.isfinite(d).all() or np.any(d < 0):
        raise ValueError("Link distances must be finite and nonnegative")
    i, j = links["from"].to_numpy(), links["to"].to_numpy()
    order = _link_order(i, j, d)
    roots, keep = _kruskal(group.max(initial=-1) + 1, group[i[order]], group[j[order]])
    result = _components(roots[group])
    edges = links.iloc[order[keep]].reset_index(drop=True)
    return ComponentForest(result.labels, result.sizes, edges)
