from collections.abc import Callable

import numpy as np
from numba import njit

from drnb._numba import prange
from drnb.distances import distance_function
from drnb.neighbors.nbrinfo import validate_neighbor_indices


def neighbor_distances(
    data: np.ndarray, idx: np.ndarray, distance: str = "euclidean"
) -> np.ndarray:
    """Compute the distances between the data points and the neighbors in `idx`."""
    validate_neighbor_indices(idx, len(data))
    dist_fun = distance_function(distance)
    return _neighbor_distances(data, idx, dist_fun)


@njit(parallel=True)
def _neighbor_distances(
    data: np.ndarray,
    idx: np.ndarray,
    dist_fun: Callable[[np.ndarray, np.ndarray], float],
) -> np.ndarray:
    """Compute the distances between the data points and the neighbors in `idx`."""
    n_items = data.shape[0]
    n_neighbors = idx.shape[1]
    distances = np.empty(idx.shape, dtype=np.float32)
    for i in prange(n_items):
        idxi = idx[i]
        di = data[i]
        for j in range(n_neighbors):
            distances[i, j] = dist_fun(di, data[idxi[j]])
    return distances
