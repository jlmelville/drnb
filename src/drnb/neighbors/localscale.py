"""Select neighbors by distance relative to the local scale at both endpoints."""

import numpy as np
from numba import njit

from drnb._numba import prange
from drnb.neighbors.nbrinfo import validate_neighbor_indices


@njit(parallel=True, cache=True)
def _compute_sigma(distances: np.ndarray, scale_from: int, scale_to: int) -> np.ndarray:
    """Average the selected distances, flooring empty or coincident neighborhoods."""
    sigma = np.empty(distances.shape[0], dtype=distances.dtype)
    for i in prange(distances.shape[0]):
        window = distances[i, scale_from : scale_to + 1]
        total = 0.0
        for distance in window:
            total += distance
        sigma[i] = max(total / window.size, 1e-10) if window.size else 1e-10
    return sigma


@njit(parallel=True, cache=True)
def _compute_locally_scaled_distances(
    indices: np.ndarray, distances: np.ndarray, sigma: np.ndarray
) -> np.ndarray:
    """Scale each squared distance by the product of the two local scales."""
    scaled = np.empty_like(distances)
    for i in prange(distances.shape[0]):
        for k in range(distances.shape[1]):
            j = indices[i, k]
            d = distances[i, k]
            scaled[i, k] = d * d / (sigma[i] * sigma[j])
    return scaled


def locally_scaled_neighbors(
    indices: np.ndarray,
    distances: np.ndarray,
    l: int,  # noqa: E741
    m: int | None = None,
    scale_from: int = 4,
    scale_to: int = 6,
) -> tuple[np.ndarray, np.ndarray]:
    """Select l of the first m neighbors by locally scaled distance.

    Supply matching arrays of neighbor IDs and distances in increasing distance
    order. By default all columns are candidates. Each row's local scale is the
    mean distance in columns scale_from through scale_to, inclusive, using the
    full input even when m limits the candidates. The default uses columns 4–6
    (zero-based). If you remove a leading self column, use 3–5 to keep the
    same neighbors in the average.

    Following the self-tuning scale of Zelnik-Manor and Perona (2004), rank
    candidates by d(i, j)² / (sigma[i] * sigma[j]). Return the selected IDs
    and their original distances in increasing order of original distance.
    """
    if indices.shape != distances.shape:
        raise ValueError("Neighbor indices and distances must have the same shape")
    k = distances.shape[1]
    if m is None:
        m = k
    if not 0 <= l <= m <= k:
        raise ValueError(f"Expected 0 <= l <= m <= k, found {l=}, {m=}, {k=}")

    candidates = indices[:, :m]
    validate_neighbor_indices(candidates)
    # Both the local means and the scaled distances can be fractional.
    work = distances.astype(np.result_type(distances.dtype, np.float32), copy=False)
    sigma = _compute_sigma(work, scale_from, scale_to)
    scaled = _compute_locally_scaled_distances(candidates, work[:, :m], sigma)
    selected = np.argsort(scaled, axis=1)[:, :l]
    del scaled

    # Reorder the columns once so each ID stays paired with its distance.
    order = np.argsort(np.take_along_axis(distances, selected, axis=1), axis=1)
    columns = np.take_along_axis(selected, order, axis=1)
    return (
        np.take_along_axis(indices, columns, axis=1),
        np.take_along_axis(distances, columns, axis=1),
    )
