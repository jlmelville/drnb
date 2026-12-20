import numba
import numpy as np


@numba.njit(fastmath=True, cache=True)
def rdist(x: np.ndarray, y: np.ndarray) -> float:
    """Compute the squared Euclidean distance between two vectors."""
    # Keep float32 accumulation for embeddings and allow wider input rows.
    result = np.float32(0.0)
    dim = x.shape[0]
    for i in range(dim):
        diff = x[i] - y[i]
        result += diff * diff

    return float(result)


@numba.njit(fastmath=True, cache=True)
def euclidean(x: np.ndarray, y: np.ndarray) -> float:
    """Compute the Euclidean distance between two vectors."""
    return np.sqrt(rdist(x, y))


@numba.njit()
def clip(val: float) -> float:
    """Clip a value to the range [-4, 4]."""
    if val > 4.0:
        return 4.0
    if val < -4.0:
        return -4.0
    return val
