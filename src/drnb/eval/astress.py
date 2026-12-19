from dataclasses import dataclass

import numba
import numpy as np
from umap.utils import tau_rand_int

from drnb._numba import prange
from drnb.distances import DistanceFunc, distance_function
from drnb.embed.context import EmbedContext
from drnb.eval.base import EvalResult
from drnb.rng import setup_rngn

from .base import EmbeddingEval
from .stress import validate_stress_inputs


def approx_stress(
    X: np.ndarray,
    coords: np.ndarray,
    metric: str = "euclidean",
    n_samples: int = 3,
    random_state: int | None = 42,
) -> float:
    """Return the square root of the mean per-row sum of squared distance errors.

    Each row draws n_samples endpoints with replacement. Self draws contribute
    zero. The sum is over draws, so compare scores at the same sample budget.
    """
    validate_stress_inputs(X, coords)
    if n_samples < 1:
        raise ValueError("At least one sample per row is required")
    xdfun = distance_function(metric)
    ydfun = distance_function("euclidean")
    rng_state = setup_rngn(X.shape[0], random_state)

    return _approx_stress(X, coords, xdfun, ydfun, n_samples, rng_state)


@numba.njit(fastmath=True, parallel=True)
def _approx_stress(
    X: np.ndarray,
    Y: np.ndarray,
    xdfun: DistanceFunc,
    ydfun: DistanceFunc,
    n_samples: int,
    rng_state: np.ndarray,
) -> float:
    nobs, _ = X.shape
    stressv = np.zeros(nobs)
    for i in prange(nobs):
        for _ in range(n_samples):
            j = tau_rand_int(rng_state[i]) % nobs
            if i == j:
                continue
            rij = xdfun(X[i], X[j])
            dij = ydfun(Y[i], Y[j])
            stressv[i] += (rij - dij) ** 2
    return np.sqrt(np.mean(stressv))


@dataclass
class ApproxStressEval(EmbeddingEval):
    """Evaluate sampled stress at a fixed budget (see approx_stress).

    Attributes:
    random_state: int - random seed
    metric: str - distance metric to use (default: "euclidean")
    n_samples: int - number of samples per item in the embedding (default: 3)
    """

    random_state: int | None = None
    metric: str = "euclidean"
    n_samples: int = 3

    def evaluate(
        self, X: np.ndarray, coords: np.ndarray, ctx: EmbedContext | None = None
    ) -> EvalResult:
        result = approx_stress(
            X, coords, self.metric, self.n_samples, self.random_state
        )

        return EvalResult(
            eval_type="ApproxStress",
            label=str(self),
            info={"metric": self.metric, "n_samples": self.n_samples},
            value=result,
        )

    def __str__(self):
        return f"astress-{self.metric}-{self.n_samples}"
