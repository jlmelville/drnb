from dataclasses import dataclass
from typing import override

import numba
import numpy as np
from numba import prange
from umap.utils import tau_rand_int

from drnb.distances import DistanceFunc, distance_function
from drnb.embed.context import EmbedContext
from drnb.eval.base import EmbeddingEval, EvalResult
from drnb.rng import setup_rngn

from .stress import validate_stress_inputs

_DEFAULT_SEED = 42


def approx_stress(
    X: np.ndarray,
    coords: np.ndarray,
    metric: str = "euclidean",
    n_samples: int = 3,
    random_state: int | None = _DEFAULT_SEED,
) -> float:
    """Return the square root of the mean per-row sum of squared distance errors.

    Each row draws `n_samples` endpoints with replacement. Self draws contribute
    zero. Increasing the budget usually increases the score even on unchanged
    coordinates. Compare layouts on the same rows with the same budget and seed.
    This score and `exact-stress` have different scales.

    The default seed pairs the draws across layouts in the same row order.
    Use a separate seed from the optimizer, or pass `None` for fresh draws.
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
    """Evaluate fixed-budget sampled stress with `approx_stress`.

    Compare scores only at the same budget. Use `exact-stress` for all pairs.

    Attributes:
        random_state: Seed for repeatable comparisons. Pass None for fresh draws.
        metric: Input distance metric. Embedding distances are Euclidean.
        n_samples: Number of draws per row, including repeats and self draws.
    """

    random_state: int | None = _DEFAULT_SEED
    metric: str = "euclidean"
    n_samples: int = 3

    @override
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
