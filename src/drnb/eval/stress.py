from dataclasses import dataclass
from typing import override

import numba
import numpy as np
from numba import prange

from drnb.distances import DistanceFunc, distance_function
from drnb.embed.context import EmbedContext
from drnb.eval.base import EmbeddingEval, EvalResult


def validate_stress_inputs(X: np.ndarray, coords: np.ndarray) -> None:
    """Both compiled stress loops index the embedding by input row."""
    if X.ndim != 2 or coords.ndim != 2 or len(X) != len(coords):
        raise ValueError("Expected matrices with the same number of rows")


def stress(
    X: np.ndarray,
    coords: np.ndarray,
    metric: str = "euclidean",
) -> float:
    """Return the square root of the sum of squared distance errors divided by N.

    Each unordered pair contributes once. N is the number of observations.
    """
    validate_stress_inputs(X, coords)
    xdfun = distance_function(metric)
    ydfun = distance_function("euclidean")

    return _stress(X, coords, xdfun, ydfun)


@numba.njit(fastmath=True, parallel=True)
def _stress(
    X: np.ndarray,
    Y: np.ndarray,
    xdfun: DistanceFunc,
    ydfun: DistanceFunc,
) -> float:
    nobs, _ = X.shape
    stressv = np.zeros(nobs)
    for i in prange(nobs):
        for j in range(i + 1, nobs):
            rij = xdfun(X[i], X[j])
            dij = ydfun(Y[i], Y[j])
            stressv[i] += (rij - dij) ** 2
    return np.sqrt(np.mean(stressv))


@dataclass
class StressEval(EmbeddingEval):
    """Evaluate stress over every unordered pair (see stress).

    Attributes:
        metric: Distance metric to use for calculating the stress.
    """

    metric: str = "euclidean"

    @override
    def evaluate(
        self, X: np.ndarray, coords: np.ndarray, ctx: EmbedContext | None = None
    ) -> EvalResult:
        result = stress(X, coords, self.metric)

        return EvalResult(
            eval_type="Stress",
            label=str(self),
            info={"metric": self.metric},
            value=result,
        )

    def __str__(self):
        return f"stress-{self.metric}"
