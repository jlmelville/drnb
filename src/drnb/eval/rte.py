from dataclasses import dataclass
from typing import override

import numpy as np

from drnb.embed.context import EmbedContext
from drnb.eval._triplets import (
    EMBEDDING_METRIC,
    TripletDistances,
    TripletEval,
    triplet_distances,
    triplet_label,
)
from drnb.eval.base import EvalResult
from drnb.types import DEFAULT_TRIPLET_STATE, TripletRandomState


@dataclass
class RandomTripletEval(TripletEval):
    """Fraction of sampled comparisons preserved in the embedding.

    For each anchor, compare whether the first endpoint is closer than the
    second in both spaces. A tie makes that strict comparison false.

    Attributes:
        random_state: "auto" reuses saved triplets or draws with seed 42.
            An integer selects that seed. None draws fresh pairs on a cache miss.
        n_triplets_per_point: Number of triplets to sample per point.
        use_precomputed_triplets: Reuse the input sample and its distances.
            Embedding distances always use the supplied coordinates.
        metric: Input distance metric. Embedding distances are Euclidean.
    """

    @override
    def evaluate(
        self, X: np.ndarray, coords: np.ndarray, ctx: EmbedContext | None = None
    ) -> EvalResult:
        scores = self.evaluatev(X, coords, ctx)

        return EvalResult(
            eval_type="RTE",
            label=str(self),
            info={
                "metric": self.metric,
                "embedding_metric": EMBEDDING_METRIC,
                "ntpp": self.n_triplets_per_point,
            },
            value=np.mean(scores),
        )

    def evaluatev(
        self,
        X: np.ndarray | None,
        coords: np.ndarray,
        ctx: EmbedContext | None = None,
        *,
        normalize: bool = True,
    ) -> np.ndarray:
        """Return the fraction or count of matching comparisons for each anchor."""
        return self.distances(X, coords, ctx).accuracy(normalize)

    def __str__(self):
        return triplet_label("rte", self.n_triplets_per_point, self.metric)


# Based on:
# https://github.com/YingfanWang/PaCMAP/blob/c7c45dbd0fec7736764d0e28203eb0e0515f3427/evaluation/evaluation.py
def random_triplet_evalv(
    X: np.ndarray,
    X_new: np.ndarray,
    triplets: np.ndarray | None = None,
    random_state: TripletRandomState = DEFAULT_TRIPLET_STATE,
    n_triplets_per_point: int = 5,
    return_triplets: bool = False,
    X_dist: np.ndarray | None = None,
    normalize: bool = True,
    metric: str = "euclidean",
    Xnew_dist: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, int] | np.ndarray:
    """Return matching distance comparisons per anchor, normalized by default.

    Both spaces use the same ordered pairs and strict less-than comparison.
    Use metric for X and Euclidean distance for X_new. Supply triplets or their
    explicit seed with precomputed distances. Without triplets, "auto" uses
    seed 42 and None draws fresh pairs.
    With return_triplets, also return input distances and the sample width.
    """
    X_dist, Xnew_dist, triplets = triplet_distances(
        X,
        X_new,
        triplets=triplets,
        random_state=random_state,
        n_triplets_per_point=n_triplets_per_point,
        X_dist=X_dist,
        metric=metric,
        Xnew_dist=Xnew_dist,
    )
    n_triplets_per_point = triplets.shape[1]
    accv = TripletDistances(X_dist, Xnew_dist).accuracy(normalize)
    if return_triplets:
        return accv, X_dist, n_triplets_per_point
    return accv


def random_triplet_eval(
    X: np.ndarray,
    X_new: np.ndarray,
    triplets: np.ndarray | None = None,
    random_state: TripletRandomState = DEFAULT_TRIPLET_STATE,
    n_triplets_per_point: int = 5,
    return_triplets: bool = False,
    X_dist: np.ndarray | None = None,
    normalize: bool = True,
    metric: str = "euclidean",
    Xnew_dist: np.ndarray | None = None,
) -> tuple[float, np.ndarray, int] | float:
    """Average the per-anchor scores from random_triplet_evalv.

    Use metric for X and Euclidean distance for X_new. Supply triplets or their
    explicit seed with precomputed distances. Without triplets, "auto" uses
    seed 42 and None draws fresh pairs.
    With return_triplets, also return input distances and the sample width.
    """
    res = random_triplet_evalv(
        X,
        X_new,
        triplets=triplets,
        random_state=random_state,
        n_triplets_per_point=n_triplets_per_point,
        return_triplets=return_triplets,
        X_dist=X_dist,
        normalize=normalize,
        metric=metric,
        Xnew_dist=Xnew_dist,
    )
    if isinstance(res, tuple):
        scores, distances, count = res
        return np.mean(scores), distances, count
    return np.mean(res)
