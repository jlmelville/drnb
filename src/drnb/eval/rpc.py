from dataclasses import dataclass
from typing import Literal, override

import numpy as np
import scipy.stats

from drnb.embed.context import EmbedContext
from drnb.eval._triplets import (
    EMBEDDING_METRIC,
    TripletEval,
    triplet_distances,
    triplet_label,
)
from drnb.eval.base import EvalResult
from drnb.types import DEFAULT_TRIPLET_STATE, TripletRandomState

type CorrelationMethod = Literal["pearson", "spearman"]


def _correlation_function(method: str):
    if method == "pearson":
        return scipy.stats.pearsonr
    if method == "spearman":
        return scipy.stats.spearmanr
    raise ValueError(f"Expected RPC method 'pearson' or 'spearman', got {method!r}")


def random_pair_correl_eval(
    X: np.ndarray,
    X_new: np.ndarray,
    triplets: np.ndarray | None = None,
    random_state: TripletRandomState = DEFAULT_TRIPLET_STATE,
    n_triplets_per_point: int = 5,
    return_triplets: bool = False,
    X_dist: np.ndarray | None = None,
    metric: str = "euclidean",
    Xnew_dist: np.ndarray | None = None,
    method: CorrelationMethod = "pearson",
) -> float | tuple[float, np.ndarray, np.ndarray]:
    """Correlate sampled distances in the input and embedding.

    Use Pearson correlation by default. With method="spearman", rank all sampled
    distances together in each space, assigning average ranks to ties.
    If return_triplets is True, also return the triplets and original input
    distances. Use metric for X and Euclidean distance for X_new. Supply triplets
    or their explicit seed with precomputed distances. Without triplets, "auto"
    uses seed 42 and None draws fresh pairs.
    """
    correlate = _correlation_function(method)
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

    correl = float(correlate(X_dist.ravel(), Xnew_dist.ravel()).statistic)
    if return_triplets:
        return correl, triplets, X_dist
    return correl


def random_pairv(
    X: np.ndarray,
    X_new: np.ndarray,
    triplets: np.ndarray | None = None,
    random_state: TripletRandomState = DEFAULT_TRIPLET_STATE,
    n_triplets_per_point: int = 5,
    X_dist: np.ndarray | None = None,
    metric: str = "euclidean",
    Xnew_dist: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Calculate the distances in the original and new embeddings using random triplets.
    Use metric for X and Euclidean distance for X_new. Supply triplets or their
    explicit seed with precomputed distances. Without triplets, "auto" uses
    seed 42 and None draws fresh pairs."""
    X_dist, Xnew_dist, _ = triplet_distances(
        X,
        X_new,
        triplets=triplets,
        random_state=random_state,
        n_triplets_per_point=n_triplets_per_point,
        X_dist=X_dist,
        metric=metric,
        Xnew_dist=Xnew_dist,
    )

    return X_dist.flatten(), Xnew_dist.flatten()


@dataclass
class RandomPairCorrelEval(TripletEval):
    """Correlate input and embedding distances for the same sampled pairs.

    Attributes:
    random_state: "auto" reuses saved pairs or draws with seed 42.
        An integer selects that seed. None draws fresh pairs on a cache miss.
    n_triplets_per_point: int - number of triplets per point
    use_precomputed_triplets: bool - reuse input pairs and distances.
        Embedding distances always use the supplied coordinates.
    metric: Input distance metric. Embedding distances are Euclidean.
    method: "pearson" for distances or "spearman" for their ranks.
    """

    method: CorrelationMethod = "pearson"

    def __post_init__(self):
        _correlation_function(self.method)

    @override
    def evaluate(
        self, X: np.ndarray, coords: np.ndarray, ctx: EmbedContext | None = None
    ) -> EvalResult:
        correlate = _correlation_function(self.method)
        original, embedded = self.evaluatev(X, coords, ctx)

        return EvalResult(
            eval_type="RPC",
            label=str(self),
            info={
                "metric": self.metric,
                "embedding_metric": EMBEDDING_METRIC,
                "ntpp": self.n_triplets_per_point,
                "method": self.method,
            },
            value=float(correlate(original, embedded).statistic),
        )

    def evaluatev(
        self, X: np.ndarray | None, coords: np.ndarray, ctx: EmbedContext | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate the embedding using random triplets. Return the distances in the
        original and new embeddings."""
        sample = self.distances(X, coords, ctx)
        return sample.original.ravel(), sample.embedded.ravel()

    def __str__(self):
        name = "rpc" if self.method == "pearson" else f"rpc-{self.method}"
        return triplet_label(name, self.n_triplets_per_point, self.metric)
