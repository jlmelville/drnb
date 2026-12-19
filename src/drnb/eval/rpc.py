from dataclasses import dataclass

import numpy as np
import scipy.stats

from drnb.embed.context import EmbedContext
from drnb.eval._triplets import (
    EMBEDDING_METRIC,
    cached_input,
    triplet_distances,
    triplet_label,
)
from drnb.eval.base import EmbeddingEval, EvalResult


def _pair_correlation(original: np.ndarray, embedded: np.ndarray) -> float:
    return float(scipy.stats.pearsonr(original, embedded).statistic)


def random_pair_correl_eval(
    X: np.ndarray,
    X_new: np.ndarray,
    triplets: np.ndarray | None = None,
    random_state: int | None = None,
    n_triplets_per_point: int = 5,
    return_triplets: bool = False,
    X_dist: np.ndarray | None = None,
    metric: str = "euclidean",
    Xnew_dist: np.ndarray | None = None,
) -> float | tuple[float, np.ndarray, np.ndarray]:
    """Evaluate the correlation between distances in the original and new embeddings
    using random triplets. Return the Pearson correlation coefficient. If
    return_triplets is True, also return the triplets and the distances in the original
    embedding. Use metric for X and Euclidean distance for X_new. Supply triplets
    or their seed with precomputed distances."""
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

    correl = _pair_correlation(X_dist.ravel(), Xnew_dist.ravel())
    if return_triplets:
        return correl, triplets, X_dist
    return correl


def random_pairv(
    X: np.ndarray,
    X_new: np.ndarray,
    triplets: np.ndarray | None = None,
    random_state: int | None = None,
    n_triplets_per_point: int = 5,
    X_dist: np.ndarray | None = None,
    metric: str = "euclidean",
    Xnew_dist: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Calculate the distances in the original and new embeddings using random triplets.
    Use metric for X and Euclidean distance for X_new. Supply triplets or their
    seed with precomputed distances."""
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
class RandomPairCorrelEval(EmbeddingEval):
    """Evaluate the embedding using random triplets. Return the Pearson correlation
    coefficient between the distances in the original and new embeddings.

    Attributes:
    random_state: int - random seed
    n_triplets_per_point: int - number of triplets per point
    use_precomputed_triplets: bool - reuse input pairs and distances.
        Embedding distances always use the supplied coordinates.
    metric: Input distance metric. Embedding distances are Euclidean.
    """

    random_state: int | None = None
    n_triplets_per_point: int = 5
    use_precomputed_triplets: bool = True
    metric: str = "euclidean"

    def requires(self):
        if not self.use_precomputed_triplets:
            return {}
        return {
            "name": "triplets",
            "n_triplets_per_point": self.n_triplets_per_point,
            "metric": self.metric,
            "random_state": self.random_state,
        }

    def evaluate(
        self, X: np.ndarray, coords: np.ndarray, ctx: EmbedContext | None = None
    ) -> EvalResult:
        original, embedded = self.evaluatev(X, coords, ctx)

        return EvalResult(
            eval_type="RPC",
            label=str(self),
            info={
                "metric": self.metric,
                "embedding_metric": EMBEDDING_METRIC,
                "ntpp": self.n_triplets_per_point,
            },
            value=_pair_correlation(original, embedded),
        )

    def evaluatev(
        self, X: np.ndarray, coords: np.ndarray, ctx: EmbedContext | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate the embedding using random triplets. Return the distances in the
        original and new embeddings."""
        idx, X_dist = cached_input(
            ctx if self.use_precomputed_triplets else None,
            self.n_triplets_per_point,
            self.metric,
            self.random_state,
        )

        return random_pairv(
            X,
            coords,
            random_state=self.random_state,
            triplets=idx,
            n_triplets_per_point=self.n_triplets_per_point,
            X_dist=X_dist,
            metric=self.metric,
        )

    def __str__(self):
        return triplet_label("rpc", self.n_triplets_per_point, self.metric)
