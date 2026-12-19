"""Sample the same pairs in both spaces for triplet accuracy and correlation."""

from dataclasses import dataclass
from functools import cached_property

import numpy as np

from drnb.distances import distance_function
from drnb.embed.context import EmbedContext
from drnb.eval.base import EmbeddingEval
from drnb.triplets import (
    calc_distances,
    find_precomputed_triplets,
    get_triplets,
    validate_triplets,
)

EMBEDDING_METRIC = "euclidean"


def triplet_label(name: str, count: int, metric: str) -> str:
    """Keep older same-metric scores distinct from mixed-space comparisons."""
    label = f"{name}-{count}-{metric}"
    if metric != EMBEDDING_METRIC:
        label += f"-to-{EMBEDDING_METRIC}"
    return label


def cached_input(
    ctx: EmbedContext | None,
    n_triplets_per_point: int,
    metric: str,
    seed: int | None,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Reuse the input sample only. An embedding can change under the same name."""
    if ctx is None or ctx.input_cache_name is None:
        return None, None
    return find_precomputed_triplets(
        ctx.input_cache_name,
        ctx.triplet_sub_dir,
        n_triplets_per_point,
        metric=metric,
        drnb_home=ctx.drnb_home,
        seed=seed,
    )


def triplet_distances(
    X: np.ndarray,
    X_new: np.ndarray,
    *,
    triplets: np.ndarray | None,
    random_state: int | None,
    n_triplets_per_point: int,
    X_dist: np.ndarray | None,
    metric: str,
    Xnew_dist: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Use metric in the input and Euclidean distance in the embedding."""
    if len(X) != len(X_new):
        raise ValueError("Input and embedding must have the same number of rows")
    if triplets is None:
        if random_state is None and (X_dist is not None or Xnew_dist is not None):
            raise ValueError("Supply triplets or a seed with precomputed distances")
        triplets = get_triplets(
            X, seed=random_state, n_triplets_per_point=n_triplets_per_point
        )
    else:
        validate_triplets(triplets, len(X))

    for distances in (X_dist, Xnew_dist):
        if distances is not None and distances.shape != triplets.shape:
            raise ValueError("Distances must match the triplet shape")

    if X_dist is None:
        X_dist = calc_distances(X, triplets, distance_function(metric))
    if Xnew_dist is None:
        Xnew_dist = calc_distances(X_new, triplets, distance_function(EMBEDDING_METRIC))
    return X_dist, Xnew_dist, triplets


@dataclass
class TripletDistances:
    """Distances in both spaces, paired by anchor and ordered endpoints."""

    original: np.ndarray
    embedded: np.ndarray

    @cached_property
    def counts(self) -> np.ndarray:
        original = self.original[:, :, 0] < self.original[:, :, 1]
        embedded = self.embedded[:, :, 0] < self.embedded[:, :, 1]
        return np.sum(original == embedded, axis=1, dtype=float)

    def accuracy(self, normalize: bool) -> np.ndarray:
        """Return fractions or counts from the same comparisons."""
        return self.counts / self.original.shape[1] if normalize else self.counts


@dataclass
class TripletEval(EmbeddingEval):
    """Select one sample and compute its distances for compatible diagnostics."""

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

    def distances(
        self, X: np.ndarray, coords: np.ndarray, ctx: EmbedContext | None
    ) -> TripletDistances:
        run = ctx.diagnostics_for(X, coords) if ctx is not None else None
        key = (
            self.metric,
            self.n_triplets_per_point,
            self.random_state,
            self.use_precomputed_triplets,
        )
        if run is not None and key in run.triplets:
            return run.triplets[key]

        idx, original = cached_input(
            ctx if self.use_precomputed_triplets else None,
            self.n_triplets_per_point,
            self.metric,
            self.random_state,
        )
        original, embedded, _ = triplet_distances(
            X,
            coords,
            triplets=idx,
            random_state=self.random_state,
            n_triplets_per_point=self.n_triplets_per_point,
            X_dist=original,
            metric=self.metric,
            Xnew_dist=None,
        )
        sample = TripletDistances(original, embedded)
        if run is not None:
            run.triplets[key] = sample
        return sample
