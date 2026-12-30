"""Sample the same pairs in both spaces for triplet accuracy and correlation."""

from dataclasses import dataclass
from functools import cached_property
from typing import override

import numpy as np

from drnb.distances import distance_function
from drnb.embed.context import EmbedContext, read_features_from_ctx
from drnb.eval.base import EmbeddingEval
from drnb.triplets import (
    calc_distances,
    find_precomputed_triplets,
    get_triplets,
    validate_triplets,
)
from drnb.types import DEFAULT_TRIPLET_STATE, TripletRandomState

EMBEDDING_METRIC = "euclidean"


def _explicit_seed(random_state: TripletRandomState) -> int | None:
    """Only an explicit seed selects a particular saved sample."""
    return None if random_state == "auto" else random_state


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
    random_state: TripletRandomState,
    n_triplets_per_point: int,
    X_dist: np.ndarray | None,
    metric: str,
    Xnew_dist: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Use metric in the input and Euclidean distance in the embedding."""
    if (
        triplets is None
        and _explicit_seed(random_state) is None
        and (X_dist is not None or Xnew_dist is not None)
    ):
        raise ValueError("Supply triplets or a seed with precomputed distances")
    sample = _input_sample(
        X, triplets, X_dist, random_state, n_triplets_per_point, metric
    )
    distances = sample.compare(X_new, Xnew_dist)
    return distances.original, distances.embedded, sample.indices


def _input_sample(
    X: np.ndarray,
    indices: np.ndarray | None,
    distances: np.ndarray | None,
    seed: TripletRandomState,
    count: int,
    metric: str,
) -> "TripletSample":
    if indices is None:
        # Apply the repeatable default only after cache selection. Explicit
        # None still asks NumPy for a fresh draw.
        if seed == "auto":
            seed = 42
        indices = get_triplets(X, seed=seed, n_triplets_per_point=count)
    else:
        validate_triplets(indices, len(X))
    if distances is None:
        distances = calc_distances(X, indices, distance_function(metric))
    elif distances.shape != indices.shape:
        raise ValueError("Distances must match the triplet shape")
    return TripletSample(indices, distances)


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
class TripletSample:
    """The input half of a comparison, reusable across embeddings of the same rows."""

    indices: np.ndarray
    original: np.ndarray

    def compare(
        self, coords: np.ndarray, embedded: np.ndarray | None = None
    ) -> TripletDistances:
        if len(self.indices) != len(coords):
            raise ValueError("Input and embedding must have the same number of rows")
        if embedded is None:
            embedded = calc_distances(
                coords, self.indices, distance_function(EMBEDDING_METRIC)
            )
        elif embedded.shape != self.indices.shape:
            raise ValueError("Distances must match the triplet shape")
        # A comparison with NaN is false and can look like a correct ordering.
        if not np.isfinite(self.original).all() or not np.isfinite(embedded).all():
            raise ValueError("Triplet distances must be finite in both spaces")
        return TripletDistances(self.original, embedded)


@dataclass
class TripletEval(EmbeddingEval):
    """Select one sample and compute its distances for compatible diagnostics."""

    random_state: TripletRandomState = DEFAULT_TRIPLET_STATE
    n_triplets_per_point: int = 5
    use_precomputed_triplets: bool = True
    metric: str = "euclidean"

    @override
    def requires(self):
        if not self.use_precomputed_triplets:
            return {}
        return {
            "name": "triplets",
            "n_triplets_per_point": self.n_triplets_per_point,
            "metric": self.metric,
            "random_state": _explicit_seed(self.random_state),
        }

    def input_sample(
        self, X: np.ndarray | None, ctx: EmbedContext | None
    ) -> TripletSample:
        """Use the selected stored endpoints when available, otherwise draw once."""
        idx, original = cached_input(
            ctx if self.use_precomputed_triplets else None,
            self.n_triplets_per_point,
            self.metric,
            _explicit_seed(self.random_state),
        )
        if original is not None and ctx is not None:
            ctx.check_cached_input(X)
        if X is None:
            if idx is not None and original is not None:
                # The reader checked both shapes. compare() checks the embedding rows.
                validate_triplets(idx, len(idx))
                return TripletSample(idx, original)
            if ctx is None:
                raise ValueError("Must provide data or context to compare distances")
            X = read_features_from_ctx(ctx)
        return _input_sample(
            X, idx, original, self.random_state, self.n_triplets_per_point, self.metric
        )

    def distances(
        self, X: np.ndarray | None, coords: np.ndarray, ctx: EmbedContext | None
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

        distances = self.input_sample(X, ctx).compare(coords)
        if run is not None:
            run.triplets[key] = distances
        return distances
