"""Sample the same pairs in both spaces for triplet accuracy and correlation."""

import numpy as np

from drnb.distances import distance_function
from drnb.embed.context import EmbedContext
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
