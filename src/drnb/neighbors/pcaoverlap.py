"""A module for computing nearest neighbor overlap between PCA results and raw data,
an alternative to looking at variance explained."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from drnb.eval.nbrpres import nn_acc
from drnb.io.dataset import read_data
from drnb.log import log
from drnb.neighbors.compute import calculate_exact_neighbors
from drnb.neighbors.store import read_neighbors

DEFAULT_COMPONENTS = [1, 2, 5, 10, 20, 50, 100, 150]


def pca_nn_overlap(
    dataset_name: str,
    n_neighbors: int = 150,
    n_neighbors_small: int | None = 15,
    components: list[int] | None = None,
    verbose: bool = False,
    *,
    random_state: int | None = None,
) -> pd.DataFrame:
    """Compute nearest neighbor overlap between PCA results and raw data. Plots the
    results as a line graph of overlap against the number of PCA components and returns
    a DataFrame with the results. Both neighborhoods include self. Each row uses
    a prefix of one PCA fit, up to the largest available component count.

    Args:
        dataset_name: name of the dataset
        n_neighbors: number of neighbors to compare overlap with.
        n_neighbors_small (optional): A smaller number of neighbors to compare overlap
        with. Used to answer the specific question: "are the top PCA neighbors in the
        extended neighborhood of the original data?"
        components (optional): list of number of PCA components to compute overlap for.
        If not provided, a default list of components between 1 and 150 will be used.
        verbose: whether to print verbose output
        random_state: Seed for randomized PCA. Changing the maximum number of
            components can change the fit even with the same seed.

    Returns:
        A DataFrame with columns:
          - n_components: number of PCA components
          - overlap_big_big: overlap between PCA and raw data for k=n_neighbors
          - overlap_small_small (optional): overlap between PCA and raw data for
            k=n_neighbors_small if provided.
          - overlap_big_small (optional): overlap between raw data with k=n_neighbors
            and PCA with k=n_neighbors_small, i.e. does the original data contain the
            top PCA neighbors in an extended neighborhood? Only returned if
            n_neighbors_small is strictly smaller than the available neighborhood.
    """
    if n_neighbors < 1:
        raise ValueError("n_neighbors must be positive")
    data = read_data(dataset=dataset_name, verbose=verbose)
    components = _component_counts(components, min(data.shape))
    if n_neighbors > len(data):
        log.warning("Limiting neighborhood to all %d observations", len(data))
        n_neighbors = len(data)

    # get exact neighbors in the original space
    raw_neighbors = read_neighbors(
        name=dataset_name,
        n_neighbors=n_neighbors,
        metric="euclidean",
        exact=True,
        return_distance=False,
        verbose=verbose,
    )
    if raw_neighbors is None:
        raise ValueError(
            f"No cached neighbors found for dataset '{dataset_name}' "
            f"(n_neighbors={n_neighbors}, metric='euclidean', exact=True)."
        )

    # PCA to the max components to get all needed scores
    pca = PCA(n_components=components[-1], random_state=random_state)
    pca_scores = pca.fit_transform(data)

    curve = create_overlap_curve(
        raw_neighbors.idx,
        pca_scores,
        n_neighbors,
        n_neighbors_small,
        components,
        verbose,
    )

    plot_overlap_curve(
        curve,
        n_neighbors,
        n_neighbors_small,
        dataset_name=dataset_name,
    )

    return curve


def create_overlap_curve(
    raw_idx: np.ndarray,
    pca_scores: np.ndarray,
    n_neighbors: int | None = None,
    n_neighbors_small: int | None = None,
    components: list[int] | None = None,
    verbose: bool = False,
) -> pd.DataFrame:
    """Compute nearest neighbor overlap between score prefixes and raw data.
    Results are returned in a DataFrame with columns:
      - n_components: number of PCA components
      - overlap_big_big: overlap between PCA and raw data for k=n_neighbors
      - overlap_small_small (optional): overlap between PCA and raw data for
        k=n_neighbors_small if provided.
      - overlap_big_small (optional): overlap between raw data with k=n_neighbors and
        PCA with k=n_neighbors_small, i.e. does the original data contain the top PCA
        neighbors in an extended neighborhood? Only returned if n_neighbors_small is
        strictly smaller than n_neighbors.
    If n_neighbors is omitted, use the full width of raw_idx. Both neighborhoods
    must include self. Oversized component counts use the last available column
    and repeated counts are evaluated once.
    """
    if len(raw_idx) != len(pca_scores):
        raise ValueError("Raw neighbors and scores must have the same number of rows")
    if n_neighbors is None:
        n_neighbors = raw_idx.shape[1]
    if not 1 <= n_neighbors <= min(raw_idx.shape):
        raise ValueError("Requested neighbors must fit the supplied raw graph")
    if n_neighbors_small is not None:
        if n_neighbors_small < 1:
            raise ValueError("n_neighbors_small must be positive")
        if n_neighbors_small >= n_neighbors:
            log.warning(
                "Omitting k=%d comparison, which requires fewer than %d neighbors",
                n_neighbors_small,
                n_neighbors,
            )
            n_neighbors_small = None

    # A comparison including self has at least one match per row, even at ties.
    smallest = n_neighbors_small or n_neighbors
    rows = np.arange(len(raw_idx))[:, None]
    if not np.all(np.any(raw_idx[:, :smallest] == rows, axis=1)):
        raise ValueError("Each raw neighborhood must include self")

    components = _component_counts(components, pca_scores.shape[1])

    raw_idx = raw_idx[:, :n_neighbors]
    overlaps_big_big = []
    overlaps_small_small = []
    overlaps_big_small = []
    for n_components in components:
        coords = pca_scores[:, :n_components]
        pca_neighbors = calculate_exact_neighbors(
            data=coords,
            n_neighbors=n_neighbors,
            metric="euclidean",
            return_distance=False,
            include_self=True,
            verbose=verbose,
            quiet_plugin_logs=True,
        )
        pca_idx = pca_neighbors.idx
        overlaps_big_big.append(nn_acc(pca_idx, raw_idx))
        if n_neighbors_small is not None:
            projected = pca_idx[:, :n_neighbors_small]
            overlaps_small_small.append(
                nn_acc(projected, raw_idx[:, :n_neighbors_small])
            )
            # nn_acc divides by the width of the second argument.
            overlaps_big_small.append(nn_acc(raw_idx, projected))

    curve = pd.DataFrame(
        {
            "n_components": components,
            "overlap_big_big": overlaps_big_big,
        }
    )

    if n_neighbors_small is not None:
        curve["overlap_small_small"] = overlaps_small_small
        curve["overlap_big_small"] = overlaps_big_small

    return curve


def _component_counts(components: list[int] | None, available: int) -> list[int]:
    """Use the same distinct prefix lengths for fitting, scoring and plotting."""
    if components is None:
        components = DEFAULT_COMPONENTS
    if len(components) == 0 or min(components) < 1 or available < 1:
        raise ValueError("At least one positive component count is required")
    if max(components) > available:
        log.warning("Limiting component counts to %d available columns", available)
    return sorted({min(count, available) for count in components})


def plot_overlap_curve(
    curve: pd.DataFrame,
    n_neighbors: int,
    n_neighbors_small: int | None,
    dataset_name: str | None = None,
    *,
    projection: str = "PCA",
) -> None:
    """Plot one already-computed value per component count on a fresh figure."""
    _, ax = plt.subplots(layout="constrained")
    counts = curve["n_components"]
    ax.plot(counts, curve["overlap_big_big"], marker="o", label=f"k={n_neighbors}")
    if "overlap_small_small" in curve.columns:
        ax.plot(
            counts,
            curve["overlap_small_small"],
            marker="o",
            label=f"k={n_neighbors_small}",
        )
    if "overlap_big_small" in curve.columns:
        ax.plot(
            counts,
            curve["overlap_big_small"],
            marker="o",
            label=f"{projection} k={n_neighbors_small} in raw k={n_neighbors}",
        )

    ax.set_xlabel(f"{projection} components")
    ax.set_ylabel("Neighbor overlap")
    ax.legend()
    title = (
        "Neighbor overlap"
        if dataset_name is None
        else f"Neighbor overlap for {dataset_name}"
    )
    ax.set_title(title)
    plt.show()
