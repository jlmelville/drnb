from dataclasses import dataclass, field
from typing import override

import numpy as np
import pandas as pd
from numba import njit, prange

from drnb.embed.context import EmbedContext
from drnb.eval.base import EmbeddingEval, EvalResult, EvalResults
from drnb.io import read_data
from drnb.log import log
from drnb.neighbors.compute import calculate_neighbors
from drnb.neighbors.nbrinfo import NearestNeighbors, validate_neighbor_indices
from drnb.util import array_digest


def _validate_sizes(sizes: list[int]) -> None:
    if len(sizes) == 0 or min(sizes) < 1:
        raise ValueError("Request at least one positive neighborhood size")


def label_pres(
    labels: np.ndarray | None,
    nbr_idxs: np.ndarray,
    n_neighbors: list[int],
    balanced: bool = True,
) -> np.ndarray:
    """Score neighbor votes at each requested positive neighborhood size.

    Average the per-class scores over observed classes when balanced, or average
    over samples otherwise. Both use the same frequency-weighted tie rule.
    """
    _validate_sizes(n_neighbors)
    if labels is None:
        log.warning("No labels provided")
        return np.full((len(n_neighbors),), np.nan)

    counts = count_integers(labels)
    # In a balanced average each observed class has total weight one.
    weights = 1 / counts.take(labels) if balanced else None
    return np.array(
        [
            np.average(_label_pres_impl(labels, nbr_idxs, k, counts), weights=weights)
            for k in n_neighbors
        ]
    )


def label_presv(
    labels: np.ndarray | None,
    nbr_idxs: np.ndarray,
    n_neighbors: list[int],
) -> np.ndarray:
    """Return majority-vote credit by neighborhood size (rows) and sample (columns).

    Each requested size must be positive.
    """
    _validate_sizes(n_neighbors)
    if labels is None:
        log.warning("No labels provided")
        return np.full((len(n_neighbors), nbr_idxs.shape[0]), np.nan)

    counts = count_integers(labels)
    return np.array(
        [_label_pres_impl(labels, nbr_idxs, n_nbrs, counts) for n_nbrs in n_neighbors]
    )


def _label_pres_impl(
    labels: np.ndarray,
    nbr_idxs: np.ndarray,
    n_nbrs: int,
    counts: np.ndarray | None = None,
) -> np.ndarray:
    if len(labels) != len(nbr_idxs):
        raise ValueError("Expected one label per neighbor row")
    if n_nbrs > nbr_idxs.shape[1]:
        return np.full(len(labels), np.nan)
    neighbors = nbr_idxs[:, :n_nbrs]
    validate_neighbor_indices(neighbors)
    predicted_labels = labels[neighbors]
    return majority_vote(labels, predicted_labels, counts)


def majority_vote(
    true_labels: np.ndarray,
    predicted_labels: np.ndarray,
    counts: np.ndarray | None = None,
) -> np.ndarray:
    """Give credit to the true class when it wins the neighbor vote.

    Tied winners share credit in proportion to their frequencies in the whole
    dataset. Optional counts are indexed by class code, as in count_integers.
    """
    if counts is None:
        counts = count_integers(true_labels)
    return majority_vote_impl(true_labels, predicted_labels, counts)


@njit(parallel=True)
def majority_vote_impl(
    true_labels: np.ndarray, predicted_labels: np.ndarray, counts: np.ndarray
) -> np.ndarray:
    """Score each vote using the supplied class frequencies."""
    num_samples = true_labels.shape[0]
    result = np.zeros(num_samples, dtype=np.float64)
    for i in prange(num_samples):
        votes = {}
        for label in predicted_labels[i]:
            if label in votes:
                votes[label] += 1
            else:
                votes[label] = 1

        max_vote = 0
        winner_frequency = 0
        for label, vote in votes.items():
            frequency = counts[int(label)] if 0 <= label < len(counts) else 0
            if vote > max_vote:
                max_vote = vote
                winner_frequency = frequency
            elif vote == max_vote:
                winner_frequency += frequency

        if winner_frequency and votes.get(true_labels[i], 0) == max_vote:
            result[i] = counts[int(true_labels[i])] / winner_frequency
    return result


def get_nbr_idxs(
    data: np.ndarray,
    n_nbrs: int = 15,
    method: str = "exact",
    metric: str = "euclidean",
    method_kwds: dict | None = None,
    nbrs: NearestNeighbors | None = None,
    verbose: bool = False,
) -> np.ndarray:
    """Get the indices of the nearest neighbors of each point in the data. If the
    `nbrs` argument is provided, the function will use the existing nearest neighbors
    object to get the indices. Otherwise, it will calculate the nearest neighbors using
    the specified method and metric. The return value is an array where the ith row
    contains the indices of the nearest neighbors of the ith point in the data."""
    if nbrs is not None:
        peers = nbrs.peers(n_nbrs)
        if peers.idx.shape[1] == n_nbrs:
            return peers.idx

    return calculate_neighbors(
        data=data,
        n_neighbors=n_nbrs,
        include_self=False,
        metric=metric,
        method=method,
        return_distance=False,
        method_kwds=method_kwds,
        verbose=verbose,
    ).idx


def get_counts(labels: np.ndarray | list[int]) -> np.ndarray:
    """Get the number of occurrences of each label in a list. The return value is an
    array where the ith element is the number of occurrences over the entire list of
    the label at position i in the input `labels` list. This provides a quick look up
    table for the number of occurrences of each label in the list."""
    return count_integers(labels).take(labels)


def count_integers(lst: np.ndarray | list[int]) -> np.ndarray:
    """Count the number of occurrences of non-negative integers in a list.
    The return value is an array where the ith element is the number of
    occurrences of the integer i in the input list."""
    return np.bincount(lst)


def label_encode(arr: np.ndarray) -> np.ndarray:
    """Encode a complete label column in sorted order."""
    if pd.isna(arr).any():
        raise ValueError("Target column contains missing labels")
    return np.unique(arr, return_inverse=True)[1]


def get_labels(
    target: np.ndarray | pd.DataFrame | range, label_id: int | str = -1
) -> np.ndarray | None:
    """Get the labels from a target array or DataFrame. If the target is an array, the
    label_id must be an integer indicating the column index of the labels. If the target
    is a DataFrame, the label_id can be an integer or a string indicating the column
    name of the labels. Returns an array of integer labels, one per sample, or None
    for a range without class labels."""
    if isinstance(target, np.ndarray):
        if not isinstance(label_id, int):
            raise ValueError("label_id must be an integer when target is an array")
        if target.ndim == 1:
            target = target[:, None]
        return label_encode(target[:, label_id])
    if isinstance(target, pd.DataFrame):
        column = (
            target.iloc[:, label_id] if isinstance(label_id, int) else target[label_id]
        )
        return label_encode(column.to_numpy())
    if isinstance(target, range):
        return None
    raise ValueError(f"Unknown target type {type(target)}")


def read_labels(ctx: EmbedContext, label_id: int | str) -> np.ndarray | None:
    """Read exactly the selected classes. read_target substitutes IDs if absent."""
    try:
        target = read_data(
            ctx.dataset_name,
            suffix=ctx.target_suffix,
            drnb_home=ctx.drnb_home,
            sub_dir=ctx.data_sub_dir,
        )
    except FileNotFoundError:
        return None
    return get_labels(target, label_id)


@dataclass
class LabelPreservationEval(EmbeddingEval):
    """Classify each sample by a majority vote of its neighbors in the embedding.

    Return NaN scores if no target file is available. A supplied target column
    must have one nonmissing label per sample.

    Attributes:
    metric: str - the distance metric to use for nearest neighbor calculations
    n_neighbors: int | list[int] - one or more neighborhood sizes
    label_id: int | str - the column index or name of the labels in the target data
    balanced: bool - whether to weight the preservation score by the inverse of the
                        frequency of each label in the dataset
    verbose: bool - whether to print verbose output during the evaluation
    """

    metric: str = "euclidean"
    n_neighbors: int | list[int] = field(default_factory=lambda: [15])
    label_id: int | str = -1
    balanced: bool = True
    verbose: bool = False

    @property
    def _sizes(self) -> list[int]:
        sizes = (
            [self.n_neighbors]
            if isinstance(self.n_neighbors, int)
            else self.n_neighbors
        )
        _validate_sizes(sizes)
        return sizes

    @override
    def requires(self):
        return {
            "name": "neighbors",
            "metric": self.metric,
            "n_neighbors": max(self._sizes),
        }

    def _evaluate_setup(self, coords, ctx):
        if ctx is None:
            raise ValueError("ctx is None")

        labels = read_labels(ctx, self.label_id)
        if labels is None:
            return None, np.empty((len(coords), 0), dtype=np.intp)

        nbr_idxs = get_nbr_idxs(
            data=coords,
            n_nbrs=max(self._sizes),
            metric=self.metric,
            verbose=self.verbose,
        )

        return labels, nbr_idxs

    def evaluatev(
        self, X: np.ndarray, coords: np.ndarray, ctx: EmbedContext | None = None
    ) -> np.ndarray:
        """Return one row of label preservation scores per neighborhood size."""
        labels, nbr_idxs = self._evaluate_setup(coords, ctx)

        return label_presv(
            labels,
            nbr_idxs,
            self._sizes,
        )

    @override
    def evaluate(
        self, X: np.ndarray, coords: np.ndarray, ctx: EmbedContext | None = None
    ) -> EvalResults:
        labels, nbr_idxs = self._evaluate_setup(coords, ctx)

        lps = label_pres(
            labels,
            nbr_idxs,
            self._sizes,
            self.balanced,
        )
        # Record the ordered class codes actually scored. The target file can
        # change before this score is combined with another fit.
        label_digest = array_digest(labels) if labels is not None else None
        return EvalResults(
            EvalResult(
                eval_type="LP",
                label=self.to_str(n_nbrs),
                info={
                    "metric": self.metric,
                    "n_neighbors": n_nbrs,
                    "label_id": self.label_id,
                    "label_digest": label_digest,
                },
                value=lp,
            )
            for n_nbrs, lp in zip(self._sizes, lps, strict=True)
        )

    def to_str(self, n_neighbors: int | list[int]) -> str:
        """Identify the neighborhood, weighting, metric and selected column."""
        base = _label_base(n_neighbors, self.balanced, self.metric)
        return _with_selector(base, self.label_id)

    def __str__(self):
        return self.to_str(self.n_neighbors)


def _label_base(size: int | list[int], balanced: bool, metric: str) -> str:
    prefix = "lpb" if balanced else "lp"
    distance = "" if metric == "euclidean" else f"-{metric}"
    return f"{prefix}-{size}{distance}"


def _with_selector(base: str, selector: int | str) -> str:
    if selector == -1:
        return base
    kind = "col" if isinstance(selector, str) else "index"
    return f"{base}-{kind}={selector}"


def stored_label_name(label: str, info: dict) -> str:
    """Recover the selector omitted from older label preservation headings."""
    size = info.get("n_neighbors")
    selector = info.get("label_id")
    if isinstance(size, int) and isinstance(selector, (int, str)):
        base = _label_base(
            size, label.startswith("lpb-"), info.get("metric", "euclidean")
        )
        qualified = _with_selector(base, selector)
        if label in (base, qualified):
            return qualified
    # An unknown or contradictory selector cannot satisfy a current request.
    return label.removesuffix("-unverified") + "-unverified"
