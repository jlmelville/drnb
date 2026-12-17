from dataclasses import dataclass
from pathlib import Path

import numpy as np

from drnb.embed.context import EmbedContext
from drnb.eval.base import EvalResult
from drnb.neighbors.hubness import nn_to_sparse
from drnb.neighbors.nbrinfo import NearestNeighbors

from .nbrpres import _NeighborEval, get_xy_nbr_idxs


def _indices(neighbors: np.ndarray | tuple | NearestNeighbors) -> np.ndarray:
    """Use edge membership even when two different points have distance zero."""
    if isinstance(neighbors, NearestNeighbors):
        return neighbors.idx
    if isinstance(neighbors, tuple):
        return neighbors[0]
    return neighbors


def unn_accv(
    approx_indices: np.ndarray | tuple | NearestNeighbors,
    true_indices: np.ndarray | tuple | NearestNeighbors,
) -> np.ndarray:
    """Calculate the undirected nearest neighbor accuracy for each point in the dataset.
    The accuracy is the Jaccard similarity between the sets of neighbors of the point in
    the approximate and true nearest neighbor indices. Neighbors are symmetrized before
    calculating the Jaccard similarity."""
    approx = nn_to_sparse(_indices(approx_indices), symmetrize="or").tocsr()
    true = nn_to_sparse(_indices(true_indices), symmetrize="or").tocsr()
    intersection = approx.multiply(true).getnnz(axis=1)
    union = approx.getnnz(axis=1) + true.getnnz(axis=1) - intersection
    return intersection / union


def unn_acc(
    approx_indices: np.ndarray | tuple | NearestNeighbors,
    true_indices: np.ndarray | tuple | NearestNeighbors,
) -> float:
    """Calculate the mean undirected nearest neighbor accuracy for the dataset. The
    accuracy is the mean Jaccard similarity between the sets of neighbors of each point
    in the approximate and true nearest neighbor indices. Neighbors are symmetrized
    before calculating the Jaccard similarity."""
    return np.mean(unn_accv(approx_indices, true_indices))


def unbr_pres(
    X: np.ndarray,
    Y: np.ndarray,
    n_nbrs: int | list[int] = 15,
    x_nbrs: NearestNeighbors | None = None,
    y_nbrs: NearestNeighbors | None = None,
    include_self: bool = False,
    x_method: str = "exact",
    x_metric: str = "euclidean",
    x_method_kwds: dict | None = None,
    y_method: str = "exact",
    y_metric: str = "euclidean",
    y_method_kwds: dict | None = None,
    verbose: bool = False,
    name: str | None = None,
    drnb_home: Path | str | None = None,
    sub_dir: str = "nn",
) -> list[float]:
    """Calculate the undirected nearest neighbor preservation for the dataset: the mean
    overlap of the symmetrized nearest neighbors of X and those of Y. The number of
    neighbors to consider can be a single integer or a list of integers. The accuracy
    is calculated for each value in the list and the results are returned in a list.

    If the number of neighbors requested is larger than the number of neighbors that
    can be calculated, NaN is returned for that value.

    If include_self is True, the first column of the indices will be the index of the
    item itself: this is normal for the definition of nearest neighbor, but reduces
    the useful range of the metric.

    Supply precomputed X neighbors. Missing Y neighbors are calculated on demand.
    """
    x_idx, y_idx = get_xy_nbr_idxs(
        X,
        Y,
        n_nbrs=n_nbrs,
        x_method=x_method,
        x_metric=x_metric,
        x_method_kwds=x_method_kwds,
        y_method=y_method,
        y_metric=y_metric,
        y_method_kwds=y_method_kwds,
        include_self=include_self,
        verbose=verbose,
        x_nbrs=x_nbrs,
        y_nbrs=y_nbrs,
        name=name,
        drnb_home=drnb_home,
        sub_dir=sub_dir,
    )

    if isinstance(n_nbrs, int):
        n_nbrs = [n_nbrs]

    return [
        unn_acc(y_idx[:, :k], x_idx[:, :k]) if k <= x_idx.shape[1] else np.nan
        for k in n_nbrs
    ]


def unbr_presv(
    X: np.ndarray,
    Y: np.ndarray,
    n_nbrs: int | list[int] = 15,
    x_nbrs: NearestNeighbors | None = None,
    y_nbrs: NearestNeighbors | None = None,
    x_method: str = "exact",
    x_metric: str = "euclidean",
    x_method_kwds: dict | None = None,
    y_method: str = "exact",
    y_metric: str = "euclidean",
    y_method_kwds: dict | None = None,
    include_self: bool = False,
    verbose: bool = False,
    name: str | None = None,
    drnb_home: Path | str | None = None,
    sub_dir: str = "nn",
) -> list[np.ndarray]:
    """Calculate the per-item undirected nearest neighbor preservation for the dataset:
    the overlap of the symmetrized nearest neighbors of X and those of Y. The number of
    neighbors to consider can be a single integer or a list of integers. The accuracy
    is calculated for each value in the list and the results are returned in a list.

    If the number of neighbors requested is larger than the number of neighbors that
    can be calculated, an array of NaNs is returned for that value.

    If include_self is True, the first column of the indices will be the index of the
    item itself: this is normal for the definition of nearest neighbor, but reduces the
    useful range of the metric.

    Supply precomputed X neighbors. Missing Y neighbors are calculated on demand.
    """
    x_idx, y_idx = get_xy_nbr_idxs(
        X,
        Y,
        n_nbrs=n_nbrs,
        x_method=x_method,
        x_metric=x_metric,
        x_method_kwds=x_method_kwds,
        y_method=y_method,
        y_metric=y_metric,
        y_method_kwds=y_method_kwds,
        include_self=include_self,
        verbose=verbose,
        x_nbrs=x_nbrs,
        y_nbrs=y_nbrs,
        name=name,
        drnb_home=drnb_home,
        sub_dir=sub_dir,
    )

    if isinstance(n_nbrs, int):
        n_nbrs = [n_nbrs]

    return [
        unn_accv(y_idx[:, :k], x_idx[:, :k])
        if k <= x_idx.shape[1]
        else np.full(Y.shape[0], np.nan)
        for k in n_nbrs
    ]


@dataclass
class UndirectedNbrPreservationEval(_NeighborEval):
    """Compute the undirected nearest neighbor preservation of an embedding: the overlap
    of the symmetrized nearest neighbors of the original and embedded points.

    Attributes:
    use_precomputed_knn: bool - require cached X neighbors unless False
    metric: str - input metric. Embedding neighbors use Euclidean distance
    n_neighbors: int | List[int] - number of neighbors to consider (default: 15)
    include_self: bool - include the item itself in the neighbors (default: False)
    verbose: bool - print progress information (default: False)
    """

    def evaluatev(
        self, X: np.ndarray, coords: np.ndarray, ctx: EmbedContext | None = None
    ) -> list[np.ndarray]:
        """Evaluate the per-item nearest neighbor preservation. Return a list of arrays
        of accuracies, one per value of n_neighbors in the evaluation."""
        x_nbrs, y_nbrs = self._evaluate_setup(X, coords, ctx, x_exact=True)

        return unbr_presv(
            X,
            coords,
            n_nbrs=self.n_neighbors,
            x_metric=self.metric,
            include_self=self.include_self,
            verbose=self.verbose,
            x_nbrs=x_nbrs,
            y_nbrs=y_nbrs,
        )

    def evaluate(
        self, X: np.ndarray, coords: np.ndarray, ctx: EmbedContext | None = None
    ) -> list[EvalResult]:
        x_nbrs, y_nbrs = self._evaluate_setup(X, coords, ctx, x_exact=True)

        nnps = unbr_pres(
            X,
            coords,
            n_nbrs=self.n_neighbors,
            x_metric=self.metric,
            include_self=self.include_self,
            verbose=self.verbose,
            x_nbrs=x_nbrs,
            y_nbrs=y_nbrs,
        )

        return [
            EvalResult(
                eval_type="UNNP",
                label=self.to_str(n_nbrs),
                info={"metric": self.metric, "n_neighbors": n_nbrs},
                value=nnp,
            )
            for n_nbrs, nnp in zip(self._sizes, nnps, strict=True)
        ]

    def to_str(self, n_neighbors: int) -> str:
        """Create a string representation of the evaluation for a given number of
        neighbors."""
        include_self_str = "self" if self.include_self else "noself"
        return f"unnp-{n_neighbors}-{include_self_str}-{self.metric}"

    def __str__(self):
        include_self_str = "self" if self.include_self else "noself"
        return f"unnp-{self.n_neighbors}-{include_self_str}-{self.metric}"
