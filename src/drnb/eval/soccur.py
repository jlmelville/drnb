from dataclasses import dataclass
from pathlib import Path
from typing import override

import numpy as np
import scipy

from drnb.embed.context import EmbedContext
from drnb.eval.base import EvalResult, EvalResults
from drnb.eval.nbrpres import _NeighborEval, get_xy_nbr_idxs
from drnb.neighbors.hubness import s_occurrences
from drnb.neighbors.nbrinfo import NearestNeighbors


def soccur(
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
    """Calculate the correlation of the s-occurrences of each point in the
    nearest neighbors of X and Y for each value of n_nbrs.
    The s-occurrence of a point is the number of mutual nearest neighbors."""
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

    max_n_nbrs = x_idx.shape[1]
    result = []
    for nbrs in n_nbrs:
        if nbrs <= max_n_nbrs:
            sox = s_occurrences(x_idx[:, :nbrs], n_neighbors=nbrs)
            soy = s_occurrences(y_idx[:, :nbrs], n_neighbors=nbrs)
            correl = scipy.stats.pearsonr(sox, soy).statistic

            result.append(correl)
        else:
            result.append(np.nan)
    return result


@dataclass
class SOccurrenceEval(_NeighborEval):
    """Evaluate the embedding using the s-occurrence metric. Return the Pearson
    correlation coefficient between the s-occurrences of the nearest neighbors of the
    original and new embeddings.

    Attributes:
        use_precomputed_knn: Require cached X neighbors unless False.
        metric: Input metric. Embedding neighbors use Euclidean distance.
        n_neighbors: Number of neighbors to use for the evaluation. Can also be a list.
        include_self: Whether to include the point itself in the neighbors.
        verbose: Whether to print verbose output.
    """

    @override
    def evaluate(
        self, X: np.ndarray, coords: np.ndarray, ctx: EmbedContext | None = None
    ) -> EvalResults:
        x_nbrs, y_nbrs = self._evaluate_setup(X, coords, ctx, x_exact=True)

        results = soccur(
            X,
            coords,
            n_nbrs=self.n_neighbors,
            x_metric=self.metric,
            include_self=self.include_self,
            verbose=self.verbose,
            x_nbrs=x_nbrs,
            y_nbrs=y_nbrs,
        )

        return EvalResults(
            EvalResult(
                eval_type="SOccur",
                label=self.to_str(n_nbrs),
                info={"metric": self.metric, "n_neighbors": n_nbrs},
                value=nnp,
            )
            for n_nbrs, nnp in zip(self._sizes, results, strict=True)
        )

    def to_str(self, n_neighbors) -> str:
        """Create a string representation of the evaluation for a given number of
        neighbors."""
        include_self_str = "self" if self.include_self else "noself"
        return f"so-{n_neighbors}-{include_self_str}-{self.metric}"

    def __str__(self):
        include_self_str = "self" if self.include_self else "noself"
        return f"so-{self.n_neighbors}-{include_self_str}-{self.metric}"
