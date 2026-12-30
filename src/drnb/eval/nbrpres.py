from bisect import bisect_right
from collections.abc import Iterator
from dataclasses import dataclass, replace
from pathlib import Path
from typing import override

import numpy as np
from numba import njit

from drnb.embed.context import EmbedContext
from drnb.eval.base import EmbeddingEval, EvalResult, EvalResults
from drnb.io.dataset import read_data_pipeline
from drnb.log import log
from drnb.neighbors.compute import calculate_neighbors, get_neighbors
from drnb.neighbors.nbrinfo import (
    NearestNeighbors,
    neighbor_index_extent,
    validate_neighbor_indices,
)
from drnb.neighbors.store import find_candidate_neighbors_info, read_neighbors


def nn_accv(
    approx_indices: np.ndarray, true_indices: np.ndarray, normalize: bool = True
) -> np.ndarray:
    """Count distinct shared neighbors for each pair of corresponding rows.

    The graphs may have different widths. Normalize by the width of the
    reference graph (`true_indices`) unless raw counts were requested.
    """
    extent = neighbor_index_extent(true_indices)
    approx_extent = neighbor_index_extent(approx_indices, len(true_indices))
    if max(extent, approx_extent) <= len(true_indices):
        result = _overlap_counts(approx_indices, true_indices)
    else:
        # Selected rows retain the original IDs. Avoid a table sized by the largest.
        result = np.array(
            [
                len(set(a).intersection(b))
                for a, b in zip(approx_indices, true_indices, strict=True)
            ],
            dtype=float,
        )
    if normalize:
        result /= true_indices.shape[1]
    return result


@njit(cache=True)
def _overlap_counts(approx_indices: np.ndarray, true_indices: np.ndarray) -> np.ndarray:
    # A row number marks membership without clearing the table between rows.
    # Keep the loop serial because the table is shared.
    seen = np.full(len(true_indices), -1)
    result = np.empty(len(true_indices))
    for i in range(len(true_indices)):
        for neighbor in true_indices[i]:
            seen[neighbor] = i
        count = 0
        for neighbor in approx_indices[i]:
            if seen[neighbor] == i:
                count += 1
                seen[neighbor] = -1  # Count repeated IDs only once.
        result[i] = count
    return result


def nn_acc(approx_indices: np.ndarray, true_indices: np.ndarray) -> float:
    """Calculate the mean nearest neighbor accuracy for the dataset."""
    return np.mean(nn_accv(approx_indices, true_indices))


def neighbor_search_width(sizes: list[int], n_items: int, include_self: bool) -> int:
    """Width of a self-first graph covering the feasible neighborhood sizes."""
    if len(sizes) == 0 or min(sizes) < 1:
        raise ValueError("Request at least one positive neighborhood size")
    offset = int(not include_self)
    return max((k + offset for k in sizes if k + offset <= n_items), default=0)


def require_nnp_graphs(datasets: list[str], sizes: list[int]) -> None:
    """Check for Euclidean input graphs before a batch of NNP comparisons.

    Check filenames without loading arrays. For older data without a recorded
    row count, check only the smallest requested neighborhood.
    """
    missing = []
    for name in datasets:
        try:
            shape = read_data_pipeline(name).get("data_shape")
        except FileNotFoundError:
            shape = None
        width = (
            neighbor_search_width(sizes, shape[0], include_self=False)
            if shape
            else min(sizes) + 1
        )
        if (
            width
            and find_candidate_neighbors_info(
                name, n_neighbors=width, return_distance=False
            )
            is None
        ):
            missing.append(f"{name} ({width - 1} neighbors)")
    if missing:
        raise FileNotFoundError(
            f"Prepare Euclidean input graphs for NNP: {', '.join(missing)}"
        )


def get_xy_nbr_idxs(
    X: np.ndarray | None,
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
    fail_on_recalc: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Return neighbor indices through the largest feasible requested size.

    Searches reserve one extra column when excluding self. Supplied graphs
    may already exclude self. Missing Y neighbors are calculated on demand.
    Recomputing X can be expensive and requires opting in with fail_on_recalc=False.
    """
    if isinstance(n_nbrs, int):
        n_nbrs = [n_nbrs]

    n_items = Y.shape[0]
    if X is not None and X.shape[0] != n_items:
        raise ValueError("Input and embedding must have the same number of rows")
    for graph in (x_nbrs, y_nbrs):
        if graph is not None and graph.idx.shape[0] != n_items:
            raise ValueError("Expected one neighbor row per embedded point")

    max_n_nbrs = neighbor_search_width(n_nbrs, n_items, include_self)
    if not max_n_nbrs:
        return np.empty((n_items, 0), dtype=int), np.empty((n_items, 0), dtype=int)

    width = max_n_nbrs - int(not include_self)

    def select(graph: NearestNeighbors) -> np.ndarray:
        if include_self:
            return graph.idx[:, :width]
        return graph.peers(width).idx

    if verbose:
        log.info("Getting X neighbors")
    x_idx = select(x_nbrs) if x_nbrs is not None else None
    if x_idx is None or x_idx.shape[1] < width:
        if fail_on_recalc:
            raise ValueError("Recalculation of X neighbors required")
        cache = name is not None
        x_nbrs = get_neighbors(
            data=X,
            n_neighbors=max_n_nbrs,
            metric=x_metric,
            method=x_method,
            return_distance=False,
            method_kwds=x_method_kwds,
            verbose=verbose,
            drnb_home=drnb_home,
            sub_dir=sub_dir,
            name=name,
            cache=cache,
        )
        x_idx = select(x_nbrs)

    if verbose:
        log.info("Getting Y neighbors")
    y_idx = select(y_nbrs) if y_nbrs is not None else None
    if y_idx is None or y_idx.shape[1] < width:
        y_nbrs = calculate_neighbors(
            data=Y,
            n_neighbors=max_n_nbrs,
            metric=y_metric,
            method=y_method,
            return_distance=False,
            method_kwds=y_method_kwds,
            verbose=verbose,
            quiet_plugin_failures=True,
        )
        y_idx = select(y_nbrs)

    validate_neighbor_indices(x_idx, n_items)
    validate_neighbor_indices(y_idx, n_items)
    return x_idx, y_idx


def nbr_pres(
    X: np.ndarray | None,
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
    """Calculate the nearest neighbor preservation for the dataset: the mean overlap
    of the nearest neighbors of X and those of Y. The number of neighbors to consider
    can be a single integer or a list of integers. The accuracy is calculated for each
    value in the list and the results are returned in a list.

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
        nn_acc(y_idx[:, :k], x_idx[:, :k]) if k <= x_idx.shape[1] else np.nan
        for k in n_nbrs
    ]


def nbr_presv(
    X: np.ndarray | None,
    Y: np.ndarray,
    n_nbrs: int | list[int] = 15,
    x_nbrs: NearestNeighbors | None = None,
    y_nbrs: NearestNeighbors | None = None,
    normalize: bool = True,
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
    """Calculate the per-item nearest neighbor preservation for the dataset: the
    overlap of the nearest neighbors of X and those of Y. The number of neighbors to
    consider can be a single integer or a list of integers. The accuracy is calculated
    for each value in the list and the results are returned in a list.

    If the number of neighbors requested is larger than the number of neighbors that
    can be calculated, an array of NaNs is returned for that value.

    If include_self is True, the first column of the indices will be the index of the
    item itself: this is normal for the definition of nearest neighbor, but reduces the
    useful range of the metric.

    Return fractions by default or counts of shared neighbors if normalize is False.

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
        nn_accv(y_idx[:, :k], x_idx[:, :k], normalize=normalize)
        if k <= x_idx.shape[1]
        else np.full(Y.shape[0], np.nan)
        for k in n_nbrs
    ]


@dataclass
class _NeighborEval(EmbeddingEval):
    """Shared graph selection for comparisons between input and embedding."""

    use_precomputed_knn: bool = True
    metric: str = "euclidean"
    n_neighbors: int | list[int] = 15
    include_self: bool = False
    verbose: bool = False

    @property
    def _sizes(self) -> list[int]:
        sizes = self.n_neighbors
        return [sizes] if isinstance(sizes, int) else sizes

    @override
    def requires(self) -> dict:
        if not self.use_precomputed_knn:
            return {}
        return {
            "name": "neighbors",
            "metric": self.metric,
            "embedding_metric": "euclidean",
            "n_neighbors": max(self._sizes),
            "neighbor_sizes": self._sizes,
            "include_self": self.include_self,
        }

    def _evaluate_setup(
        self,
        X: np.ndarray | None,
        coords: np.ndarray,
        ctx: EmbedContext | None,
        *,
        x_exact: bool | None,
    ) -> tuple[NearestNeighbors | None, NearestNeighbors | None]:
        """Read indices for feasible sizes. Only directed overlap allows an
        approximate input graph when an exact one is unavailable (x_exact=None).
        """
        width = neighbor_search_width(self._sizes, coords.shape[0], self.include_self)
        if not width:
            return None, None

        if not self.use_precomputed_knn:
            if X is None:
                raise ValueError("Input data required to calculate neighbors")
            return calculate_neighbors(
                X,
                width,
                method="exact",
                metric=self.metric,
                return_distance=False,
                verbose=self.verbose,
            ), None

        if ctx is None:
            return None, None

        x_nbrs = read_neighbors(
            name=ctx.input_cache_name,
            n_neighbors=width,
            metric=self.metric,
            exact=x_exact,
            drnb_home=ctx.drnb_home,
            sub_dir=ctx.nn_sub_dir,
            return_distance=False,
        )
        if x_nbrs is not None:
            ctx.check_cached_input(X)
        y_nbrs = None
        if ctx.experiment_name:
            y_nbrs = read_neighbors(
                name=ctx.embed_nn_name,
                embedding_coords=coords,
                n_neighbors=width,
                metric="euclidean",
                exact=True,
                drnb_home=ctx.drnb_home,
                sub_dir=ctx.experiment_name,
                return_distance=False,
            )
        return x_nbrs, y_nbrs


@dataclass
class NbrPreservationEval(_NeighborEval):
    """Evaluate the preservation of nearest neighbors in the embedding.

    Attributes:
    use_precomputed_knn: bool - require cached X neighbors unless False
    metric: str - input metric. Embedding neighbors use Euclidean distance
    n_neighbors: int | list[int] - number of neighbors to consider
    include_self: bool - include the item itself in the nearest neighbors
    verbose: bool - print verbose output
    """

    def _size_groups(
        self, sizes: list[int], n_items: int, ctx: EmbedContext | None
    ) -> Iterator[list[int]]:
        """Group sizes served by the same preferred input graph.

        A wider request must not displace an exact graph with an approximate
        one. The preferred file for the smallest k stays preferred until it
        runs out of columns.
        """
        if not sizes:
            return
        if not self.use_precomputed_knn or ctx is None or len(sizes) < 2:
            yield sizes
            return

        width = neighbor_search_width(sizes, n_items, self.include_self)
        offset = int(not self.include_self)
        sizes = sorted(sizes)
        while sizes[0] + offset < width:
            info = find_candidate_neighbors_info(
                name=ctx.input_cache_name,
                drnb_home=ctx.drnb_home,
                sub_dir=ctx.nn_sub_dir,
                n_neighbors=sizes[0] + offset,
                metric=self.metric,
                return_distance=False,
            )
            if info is None or info.n_nbrs >= width:
                break
            stop = bisect_right(sizes, info.n_nbrs - offset)
            yield sizes[:stop]
            sizes = sizes[stop:]
        yield sizes

    def evaluatev(
        self,
        X: np.ndarray | None,
        coords: np.ndarray,
        ctx: EmbedContext | None = None,
        *,
        normalize: bool = True,
    ) -> list[np.ndarray]:
        """Return per-point fractions or raw overlap counts at each size."""
        requested = self._sizes
        neighbor_search_width(requested, len(coords), self.include_self)
        run = ctx.diagnostics_for(X, coords) if ctx is not None else None
        key = (self.metric, self.include_self, self.use_precomputed_knn)
        counts = run.overlaps.setdefault(key, {}) if run is not None else {}
        missing = [k for k in dict.fromkeys(requested) if k not in counts]
        for sizes in self._size_groups(missing, len(coords), ctx):
            evaluation = replace(self, n_neighbors=sizes)
            x_nbrs, y_nbrs = evaluation._evaluate_setup(X, coords, ctx, x_exact=None)
            vectors = nbr_presv(
                X,
                coords,
                normalize=False,
                n_nbrs=sizes,
                x_metric=self.metric,
                include_self=self.include_self,
                verbose=self.verbose,
                x_nbrs=x_nbrs,
                y_nbrs=y_nbrs,
            )
            counts.update(zip(sizes, vectors, strict=True))
        return [counts[k] / k if normalize else counts[k] for k in requested]

    @override
    def evaluate(
        self, X: np.ndarray, coords: np.ndarray, ctx: EmbedContext | None = None
    ) -> EvalResults:
        nnps = self.evaluatev(X, coords, ctx)

        return EvalResults(
            EvalResult(
                eval_type="NNP",
                label=self.to_str(n_nbrs),
                info={"metric": self.metric, "n_neighbors": n_nbrs},
                value=np.mean(nnp),
            )
            for n_nbrs, nnp in zip(self._sizes, nnps, strict=True)
        )

    def to_str(self, n_neighbors: int) -> str:
        """Create a string representation of the evaluation for a given number of
        neighbors."""
        include_self_str = "self" if self.include_self else "noself"
        return f"nnp-{n_neighbors}-{include_self_str}-{self.metric}"

    def __str__(self):
        include_self_str = "self" if self.include_self else "noself"
        return f"nnp-{self.n_neighbors}-{include_self_str}-{self.metric}"
