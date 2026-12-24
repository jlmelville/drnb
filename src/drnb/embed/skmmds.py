"""Stochastic MDS with a nearest-neighbor graph.

In SKMMDS, SIKMMDS and LCMMDS, the scheduled `n_samples` is the number of
negative attempts per positive edge, capped at N - 1 attempts per point.
By default all attempts draw fresh targets. With `n_random_neighbors`, each
point first uses a fixed list of random pairs, then draws any remainder.
Symmetrization can change the list length. If only part of a list fits,
the same shuffled order is used throughout the fit.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import matplotlib.pyplot as plt
import numba
import numpy as np
import seaborn as sns
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from umap.utils import tau_rand_int

import drnb.embed
import drnb.embed.base
import drnb.neighbors.random
from drnb._numba import prange
from drnb.embed.context import EmbedContext
from drnb.embed.mixins import InitMixin, KNNMixin
from drnb.embed.umap.utils import euclidean, rdist
from drnb.graph import Symmetrize, neighbor_graph
from drnb.log import log
from drnb.neighbors.compute import calculate_exact_neighbors
from drnb.neighbors.distances import neighbor_distances
from drnb.neighbors.random import random_neighbors, sort_neighbors
from drnb.optim import OptimizerProtocol, create_opt
from drnb.preprocess import pca as pca_reduce
from drnb.rng import setup_rngn
from drnb.sampling import create_sample_plan
from drnb.types import EmbedResult
from drnb.yinit import landmark_isomap_init, standard_neighbor_init

# The legacy dynamic and fixed options both leave sampled distances unchanged.
type NonNeighborStrategy = Literal["dynamic", "fixed", "localmean", "mean", "raw"]

# For short rows the extra branch can cost more than the ambient distance.
_MIN_DIM_FOR_DISTANCE_BOUND = 32


@numba.njit(fastmath=True)
def l2dist(x: np.ndarray, y: np.ndarray) -> float:
    """Euclidean distance between two vectors."""
    result = 0.0
    dim = x.shape[0]
    for i in range(dim):
        diff = x[i] - y[i]
        result += diff * diff
    return np.sqrt(result)


def embedded_nbr_dist(
    data: np.ndarray,
    nbr_idx: np.ndarray,
    n_components: int = 2,
    algorithm: Literal["arpack", "randomized"] = "arpack",
    random_state: int = 42,
) -> tuple[tuple[np.ndarray, np.ndarray], np.ndarray]:
    """Calculate the distances between embedded neighbors, and the variance explained
    by the embedding, using a truncated SVD on the neighbors of each point.
    """
    if data.shape[0] != nbr_idx.shape[0]:
        raise ValueError("Incompatible nbr idx and data shape")
    embedded_dist = np.zeros(nbr_idx.shape, np.float32)
    varex = np.zeros(nbr_idx.shape[0])
    tsvd = TruncatedSVD(
        n_components=n_components, random_state=random_state, algorithm=algorithm
    )
    for i in range(nbr_idx.shape[0]):
        # nbr_idx does *not* contain i itself, so we need to add it the SVD
        embedded_nbrs = tsvd.fit_transform(data[np.r_[i, nbr_idx[i]], :])
        varex[i] = np.sum(tsvd.explained_variance_ratio_)

        # calculate the distances from embedded i to the other embedded points
        for j in range(1, embedded_nbrs.shape[0]):
            embedded_dist[i, j - 1] = l2dist(embedded_nbrs[0, :], embedded_nbrs[j, :])
    return sort_neighbors(nbr_idx, embedded_dist), varex


def center(Y: np.ndarray):
    """Center the data in Y."""
    ndim = Y.shape[1]
    for d in range(ndim):
        Yd = Y[:, d]
        Y[:, d] = Yd - np.mean(Yd)


def setup_opt(
    nobs, learning_rate=1.0, opt="adam", optargs: dict | None = None
) -> OptimizerProtocol:
    """Setup the optimizer."""
    if optargs is None:
        optargs = {"decay_alpha": True}
    return create_opt(nobs, opt, optargs, learning_rate=learning_rate)


def knn_pca(
    X: np.ndarray,
    knn_idx: np.ndarray,
    knn_dist: np.ndarray,
    n_components: int | None = None,
    *,
    random_state: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Keep the same number of non-self neighbors across optional PCA."""
    if n_components is None:
        return X, knn_idx, knn_dist
    if min(X.shape) <= n_components:
        log.info(
            "Requested PCA with n_components=%d is not possible, skipping", n_components
        )
        return X, knn_idx, knn_dist

    X = pca_reduce(X, n_components=n_components, random_state=random_state)
    log.info("Calculating new nearest neighbor data after PCA reduction")
    pca_nn = calculate_exact_neighbors(
        data=X, metric="euclidean", n_neighbors=knn_idx.shape[1], include_self=False
    )
    return X, pca_nn.idx, pca_nn.require_distances()


def knn_init(
    X: np.ndarray,
    knn_idx: np.ndarray,
    knn_dist: np.ndarray,
    init: np.ndarray | Literal["pca", "rand", "spectral", "gspectral"],
    random_state: int,
    init_scale: float | Literal["knn"] | None,
) -> np.ndarray:
    """Initialize the embedding. If init is a string, use the corresponding method to
    initialize the embedding. If it is an array, use it as the initial embedding. If
    init_scale = "knn", use the mean of the knn distances as the scale for the
    initialization."""
    if isinstance(init_scale, str) and init_scale == "knn":
        init_scale = np.mean(knn_dist)
        log.info("Using knn distance mean for init_scale: %f", init_scale)
    return standard_neighbor_init(
        init,
        nobs=knn_idx.shape[0],
        random_state=random_state,
        knn_idx=knn_idx,
        X=X,
        init_scale=init_scale,
    )


def symmetrize_nn(
    nbr_idx: np.ndarray,
    nbr_dist: np.ndarray,
    symmetrize: Symmetrize = "or",
) -> csr_matrix:
    """Retain every distinct neighbor, even at distance zero."""
    return neighbor_graph(nbr_idx, nbr_dist, symmetrize, exclude_self=True)


def symmetrized_random_neighbors(
    X: np.ndarray,
    n_samples: int,
    nnbr_dist_strategy: NonNeighborStrategy | None,
    symmetrize: Symmetrize = "or",
) -> csr_matrix:
    """Create a symmetrized random non-neighbors graph. If nnbr_dist_strategy is
    "localmean", the distance to all neighbors is set as the mean of the neighbors of
    that item. If it is "mean", the global mean distance is used. If it is "raw", the
    raw distances are retained. This allows for experimentation around how accurate
    non-neighbor distances need to be."""
    rnbrs = random_neighbors(
        X, n_neighbors=n_samples, distance="euclidean", random_state=42
    )
    rnbrs_idx = rnbrs.idx
    rnbrs_dist = rnbrs.require_distances()
    if nnbr_dist_strategy is not None:
        if nnbr_dist_strategy == "localmean":
            rnbrs_dist = np.mean(rnbrs_dist, axis=1)[:, np.newaxis].repeat(
                rnbrs_dist.shape[1], axis=1
            )
        elif nnbr_dist_strategy == "mean":
            rnbrs_dist = np.full_like(rnbrs_dist, np.mean(rnbrs_dist))

    return symmetrize_nn(rnbrs_idx, rnbrs_dist, symmetrize=symmetrize)


def random_neighbors_init(
    X: np.ndarray,
    n_random_neighbors: int,
    nnbr_dist_strategy: NonNeighborStrategy | None,
    symmetrize: Symmetrize = "or",
) -> csr_matrix:
    """Create a random non-neighbors graph. If nnbr_dist_strategy is "localmean", the
    distance to all neighbors is set as the mean of the neighbors of that item. If it is
    "mean", the global mean distance is used. If it is "raw", the raw distances are
    retained. If n_random_neighbors is 0, return an empty graph."""
    if n_random_neighbors == 0:
        log.info("Using dynamically allocated random neighbors only")
        nobs = X.shape[0]
        return csr_matrix((nobs, nobs), dtype=np.float32)
    log.info("Using %d pre-allocated random non-neighbors graph", n_random_neighbors)
    return symmetrized_random_neighbors(
        X, n_random_neighbors, nnbr_dist_strategy, symmetrize=symmetrize
    )


def _fixed_negative_rows(
    graph: csr_matrix,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Give fixed pairs a stable order independent of the dynamic draw stream."""
    ptr = graph.indptr
    if not graph.nnz:
        return ptr, graph.indices, graph.data

    # Sparse rows are sorted by column. Shuffle once so a small budget
    # doesn't systematically favor low point IDs. Keep distances paired.
    rng = np.random.default_rng(0)
    order = np.arange(graph.nnz)
    for start, stop in zip(ptr[:-1], ptr[1:], strict=True):
        rng.shuffle(order[start:stop])
    return ptr, graph.indices[order], graph.data[order]


@numba.njit(inline="always")
def _log_cosh_gradient(dij: float, rij: float, t: float, eps: float) -> float:
    """Use the bounded derivative directly to avoid overflow at large distances."""
    return t * np.tanh(t * (dij - rij)) / (dij + eps)


@numba.njit(fastmath=True, parallel=True)
def _sample_negatives(
    X: np.ndarray,
    Y: np.ndarray,
    ptr: np.ndarray,
    fixed: tuple[np.ndarray, np.ndarray, np.ndarray],
    n_samples: int,
    rng_state: np.ndarray,
    eps: float,
    grads: np.ndarray,
    isometric: bool = False,
    t: float | None = None,
    radii: np.ndarray | None = None,
    repulsion_strength: float | None = None,
    normalize_grad: bool = False,
):
    """Repeated targets and self draws still consume a dynamic attempt."""
    nobs, ndim = Y.shape
    fixed_ptr, indices, distances = fixed
    for i in prange(nobs):
        degree = ptr[i + 1] - ptr[i]
        budget = min(degree * n_samples, nobs - 1)
        weight = 1.0
        if repulsion_strength is not None and budget:
            # Both counts include self draws and inactive pairs, even when screened.
            weight = min(degree * repulsion_strength, nobs - 1) / budget
        start, stop = fixed_ptr[i], fixed_ptr[i + 1]
        Yi = Y[i]
        active = 0
        for offset in range(budget):
            if offset < stop - start:
                j = indices[start + offset]
                rij = distances[start + offset]
                dij = euclidean(Yi, Y[j])
            else:
                j = tau_rand_int(rng_state[i]) % nobs
                if i == j:
                    continue
                d2 = rdist(Yi, Y[j])
                if radii is not None:
                    # By the triangle inequality X[i] and X[j] are at most
                    # this far apart. Fixed targets can use other distances.
                    upper = radii[i] + radii[j]
                    if d2 >= upper * upper:
                        continue
                rij = euclidean(X[i], X[j])
                dij = np.sqrt(d2)

            if isometric and dij >= rij:
                continue
            if normalize_grad:
                active += 1
            if t is None:
                grad_coeff = weight * ((dij - rij) / (dij + eps))
            else:
                grad_coeff = _log_cosh_gradient(dij, rij, t, eps)
            Yj = Y[j]
            for d in range(ndim):
                grads[i, d] += grad_coeff * (Yi[d] - Yj[d])

        if normalize_grad and degree:
            # This row now includes both neighbor and sampled contributions.
            denom = degree + weight * active
            for d in range(ndim):
                grads[i, d] /= denom


def lcmmds(
    X: np.ndarray,
    knn_idx: np.ndarray,
    knn_dist: np.ndarray,
    n_epochs: int = 500,
    init: np.ndarray | Literal["pca", "rand", "spectral", "gspectral"] = "spectral",
    n_samples: int = 5,
    sample_strategy: Literal["unif", "inc", "dec"] | None = None,
    random_state: int = 42,
    learning_rate: float = 1.0,
    opt: str = "adam",
    optargs: dict | None = None,
    symmetrize: Symmetrize = "or",
    init_scale: float | Literal["knn"] | None = 10.0,
    pca: int | None = None,
    eps: float = 1e-10,
    n_random_neighbors: int = 0,
    nnbr_dist_strategy: NonNeighborStrategy = "dynamic",
    nbr_dist_strategy: Literal["localmean", "mean", "raw"] | None = None,
    tnbr: float = 1.0,
    tnnbr: float = 1.0,
) -> np.ndarray:
    """MMDS with a log-cosh loss function."""
    nobs = X.shape[0]

    optimizer = setup_opt(nobs, learning_rate, opt, optargs)

    rng_state = setup_rngn(nobs, random_state)

    X, knn_idx, knn_dist = knn_pca(
        X, knn_idx, knn_dist, n_components=pca, random_state=random_state
    )

    Y = knn_init(X, knn_idx, knn_dist, init, random_state, init_scale)

    nbr_graph = symmetrize_nn(knn_idx, knn_dist, symmetrize=symmetrize)

    samples = create_sample_plan(n_samples, n_epochs, strategy=sample_strategy)

    rnbr_graph = random_neighbors_init(
        X, n_random_neighbors, nnbr_dist_strategy, symmetrize
    )

    if nbr_dist_strategy is None:
        nbr_dist_strategy = "raw"
    if nbr_dist_strategy == "localmean":
        nnz = np.diff(nbr_graph.indptr)
        row_means = np.array(nbr_graph.sum(axis=1)).flatten() / nnz
        nbr_graph.data = row_means[np.repeat(np.arange(nbr_graph.shape[0]), nnz)]
    elif nbr_dist_strategy == "mean":
        nbr_graph.data = np.full_like(nbr_graph.data, np.mean(nbr_graph.data))
    elif nbr_dist_strategy == "raw":
        pass
    else:
        raise ValueError(f"Unknown nbr_dist_strategy: {nbr_dist_strategy}")

    rng_state = setup_rngn(nobs, random_state)
    return _lcmmds(
        X,
        Y,
        n_epochs,
        optimizer,
        samples,
        rng_state,
        nbr_graph,
        rnbr_graph,
        eps,
        tnbr,
        tnnbr,
    )


def _lcmmds(
    X: np.ndarray,
    Y: np.ndarray,
    n_epochs: int,
    opt: OptimizerProtocol,
    samples: np.ndarray,
    rng_state: np.ndarray,
    nbr_graph: csr_matrix,
    rnbr_graph: csr_matrix,
    eps: float,
    tnbr: float,
    tnnbr: float,
) -> np.ndarray:
    nobs, ndim = Y.shape
    graph_j, graph_dist, ptr = nbr_graph.indices, nbr_graph.data, nbr_graph.indptr
    fixed = _fixed_negative_rows(rnbr_graph)

    for n in range(n_epochs):
        grads = np.zeros((nobs, ndim), dtype=np.float32)
        _glcmmds_nbrs(Y, graph_j, graph_dist, ptr, eps, tnbr, grads)
        _sample_negatives(X, Y, ptr, fixed, samples[n], rng_state, eps, grads, t=tnnbr)

        Y = opt.opt(Y, grads, n, n_epochs)
        center(Y)

    return Y


@numba.jit(nopython=True, fastmath=True, parallel=True)
def _glcmmds_nbrs(
    Y: np.ndarray,
    graph_j: np.ndarray,
    graph_dist: np.ndarray,
    ptr: np.ndarray,
    eps: float,
    t: float,
    grads: np.ndarray,
):
    nobs, ndim = Y.shape
    for i in prange(nobs):
        Yi = Y[i]
        for edge in range(ptr[i], ptr[i + 1]):
            j = graph_j[edge]
            rij = graph_dist[edge]
            Yj = Y[j]

            dij = euclidean(Yi, Yj)
            grad_coeff = _log_cosh_gradient(dij, rij, t, eps)

            for d in range(ndim):
                grads[i, d] += grad_coeff * (Yi[d] - Yj[d])


@dataclass
class Lcmmds(InitMixin, KNNMixin, drnb.embed.base.Embedder):
    """Log-cosh Metric MMDS"""

    def embed_impl(
        self, x: np.ndarray, params: dict, ctx: EmbedContext | None = None
    ) -> EmbedResult:
        params = self.handle_precomputed_init(params)
        params = self.handle_precomputed_knn(x, params, ctx=ctx)

        log.info("Running LCMMDS")
        params["X"] = x
        embedded = lcmmds(**params)
        log.info("Embedding completed")

        return embedded


def skmmds(
    X: np.ndarray,
    knn_idx: np.ndarray,
    knn_dist: np.ndarray,
    n_epochs: int = 500,
    init: np.ndarray | Literal["pca", "rand", "spectral", "gspectral"] = "spectral",
    n_samples: int = 5,
    sample_strategy: Literal["unif", "inc", "dec"] | None = None,
    random_state: int = 42,
    learning_rate: float = 1.0,
    opt: str = "adam",
    optargs: dict | None = None,
    symmetrize: Symmetrize = "or",
    init_scale: float | Literal["knn"] | None = 10.0,
    pca: int | None = None,
    eps: float = 1e-10,
    n_random_neighbors: int = 0,
    nnbr_dist_strategy: NonNeighborStrategy = "dynamic",
    nbr_dist_strategy: Literal["localmean", "mean", "raw"] | None = None,
) -> np.ndarray:
    """Stochastic k-Metric Multidimensional Scaling"""
    nobs = X.shape[0]

    optimizer = setup_opt(nobs, learning_rate, opt, optargs)

    rng_state = setup_rngn(nobs, random_state)

    X, knn_idx, knn_dist = knn_pca(
        X, knn_idx, knn_dist, n_components=pca, random_state=random_state
    )

    Y = knn_init(X, knn_idx, knn_dist, init, random_state, init_scale)

    nbr_graph = symmetrize_nn(knn_idx, knn_dist, symmetrize=symmetrize)

    samples = create_sample_plan(n_samples, n_epochs, strategy=sample_strategy)

    rnbr_graph = random_neighbors_init(
        X, n_random_neighbors, nnbr_dist_strategy, symmetrize
    )

    if nbr_dist_strategy is None:
        nbr_dist_strategy = "raw"
    if nbr_dist_strategy == "localmean":
        nnz = np.diff(nbr_graph.indptr)
        row_means = np.array(nbr_graph.sum(axis=1)).flatten() / nnz
        nbr_graph.data = row_means[np.repeat(np.arange(nbr_graph.shape[0]), nnz)]
    elif nbr_dist_strategy == "mean":
        nbr_graph.data = np.full_like(nbr_graph.data, np.mean(nbr_graph.data))
    elif nbr_dist_strategy == "raw":
        pass
    else:
        raise ValueError(f"Unknown nbr_dist_strategy: {nbr_dist_strategy}")

    rng_state = setup_rngn(nobs, random_state)
    return _skmmds(
        X,
        Y,
        n_epochs,
        optimizer,
        samples,
        rng_state,
        nbr_graph,
        rnbr_graph,
        eps,
    )


def _skmmds(
    X: np.ndarray,
    Y: np.ndarray,
    n_epochs: int,
    opt: OptimizerProtocol,
    samples: np.ndarray,
    rng_state: np.ndarray,
    nbr_graph: csr_matrix,
    rnbr_graph: csr_matrix,
    eps: float,
) -> np.ndarray:
    nobs, ndim = Y.shape
    graph_j, graph_dist, ptr = nbr_graph.indices, nbr_graph.data, nbr_graph.indptr
    fixed = _fixed_negative_rows(rnbr_graph)

    for n in range(n_epochs):
        grads = np.zeros((nobs, ndim), dtype=np.float32)
        _skmmds_nbrs(Y, graph_j, graph_dist, ptr, eps, grads)
        _sample_negatives(X, Y, ptr, fixed, samples[n], rng_state, eps, grads)

        Y = opt.opt(Y, grads, n, n_epochs)
        center(Y)

    return Y


@numba.jit(nopython=True, fastmath=True, parallel=True)
def _skmmds_nbrs(
    Y: np.ndarray,
    graph_j: np.ndarray,
    graph_dist: np.ndarray,
    ptr: np.ndarray,
    eps: float,
    grads: np.ndarray,
):
    nobs, ndim = Y.shape
    for i in prange(nobs):
        Yi = Y[i]
        for edge in range(ptr[i], ptr[i + 1]):
            j = graph_j[edge]
            rij = graph_dist[edge]
            Yj = Y[j]

            dij = euclidean(Yi, Yj)
            grad_coeff = (dij - rij) / (dij + eps)

            for d in range(ndim):
                grads[i, d] += grad_coeff * (Yi[d] - Yj[d])


@dataclass
class Skmmds(InitMixin, KNNMixin, drnb.embed.base.Embedder):
    """Stochastic k-Metric Multidimensional Scaling.

    Fit the distances of both nearest neighbors and sampled pairs.
    """

    def embed_impl(
        self, x: np.ndarray, params: dict, ctx: EmbedContext | None = None
    ) -> EmbedResult:
        params = self.handle_precomputed_init(params)
        params = self.handle_precomputed_knn(x, params, ctx=ctx)

        log.info("Running SKMMDS")
        params["X"] = x
        embedded = skmmds(**params)
        log.info("Embedding completed")

        return embedded


### SIKMMDS


@numba.njit
def _centroid_radii(X: np.ndarray, centroid: np.ndarray) -> np.ndarray:
    """Upper bounds on distances from a common center, without a centered copy."""
    radii = np.empty(X.shape[0], dtype=np.float64)
    # Leave near-equalities to the original float32 distance calculation.
    margin = 1.0 + 4.0 * X.shape[1] * np.finfo(np.float32).eps
    for i in range(X.shape[0]):
        radii[i] = margin * euclidean(X[i], centroid)
    return radii


def _sikmmds_plans(
    n_epochs: int,
    n_samples: int | np.ndarray,
    sample_strategy: Literal["unif", "inc", "dec"] | None,
    repulsion_strength: float | np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Resolve negative attempts and optional strengths before fitting."""
    samples = np.asarray(n_samples)
    if samples.dtype.kind not in "iu" or np.any(samples < 0):
        raise ValueError("n_samples must contain nonnegative integers")
    if samples.ndim == 0:
        samples = create_sample_plan(samples.item(), n_epochs, strategy=sample_strategy)
    elif sample_strategy is not None:
        raise ValueError("Omit sample_strategy with per-epoch n_samples")
    elif samples.shape != (n_epochs,):
        raise ValueError("n_samples must contain one integer per epoch")
    else:
        samples = samples.astype(np.int64, copy=False)

    if repulsion_strength is None:
        return samples, None

    strengths = np.asarray(repulsion_strength)
    if strengths.shape not in ((), (n_epochs,)):
        raise ValueError("repulsion_strength must be a scalar or one value per epoch")
    if (
        strengths.dtype.kind not in "iuf"
        or not np.isfinite(strengths).all()
        or np.any(strengths < 0)
    ):
        raise ValueError("repulsion_strength must be finite and nonnegative")
    if np.any((samples == 0) & (strengths > 0)):
        raise ValueError("Positive repulsion_strength requires positive n_samples")
    return samples, np.broadcast_to(strengths.astype(float, copy=False), (n_epochs,))


def sikmmds(
    X: np.ndarray,
    knn_idx: np.ndarray,
    knn_dist: np.ndarray,
    n_epochs: int = 500,
    init: np.ndarray
    | Literal["pca", "rand", "spectral", "gspectral", "landmark"] = "spectral",
    n_samples: int | np.ndarray = 5,
    sample_strategy: Literal["unif", "inc", "dec"] | None = None,
    random_state: int = 42,
    learning_rate: float | Literal["knn"] = 1.0,
    opt: str = "adam",
    optargs: dict | None = None,
    symmetrize: Symmetrize = "or",
    init_scale: float | Literal["auto", "knn"] | None = "auto",
    pca: int | None = None,
    eps: float = 1e-10,
    n_random_neighbors: int = 0,
    nnbr_dist_strategy: NonNeighborStrategy = "dynamic",
    nbr_dist_strategy: Literal["localmean", "mean", "raw"] | None = None,
    repulsion_strength: float | np.ndarray | None = None,
    n_landmarks: int = 8,
    normalize_grad: bool = False,
) -> np.ndarray:
    """Stochastic Isometric k-Metric Multidimensional Scaling.

    `init="landmark"` uses Landmark Isomap with `n_landmarks` farthest-first
    points on the weighted neighbor graph after optional PCA. The graph
    must be connected when treated as undirected. The default
    `init_scale="auto"` preserves graph distance units for landmarks
    and scales every other start to a maximum absolute coordinate of 10.
    Pass `None` to skip scaling, a number for a specific maximum, or
    `"knn"` for the mean neighbor distance.

    `learning_rate="knn"` sets the initial learning rate to the mean directed
    neighbor distance after optional PCA, before graph symmetrization or
    distance overrides. It is independent of `init_scale`. The default is 1.0.

    `n_samples` sets the number of negative attempts per neighbor. Pass a
    nonnegative integer with an optional `sample_strategy`, or an array of
    one nonnegative integer per epoch with no strategy.

    `repulsion_strength` sets the equivalent number of unit-weight attempts
    per neighbor. Pass a finite nonnegative scalar or one such value per epoch.
    The default (`None`) gives every attempt weight one. For example,
    `n_samples=1, repulsion_strength=5` gives each attempt weight five
    when neither count hits the per-point cap of N - 1. Positive strength
    requires at least one attempt. Fixed and fresh targets share the weight.
    With fresh draws at a given strength, changing the sample count changes
    the variance while preserving the expected repulsive gradient before
    normalization. With fixed targets it can also change which pairs are used.

    `normalize_grad=True` divides each point's total gradient by its neighbor
    count plus the summed weight of sampled pairs that repel it. The divisor
    depends on the draws, so the expected normalized gradient can change
    with the sample count. Normalization happens before any optimizer.
    For Nesterov momentum, set `opt="mom"` and include `nesterov=True` in
    `optargs`. Both options default to False.

    For high-dimensional inputs, the triangle inequality lets us skip ambient
    distances when a sampled pair is already too far apart to repel.
    """
    samples, strengths = _sikmmds_plans(
        n_epochs, n_samples, sample_strategy, repulsion_strength
    )
    nobs = X.shape[0]

    rng_state = setup_rngn(nobs, random_state)

    X, knn_idx, knn_dist = knn_pca(
        X, knn_idx, knn_dist, n_components=pca, random_state=random_state
    )

    if isinstance(learning_rate, str):
        if learning_rate != "knn":
            raise ValueError('learning_rate must be a number or "knn"')
        learning_rate = float(np.mean(knn_dist))
        log.info("Using knn distance mean for learning_rate: %f", learning_rate)
    optimizer = setup_opt(nobs, learning_rate, opt, optargs)

    nbr_graph = symmetrize_nn(knn_idx, knn_dist, symmetrize=symmetrize)

    if isinstance(init, str) and init == "landmark":
        init = landmark_isomap_init(nbr_graph, n_landmarks, random_state)
        if init_scale == "auto":
            init_scale = None
    elif init_scale == "auto":
        init_scale = 10.0
    Y = knn_init(X, knn_idx, knn_dist, init, random_state, init_scale)

    rnbr_graph = random_neighbors_init(
        X, n_random_neighbors, nnbr_dist_strategy, symmetrize
    )

    rng_state = setup_rngn(nobs, random_state)

    if nbr_dist_strategy is None:
        nbr_dist_strategy = "raw"
    if nbr_dist_strategy == "localmean":
        nnz = np.diff(nbr_graph.indptr)
        row_means = np.array(nbr_graph.sum(axis=1)).flatten() / nnz
        nbr_graph.data = row_means[np.repeat(np.arange(nbr_graph.shape[0]), nnz)]
    elif nbr_dist_strategy == "mean":
        nbr_graph.data = np.full_like(nbr_graph.data, np.mean(nbr_graph.data))
    elif nbr_dist_strategy == "raw":
        pass
    else:
        raise ValueError(f"Unknown nbr_dist_strategy: {nbr_dist_strategy}")

    return _sikmmds(
        X,
        Y,
        n_epochs,
        optimizer,
        samples,
        rng_state,
        nbr_graph,
        rnbr_graph,
        eps,
        strengths,
        normalize_grad=normalize_grad,
    )


def _sikmmds(
    X: np.ndarray,
    Y: np.ndarray,
    n_epochs: int,
    opt: OptimizerProtocol,
    samples: np.ndarray,
    rng_state: np.ndarray,
    nbr_graph: csr_matrix,
    rnbr_graph: csr_matrix,
    eps: float,
    strengths: np.ndarray | None = None,
    normalize_grad: bool = False,
) -> np.ndarray:
    nobs, ndim = Y.shape
    graph_j, graph_dist, ptr = nbr_graph.indices, nbr_graph.data, nbr_graph.indptr
    fixed = _fixed_negative_rows(rnbr_graph)
    radii = None
    if X.shape[1] >= _MIN_DIM_FOR_DISTANCE_BOUND and samples.size:
        max_budget = np.minimum(np.diff(ptr) * samples.max(), nobs - 1)
        if np.any(max_budget > np.diff(fixed[0])):
            radii = _centroid_radii(X, X.mean(axis=0, dtype=np.float64))

    for n in range(n_epochs):
        grads = np.zeros((nobs, ndim), dtype=np.float32)
        _skmmds_nbrs(Y, graph_j, graph_dist, ptr, eps, grads)
        _sample_negatives(
            X,
            Y,
            ptr,
            fixed,
            samples[n],
            rng_state,
            eps,
            grads,
            isometric=True,
            radii=radii,
            repulsion_strength=None if strengths is None else strengths[n],
            normalize_grad=normalize_grad,
        )

        Y = opt.opt(Y, grads, n, n_epochs)
        center(Y)

    return Y


@dataclass
class Sikmmds(InitMixin, KNNMixin, drnb.embed.base.Embedder):
    """Stochastic Isometric k-Metric Multidimensional Scaling.

    Fit nearest-neighbor distances. For sampled pairs, the ambient distance
    is a lower bound, so only pairs that are too close repel each other.
    """

    def embed_impl(
        self, x: np.ndarray, params: dict, ctx: EmbedContext | None = None
    ) -> EmbedResult:
        params = self.handle_precomputed_init(params)
        params = self.handle_precomputed_knn(x, params, ctx=ctx)

        log.info("Running SIKMMDS")
        params["X"] = x
        embedded = sikmmds(**params)
        log.info("Embedding completed")

        return embedded


# RSIKMMDS


def rsikmmds(
    X: np.ndarray,
    knn_idx: np.ndarray,
    knn_dist: np.ndarray,
    n_epochs: int = 500,
    init: np.ndarray | Literal["pca", "rand", "spectral", "gspectral"] = "spectral",
    n_samples: int = 5,
    sample_strategy: Literal["unif", "inc", "dec"] | None = None,
    random_state: int = 42,
    learning_rate: float = 1.0,
    opt: str = "adam",
    optargs: dict | None = None,
    symmetrize: Symmetrize = "or",
    init_scale: float | Literal["knn"] | None = 10.0,
    pca: int | None = None,
    eps: float = 1e-10,
    scale_dist: bool = False,
    local_pca: bool = False,
    far_weight: float = 1.0,
    iso_nbrs: tuple[float, float] | bool = False,
    iso_nnbrs: tuple[float, float] | bool = True,
    lc_nbrs: float | tuple[float, float] | None = None,
    lc_nnbrs: float | tuple[float, float] | None = None,
    plot_high: bool = False,
    plot_low: bool = False,
) -> np.ndarray:
    """Radius Stochastic Isometric k-Metric Multidimensional Scaling"""

    nobs = X.shape[0]

    optimizer = setup_opt(nobs, learning_rate, opt, optargs)

    rng_state = setup_rngn(nobs, random_state)

    X, knn_idx, knn_dist = knn_pca(
        X, knn_idx, knn_dist, n_components=pca, random_state=random_state
    )

    Y = knn_init(X, knn_idx, knn_dist, init, random_state, init_scale)

    if plot_high:
        ncols = 3 if local_pca else 1
        _, grid = plt.subplots(
            nrows=1, ncols=ncols, figsize=(4 * ncols, 4), squeeze=False
        )
        axes = grid[0]
        sns.histplot(
            knn_dist.flatten(),
            ax=axes[0],
        )
        axes[0].set_title("Ambient Neighbor Distances")

    if local_pca:
        ((lknn_idx, lknn_dist), varex) = embedded_nbr_dist(
            X, knn_idx, n_components=2, algorithm="arpack", random_state=random_state
        )
        log.info("Mean variances explained of local PCA: %f", np.mean(varex))
        if plot_high:
            sns.histplot(lknn_dist.flatten(), ax=axes[1])
            axes[1].set_title(
                f"LPCA Neighbor Distances varex={np.mean(varex) * 100.0:.2f}%"
            )
            sns.scatterplot(
                x=knn_dist.ravel(), y=lknn_dist.ravel(), ax=axes[2], s=8.0, alpha=0.5
            )
            axes[2].set_title("LPCA v Ambient Neighbor Distances")
            axes[2].set_xlabel("Ambient Neighbor Distances")
            axes[2].set_ylabel("LPCA Neighbor Distances")
            plt.tight_layout()
            plt.show()
        knn_idx, knn_dist = lknn_idx, lknn_dist

    if scale_dist:
        knn_dist = knn_dist / np.max(knn_dist)

    nbr_graph = symmetrize_nn(knn_idx, knn_dist, symmetrize=symmetrize)

    samples = create_sample_plan(n_samples, n_epochs, strategy=sample_strategy)

    Y = _rsikmmds(
        Y,
        n_epochs,
        optimizer,
        samples,
        rng_state,
        nbr_graph,
        eps,
        far_weight,
        iso_nbrs,
        iso_nnbrs,
        lc_nbrs,
        lc_nnbrs,
    )

    if plot_low:
        _, axes = plt.subplots(nrows=1, ncols=3, figsize=(4 * 3, 4))

        Ydist = neighbor_distances(Y, knn_idx)

        sns.scatterplot(
            x=knn_dist.ravel(), y=Ydist.ravel(), ax=axes[0], s=8.0, alpha=0.5
        )
        axes[0].set_title("Low v High Neighbor Distances")
        axes[0].set_xlabel("High D Neighbor Distances")
        axes[0].set_ylabel("Low D Neighbor Distances")

        sns.histplot(Ydist.ravel(), ax=axes[1])
        axes[1].set_title("Embedded Neighbor Distances")

        sns.histplot(
            calculate_exact_neighbors(Y, n_neighbors=knn_dist.shape[1] + 1)
            .require_distances()[:, 1:]
            .flatten(),
            ax=axes[2],
        )
        axes[2].set_title("LowD Neighbor Distances")

        plt.tight_layout()
        plt.show()

    return Y


def _rsikmmds(
    Y: np.ndarray,
    n_epochs: int,
    opt: OptimizerProtocol,
    samples: np.ndarray,
    rng_state: np.ndarray,
    nbr_graph: csr_matrix,
    eps: float,
    far_weight: float,
    iso_nbrs: tuple[float, float] | bool = False,
    iso_nnbrs: tuple[float, float] | bool = True,
    lc_nbrs: float | tuple[float, float] | None = None,
    lc_nnbrs: float | tuple[float, float] | None = None,
) -> np.ndarray:
    nobs, ndim = Y.shape
    graph_j, graph_dist, ptr = nbr_graph.indices, nbr_graph.data, nbr_graph.indptr
    radii = nbr_graph.max(axis=1).toarray().flatten()
    if lc_nbrs is not None:
        if isinstance(lc_nbrs, tuple):
            nbr_func = _create_glcmmds_nbrs2(*lc_nbrs)
        elif iso_nbrs:
            nbr_func = _create_glcmmds_iso_nbrs(lc_nbrs)
        else:
            nbr_func = _create_glcmmds_nbrs(lc_nbrs)
    else:
        if iso_nbrs:
            nbr_func = _rsikmmds_nbrs
        else:
            nbr_func = _skmmds_nbrs
    if lc_nnbrs is not None:
        if isinstance(lc_nnbrs, tuple):
            nnbr_func = _create_glcmmds_nnbrs2(*lc_nnbrs)
        elif iso_nnbrs:
            nnbr_func = _create_glcmmds_iso_nnbrs(lc_nnbrs)
        else:
            nnbr_func = _create_glcmmds_nnbrs(lc_nnbrs)
    else:
        if iso_nnbrs:
            nnbr_func = _rsikmmds_non_nbrs
        else:
            nnbr_func = _rskmmds_non_nbrs

    for n in range(n_epochs):
        grads = np.zeros((nobs, ndim), dtype=np.float32)
        nbr_func(Y, graph_j, graph_dist, ptr, eps, grads)
        if np.any(np.isnan(grads)):
            raise ValueError(f"NaNs in nbr gradient epoch {n}")
        nnbr_func(radii, Y, samples[n], ptr, rng_state, eps, far_weight, grads)
        if np.any(np.isnan(grads)):
            raise ValueError(f"NaNs in nnbr gradient epoch {n}")
        Y = opt.opt(Y, grads, n, n_epochs)
        if np.any(np.isnan(Y)):
            raise ValueError(f"NaNs in Y epoch {n}")
        center(Y)

    return Y


def _create_glcmmds_nbrs2(delta1: float, delta2: float) -> Callable:
    t1 = 1.2311 / delta1
    t2 = 1.2311 / delta2

    @numba.jit(nopython=True, fastmath=True, parallel=True)
    def _glcmmds_nbrs(
        Y: np.ndarray,
        graph_j: np.ndarray,
        graph_dist: np.ndarray,
        ptr: np.ndarray,
        eps: float,
        grads: np.ndarray,
    ):
        nobs, ndim = Y.shape
        for i in prange(nobs):
            Yi = Y[i]
            for edge in range(ptr[i], ptr[i + 1]):
                j = graph_j[edge]
                rij = graph_dist[edge]
                Yj = Y[j]

                dij = euclidean(Yi, Yj)
                (t, delta) = (t2, delta2) if dij < rij else (t1, delta1)
                grad_coeff = -2.0 * delta * np.tanh(t * (rij - dij)) / (dij + eps)

                for d in range(ndim):
                    grads[i, d] += grad_coeff * (Yi[d] - Yj[d])

    return _glcmmds_nbrs


def _create_glcmmds_nbrs(delta: float) -> Callable:
    t = 1.2311 / delta
    delta2 = -2.0 * delta

    @numba.jit(nopython=True, fastmath=True, parallel=True)
    def _glcmmds_nbrs(
        Y: np.ndarray,
        graph_j: np.ndarray,
        graph_dist: np.ndarray,
        ptr: np.ndarray,
        eps: float,
        grads: np.ndarray,
    ):
        nobs, ndim = Y.shape
        for i in prange(nobs):
            Yi = Y[i]
            for edge in range(ptr[i], ptr[i + 1]):
                j = graph_j[edge]
                rij = graph_dist[edge]
                Yj = Y[j]

                dij = euclidean(Yi, Yj)
                grad_coeff = delta2 * np.tanh(t * (rij - dij)) / (dij + eps)
                # grad_coeff = delta2 / (dij + eps)

                for d in range(ndim):
                    grads[i, d] += grad_coeff * (Yi[d] - Yj[d])

    return _glcmmds_nbrs


def _create_glcmmds_iso_nbrs(delta: float) -> Callable:
    t = 1.2311 / delta
    delta2 = -2.0 * delta

    @numba.jit(nopython=True, fastmath=True, parallel=True)
    def _glcmmds_iso_nbrs(
        Y: np.ndarray,
        graph_j: np.ndarray,
        graph_dist: np.ndarray,
        ptr: np.ndarray,
        eps: float,
        grads: np.ndarray,
    ):
        nobs, ndim = Y.shape
        for i in prange(nobs):
            Yi = Y[i]
            for edge in range(ptr[i], ptr[i + 1]):
                j = graph_j[edge]
                rij = graph_dist[edge]
                Yj = Y[j]

                dij = euclidean(Yi, Yj)
                if dij < rij:
                    continue
                grad_coeff = delta2 * np.tanh(t * (rij - dij)) / (dij + eps)
                # grad_coeff = delta2 / (dij + eps)

                for d in range(ndim):
                    grads[i, d] += grad_coeff * (Yi[d] - Yj[d])

    return _glcmmds_iso_nbrs


def _create_glcmmds_iso_nnbrs(delta: float) -> Callable:
    t = 1.2311 / delta
    delta2 = -2.0 * delta

    @numba.jit(nopython=True, fastmath=True, parallel=True)
    def _glcmmds_non_nbrs(
        radii: np.ndarray,
        Y: np.ndarray,
        n_samples: int,
        ptr: np.ndarray,
        rng_state: np.ndarray,
        eps: float,
        far_weight: float,
        grads: np.ndarray,
    ):
        nobs, ndim = Y.shape
        nobs_minus_1 = nobs - 1

        for i in prange(nobs):
            n_nbr_edges = ptr[i + 1] - ptr[i]
            n_nnbr_edges_to_sample = n_nbr_edges * n_samples
            ri = radii[i]
            n_nnbr_edges_to_sample = min(n_nnbr_edges_to_sample, nobs_minus_1)
            Yi = Y[i]
            for _ in range(n_nnbr_edges_to_sample):
                j = tau_rand_int(rng_state[i]) % nobs
                if i == j:
                    continue
                Yj = Y[j]

                rij = far_weight * (ri + radii[j])
                dij = euclidean(Yi, Yj)

                if dij >= rij:
                    continue

                grad_coeff = delta2 * np.tanh(t * (rij - dij)) / (dij + eps)
                # grad_coeff = delta2 / (dij + eps)
                for d in range(ndim):
                    grads[i, d] += grad_coeff * (Yi[d] - Yj[d])

    return _glcmmds_non_nbrs


def _create_glcmmds_nnbrs(delta: float) -> Callable:
    t = 1.2311 / delta
    delta2 = -2.0 * delta

    @numba.jit(nopython=True, fastmath=True, parallel=True)
    def _glcmmds_non_nbrs(
        radii: np.ndarray,
        Y: np.ndarray,
        n_samples: int,
        ptr: np.ndarray,
        rng_state: np.ndarray,
        eps: float,
        far_weight: float,
        grads: np.ndarray,
    ):
        nobs, ndim = Y.shape
        nobs_minus_1 = nobs - 1

        for i in prange(nobs):
            n_nbr_edges = ptr[i + 1] - ptr[i]
            n_nnbr_edges_to_sample = n_nbr_edges * n_samples
            ri = radii[i]
            n_nnbr_edges_to_sample = min(n_nnbr_edges_to_sample, nobs_minus_1)
            Yi = Y[i]
            for _ in range(n_nnbr_edges_to_sample):
                j = tau_rand_int(rng_state[i]) % nobs
                if i == j:
                    continue
                Yj = Y[j]

                rij = far_weight * (ri + radii[j])
                dij = euclidean(Yi, Yj)

                grad_coeff = delta2 * np.tanh(t * (rij - dij)) / (dij + eps)
                # grad_coeff = delta2 / (dij + eps)
                for d in range(ndim):
                    grads[i, d] += grad_coeff * (Yi[d] - Yj[d])

    return _glcmmds_non_nbrs


def _create_glcmmds_nnbrs2(delta1: float, delta2: float) -> Callable:
    t1 = 1.2311 / delta1
    t2 = 1.2311 / delta2

    @numba.jit(nopython=True, fastmath=True, parallel=True)
    def _glcmmds_non_nbrs(
        radii: np.ndarray,
        Y: np.ndarray,
        n_samples: int,
        ptr: np.ndarray,
        rng_state: np.ndarray,
        eps: float,
        far_weight: float,
        grads: np.ndarray,
    ):
        nobs, ndim = Y.shape
        nobs_minus_1 = nobs - 1

        for i in prange(nobs):
            n_nbr_edges = ptr[i + 1] - ptr[i]
            n_nnbr_edges_to_sample = n_nbr_edges * n_samples
            ri = radii[i]
            n_nnbr_edges_to_sample = min(n_nnbr_edges_to_sample, nobs_minus_1)
            Yi = Y[i]
            for _ in range(n_nnbr_edges_to_sample):
                j = tau_rand_int(rng_state[i]) % nobs
                if i == j:
                    continue
                Yj = Y[j]

                rij = far_weight * (ri + radii[j])
                dij = euclidean(Yi, Yj)
                (t, delta) = (t1, delta1) if dij < rij else (t2, delta2)

                grad_coeff = -2.0 * delta * np.tanh(t * (rij - dij)) / (dij + eps)
                for d in range(ndim):
                    grads[i, d] += grad_coeff * (Yi[d] - Yj[d])

    return _glcmmds_non_nbrs


@numba.jit(nopython=True, fastmath=True, parallel=True)
def _rsikmmds_nbrs(
    Y: np.ndarray,
    graph_j: np.ndarray,
    graph_dist: np.ndarray,
    ptr: np.ndarray,
    eps: float,
    grads: np.ndarray,
):
    nobs, ndim = Y.shape
    for i in prange(nobs):
        Yi = Y[i]
        for edge in range(ptr[i], ptr[i + 1]):
            j = graph_j[edge]
            rij = graph_dist[edge]
            Yj = Y[j]

            dij = euclidean(Yi, Yj)
            if dij < rij:
                continue

            grad_coeff = (dij - rij) / (dij + eps)
            for d in range(ndim):
                grads[i, d] += grad_coeff * (Yi[d] - Yj[d])


@numba.jit(nopython=True, fastmath=True, parallel=True)
def _rsikmmds_non_nbrs(
    radii: np.ndarray,
    Y: np.ndarray,
    n_samples: int,
    ptr: np.ndarray,
    rng_state: np.ndarray,
    eps: float,
    far_weight: float,
    grads: np.ndarray,
):
    nobs, ndim = Y.shape
    nobs_minus_1 = nobs - 1

    for i in prange(nobs):
        n_nbr_edges = ptr[i + 1] - ptr[i]
        n_nnbr_edges_to_sample = n_nbr_edges * n_samples
        ri = radii[i]
        n_nnbr_edges_to_sample = min(n_nnbr_edges_to_sample, nobs_minus_1)
        Yi = Y[i]
        for _ in range(n_nnbr_edges_to_sample):
            j = tau_rand_int(rng_state[i]) % nobs
            if i == j:
                continue
            Yj = Y[j]

            rij = far_weight * (ri + radii[j])
            dij = euclidean(Yi, Yj)

            if dij >= rij:
                continue

            grad_coeff = (dij - rij) / (dij + eps)
            for d in range(ndim):
                grads[i, d] += grad_coeff * (Yi[d] - Yj[d])


@numba.jit(nopython=True, fastmath=True, parallel=True)
def _rskmmds_non_nbrs(
    radii: np.ndarray,
    Y: np.ndarray,
    n_samples: int,
    ptr: np.ndarray,
    rng_state: np.ndarray,
    eps: float,
    far_weight: float,
    grads: np.ndarray,
):
    nobs, ndim = Y.shape
    nobs_minus_1 = nobs - 1

    for i in prange(nobs):
        n_nbr_edges = ptr[i + 1] - ptr[i]
        n_nnbr_edges_to_sample = n_nbr_edges * n_samples
        ri = radii[i]
        n_nnbr_edges_to_sample = min(n_nnbr_edges_to_sample, nobs_minus_1)
        Yi = Y[i]
        for _ in range(n_nnbr_edges_to_sample):
            j = tau_rand_int(rng_state[i]) % nobs
            if i == j:
                continue
            Yj = Y[j]

            rij = far_weight * (ri + radii[j])
            dij = euclidean(Yi, Yj)

            grad_coeff = (dij - rij) / (dij + eps)
            for d in range(ndim):
                grads[i, d] += grad_coeff * (Yi[d] - Yj[d])


@dataclass
class Rsikmmds(InitMixin, KNNMixin, drnb.embed.base.Embedder):
    """Radius Stochastic Isometric k-Metric Multidimensional Scaling"""

    def embed_impl(
        self, x: np.ndarray, params: dict, ctx: EmbedContext | None = None
    ) -> EmbedResult:
        params = self.handle_precomputed_init(params)
        params = self.handle_precomputed_knn(x, params, ctx=ctx)

        log.info("Running RSIKMMDS")
        params["X"] = x
        embedded = rsikmmds(**params)
        log.info("Embedding completed")

        return embedded


def mrsikmmds(
    X: np.ndarray,
    knn_idx: np.ndarray,
    knn_dist: np.ndarray,
    n_epochs: int = 500,
    init: np.ndarray | Literal["pca", "rand", "spectral", "gspectral"] = "spectral",
    n_samples: int = 5,
    sample_strategy: Literal["unif", "inc", "dec"] | None = None,
    random_state: int = 42,
    learning_rate: float = 1.0,
    opt: str = "adam",
    optargs: dict | None = None,
    symmetrize: Symmetrize = "or",
    init_scale: float | Literal["knn"] | None = 10.0,
    pca: int | None = None,
    eps: float = 1e-10,
) -> np.ndarray:
    """Multi-Radius Stochastic Isometric k-Metric Multidimensional Scaling"""
    nobs = X.shape[0]

    optimizer = setup_opt(nobs, learning_rate, opt, optargs)

    rng_state = setup_rngn(nobs, random_state)

    X, knn_idx, knn_dist = knn_pca(
        X, knn_idx, knn_dist, n_components=pca, random_state=random_state
    )

    Y = knn_init(
        X,
        knn_idx,
        knn_dist,
        init,
        random_state,
        init_scale,
    )

    nbr_graph = symmetrize_nn(knn_idx, knn_dist, symmetrize=symmetrize)

    samples = create_sample_plan(n_samples, n_epochs, strategy=sample_strategy)

    rnbrs = random_neighbors(X, n_neighbors=knn_idx.shape[1], distance="euclidean")
    radii = np.mean(rnbrs.require_distances(), axis=1)

    Y = _mrsikmmds(Y, n_epochs, optimizer, samples, rng_state, nbr_graph, radii, eps)

    return Y


def _mrsikmmds(
    Y: np.ndarray,
    n_epochs: int,
    opt: OptimizerProtocol,
    samples: np.ndarray,
    rng_state: np.ndarray,
    nbr_graph: csr_matrix,
    radii: np.ndarray,
    eps: float,
) -> np.ndarray:
    nobs, ndim = Y.shape
    graph_j, graph_dist, ptr = nbr_graph.indices, nbr_graph.data, nbr_graph.indptr
    lradii = nbr_graph.max(axis=1).toarray().flatten()

    for n in range(n_epochs):
        grads = np.zeros((nobs, ndim), dtype=np.float32)
        _skmmds_nbrs(Y, graph_j, graph_dist, ptr, eps, grads)
        _mrsikmmds_non_nbrs(radii, lradii, Y, samples[n], ptr, rng_state, eps, grads)

        Y = opt.opt(Y, grads, n, n_epochs)
        center(Y)

    return Y


@numba.jit(nopython=True, fastmath=True, parallel=True)
def _mrsikmmds_non_nbrs(
    radii: np.ndarray,
    lradii: np.ndarray,
    Y: np.ndarray,
    n_samples: int,
    ptr: np.ndarray,
    rng_state: np.ndarray,
    eps: float,
    grads: np.ndarray,
):
    nobs, ndim = Y.shape
    nobs_minus_1 = nobs - 1

    for i in prange(nobs):
        n_nbr_edges = ptr[i + 1] - ptr[i]
        n_nnbr_edges_to_sample = n_nbr_edges * n_samples
        ri = radii[i]
        lri = lradii[i]
        n_nnbr_edges_to_sample = min(n_nnbr_edges_to_sample, nobs_minus_1)
        Yi = Y[i]
        for _ in range(n_nnbr_edges_to_sample):
            j = tau_rand_int(rng_state[i]) % nobs
            if i == j:
                continue
            Yj = Y[j]

            rij = ri + radii[j]
            dij = euclidean(Yi, Yj)

            if dij >= rij:
                continue

            rij = 0.5 * (lri + lradii[j])
            grad_coeff = (dij - rij) / (dij + eps)
            for d in range(ndim):
                grads[i, d] += grad_coeff * (Yi[d] - Yj[d])


@dataclass
class Mrsikmmds(InitMixin, KNNMixin, drnb.embed.base.Embedder):
    """Multi-Radius Stochastic Isometric k-Metric Multidimensional Scaling"""

    def embed_impl(
        self, x: np.ndarray, params: dict, ctx: EmbedContext | None = None
    ) -> EmbedResult:
        params = self.handle_precomputed_init(params)
        params = self.handle_precomputed_knn(x, params, ctx=ctx)

        log.info("Running MRSIKMMDS")
        params["X"] = x
        embedded = mrsikmmds(**params)
        log.info("Embedding completed")

        return embedded
