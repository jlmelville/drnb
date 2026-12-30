from dataclasses import dataclass
from typing import Any, cast, override

import numpy as np
import pynndescent
import umap
from scipy.sparse import coo_matrix

import drnb.embed
import drnb.embed.base
import drnb.neighbors.compute as nbrs
from drnb.embed.context import EmbedContext, get_neighbors_with_ctx
from drnb.log import log
from drnb.neighbors.compute import n_connected_components
from drnb.types import EmbedResult
from drnb.util import get_method_and_args
from drnb.yinit import (
    spca,
    spectral_graph_embed,
    tsvd_warm_spectral,
    umap_graph_spectral_init,
)


# https://github.com/lmcinnes/umap/issues/848
class DummyNNDescent(pynndescent.NNDescent):
    """A subclass of NNDescent which exists purely to escape the scrutiny of a
    validation type check in UMAP when using pre-computed knn."""

    def __init__(self):
        return


def umap_knn(
    idx: np.ndarray, dist: np.ndarray
) -> tuple[np.ndarray, np.ndarray, pynndescent.NNDescent]:
    """Construct a tuple of nearest neighbors for UMAP."""
    # we aren't going to transform new data so we don't need the search index
    # to actually work
    dummy_search_index = DummyNNDescent()
    return (
        idx,
        dist,
        dummy_search_index,
    )


def umap_spectral_init(
    x: np.ndarray,
    knn: tuple[np.ndarray, np.ndarray] | nbrs.NearestNeighbors | None = None,
    metric: str = "euclidean",
    n_neighbors: int = 15,
    random_state: int = 42,
    tsvdw: bool = False,
    tsvdw_tol: float = 1e-5,
    jitter: bool = True,
) -> np.ndarray:
    """Initialize UMAP embedding using spectral initialization."""
    if knn is None:
        knn = nbrs.calculate_neighbors(
            x,
            n_neighbors=n_neighbors,
            metric=metric,
            method="pynndescent",
            return_distance=True,
            method_kwds={"random_state": random_state},
        )
    knn_fss = umap_graph(knn)

    nc = n_connected_components(knn_fss)
    if nc > 1:
        log.warning("UMAP graph has %d components", nc)

    return spectral_graph_embed(knn_fss, random_state, tsvdw, tsvdw_tol, jitter)


def umap_graph(
    knn: tuple[np.ndarray, np.ndarray]
    | tuple[np.ndarray, np.ndarray, pynndescent.NNDescent]
    | nbrs.NearestNeighbors,
    x: np.ndarray | None = None,
) -> coo_matrix:
    """Construct the fuzzy simplicial set (symmetric affinity matrix) from a k-nearest
    neighbors graph."""
    if isinstance(knn, nbrs.NearestNeighbors):
        knn = (knn.idx, knn.require_distances())
    if x is None:
        x = np.empty((knn[0].shape[0], 0), dtype=np.int8)
    knn_fss, _, _ = umap.umap_.fuzzy_simplicial_set(
        X=x,
        knn_indices=knn[0],
        knn_dists=knn[1],
        n_neighbors=knn[0].shape[1],
        random_state=None,
        metric=None,
        return_dists=None,
    )
    return knn_fss


def set_layout_default(params: dict) -> None:
    """Keep classic UMAP unless the caller selects a layout or modern optimizer."""
    if params.get("compatibility_layout") is None and params.get("optimizer") in (
        None,
        "compatibility",
    ):
        params["compatibility_layout"] = True


def _looks_like_distances(x: np.ndarray) -> bool:
    """Recognize plausible pairwise distances when the caller omits the metric."""
    if x.ndim != 2 or x.shape[0] != x.shape[1] or not len(x):
        return False
    if x.dtype.kind not in "biuf" or np.any(x.diagonal()):
        return False
    # Limit temporary arrays in allclose to about 64K values or one row.
    rows = max(1, (1 << 16) // len(x))
    for start in range(0, len(x), rows):
        block = x[start : start + rows]
        if not np.isfinite(block).all() or block.min() < 0:
            return False
        if not np.allclose(block, x.T[start : start + rows]):
            return False
    return True


@dataclass
class Umap(drnb.embed.base.Embedder):
    """Embedder for UMAP.

    The default layout uses spectral initialization and classic SGD.
    Set compatibility_layout=False for recursive initialization and Adam.

    A square array defaults to precomputed distances only if it is finite,
    nonnegative, approximately symmetric and has a zero diagonal. Set metric
    explicitly for ambiguous inputs or asymmetric dissimilarities.
    A supplied precomputed_knn takes priority. UMAP handles distance matrices,
    callable metrics and metrics with metric_kwds itself, since drnb caches
    identify the input metric by name alone.

    Set output_dens=True to return coordinates and the original and embedded
    log radii (dens_ro and dens_re). This also works without densMAP.

    Attributes:
        use_precomputed_knn: Use drnb neighbors, optionally with lookup options.
        drnb_init: Method for initializing UMAP.
        precomputed_init: Precomputed initial coordinates for embedding.
    """

    use_precomputed_knn: bool | dict = True
    drnb_init: str | None = None
    precomputed_init: np.ndarray | None = None

    def update_params(
        self, x: np.ndarray, params: dict, ctx: EmbedContext | None = None
    ) -> dict:
        """Update parameters for UMAP embedding, including initialization and
        pre-computed nearest neighbors."""
        if (
            "metric" not in params
            and isinstance(x, np.ndarray)
            and _looks_like_distances(x)
        ):
            params["metric"] = "precomputed"
        metric = params.get("metric", "euclidean")
        n_neighbors = params.get("n_neighbors", 15)
        named_metric = (
            isinstance(metric, str)
            and metric != "precomputed"
            and not params.get("metric_kwds")
        )
        options = self.use_precomputed_knn
        supplied = params.get("precomputed_knn")
        if supplied is not None and supplied[0] is not None:
            # UMAP disconnects distant edges in-place. Keep the caller's graph
            # intact for subsequent fits and share the optional search index.
            idx, dist, *search = supplied
            params["precomputed_knn"] = (idx.copy(), dist.copy(), *search)
        elif options is not False and ctx is not None and named_metric:
            log.info("Using precomputed knn")
            knn_params = options if isinstance(options, dict) else None
            precomputed_knn = get_neighbors_with_ctx(
                x, metric, n_neighbors, knn_params=knn_params, ctx=ctx
            )

            params["precomputed_knn"] = umap_knn(
                precomputed_knn.idx, precomputed_knn.require_distances()
            )
            # also UMAP complains when a precomputed knn is used with a smaller dataset
            # unless this flag is set
            params["force_approximation_algorithm"] = True

        if self.precomputed_init is not None:
            log.info("Using precomputed initial coordinates")
            params["init"] = self.precomputed_init
        elif self.drnb_init is not None:
            drnb_init, init_params = get_method_and_args(self.drnb_init, {})
            init_params = cast(dict[str, Any], init_params)
            if drnb_init == "spca":
                params["init"] = spca(x, random_state=params.get("random_state"))
            elif drnb_init == "global_spectral":
                global_neighbors = init_params.get("global_neighbors", "random")
                if not named_metric and (
                    params.get("precomputed_knn") is None
                    or global_neighbors is not None
                ):
                    raise ValueError(
                        "global_spectral needs a named feature metric "
                        "without metric_kwds to search for neighbors"
                    )
                params["init"] = umap_graph_spectral_init(
                    x,
                    knn=params.get("precomputed_knn"),
                    metric=metric,
                    n_neighbors=n_neighbors,
                    op=init_params.get("op", "intersection"),
                    global_weight=init_params.get("global_weight", 0.2),
                    random_state=params.get("random_state", 42),
                    global_neighbors=global_neighbors,
                    n_global_neighbors=init_params.get("n_global_neighbors"),
                    tsvdw=init_params.get("tsvdw", False),
                    tsvdw_tol=init_params.get("tsvdw_tol", 1e-5),
                )
            elif drnb_init == "tsvd_spectral":
                log.info("Initializing via truncated SVD-warmed spectral")
                if params.get("precomputed_knn") is None:
                    raise ValueError(
                        "tsvd_spectral requires a neighbor graph. "
                        "Use init='tswspectral' for UMAP's built-in warm start."
                    )
                graph = umap_graph(params["precomputed_knn"], x)
                params["init"] = tsvd_warm_spectral(
                    graph,
                    dim=2,
                    random_state=params.get("random_state", 42),
                )
            else:
                raise ValueError(f"Unknown drnb initialization '{self.drnb_init}'")

        # tqdm doesn't behave well in a notebook so if verbose is set, unless tqdm_kwds
        # has been set explicitly, disable it
        if params.get("verbose", False) and "tqdm_kwds" not in params:
            params["tqdm_kwds"] = {"disable": True}

        return params

    @override
    def embed_impl(
        self, x: np.ndarray, params: dict, ctx: EmbedContext | None = None
    ) -> EmbedResult:
        params = self.update_params(x, params, ctx)
        # The frozen 0.5.12 runner shares update_params but has no layout flag.
        set_layout_default(params)
        if params.get("random_state") is not None:
            # Seeded UMAP fits run serially.
            params["n_jobs"] = 1

        log.info("Running UMAP")
        embedder = umap.UMAP(**params)
        embedded = embedder.fit_transform(x)
        log.info("Embedding completed")

        # UMAP can report radii with either optimization objective.
        if isinstance(embedded, tuple):
            coords, original, projected = embedded
            return {"coords": coords, "dens_ro": original, "dens_re": projected}

        return embedded
