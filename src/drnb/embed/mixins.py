from dataclasses import dataclass

import numpy as np

from drnb.embed.context import EmbedContext, get_neighbors_with_ctx
from drnb.log import log
from drnb.neighbors.nbrinfo import NearestNeighbors, validate_neighbor_indices


def set_neighbor_params(
    x: np.ndarray,
    params: dict,
    n_neighbors_default: int,
    ctx: EmbedContext | None,
    *,
    return_distance: bool = True,
) -> None:
    """Replace graph lookup options with the peer arrays used by the fit."""
    n_neighbors = params.pop("n_neighbors", n_neighbors_default)
    metric = params.pop("metric", "euclidean")
    graph = get_neighbors_with_ctx(
        x, metric, n_neighbors + 1, return_distance=return_distance, ctx=ctx
    )
    peers = graph.peers(n_neighbors)
    params["knn_idx"] = peers.idx
    if return_distance:
        params["knn_dist"] = peers.require_distances()


@dataclass
class InitMixin:
    """Mixin for handling precomputed initial coordinates.

    Attributes:
        precomputed_init: Optional array of initial coordinates for embedding.
    """

    precomputed_init: np.ndarray | None = None

    def handle_precomputed_init(self, params: dict) -> dict:
        """Store precomputed initial coordinates in params."""
        if self.precomputed_init is not None:
            log.info("Using precomputed initial coordinates")
            params["init"] = self.precomputed_init
        return params


@dataclass
class KNNMixin:
    """Handle Euclidean neighbors for the stochastic MDS variants.

    Sampled pairs and neighbors recomputed after PCA use Euclidean distances.
    Supplied graphs without metric metadata must use the same units.

    Attributes:
        precomputed_knn: Optional precomputed NearestNeighbors.
    """

    precomputed_knn: NearestNeighbors | None = None

    def _require_euclidean(self, metric: str, source: str) -> None:
        if metric not in ("euclidean", "l2"):
            raise ValueError(
                f"{type(self).__name__} requires Euclidean distances "
                f"({source} metric {metric!r})"
            )

    def handle_precomputed_knn(
        self,
        x: np.ndarray,
        params: dict,
        n_neighbors_default: int = 15,
        ctx: EmbedContext | None = None,
    ) -> dict:
        """Use the requested peers, or the supplied graph's full width by default."""
        self._require_euclidean(params.pop("metric", "euclidean"), "requested")
        n_neighbors = params.pop("n_neighbors", None)

        if self.precomputed_knn is not None:
            if self.precomputed_knn.info is not None:
                self._require_euclidean(
                    self.precomputed_knn.info.metric, "supplied graph"
                )
            log.info("Using directly-provided precomputed knn")
            peers = self.precomputed_knn.peers(n_neighbors)
            validate_neighbor_indices(peers.idx, len(x))
            if n_neighbors is not None and peers.idx.shape[1] < n_neighbors:
                raise ValueError(
                    f"Requested {n_neighbors} non-self neighbors per row, "
                    f"but the supplied graph provides {peers.idx.shape[1]}"
                )
        else:
            log.info("Looking up precomputed knn")
            if n_neighbors is None:
                n_neighbors = n_neighbors_default
            graph = get_neighbors_with_ctx(x, "euclidean", n_neighbors + 1, ctx=ctx)
            peers = graph.peers(n_neighbors)

        params["knn_idx"] = peers.idx
        params["knn_dist"] = peers.require_distances()

        return params
