from dataclasses import dataclass

import numpy as np

from drnb.embed.context import EmbedContext, get_neighbors_with_ctx
from drnb.log import log
from drnb.neighbors.nbrinfo import NearestNeighbors, validate_neighbor_indices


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
    """Mixin for handling precomputed knn.

    Attributes:
        precomputed_knn: Optional precomputed NearestNeighbors.
    """

    precomputed_knn: NearestNeighbors | None = None

    def handle_precomputed_knn(
        self,
        x: np.ndarray,
        params: dict,
        n_neighbors_default: int = 15,
        ctx: EmbedContext | None = None,
    ) -> dict:
        """Use the requested peers, or the supplied graph's full width by default."""
        n_neighbors = params.pop("n_neighbors", None)

        if self.precomputed_knn is not None:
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
            graph = get_neighbors_with_ctx(
                x, params.get("metric", "euclidean"), n_neighbors + 1, ctx=ctx
            )
            peers = graph.peers(n_neighbors)

        params["knn_idx"] = peers.idx
        params["knn_dist"] = peers.require_distances()

        return params
