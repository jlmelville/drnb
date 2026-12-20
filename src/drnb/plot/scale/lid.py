from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from drnb.dimension import mle_local
from drnb.embed.context import (
    EmbedContext,
    get_neighbors_with_ctx,
    read_features_from_ctx,
    read_neighbors_with_ctx,
)
from drnb.neighbors.nbrinfo import NearestNeighbors
from drnb.plot.scale import ColorScale


@dataclass
class ColorByLid:
    """Color by the Levina-Bickel local intrinsic dimensionality estimate.

    Use saved input distances when available. Otherwise the color plot and
    histogram both default to exact search. knn_params controls that fallback.
    After a call, the label includes the backend that supplied the distances.
    """

    # Load features only when the input graph lacks distances.
    needs_features = False
    n_neighbors: int = 15
    metric: str = "euclidean"
    scale: ColorScale = field(default_factory=ColorScale)
    remove_self: bool = True
    eps: float = 1.0e-10
    knn_params: dict | None = None
    _method: str | None = field(default=None, init=False, repr=False, compare=False)

    def _neighbors(
        self, data: np.ndarray | None, ctx: EmbedContext | None
    ) -> NearestNeighbors:
        width = self.n_neighbors + int(self.remove_self)
        neighbors = read_neighbors_with_ctx(self.metric, width, ctx)
        if neighbors is None:
            if data is None:
                if ctx is None:
                    raise ValueError("Must provide data or context to compute LID")
                data = read_features_from_ctx(ctx)
            neighbors = get_neighbors_with_ctx(
                data=np.asarray(data),
                metric=self.metric,
                n_neighbors=width,
                knn_params=self.knn_params,
                ctx=ctx,
                return_distance=True,
                quiet_failures=True,
            )
        return neighbors

    def __call__(
        self,
        data: np.ndarray | None,
        _: pd.DataFrame | pd.Series | np.ndarray | range | None,
        coords: np.ndarray,
        ctx: EmbedContext | None = None,
    ) -> np.ndarray:
        # Custom search options can contain arbitrary arrays or backend objects.
        params = self.knn_params or {}
        run = (
            ctx.diagnostics_for(data, coords)
            if ctx is not None and params.keys() <= {"method"}
            else None
        )
        key = (
            self.metric,
            self.n_neighbors,
            self.remove_self,
            self.eps,
            params.get("method"),
        )
        if run is not None and key in run.lid:
            values, self._method = run.lid[key]
            return values

        neighbors = self._neighbors(data, ctx)
        distances = neighbors.require_distances()
        available = distances.shape[1] - int(self.remove_self)
        if available < 2:
            raise ValueError(
                f"Need at least two neighbors to estimate intrinsic dimensionality, "
                f"found {available}"
            )
        values = mle_local(
            distances,
            eps=self.eps,
            n_neighbors=min(self.n_neighbors, available),
            remove_self=self.remove_self,
        )
        self._method = neighbors.info.method if neighbors.info else None
        if run is not None:
            run.lid[key] = values, self._method
        return values

    def __str__(self) -> str:
        base = f"lid-{self.n_neighbors}-{self.metric}"
        if self._method is not None:
            base = f"{base}-{self._method}"
        if not self.remove_self:
            base = f"{base}-self"
        return base
