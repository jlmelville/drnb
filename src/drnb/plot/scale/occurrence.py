from collections.abc import Callable
from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np
import pandas as pd

import drnb.neighbors.hubness as hub
from drnb.embed.context import EmbedContext
from drnb.plot.scale import ColorScale


@dataclass
class ColorByOccurrence:
    """Count occurrences in a saved input graph, optionally dividing by k before log1p."""

    needs_features = False
    name: ClassVar[str]
    count: ClassVar[Callable[[np.ndarray], np.ndarray]]

    n_neighbors: int = 15
    scale: ColorScale = field(default_factory=ColorScale)
    normalize: bool = True
    log1p: bool = False
    metric: str = "euclidean"

    def __call__(
        self,
        _: np.ndarray | None,
        __: pd.DataFrame | pd.Series | np.ndarray | range | None,
        ___: np.ndarray,
        ctx: EmbedContext | None = None,
    ) -> np.ndarray:
        if ctx is None:
            raise ValueError(
                f"{self.name} needs a context to find the input neighbor graph"
            )
        if ctx.input_cache_name is None:
            raise ValueError(
                f"{self.name} requires the default feature file's neighbor graph"
            )
        nbrs = hub.get_nbrs(
            ctx.input_cache_name,
            self.n_neighbors,
            metric=self.metric,
            drnb_home=ctx.drnb_home,
            sub_dir=ctx.nn_sub_dir,
            return_distance=False,
        )
        res = self.count(nbrs.idx)
        if self.normalize:
            res = res / self.n_neighbors
        if self.log1p:
            return np.log1p(res)
        return res

    def __str__(self) -> str:
        metric = "" if self.metric == "euclidean" else f"-{self.metric}"
        return (
            f"{self.name}-{self.n_neighbors}{metric}"
            f"{' log' if self.log1p else ''}{' norm' if self.normalize else ''}"
        )
