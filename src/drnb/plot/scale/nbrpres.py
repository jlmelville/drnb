from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from drnb.embed.context import EmbedContext
from drnb.eval.nbrpres import NbrPreservationEval
from drnb.plot.scale import ColorScale


@dataclass
class ColorByNbrPres:
    """Color each point by the fraction or count of its neighbors preserved
    in the embedding.

    Attributes:
        n_neighbors: The number of neighbors to consider (default 15).
        scale: Color scale for the scores. Defaults to a new ColorScale.
        normalize: Whether to normalize the neighbor preservation by the number of
            neighbors (default True).
        metric: The metric to use when calculating the neighbor preservation (default
            "euclidean").
    """

    # This diagnostic requires a saved input graph. The features are never searched.
    needs_features = False
    n_neighbors: int = 15
    scale: ColorScale = field(default_factory=ColorScale)
    normalize: bool = True
    metric: str = "euclidean"

    @property
    def color_limits(self) -> tuple[float, float]:
        """Full range of possible scores for this diagnostic."""
        high = 1.0 if self.normalize else self.n_neighbors
        return 0.0, high

    def npe(self) -> NbrPreservationEval:
        """Create a NbrPreservationEval object."""
        return NbrPreservationEval(
            metric=self.metric, n_neighbors=self.n_neighbors, include_self=False
        )

    def __call__(
        self,
        data: np.ndarray | None,
        _: pd.DataFrame | pd.Series | np.ndarray | range | None,
        coords: np.ndarray,
        ctx: EmbedContext | None = None,
    ) -> np.ndarray:
        return self.npe().evaluatev(data, coords, ctx=ctx, normalize=self.normalize)[0]

    def __str__(self):
        return str(self.npe()) + f"{' norm' if self.normalize else ''}"

    def requires(self) -> dict:
        """Return the requirements for the ColorByNbrPres object."""
        return self.npe().requires()
