from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.axes import Axes

from drnb.embed import get_coords
from drnb.embed.context import EmbedContext
from drnb.eval.nbrpres import NbrPreservationEval
from drnb.plot.util import plot_axes, preservation_bins
from drnb.types import EmbedResult


@dataclass
class NbrPreservationHistogram:
    """A histogram of the neighbor preservation evaluation for the embedded data.

    Attributes:
        n_neighbors: The number of neighbors to consider (default 15).
        metric: The metric to use when calculating the neighbor preservation (default
            "euclidean").
        normalize: Whether to normalize the neighbor preservation (default True).
    """

    n_neighbors: int = 15
    metric: str = "euclidean"
    normalize: bool = True
    show: bool = True

    def npe(self) -> NbrPreservationEval:
        """Create a NbrPreservationEval object."""
        return NbrPreservationEval(
            metric=self.metric, n_neighbors=self.n_neighbors, include_self=False
        )

    # pylint: disable=unused-argument
    def plot(
        self,
        embedding_result: EmbedResult,
        data: np.ndarray | None = None,
        y: pd.DataFrame | pd.Series | np.ndarray | range | None = None,
        ctx: EmbedContext | None = None,
        ax: Axes | None = None,
    ) -> Axes:
        """Plot a histogram of the neighbor preservation evaluation for the embedded
        data."""
        vec = self.npe().evaluatev(
            data, get_coords(embedding_result), ctx=ctx, normalize=self.normalize
        )[0]
        bins = preservation_bins(self.n_neighbors, self.normalize)
        plot = sns.histplot(x=vec, ax=plot_axes(ax), bins=bins)
        plot.set(title=str(self))
        plot.set_xlabel(
            "neighbor preservation" if self.normalize else "preserved neighbors"
        )
        if self.show and ax is None:
            plt.show()
        return plot

    def requires(self) -> dict:
        """Return the requirements for the NbrPreservationHistogram object."""
        return self.npe().requires()

    def __str__(self):
        return str(self.npe()) + f"{' norm' if self.normalize else ''}"
