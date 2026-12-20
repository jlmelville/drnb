from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.axes import Axes

from drnb.embed import get_coords
from drnb.embed.context import EmbedContext
from drnb.plot.scale.lid import ColorByLid
from drnb.plot.util import plot_axes
from drnb.types import EmbedResult


@dataclass
class LidHistogram:
    """Histogram of the same input-space estimates used by ColorByLid."""

    n_neighbors: int = 15
    metric: str = "euclidean"
    remove_self: bool = True
    eps: float = 1.0e-10
    knn_params: dict | None = None
    show: bool = True

    def lid(self) -> ColorByLid:
        """Create a ColorByLid helper with matching parameters."""
        return ColorByLid(
            n_neighbors=self.n_neighbors,
            metric=self.metric,
            remove_self=self.remove_self,
            eps=self.eps,
            knn_params=self.knn_params,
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
        """Plot a histogram of local intrinsic dimensionality values."""
        lid = self.lid()
        vec = lid(data, None, get_coords(embedding_result), ctx)
        plot = sns.histplot(x=vec, ax=plot_axes(ax), bins="auto")
        plot.set(title=str(lid))
        plot.set_xlabel("local intrinsic dimensionality")
        if self.show and ax is None:
            plt.show()
        return plot

    def requires(self) -> dict:
        """LID uses only input distances. No embedding graph needs exporting."""
        return {}

    def __str__(self) -> str:
        return str(self.lid())
