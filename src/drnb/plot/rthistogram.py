from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.axes import Axes

from drnb.embed import get_coords
from drnb.embed.context import EmbedContext
from drnb.eval.rte import RandomTripletEval
from drnb.plot.util import plot_axes, preservation_bins
from drnb.types import DEFAULT_TRIPLET_STATE, EmbedResult, TripletRandomState


@dataclass
class RandomTripletHistogram:
    """A histogram of the random triplet accuracy for the embedded data.

    Attributes:
        n_triplets_per_point: The number of triplets to consider per point (default 5).
        normalize: Whether to normalize the random triplet accuracy (default True).
        metric: The metric to use when calculating the random triplet accuracy (default
            "euclidean").
        random_state: "auto" reuses saved triplets or draws with seed 42.
            An integer selects that seed. None draws fresh pairs on a cache miss.
    """

    n_triplets_per_point: int = 5
    normalize: bool = True
    metric: str = "euclidean"
    random_state: TripletRandomState = DEFAULT_TRIPLET_STATE
    show: bool = True

    def rte(self) -> RandomTripletEval:
        """Create a RandomTripletEval object."""
        return RandomTripletEval(
            random_state=self.random_state,
            metric=self.metric,
            n_triplets_per_point=self.n_triplets_per_point,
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
        """Plot a histogram of the random triplet accuracy for the embedded data."""
        vec = self.rte().evaluatev(
            data, get_coords(embedding_result), ctx, normalize=self.normalize
        )
        bins = preservation_bins(self.n_triplets_per_point, self.normalize)
        plot = sns.histplot(x=vec, ax=plot_axes(ax), bins=bins)
        plot.set(title=str(self))
        plot.set_xlabel(
            "random triplet accuracy" if self.normalize else "preserved triplets"
        )
        if self.show and ax is None:
            plt.show()
        return plot

    def requires(self) -> dict:
        """Return the requirements for the RandomTripletHistogram object."""
        return self.rte().requires()

    def __str__(self):
        return str(self.rte()) + f"{' norm' if self.normalize else ''}"
