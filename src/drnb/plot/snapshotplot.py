from collections.abc import Mapping
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes

from drnb.embed.context import EmbedContext
from drnb.log import log
from drnb.plot import plot_embedding
from drnb.plot.color_helpers import get_ctx_from_embed_result, get_palette, plot_inputs
from drnb.types import EmbeddingInput


@dataclass
class EmbeddingSnapshotPlot:
    """Plot the evolution of an embedding through its snapshots.

    Attributes:
        figsize: The size of each subplot as (width, height) in inches.
        n_cols: Number of columns in the grid layout. Rows will be calculated
        automatically.
        align: Whether to align snapshots using Kabsch alignment to the final embedding.
        cex: The size of the points in the scatterplots.
        alpha_scale: The alpha value for the points in the scatterplots.
        legend: Draw one legend beside the last snapshot.
    """

    figsize: tuple[float, float] = (8, 6)
    n_cols: int = 1
    align: bool = True
    cex: int | None = 1
    alpha_scale: float | None = 0.5
    legend: bool = False

    def plot(
        self,
        embedding_result: EmbeddingInput,
        data: np.ndarray | None = None,
        y: pd.DataFrame | pd.Series | np.ndarray | range | None = None,
        ctx: EmbedContext | None = None,
        ax: Axes | np.ndarray | None = None,
    ) -> np.ndarray | None:
        """Plot snapshots of the embedding evolution.

        If snapshots are not present in the embedding_result, returns None.
        """
        if not isinstance(embedding_result, Mapping) or not embedding_result.get(
            "snapshots"
        ):
            log.warning("No snapshots found in embedding result")
            return None

        if ctx is None:
            ctx = get_ctx_from_embed_result(embedding_result)

        snapshots = embedding_result["snapshots"]
        # Nested arrays in a saved experiment come back as JSON lists.
        iterations = sorted(
            (int(key.removeprefix("it_")), np.asarray(coords))
            for key, coords in snapshots.items()
        )
        count = len(iterations)
        if ax is None:
            n_rows = (count + self.n_cols - 1) // self.n_cols
            width, height = self.figsize
            _, axes = plt.subplots(
                n_rows,
                self.n_cols,
                figsize=(width * self.n_cols, height * n_rows),
                squeeze=False,
                layout="constrained",
                subplot_kw={"anchor": "N"},
            )
            for unused in axes.flat[count:]:
                unused.set_visible(False)
        else:
            axes = np.array(ax, dtype=object, ndmin=2)
            if axes.size < count:
                raise ValueError(f"Expected at least {count} axes for the snapshots")

        # All iterations refer to the same points in the same order.
        fixed = embedding_result["coords"] if self.align else None
        _, labels = plot_inputs(iterations[0][1], data, y, ctx, None)
        palette = get_palette(ctx) if y is None else None
        for panel, (iteration, coords) in zip(
            axes.flat[:count], iterations, strict=True
        ):
            plot_embedding(
                coords,
                ax=panel,
                fixed=fixed,
                labels=labels,
                palette=palette,
                legend=self.legend and panel is axes.flat[count - 1],
                title=f"Iteration {iteration}",
                cex=self.cex,
                alpha_scale=self.alpha_scale,
            )
        return axes

    def requires(self) -> dict:
        """Return the requirements for the EmbeddingSnapshotPlot."""
        return {}

    def __str__(self) -> str:
        return "Embedding Evolution Plot"


def plot_embedding_snapshots(
    embedding_result: EmbeddingInput,
    *,
    figsize: tuple[float, float] = (8, 6),
    n_cols: int = 1,
    align: bool = True,
    cex: int | None = None,
    alpha_scale: float | None = None,
    labels: pd.DataFrame | pd.Series | np.ndarray | range | None = None,
    axes: Axes | np.ndarray | None = None,
    legend: bool = False,
) -> np.ndarray | None:
    """Plot snapshots showing the evolution of an embedding.

    Args:
        embedding_result: A live or saved result containing snapshots. Pass
            `exp.results[method][dataset]` with `align=False` to plot saved
            snapshots without loading the final coordinates.
        figsize: Size of the figure as (width, height) in inches.
        n_cols: Number of columns in the grid layout.
        align: Whether to align snapshots to the final embedding.
        cex: Size of the points in the scatterplots.
        alpha_scale: Alpha value for the points.
        labels: Labels in the same row order as the embedding.
        axes: Existing panels to fill in row-major order. Extra axes are untouched.
        legend: Draw one legend beside the last snapshot.

    Returns:
        The matplotlib axes array if successful, None if no snapshots found.
    """
    plotter = EmbeddingSnapshotPlot(
        figsize=figsize,
        n_cols=n_cols,
        align=align,
        cex=cex,
        alpha_scale=alpha_scale,
        legend=legend,
    )
    return plotter.plot(embedding_result, y=labels, ax=axes)
