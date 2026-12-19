from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Self

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.axes import Axes

from drnb.embed import get_coords
from drnb.embed.context import EmbedContext, read_dataset_from_ctx
from drnb.io.dataset import read_palette
from drnb.log import log
from drnb.plot.color_helpers import (
    FixedVectorColorBy,
    get_ctx_from_embed_result,
    normalize_color_values,
)
from drnb.plot.palette import Palette, prepare_colors
from drnb.plot.scale import ColorScale
from drnb.plot.util import (
    DEFAULT_EQUAL_AXES,
    is_hex,
    plot_axes,
    plot_coordinates,
    point_style,
)
from drnb.types import EmbedResult


# pylint:disable=too-many-statements
def sns_embed_plot(
    coords: np.ndarray,
    color_col: pd.DataFrame | pd.Series | np.ndarray | range | None = None,
    cex: float = 10.0,
    alpha_scale: float = 1.0,
    palette: Palette | None = None,
    hue_norm: tuple[float, float] | plt.Normalize | None = None,
    title: str | None = "",
    figsize: tuple[float, float] | None = None,
    legend: bool | Literal["force"] = True,
    pc_axes: bool = False,
    flipx: bool = False,
    flipy: bool = False,
    show_axes: bool = False,
    equal_axes: bool = DEFAULT_EQUAL_AXES,
    ax: Axes | None = None,
) -> Axes:
    """Create a Seaborn scatter plot of the embedded data.

    Args:
        coords: The embedded data.
        color_col: The color column for the plot.
        cex: The size of the points in the plot.
        alpha_scale: The alpha scale of the points in the plot.
        palette: The palette to use for the plot.
        hue_norm: Optional normalization for numeric hues.
        title: The title of the plot.
        figsize: The size of the figure.
        legend: Whether to show the legend.
        pc_axes: Whether to use principal component axes.
        flipx: Whether to flip the x-axis.
        flipy: Whether to flip the y-axis.
        show_axes: Whether to show the axes.
        equal_axes: Use the same scale on both axes. Set False to fill the panel.
        ax: The axes to use for the plot.
    """
    scatter_kwargs: dict[str, object] = {}

    if color_col is None:
        color_col = range(coords.shape[0])
    color_col, palette = prepare_colors(color_col, palette)
    if isinstance(color_col, pd.Series) and isinstance(
        color_col.dtype, pd.CategoricalDtype
    ):
        scatter_kwargs["hue_order"] = color_col.cat.categories

    if is_hex(color_col):
        scatter_kwargs["c"] = np.asarray(color_col)
        legend = False
    else:
        scatter_kwargs["hue"] = color_col
        if hue_norm is not None:
            scatter_kwargs["hue_norm"] = hue_norm

        scatter_kwargs["palette"] = palette if palette is not None else "viridis"

    figsize = figsize or (6, 4)
    ncols = 1
    if legend and isinstance(color_col, pd.Series):
        ncols += int(color_col.nunique() / (figsize[1] * 4))
        if ncols > 1 and legend != "force":
            log.info("Not showing large legend")
            legend = False

    x, y = plot_coordinates(coords, pc_axes=pc_axes, flipx=flipx, flipy=flipy)
    plot = sns.scatterplot(
        x=x,
        y=y,
        ax=plot_axes(ax, figsize),
        s=cex,
        alpha=alpha_scale,
        legend=bool(legend),
        edgecolor=None,
        **scatter_kwargs,
    )
    plot.set(aspect="equal" if equal_axes else "auto")
    if title is not None:
        plot.set_title(title)
    if show_axes:
        plot.set_axis_on()
    else:
        plot.set_axis_off()

    if legend and plot.get_legend() is not None:
        name = getattr(color_col, "name", None)
        sns.move_legend(
            plot,
            "upper left",
            bbox_to_anchor=(1.02, 1),
            borderaxespad=0,
            ncols=ncols,
            title=None if name == "V1" else name,
        )
        for marker in plot.get_legend().get_lines():
            marker.set(alpha=1, markersize=10)

    return plot


@dataclass
# pylint: disable=too-many-instance-attributes
class SeabornPlotter:
    """A Seaborn plotter object.

    Attributes:
        cex: The size of the points in the plot (default None).
        alpha_scale: The alpha scale of the points in the plot (default None).
        title: The title of the plot (default None).
        figsize: The size of the figure (default None).
        legend: Whether to show the legend (default True).
        palette: The palette to use for the plot (default None).
        color_by: The color_by function to use for the plot (default None).
        vmin: The minimum value for the color scale (default None).
        vmax: The maximum value for the color scale (default None).
        pc_axes: Whether to use principal component axes (default False).
        flipx: Whether to flip the x-axis (default False).
        flipy: Whether to flip the y-axis (default False).
        show_axes: Whether to show the axes (default False).
        equal_axes: Use the same scale on both axes (default True).
    """

    cex: float | None = None
    alpha_scale: float | None = None
    title: str | None = None
    figsize: tuple[float, float] | None = None
    legend: bool | Literal["force"] = True
    palette: Palette | None = None
    color_by: Any | None = None
    vmin: float | None = None
    vmax: float | None = None
    pc_axes: bool = False
    flipx: bool = False
    flipy: bool = False
    show_axes: bool = False
    equal_axes: bool = DEFAULT_EQUAL_AXES

    @classmethod
    def new(cls, **kwargs) -> Self:
        """Create a new SeabornPlotter object."""
        return cls(**kwargs)

    def plot(
        self,
        embedded: EmbedResult,
        data: np.ndarray | None = None,
        y: pd.DataFrame | pd.Series | np.ndarray | range | None = None,
        ctx: EmbedContext | None = None,
        ax: Axes | None = None,
    ) -> Axes:
        """Plot the embedded data."""
        if data is None and not isinstance(self.color_by, FixedVectorColorBy):
            if ctx is None:
                raise ValueError("Must provide data")
            dataset = read_dataset_from_ctx(ctx)
            data = np.asarray(dataset[0])
            if y is None:
                y = dataset[1]
        coords = get_coords(embedded)

        title = self.title
        legend = self.legend
        palette = self.palette
        if palette is None and getattr(self.color_by, "scale", None) is None:
            palette = self.get_palette(ctx)
        if not palette:
            palette = None

        # used for a color bar (if needed)
        scalar_mappable = None
        hue_norm = None
        if isinstance(self.color_by, Callable):
            y = self.color_by(data, y, coords, ctx)
            if hasattr(self.color_by, "scale") and self.color_by.scale is not None:
                scale = self.color_by.scale
                scalar_mappable = scale(y, self.vmin, self.vmax, palette)
                palette = scalar_mappable.cmap
                hue_norm = scalar_mappable.norm
                legend = False
                if title is None:
                    title = str(self.color_by)

        cex, alpha_scale = point_style(len(coords), self.cex, self.alpha_scale)
        ax_out = sns_embed_plot(
            coords,
            color_col=y,
            cex=cex,
            alpha_scale=alpha_scale,
            palette=palette,
            title=title,
            figsize=self.figsize,
            legend=legend,
            pc_axes=self.pc_axes,
            flipx=self.flipx,
            flipy=self.flipy,
            ax=ax,
            show_axes=self.show_axes,
            equal_axes=self.equal_axes,
            hue_norm=hue_norm,
        )
        if scalar_mappable is not None:
            if ax_out.get_legend() is not None:
                ax_out.get_legend().remove()
            ax_out.figure.colorbar(scalar_mappable, ax=ax_out)
        if ax is None:
            plt.show()
        return ax_out

    def get_palette(self, ctx: EmbedContext | None) -> dict | None:
        """Get the palette for the SeabornPlotter object, if it exists."""
        if ctx is None:
            return None
        try:
            return read_palette(
                ctx.dataset_name,
                drnb_home=ctx.drnb_home,
                sub_dir=ctx.data_sub_dir,
                verbose=False,
            )
        except FileNotFoundError:
            return None

    def requires(self) -> dict:
        """Return the requirements for the SeabornPlotter object."""
        if self.color_by is not None and hasattr(self.color_by, "requires"):
            return self.color_by.requires()
        return {}


def sns_result_plot(embed_result: dict, *, ax=None, **kwargs) -> Axes:
    """Plot the result of an embedding using Seaborn."""
    return SeabornPlotter(**kwargs).plot(
        embed_result["coords"], ctx=embed_result["context"], ax=ax
    )


def plot_color(
    embed_result: EmbedResult | dict[str, Any],
    values: np.ndarray | Sequence[float],
    **plot_kwargs,
) -> Axes:
    """Convenience helper to color an existing embedding with a numeric vector.

    - Pulls coords (and context) from a pipeline `result` dict.
    - Uses a ColorScale so a colorbar is attached automatically.
    - Reads data/targets lazily via the context if the plotter needs them.
    - Accepts any SeabornPlotter init kwargs (cex, alpha_scale, etc.) via **plot_kwargs.
    """
    coords = get_coords(embed_result)
    values = normalize_color_values(values, coords.shape[0])
    ctx = get_ctx_from_embed_result(embed_result)

    plotter_kwargs = dict(plot_kwargs)
    label = plotter_kwargs.pop("label", None)
    ax = plotter_kwargs.pop("ax", None)

    palette = plotter_kwargs.get("palette", "magma")
    vmin = plotter_kwargs.get("vmin")
    vmax = plotter_kwargs.get("vmax")

    plotter_kwargs["palette"] = palette
    plotter_kwargs["color_by"] = FixedVectorColorBy(
        values=values,
        scale=ColorScale(vmin=vmin, vmax=vmax, palette=palette),
        label=label,
    )

    plotter = SeabornPlotter.new(**plotter_kwargs)
    return plotter.plot(embed_result, ctx=ctx, ax=ax)
