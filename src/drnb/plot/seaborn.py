from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Self

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable

from drnb.embed import get_coords
from drnb.embed.context import EmbedContext
from drnb.log import log
from drnb.plot import themes
from drnb.plot.align import kabsch_best_align
from drnb.plot.annotations import Callout, label_groups
from drnb.plot.color_helpers import diagnostic_limits, get_palette, plot_inputs
from drnb.plot.palette import Highlight, Palette, prepare_colors
from drnb.plot.util import (
    DEFAULT_EQUAL_AXES,
    is_hex,
    panel_point_style,
    plot_axes,
    plot_coordinates,
    point_style,
)
from drnb.types import EmbedResult

DEFAULT_OTHER_COLOR = "#b8c5cf"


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
    highlight: Highlight | None = None,
    other_color: str | None = DEFAULT_OTHER_COLOR,
    label_centers: bool = False,
    callouts: Sequence[Callout] = (),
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
        highlight: Labels to draw in front, optionally mapped to explicit colors.
        other_color: Background point color. Use None to hide the other labels.
        label_centers: Write the visible group names at their median positions.
        callouts: Arrows for subsets defined in the original row order.
    """
    scatter_kwargs: dict[str, object] = {}

    categorical = highlight is not None or label_centers
    if categorical and color_col is None:
        raise ValueError("Highlighting or labeling groups requires labels")
    if color_col is None:
        color_col = range(coords.shape[0])
    color_col, palette = prepare_colors(
        color_col, palette, highlight=highlight, label_centers=label_centers
    )
    x, y = plot_coordinates(coords, pc_axes=pc_axes, flipx=flipx, flipy=flipy)
    keep = None
    if categorical and len(color_col) != len(x):
        raise ValueError("Expected one label per point")
    if highlight is not None:
        keep = color_col.notna().to_numpy()
        color_col = color_col[keep].reset_index(drop=True)
    visible = keep if other_color is None else None
    targets = [(note, note.position(x, y, visible)) for note in callouts]
    if isinstance(color_col, pd.Series) and isinstance(
        color_col.dtype, pd.CategoricalDtype
    ):
        scatter_kwargs["hue_order"] = color_col.cat.categories

    if not categorical and is_hex(color_col):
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

    ax = plot_axes(ax, figsize)
    if keep is not None:
        if other_color is not None and not keep.all():
            ax.scatter(
                x[~keep],
                y[~keep],
                s=cex,
                color=other_color,
                alpha=alpha_scale,
                edgecolors="none",
            )
        x, y = x[keep], y[keep]
    plot = sns.scatterplot(
        x=x,
        y=y,
        ax=ax,
        s=cex,
        alpha=alpha_scale,
        legend=bool(legend),
        edgecolor=None,
        **scatter_kwargs,
    )
    if label_centers:
        label_groups(ax, x, y, color_col, palette)
    for note, position in targets:
        note.draw(ax, position)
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
        show: Display standalone plots immediately (default True).
        adaptive_points: Estimate missing size and opacity from panel size and point count.
        theme: Matplotlib presentation preset or custom Theme.
        colorbar: Show a diagnostic bar, hide it with False, or pass a function
            that places the resolved Matplotlib ScalarMappable in a layout.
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
    show: bool = True
    colorbar: bool | Callable[[ScalarMappable], object] = True
    adaptive_points: bool = False
    theme: themes.ThemeSpec = themes.default
    highlight: Highlight | None = None
    other_color: str | None = DEFAULT_OTHER_COLOR
    label_centers: bool = False
    callouts: Sequence[Callout] = ()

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
        *,
        fixed: np.ndarray | None = None,
    ) -> Axes:
        """Plot the embedded data."""
        if self.color_by is not None and (
            self.highlight is not None or self.label_centers
        ):
            raise ValueError(
                "Use label highlighting separately from color_by diagnostics"
            )
        coords = get_coords(embedded)
        data, y = plot_inputs(coords, data, y, ctx, self.color_by)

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
                vmin, vmax = diagnostic_limits(self.color_by, self.vmin, self.vmax)
                scalar_mappable = scale(y, vmin, vmax, palette)
                palette = scalar_mappable.cmap
                hue_norm = scalar_mappable.norm
                legend = False
                if title is None:
                    title = str(self.color_by)

        style = themes.resolve(self.theme)
        with themes.context(style):
            panel = ax
            if self.adaptive_points:
                panel = plot_axes(ax, self.figsize or (6, 4))
                cex, alpha_scale = panel_point_style(
                    panel, len(coords), self.cex, self.alpha_scale
                )
            else:
                cex, alpha_scale = point_style(len(coords), self.cex, self.alpha_scale)
            ax_out = sns_embed_plot(
                kabsch_best_align(fixed, coords),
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
                ax=panel,
                show_axes=self.show_axes,
                equal_axes=self.equal_axes,
                hue_norm=hue_norm,
                highlight=self.highlight,
                other_color=self.other_color,
                label_centers=self.label_centers,
                callouts=self.callouts,
            )
            if scalar_mappable is not None:
                if callable(self.colorbar):
                    self.colorbar(scalar_mappable)
                elif self.colorbar:
                    ax_out.figure.colorbar(scalar_mappable, ax=ax_out)
            if style.accent and title:
                ax_out.set_title(
                    title,
                    color=style.accent,
                    fontsize=style.heading_size,
                    fontweight="bold",
                )
        if self.show and ax is None:
            plt.show()
        return ax_out

    get_palette = staticmethod(get_palette)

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
    """Color an embedding by a numeric vector with a matching colorbar."""
    from drnb.plot.colorplot import plot_color as color_plot

    return color_plot(embed_result, values, backend="seaborn", **plot_kwargs)
