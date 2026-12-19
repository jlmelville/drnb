import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Self

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import sklearn.decomposition
from IPython.display import display
from matplotlib.axes import Axes
from matplotlib.colors import Colormap, to_hex

from drnb.embed import get_coords
from drnb.embed.context import (
    EmbedContext,
    read_dataset_from_ctx,
    read_neighbors_with_ctx,
)
from drnb.io.dataset import read_palette
from drnb.log import log
from drnb.neighbors.nbrinfo import put_self_first, validate_neighbor_indices
from drnb.plot.color_helpers import (
    FixedVectorColorBy,
    get_ctx_from_embed_result,
    normalize_color_values,
)
from drnb.plot.palette import Palette, prepare_colors
from drnb.plot.scale import ColorScale
from drnb.plot.util import DEFAULT_EQUAL_AXES, is_hex
from drnb.types import EmbedResult


def _to_plotly_colorscale(
    color_scale: list[str] | str | Colormap | None,
) -> list[str] | str | None:
    """Convert common color scale types into a Plotly-friendly format."""
    if isinstance(color_scale, Colormap):
        return [to_hex(c) for c in color_scale(np.linspace(0, 1, 10))]
    return color_scale


# pylint: disable=too-many-statements
def plotly_embed_plot(
    coords: np.ndarray,
    color_col: pd.DataFrame | pd.Series | np.ndarray | range | None = None,
    cex: float = 10.0,
    alpha_scale: float = 1.0,
    palette: Palette | None = None,
    color_continuous_scale: list[str] | str | Colormap | None = None,
    range_color: tuple[float, float] | None = None,
    show_colorbar: bool | None = None,
    title: str | None = "",
    figsize: tuple[float, float] | None = None,
    legend: bool = True,
    pc_axes: bool = False,
    flipx: bool = False,
    flipy: bool = False,
    hover: pd.DataFrame | None = None,
    show_axes: bool = False,
    equal_axes: bool = DEFAULT_EQUAL_AXES,
) -> go.Figure:
    """Create a Plotly scatter plot of the embedded data.

    Args:
        coords: The embedded data.
        color_col: The color column for the plot.
        cex: The size of the points in the plot.
        alpha_scale: The alpha scale of the points in the plot.
        palette: The palette to use for the plot.
        color_continuous_scale: Continuous colorscale for numeric color columns.
        range_color: Value range to map to the color scale.
        show_colorbar: Whether to show the color bar (defaults to legend flag if None).
        title: The title of the plot.
        figsize: The size of the figure.
        legend: Whether to show the legend.
        pc_axes: Whether to use principal component axes.
        flipx: Whether to flip the x-axis.
        flipy: Whether to flip the y-axis.
        hover: The hover data for the plot.
        show_axes: Whether to show the axes.
        equal_axes: Use the same scale on both axes. Set False to fill the panel.
    """
    scatter_kwargs = {}

    color_col_name = None
    if color_col is None:
        color_col = range(coords.shape[0])
        legend = False
    color_col, palette = prepare_colors(color_col, palette)
    if isinstance(color_col, pd.Series):
        color_col_name = color_col.name

    literal_colors = is_hex(color_col)
    if literal_colors:
        legend = False
    elif isinstance(color_col, range) or pd.api.types.is_numeric_dtype(color_col.dtype):
        color_scale = color_continuous_scale
        if color_scale is None and not isinstance(palette, dict):
            color_scale = palette
        color_scale = _to_plotly_colorscale(color_scale)
        if color_scale is not None:
            scatter_kwargs["color_continuous_scale"] = color_scale
        if range_color is not None:
            scatter_kwargs["range_color"] = range_color
    elif isinstance(palette, dict):
        scatter_kwargs["color_discrete_map"] = palette

    if pc_axes:
        coords = sklearn.decomposition.PCA(n_components=2).fit_transform(coords)

    if figsize is None:
        figsize = (6.5, 5)

    labels = {}
    if color_col_name is not None:
        labels["color"] = str(color_col_name)

    # use any category ordering rather than data ordering for the legend/colors
    if isinstance(color_col, pd.Series) and isinstance(
        color_col.dtype, pd.CategoricalDtype
    ):
        scatter_kwargs["category_orders"] = {"color": color_col.cat.categories.tolist()}

    if title is None:
        title = ""

    if show_colorbar is None:
        show_colorbar = legend

    df = pd.DataFrame(
        {
            "x": -coords[:, 0] if flipx else coords[:, 0],
            "y": -coords[:, 1] if flipy else coords[:, 1],
            "color": color_col,
            "idx": np.arange(len(coords)),
        }
    )

    # Keep the positional row ID first, independent of the user's index or
    # hover names (which may themselves include "x", "color" or "idx").
    scatter_kwargs["custom_data"] = ["idx"]
    if hover is not None:
        if len(hover) != len(coords):
            raise ValueError("Expected one hover row per embedded point")
        df["index"] = hover.index
        hover_data = ["idx", "index"]
        for i, (name, values) in enumerate(hover.items()):
            key = f"hover_{i}"
            df[key] = values.array
            # Plotly collapses tooltip entries with the same display label.
            labels[key] = f"target.{name}" if name in df.columns else str(name)
            hover_data.append(key)
        scatter_kwargs["hover_data"] = hover_data
    scatter_kwargs["labels"] = labels

    # pylint:disable=no-member
    plot = (
        px.scatter(
            df,
            x="x",
            y="y",
            color=None if literal_colors else "color",
            title=str(title),
            width=figsize[0] * 100,
            height=figsize[1] * 100,
            **scatter_kwargs,
        )
        .update_traces(marker={"size": cex, "opacity": alpha_scale})
        .update_layout(
            showlegend=legend,
            coloraxis_showscale=show_colorbar,
            plot_bgcolor="rgba(0, 0, 0, 0)",
            # praise be Anton Björk for this partial workaround to marker size in the
            # legend being tied to the scatterplot marker size
            # https://community.plotly.com/t/modify-marker-size-in-legend/5338/13
            legend={"itemsizing": "constant"},
        )
        .update_xaxes(
            showline=show_axes,
            linecolor="black",
            mirror=True,
            showticklabels=show_axes,
            showgrid=show_axes,
            title={"text": ""},
        )
        .update_yaxes(
            showline=show_axes,
            linecolor="black",
            mirror=True,
            showticklabels=show_axes,
            showgrid=show_axes,
            title={"text": ""},
        )
    )

    if literal_colors:
        plot.update_traces(marker_color=np.asarray(color_col))

    if equal_axes:
        # Let Plotly pad the ranges for the marker radii when the figure resizes.
        plot.update_yaxes(scaleanchor="x", scaleratio=1)

    return plot


# pylint: disable=too-many-instance-attributes
@dataclass
class PlotlyPlotter:
    """A Plotly plotter object.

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
        hover: The names of the columns in the target data to use as part of the hover
            data (default None).
        show_axes: Whether to show the axes (default False).
        equal_axes: Use the same scale on both axes (default True).
        renderer: The renderer to use for the plot (default "jupyterlab").
        clickable: Whether to make the plot clickable (default False).
        clickable_n_neighbors: The number of neighbors to consider for clickability
            (default 15).
        clickable_metric: The metric to use for clickability (default "euclidean").
    """

    cex: float | None = None
    alpha_scale: float | None = None
    title: str | None = None
    figsize: tuple[float, float] | None = None
    legend: bool = True
    palette: Palette | None = None
    color_by: Any | None = None
    vmin: float | None = None
    vmax: float | None = None
    pc_axes: bool = False
    flipx: bool = False
    flipy: bool = False
    hover: list[str] | None = None
    show_axes: bool = False
    equal_axes: bool = DEFAULT_EQUAL_AXES
    renderer: str = "jupyterlab"
    clickable: bool = False
    clickable_n_neighbors: int = 15
    clickable_metric: str = "euclidean"

    @classmethod
    def new(cls, **kwargs) -> Self:
        """Create a new PlotlyPlotter object."""
        return cls(**kwargs)

    # pylint: disable=too-many-statements
    def plot(
        self,
        embedding_result: EmbedResult,
        data: np.ndarray | None = None,
        y: pd.DataFrame | pd.Series | np.ndarray | range | None = None,
        ctx: EmbedContext | None = None,
        _: Axes | None = None,
    ) -> go.Figure | go.FigureWidget:
        """Plot the embedded data."""
        if data is None and (
            not isinstance(self.color_by, FixedVectorColorBy)
            or (self.hover and ctx is not None)
        ):
            if ctx is None:
                raise ValueError("Must provide data")
            dataset = read_dataset_from_ctx(ctx)
            data = np.asarray(dataset[0])
            if y is None:
                y = dataset[1]

        coords = get_coords(embedding_result)
        # Capture the labels before a diagnostic replaces y with its scores.
        hover = (
            y.loc[:, self.hover] if self.hover and isinstance(y, pd.DataFrame) else None
        )

        title = self.title
        palette = self.palette
        color_continuous_scale = None
        range_color = None
        show_colorbar = None
        if palette is None and getattr(self.color_by, "scale", None) is None:
            palette = self.get_palette(ctx)
        # Setting the palette to "False" means to force the palette off so you get
        # the glasbey colors (e.g. you think the original dataset palette is bad)
        if not palette:
            palette = None
        if isinstance(self.color_by, Callable):
            y = self.color_by(data, y, coords, ctx)

            # name the color bar after the metric name
            # as it can be a bit long, stop after the first "-" or " " encountered
            # (or 5 characters if no such character exists)
            yname = str(self.color_by)
            yname_break = len(yname)
            for ch in [" ", "-"]:
                br = yname.find(ch)
                if br != -1 and br < yname_break:
                    yname_break = br
            if yname_break == -1:
                yname_break = 5
            yname = yname[:yname_break]

            if hasattr(self.color_by, "scale") and self.color_by.scale is not None:
                scale = self.color_by.scale
                vmin, vmax, scale_palette = scale.resolve(
                    np.asarray(y), self.vmin, self.vmax, palette
                )
                range_color = (vmin, vmax)
                color_continuous_scale = scale_palette
                palette = scale_palette
                show_colorbar = True
                if title is None:
                    title = str(self.color_by)

            y = pd.Series(y, name=yname)

        # did a log-log plot of N vs the average 15-NN distance in the embedded space
        # multiplying the 15-NN distance by 100 gave a good-enough value for the
        # point size when figsize=(9, 6)
        if self.cex is None:
            cex = 100.0 * (
                10.0 ** (0.4591008 - 0.3722813 * math.log10(coords.shape[0]))
            )
        else:
            cex = self.cex

        if self.alpha_scale is None:
            estimated_cex = 10.0 ** (
                0.4591008 - 0.3722813 * math.log10(coords.shape[0])
            )
            # if you are displaying the legend then presumably you would like it have
            # identifiable points, so make them more opaque: you can always zoom and
            # toggle points. If the legend is off we don't need to be as constrained
            alpha_lower = 0.8 if self.legend else 0.05
            alpha_upper = 1.0 if self.legend else 0.8
            alpha_scale = np.clip(estimated_cex * 2.0, alpha_lower, alpha_upper)
        else:
            alpha_scale = self.alpha_scale

        fig = plotly_embed_plot(
            coords,
            color_col=y,
            cex=math.sqrt(cex),
            alpha_scale=alpha_scale,
            palette=palette,
            title=title,
            figsize=self.figsize,
            legend=self.legend,
            pc_axes=self.pc_axes,
            flipx=self.flipx,
            flipy=self.flipy,
            hover=hover,
            show_axes=self.show_axes,
            equal_axes=self.equal_axes,
            color_continuous_scale=color_continuous_scale,
            range_color=range_color,
            show_colorbar=show_colorbar,
        )

        output_fig: go.Figure | go.FigureWidget = fig
        if self.clickable:
            click_fig = self.make_clickable(fig, ctx, n_items=len(coords))
            display(click_fig)
            output_fig = click_fig
        else:
            # if jupyterlab-plotly extension is not installed, try one of:
            #  colab, iframe, iframe-connected, sphinx-gallery
            fig.show(renderer=self.renderer)
            output_fig = fig

        return output_fig

    def make_clickable(
        self,
        fig: go.Figure,
        ctx: EmbedContext | None,
        *,
        n_items: int | None = None,
    ) -> go.FigureWidget | go.Figure:
        """Make the PlotlyPlotter object clickable."""
        if ctx is None:
            return fig
        knn = read_neighbors_with_ctx(
            metric=self.clickable_metric,
            n_neighbors=self.clickable_n_neighbors + 1,
            ctx=ctx,
            return_distance=False,
        )
        if knn is None:
            log.warning(
                "Clickable Plotly plot requested %d %s neighbors but none were found; "
                "falling back to a static figure",
                self.clickable_n_neighbors,
                self.clickable_metric,
            )
            return fig
        # For similarities such as a dot product, self need not rank first.
        put_self_first(knn.idx, None, self.clickable_metric, exclude_self=True)
        return clickable_neighbors(fig, knn.idx[:, 1:], n_items=n_items)

    def get_palette(self, ctx: EmbedContext | None) -> dict | None:
        """Get the palette for the PlotlyPlotter object, if it exists."""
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
        """Return the requirements for the PlotlyPlotter object."""
        if self.color_by is not None and hasattr(self.color_by, "requires"):
            return self.color_by.requires()
        return {}


def clickable_neighbors(
    plot: go.Figure, nn: np.ndarray, *, n_items: int | None = None
) -> go.FigureWidget:
    """Highlight input neighbors by original row ID, even across category traces."""
    validate_neighbor_indices(nn, n_items)
    widget = go.FigureWidget(plot)
    positions = {
        int(row[0]): (i, j)
        for i, trace in enumerate(widget.data)
        for j, row in enumerate(trace.customdata)
    }
    sizes = [trace.marker.size for trace in widget.data]
    symbols = [trace.marker.symbol for trace in widget.data]
    selected = None

    def highlight_neighbors(trace, points, state):
        nonlocal selected
        if not points.point_inds:
            return
        i, j = points.trace_index, points.point_inds[0]
        selected = None if selected == (i, j) else (i, j)
        marker_sizes = [
            [size] * len(t.x) for size, t in zip(sizes, widget.data, strict=True)
        ]
        marker_symbols = [
            [s] * len(t.x) for s, t in zip(symbols, widget.data, strict=True)
        ]
        if selected is not None:
            marker_sizes[i][j] *= 1.5
            marker_symbols[i][j] = "diamond"
            row = int(trace.customdata[j][0])
            for neighbor in nn[row]:
                # Plotly omits rows with a missing category.
                if neighbor in positions:
                    t, k = positions[neighbor]
                    marker_sizes[t][k] = 2 * sizes[t]
        with widget.batch_update():
            for t, datum in enumerate(widget.data):
                datum.marker.size = marker_sizes[t]
                datum.marker.symbol = marker_symbols[t]

    for trace in widget.data:
        trace.marker.line.width = 0
        trace.on_click(highlight_neighbors)
    return widget


def plotly_result_plot(embed_result: dict, **kwargs):
    """Plot the result of an embedding using Plotly."""
    return PlotlyPlotter(**kwargs).plot(
        embed_result["coords"], ctx=embed_result["context"]
    )


def plot_color(
    embed_result: EmbedResult | dict[str, Any],
    values: np.ndarray | Sequence[float],
    **plot_kwargs,
) -> go.Figure | go.FigureWidget:
    """Convenience helper to color an existing embedding with a numeric vector.

    Accepts any PlotlyPlotter init kwargs (cex, alpha_scale, hover, clickable, etc.)
    via **plot_kwargs.
    """
    coords = get_coords(embed_result)
    values = normalize_color_values(values, coords.shape[0])
    ctx = get_ctx_from_embed_result(embed_result)

    plotter_kwargs: dict[str, Any] = dict(plot_kwargs)
    label = plotter_kwargs.pop("label", None)

    palette = plotter_kwargs.get("palette", "magma")
    vmin = plotter_kwargs.get("vmin")
    vmax = plotter_kwargs.get("vmax")

    plotter_kwargs["palette"] = palette
    plotter_kwargs.setdefault("renderer", "jupyterlab")
    plotter_kwargs["color_by"] = FixedVectorColorBy(
        values=values,
        scale=ColorScale(vmin=vmin, vmax=vmax, palette=palette),
        label=label,
    )

    plotter = PlotlyPlotter.new(**plotter_kwargs)
    return plotter.plot(embed_result, ctx=ctx)
