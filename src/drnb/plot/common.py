from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Literal, overload

import numpy as np
import pandas as pd

from drnb.embed import get_coords
from drnb.plot.themes import DEFAULT_OTHER_COLOR, ThemeSpec
from drnb.types import EmbeddingInput

if TYPE_CHECKING:
    import plotly.graph_objects as go
    from matplotlib.axes import Axes
    from matplotlib.cm import ScalarMappable
    from matplotlib.figure import Figure

    from drnb.plot.annotations import Callout
    from drnb.plot.colorby import ColorByLike
    from drnb.plot.grid import GridAxes
    from drnb.plot.palette import Highlight, Palette
    from drnb.types import ActionConfig


def embedding_labels(result: EmbeddingInput, column: int | str = -1) -> pd.Series:
    """Read the labels used to color an embedding.

    Parameters
    ----------
    result : mapping
        Pipeline or experiment result with a dataset context.
    column : str or int, default -1
        Target column name or position. The last column supplies the
        default plot colors.

    Returns
    -------
    pandas.Series
        Labels in point order with a fresh positional index. A dataset
        without a target uses the row numbers.
    """
    from drnb.plot.color_helpers import get_ctx_from_embed_result, plot_inputs

    ctx = get_ctx_from_embed_result(result)
    if ctx is None:
        raise ValueError("Reading labels requires a result with dataset context")
    coords = get_coords(result)
    _, labels = plot_inputs(coords, None, None, ctx, None)
    frame = pd.DataFrame(labels)
    if len(frame) != len(coords):
        raise ValueError("Expected one label per point")
    values = frame.iloc[:, column] if isinstance(column, int) else frame[column]
    return values.reset_index(drop=True)


def embedding_frame(
    result: EmbeddingInput,
    *,
    pc_axes: bool = False,
    flipx: bool = False,
    flipy: bool = False,
    **columns,
) -> pd.DataFrame:
    """Build a table for plotting an embedding with Seaborn or Plotly Express.

    Parameters
    ----------
    result : array-like or mapping
        Coordinates or a result containing them.
    pc_axes : bool, default False
        Project the embedding onto its first two principal components.
    flipx, flipy : bool, default False
        Negate the x or y coordinates after projection.
    **columns : array-like
        Additional columns in point order, e.g. species=y. Series indices
        are ignored. The names x, y and idx are reserved.

    Returns
    -------
    pandas.DataFrame
        Coordinates x and y, original row positions idx and the supplied
        columns. Use hue="species" in Seaborn or color="species" in Plotly.
    """
    from drnb.plot.util import plot_coordinates

    if {"x", "y", "idx"}.intersection(columns):
        raise ValueError("x, y and idx are reserved for the embedding")
    coords = get_coords(result)
    x, y = plot_coordinates(coords, pc_axes=pc_axes, flipx=flipx, flipy=flipy)
    return pd.DataFrame(
        {
            "x": x,
            "y": y,
            "idx": np.arange(len(coords)),
            **{
                k: v.array if isinstance(v, pd.Series) else v
                for k, v in columns.items()
            },
        }
    )


@overload
def plot_embedding(
    result: EmbeddingInput,
    *,
    backend: Literal["seaborn"] = "seaborn",
    ax: Axes | None = None,
    legend: bool | Literal["force"] = True,
    theme: ThemeSpec = "default",
    colorbar: bool | Callable[[ScalarMappable], object] = True,
    highlight: Highlight | None = None,
    other_color: str | None = DEFAULT_OTHER_COLOR,
    label_centers: bool = False,
    callouts: Sequence[Callout] = (),
    labels: pd.DataFrame | pd.Series | np.ndarray | range | None = None,
    data: np.ndarray | None = None,
    fixed: np.ndarray | None = None,
    color_by: ColorByLike | None = None,
    palette: Palette | Literal[False] | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    cex: float | None = None,
    alpha_scale: float | None = None,
    title: str | None = None,
    figsize: tuple[float, float] | None = None,
    pc_axes: bool = False,
    flipx: bool = False,
    flipy: bool = False,
    show_axes: bool = False,
    equal_axes: bool = True,
    show: bool = False,
) -> Axes: ...


@overload
def plot_embedding(
    result: EmbeddingInput,
    *,
    backend: Literal["plotly"],
    legend: bool = True,
    hover: list[str] | None = None,
    renderer: str = "jupyterlab",
    clickable: bool = False,
    clickable_n_neighbors: int = 15,
    clickable_metric: str = "euclidean",
    labels: pd.DataFrame | pd.Series | np.ndarray | range | None = None,
    data: np.ndarray | None = None,
    fixed: np.ndarray | None = None,
    color_by: ColorByLike | None = None,
    palette: Palette | Literal[False] | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    cex: float | None = None,
    alpha_scale: float | None = None,
    title: str | None = None,
    figsize: tuple[float, float] | None = None,
    pc_axes: bool = False,
    flipx: bool = False,
    flipy: bool = False,
    show_axes: bool = False,
    equal_axes: bool = True,
    show: bool = False,
) -> go.Figure | go.FigureWidget: ...


def plot_embedding(
    result: EmbeddingInput,
    *,
    backend: Literal["seaborn", "plotly"] = "seaborn",
    ax: Axes | None = None,
    labels: pd.DataFrame | pd.Series | np.ndarray | range | None = None,
    data: np.ndarray | None = None,
    fixed: np.ndarray | None = None,
    color_by: ColorByLike | None = None,
    palette: Palette | Literal[False] | None = None,
    legend: bool | Literal["force"] = True,
    vmin: float | None = None,
    vmax: float | None = None,
    cex: float | None = None,
    alpha_scale: float | None = None,
    title: str | None = None,
    figsize: tuple[float, float] | None = None,
    pc_axes: bool = False,
    flipx: bool = False,
    flipy: bool = False,
    show_axes: bool = False,
    equal_axes: bool = True,
    theme: ThemeSpec = "default",
    colorbar: bool | Callable[[ScalarMappable], object] = True,
    highlight: Highlight | None = None,
    other_color: str | None = DEFAULT_OTHER_COLOR,
    label_centers: bool = False,
    callouts: Sequence[Callout] = (),
    hover: list[str] | None = None,
    renderer: str = "jupyterlab",
    clickable: bool = False,
    clickable_n_neighbors: int = 15,
    clickable_metric: str = "euclidean",
    show: bool = False,
) -> Axes | go.Figure | go.FigureWidget:
    """Draw one embedding as a static or interactive scatter plot.

    Parameters
    ----------
    result : ndarray or mapping
        Coordinates of shape (n_points, 2), a pipeline result or a saved fit.
    backend : {"seaborn", "plotly"}, default "seaborn"
        Use Matplotlib through Seaborn or create an interactive Plotly figure.
    ax : Axes, optional
        Existing Matplotlib panel for a static plot.
    labels : array-like or DataFrame, optional
        Labels in point order. Defaults to the saved target. For a table,
        the last column determines the colors.
    data : ndarray, optional
        Input features for diagnostics. Read from the result when needed.
    fixed : ndarray, optional
        Align the display to these reference coordinates by translation,
        rotation and possible reflection. Both arrays must have the same
        points in the same order. Diagnostics use the original coordinates.
    color_by : str, tuple or callable, optional
        Diagnostic to compute instead of coloring by label. Use "nbrpres",
        "rte", "lid", "ko", "so", (name, options), or a function accepting
        (data, labels, coords, context) and returning one value per point.
    palette : str, sequence, mapping or False, optional
        Palette name, colors or label-to-color mapping. False ignores the
        saved palette, as does supplying new labels.
    legend : bool or "force", default True
        Show the legend. Use "force" to keep large legends on static plots.
    vmin, vmax : float, optional
        Limits of the diagnostic color scale.
    cex : float, optional
        Marker area in square points for static plots. Plotly uses its
        square root as the marker diameter in pixels.
    alpha_scale : float, optional
        Opacity from 0 to 1. Missing marker settings depend on point count
        and, for static plots, the initial panel dimensions.
    title : str, optional
        Panel heading. A diagnostic can supply a default heading.
    figsize : pair of float, optional
        Width and height in inches. Plotly uses 100 pixels per inch.
    pc_axes : bool, default False
        Project the display onto the first two principal components.
    flipx, flipy : bool, default False
        Reflect the displayed x or y coordinates after projection.
    show_axes : bool, default False
        Draw axes and tick labels.
    equal_axes : bool, default True
        Keep the same physical scale on both axes.
    theme : {"default", "paper", "dark"} or Theme, optional
        Static plot style, independent of the class palette.
    colorbar : bool or callable, default True
        Show a static diagnostic colorbar or pass a function to place
        the Matplotlib ScalarMappable on custom axes.
    highlight : sequence or mapping, optional
        Labels to draw in front on a static plot, optionally mapped to
        colors. Use with labels instead of a diagnostic.
    other_color : color or None, default "#b8c5cf"
        Background color for unselected points. None hides them.
    label_centers : bool, default False
        Label group medians on a static plot.
    callouts : sequence of Callout, optional
        Annotate subsets on a static plot using masks in original row order.
    hover : list of str, optional
        Target columns to show in Plotly tooltips.
    renderer : str, default "jupyterlab"
        Plotly renderer for immediate display.
    clickable : bool, default False
        With Plotly and a dataset context, click to highlight neighbors.
    clickable_n_neighbors : int, default 15
        Number of input neighbors to highlight.
    clickable_metric : str, default "euclidean"
        Input distance metric for the clickable plot.
    show : bool, default False
        Display a standalone plot immediately.

    Returns
    -------
    matplotlib.axes.Axes or plotly.graph_objects.Figure or FigureWidget
        Editable panel, interactive plot or clickable widget.

    Examples
    --------
    >>> xy = np.array([[0, 0], [1, 0], [0, 1]])
    >>> ax = plot_embedding(xy, labels=np.array(["A", "B", "B"]), theme="paper")
    """
    from drnb.plot.color_helpers import get_ctx_from_embed_result
    from drnb.plot.colorby import create_color_by
    from drnb.plot.factory import plotter_class

    coords = get_coords(result)
    ctx = get_ctx_from_embed_result(result)
    if labels is not None and palette is None and color_by is None:
        # The saved palette describes the saved target, not new labels.
        palette = False
    if backend == "seaborn":
        if (
            hover is not None
            or clickable
            or renderer != "jupyterlab"
            or clickable_n_neighbors != 15
            or clickable_metric != "euclidean"
        ):
            raise ValueError(
                "Hover, click and renderer options require backend='plotly'"
            )
        options = dict(
            theme=theme,
            colorbar=colorbar,
            highlight=highlight,
            other_color=other_color,
            label_centers=label_centers,
            callouts=callouts,
        )
    else:
        if (
            theme != "default"
            or colorbar is not True
            or highlight is not None
            or label_centers
            or callouts
            or legend == "force"
            or other_color != DEFAULT_OTHER_COLOR
        ):
            raise ValueError("Static styling and annotations require backend='seaborn'")
        options = dict(
            hover=hover,
            renderer=renderer,
            clickable=clickable,
            clickable_n_neighbors=clickable_n_neighbors,
            clickable_metric=clickable_metric,
        )
    plotter = plotter_class(backend)(
        color_by=create_color_by(color_by) if color_by is not None else None,
        palette=palette,
        legend=legend,
        vmin=vmin,
        vmax=vmax,
        cex=cex,
        alpha_scale=alpha_scale,
        title=title,
        figsize=figsize,
        pc_axes=pc_axes,
        flipx=flipx,
        flipy=flipy,
        show_axes=show_axes,
        equal_axes=equal_axes,
        show=show,
        **options,
    )
    return plotter.plot(coords, data, labels, ctx, ax, fixed=fixed)


def plot_grid(
    rows: Mapping[str, Mapping[str, EmbeddingInput | None]],
    *,
    align: bool = True,
    metrics: str | Sequence[str] | None = None,
    metric_format: str | None = None,
    labels: pd.DataFrame | pd.Series | np.ndarray | range | None = None,
    palette: Palette | Literal[False] | None = None,
    legend: bool | Literal["row", "force"] = "row",
    highlight: Highlight | None = None,
    other_color: str | None = DEFAULT_OTHER_COLOR,
    label_centers: bool = False,
    callouts: Sequence[Callout] = (),
    color_by: ColorByLike | None = None,
    data: np.ndarray | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    colorbar: bool | Literal["row"] | Callable[[ScalarMappable], object] = "row",
    cex: float | None = None,
    alpha_scale: float | None = None,
    pc_axes: bool = False,
    flipx: bool = False,
    flipy: bool = False,
    show_axes: bool = False,
    equal_axes: bool = True,
    theme: ThemeSpec = "default",
    title: str = "",
    subtitle: str = "",
    footer: str = "",
    row_titles: Mapping[str, str] | None = None,
    column_titles: Mapping[str, str] | None = None,
    grid_color: str | None = None,
    axes: GridAxes | None = None,
    figsize: tuple[float, float] | None = None,
    show: bool = False,
) -> tuple[Figure, np.ndarray] | None:
    """Compare existing embeddings in a grid of Matplotlib scatter plots.

    Each row usually represents one dataset and each column one method.
    The first available embedding in each row sets the orientation. Plotting
    leaves the input coordinates and stored scores unchanged.

    Parameters
    ----------
    rows : mapping
        Each key names a row. Its value maps panel headings to pipeline
        results, saved fits or arrays of shape (n_points, 2). Insertion
        order determines layout. Give each row the same number of entries.
        Use None for a missing panel. Matching headings appear only once.
    align : bool, default True
        Translate, rotate and, if helpful, reflect each embedding to match
        the first in its row. Points must correspond in the same order.
        Set False for unrelated point sets or to keep the original orientations.
    metrics : str or sequence of str, optional
        Stored scores to print below each panel. Use a full label or a
        unique short name such as "nnp-15". A missing score gets a dash.
        Selecting scores never runs an evaluation.
    metric_format : str, optional
        Format each score with {label} (the stored name) and {value} (the
        numeric score), e.g. "{label} {value:.2%}". Neighbor overlap and
        standard triplet accuracy use percentages. Correlations and other
        scores use three decimals.
    labels : array-like or DataFrame, optional
        One label per point, in the same order in every panel. Defaults to
        the last target column of each saved dataset. A DataFrame also
        uses its last column. Hex color strings specify colors directly.
    palette : str, sequence, mapping or False, optional
        Seaborn palette name, ordered colors or mapping from labels to
        colors. False ignores a saved palette. Explicit labels also bypass
        the saved palette. Themes leave class colors unchanged.
    legend : {"row", True, False, "force"}, default "row"
        Share a legend at the end of each row with matching targets.
        True requests one per panel, False hides legends and "force"
        also shows legends with many categories.
    highlight : sequence or mapping, optional
        Labels to draw in front, optionally mapped to colors. Use the
        stored label type, e.g. ["3", "5"] for MNIST.
    other_color : color or None, default "#b8c5cf"
        Color of unselected points when highlighting. None hides them.
    label_centers : bool, default False
        Write each visible group name at its coordinate-wise median.
    callouts : sequence of Callout, optional
        Draw arrows to the same observations in every panel. Supply each
        Boolean mask in the original point order, before highlighting.
    color_by : str, tuple or callable, optional
        Color by a diagnostic instead of class labels. Choose "nbrpres",
        "rte", "lid", "ko" or "so", or pass (name, options). A callable
        receives (data, labels, coords, context) and returns one value per
        point. Diagnostics see the original coordinates and can require
        input data. Incompatible with highlight and label_centers.
    data : ndarray, optional
        Original features for a diagnostic, shared across panels. Otherwise
        read them from each result's context when needed.
    vmin, vmax : float, optional
        Lower and upper limits of the diagnostic color scale.
    colorbar : {"row", True, False} or callable, default "row"
        Share a colorbar where the diagnostic has a common scale. True
        requests separate bars, False hides them. A callable receives a
        Matplotlib ScalarMappable for custom placement.
    cex : float, optional
        Marker area in square points. Estimated from the point count and
        the shorter side of the initial panel.
    alpha_scale : float, optional
        Marker opacity from 0 to 1. Estimated from marker area, panel
        size and point count. Either marker setting can be overridden.
    pc_axes : bool, default False
        Project each panel onto its own first two principal components
        after alignment.
    flipx, flipy : bool, default False
        Reflect the displayed x or y coordinates, respectively.
    show_axes : bool, default False
        Show axis lines, tick marks and tick labels.
    equal_axes : bool, default True
        Use the same physical scale on both axes. False fills each panel.
    theme : {"default", "paper", "dark"} or Theme, default "default"
        Style the background, text and dividers.
    title, subtitle, footer : str, optional
        Figure-wide text for a new figure. When supplying axes, add text
        to their parent figure instead.
    row_titles, column_titles : mapping, optional
        Replace selected row names or column headings for display.
    grid_color : color, optional
        Color of vertical dividers. Defaults to the theme's rule color
        unless it uses horizontal dividers. An empty string hides them.
    axes : Axes or array-like of Axes, optional
        Existing panels on one figure, matching the grid shape. A single
        row or column accepts a flat sequence.
    figsize : pair of float, optional
        Width and height in inches for a new figure. Defaults to 4.5 inches
        per column and 3.5 per row, plus space for figure text.
    show : bool, default False
        Display the figure immediately and return None.

    Returns
    -------
    (Figure, ndarray) or None
        The figure and a two-dimensional array of axes, even for one
        panel, unless show=True.

    Raises
    ------
    ValueError
        If row widths differ, aligned panels have different point counts,
        a metric is unknown or ambiguous, or supplied axes do not match
        the grid.

    See Also
    --------
    plot_embedding : Draw a single static or interactive embedding.
    plot_paired : Compare two columns of scores across datasets.

    Examples
    --------
    Compare two existing results with their stored neighbor scores.

        rows = {"MNIST": {"t-SNE": tsne_result, "UMAP": umap_result}}
        fig, axes = plot_grid(rows, metrics="nnp-15", theme="dark")

    To see the original orientation of two coordinate arrays, turn off
    alignment.

    >>> xy = np.array([[0, 0], [1, 0], [0, 2]])
    >>> row = {"": {"Original": xy, "Reflected": xy[:, ::-1]}}
    >>> fig, axes = plot_grid(row, align=False)
    >>> axes.shape
    (1, 2)
    """
    from drnb.experiment.report import plot_rows

    def result(value: EmbeddingInput | None):
        if value is None or isinstance(value, Mapping):
            return value
        return {"coords": get_coords(value)}

    return plot_rows(
        [
            (name, list(row), [result(r) for r in row.values()])
            for name, row in rows.items()
        ],
        theme=theme,
        title=title,
        subtitle=subtitle,
        footer=footer,
        metrics=metrics,
        metric_format=metric_format,
        align=align,
        labels=labels,
        palette=palette,
        legend=legend,
        highlight=highlight,
        other_color=other_color,
        label_centers=label_centers,
        callouts=callouts,
        color_by=color_by,
        data=data,
        vmin=vmin,
        vmax=vmax,
        colorbar=colorbar,
        cex=cex,
        alpha_scale=alpha_scale,
        pc_axes=pc_axes,
        flipx=flipx,
        flipy=flipy,
        show_axes=show_axes,
        equal_axes=equal_axes,
        row_titles=row_titles,
        column_titles=column_titles,
        grid_color=grid_color,
        axes=axes,
        figsize=figsize,
        show=show,
    )


def plot_recipe(
    result: Mapping[str, object],
    *,
    backend: Literal["seaborn", "plotly"] = "seaborn",
    color_by: ColorByLike | Sequence[ColorByLike] | None = None,
    extras: ActionConfig | Sequence[ActionConfig] | None = None,
    axes: GridAxes | None = None,
    show: bool = False,
    **options,
):
    """Replay a pipeline's plotting options without fitting the embedding again.

    Parameters
    ----------
    result : mapping
        Pipeline or saved result with coordinates and dataset context.
    backend : {"seaborn", "plotly"}, default "seaborn"
        Renderer for the target and diagnostic scatter plots.
    color_by : str, tuple, callable or sequence, optional
        Add one panel per diagnostic. Accepts the same names, (name, options)
        pairs and functions as plot_embedding. Matching triplet diagnostics
        share a sample within the call.
    extras : str, tuple or sequence, optional
        Add "nnphist", "rthist", "rpscatter" or "lidhist" panels. Use
        (name, options) to configure an individual panel.
    axes : Axes or array-like of Axes, optional
        Existing Matplotlib panels for a static recipe, one per plot in
        display order. Pass a flat sequence or a single row.
    show : bool, default False
        Display standalone plots as they are created.
    **options
        Scatter plot settings accepted by the selected backend, e.g.
        palette, legend, cex and alpha_scale. To replay a configuration
        from create_pipeline(plot=options), use plot_recipe(fit, **options).

    Returns
    -------
    list
        The target plot, then one plot per diagnostic, then the extras.
        Extras always use Matplotlib, even with the Plotly backend.

    Examples
    --------
    Compare a fit's labels with local neighbor preservation.

        target, overlap = plot_recipe(fit, color_by="nbrpres")
    """
    from drnb.plot.color_helpers import get_ctx_from_embed_result, plot_inputs
    from drnb.plot.factory import create_plotters

    ctx = get_ctx_from_embed_result(result)
    if ctx is None:
        raise ValueError("A recipe needs a pipeline or experiment result with context")
    plotters = create_plotters(
        dict(backend=backend, color_by=color_by, extras=extras, show=show, **options)
    )
    if axes is None:
        panels = [None] * len(plotters)
    else:
        from drnb.plot.grid import grid_axes

        _, grid = grid_axes(
            1, len(plotters), np.asarray(axes, dtype=object).ravel(), None
        )
        panels = grid[0]

    coords = get_coords(result)
    _, labels = plot_inputs(coords, None, None, ctx, None)
    run_ctx = ctx.for_diagnostics(None, coords)
    return [
        plotter.plot(coords, y=labels, ctx=run_ctx, ax=ax)
        for plotter, ax in zip(plotters, panels, strict=True)
    ]


def result_plot(
    embed_result: dict,
    plot_type: Literal["sns", "plotly"] = "sns",
    *,
    show: bool = True,
    **kwargs,
) -> Axes | go.Figure | go.FigureWidget | None:
    """Legacy display helper. Use show=False to keep an editable Plotly figure."""
    if plot_type == "sns":
        return plot_embedding(embed_result, show=show, **kwargs)
    if plot_type == "plotly":
        fig = plot_embedding(embed_result, backend="plotly", show=show, **kwargs)
        # Returning a displayed figure would render it twice at the end of a cell.
        return None if show else fig
    raise ValueError(f"Unknown plot_type {plot_type}")
