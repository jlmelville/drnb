from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Literal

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


def _embedding_inputs(result: EmbeddingInput, labels, palette, color_by):
    """Resolve the data source and colors before choosing how to draw the points."""
    from drnb.plot.color_helpers import get_ctx_from_embed_result
    from drnb.plot.colorby import create_color_by

    if labels is not None and palette is None and color_by is None:
        # The saved palette describes the saved target, not new labels.
        palette = False
    diagnostic = create_color_by(color_by) if color_by is not None else None
    return get_coords(result), get_ctx_from_embed_result(result), palette, diagnostic


def plot_embedding(
    result: EmbeddingInput,
    *,
    ax: Axes | None = None,
    fixed: np.ndarray | None = None,
    labels: pd.DataFrame | pd.Series | np.ndarray | range | None = None,
    palette: Palette | Literal[False] | None = None,
    legend: bool | Literal["force"] = True,
    highlight: Highlight | None = None,
    other_color: str | None = DEFAULT_OTHER_COLOR,
    label_centers: bool = False,
    callouts: Sequence[Callout] = (),
    color_by: ColorByLike | None = None,
    data: np.ndarray | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    colorbar: bool | Callable[[ScalarMappable], object] = True,
    cex: float | None = None,
    alpha_scale: float | None = None,
    pc_axes: bool = False,
    flipx: bool = False,
    flipy: bool = False,
    show_axes: bool = False,
    equal_axes: bool = True,
    theme: ThemeSpec = "default",
    title: str | None = None,
    figsize: tuple[float, float] | None = None,
    show: bool = False,
) -> Axes:
    """Draw one embedding on Matplotlib axes.

    Parameters
    ----------
    result : ndarray or mapping
        Coordinates of shape (n_points, 2), a pipeline result or a saved fit.
    ax : Axes, optional
        Existing panel to draw on. By default, create a new figure.
    fixed : ndarray, optional
        Align the display to these reference coordinates by translation,
        rotation and possible reflection. Points must match in order.
        Diagnostics use the original coordinates.
    labels : array-like or DataFrame, optional
        Labels in point order. Defaults to the saved target. For a table,
        the last column determines the colors.
    palette : str, sequence, mapping or False, optional
        Palette name, colors or label-to-color mapping. False ignores the
        saved palette, as does supplying new labels.
    legend : bool or "force", default True
        Show the legend. Use "force" to keep large legends.
    highlight : sequence or mapping, optional
        Labels to draw in front, optionally mapped to colors. Use the
        stored label type, e.g. ["3", "5"] for MNIST.
    other_color : color or None, default "#b8c5cf"
        Color of unselected points when highlighting. None hides them.
    label_centers : bool, default False
        Write each visible group name at its coordinate-wise median.
    callouts : sequence of Callout, optional
        Annotate subsets using Boolean masks in the original point order.
    color_by : str, tuple or callable, optional
        Color by a diagnostic instead of class labels. Choose "nbrpres",
        "rte", "lid", "ko" or "so", or pass (name, options). A callable
        receives (data, labels, coords, context) and returns one value per
        point. Incompatible with highlight and label_centers.
    data : ndarray, optional
        Input features for diagnostics. Omit to load them when needed.
        To use saved labels, supply the original features in row order.
        For transformed features, pass aligned labels explicitly.
    vmin, vmax : float, optional
        Lower and upper limits of the diagnostic color scale. For a plain
        callable returning numeric scores, either bound enables a continuous
        scale. Categorical values and literal colors ignore these limits.
    colorbar : bool or callable, default True
        Show a diagnostic colorbar or pass a function to place the
        Matplotlib ScalarMappable on custom axes.
    cex : float, optional
        Marker area in square points. Estimated from the point count and
        the shorter side of the initial panel.
    alpha_scale : float, optional
        Marker opacity from 0 to 1. Estimated from marker area, panel
        size and point count. Either marker setting can be overridden.
    pc_axes : bool, default False
        Project onto the first two principal components after alignment.
    flipx, flipy : bool, default False
        Reflect the displayed x or y coordinates after projection.
    show_axes : bool, default False
        Show axis lines, tick marks and tick labels.
    equal_axes : bool, default True
        Use the same physical scale on both axes. False fills the panel.
    theme : {"default", "paper", "dark"} or Theme, default "default"
        Style the background and text independently of the class palette.
    title : str, optional
        Panel heading. A diagnostic can supply a default heading.
    figsize : pair of float, optional
        Width and height in inches for a new figure.
    show : bool, default False
        Display the standalone plot immediately.

    Returns
    -------
    matplotlib.axes.Axes
        The panel containing the embedding.

    See Also
    --------
    plot_grid : Compare several embeddings side by side.
    plot_interactive : Explore an embedding in Plotly.

    Examples
    --------
    >>> import numpy as np
    >>> from drnb.plot import plot_embedding
    >>> xy = np.array([[0, 0], [1, 0], [0, 1]])
    >>> ax = plot_embedding(xy, labels=np.array(["A", "B", "B"]), theme="paper")
    >>> [text.get_text() for text in ax.get_legend().get_texts()]
    ['A', 'B']
    """
    from drnb.plot.seaborn import SeabornPlotter

    coords, ctx, palette, diagnostic = _embedding_inputs(
        result, labels, palette, color_by
    )
    plotter = SeabornPlotter(
        palette=palette,
        legend=legend,
        highlight=highlight,
        other_color=other_color,
        label_centers=label_centers,
        callouts=callouts,
        color_by=diagnostic,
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
        theme=theme,
        title=title,
        figsize=figsize,
        show=show,
    )
    return plotter.plot(coords, data, labels, ctx, ax, fixed=fixed)


def plot_interactive(
    result: EmbeddingInput,
    *,
    fixed: np.ndarray | None = None,
    labels: pd.DataFrame | pd.Series | np.ndarray | range | None = None,
    palette: Palette | Literal[False] | None = None,
    legend: bool = True,
    color_by: ColorByLike | None = None,
    data: np.ndarray | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    cex: float | None = None,
    alpha_scale: float | None = None,
    pc_axes: bool = False,
    flipx: bool = False,
    flipy: bool = False,
    show_axes: bool = False,
    equal_axes: bool = True,
    title: str | None = None,
    figsize: tuple[float, float] | None = None,
    hover: list[str] | None = None,
    renderer: str = "jupyterlab",
    clickable: bool = False,
    clickable_n_neighbors: int = 15,
    clickable_metric: str = "euclidean",
    show: bool = False,
) -> go.Figure | go.FigureWidget:
    """Explore one embedding in Plotly, optionally highlighting neighbors on click.

    Parameters
    ----------
    result : ndarray or mapping
        Coordinates of shape (n_points, 2), a pipeline result or a saved fit.
    fixed : ndarray, optional
        Align the display to these reference coordinates by translation,
        rotation and possible reflection. Points must match in order.
        Diagnostics use the original coordinates.
    labels : array-like or DataFrame, optional
        Labels in point order. Defaults to the saved target. For a table,
        the last column determines the colors.
    palette : str, sequence, mapping or False, optional
        Palette name, colors or label-to-color mapping. False ignores the
        saved palette, as does supplying new labels.
    legend : bool, default True
        Show the class legend.
    color_by : str, tuple or callable, optional
        Color by a diagnostic instead of class labels. Choose "nbrpres",
        "rte", "lid", "ko" or "so", or pass (name, options). A callable
        receives (data, labels, coords, context) and returns one value per
        point.
    data : ndarray, optional
        Input features for diagnostics. Omit to load them when needed.
        To use saved labels or hover IDs, supply the original features in
        row order. For transformed features, pass aligned labels explicitly.
    vmin, vmax : float, optional
        Lower and upper limits of the diagnostic color scale. For a plain
        callable returning numeric scores, either bound enables a continuous
        scale. Categorical values and literal colors ignore these limits.
    cex : float, optional
        Marker size. Plotly uses its square root as the diameter in pixels.
        The default depends on the number of points.
    alpha_scale : float, optional
        Marker opacity from 0 to 1. Defaults to an estimate based on point count.
    pc_axes : bool, default False
        Project onto the first two principal components after alignment.
    flipx, flipy : bool, default False
        Reflect the displayed x or y coordinates after projection.
    show_axes : bool, default False
        Show axis lines, tick marks and tick labels.
    equal_axes : bool, default True
        Use the same physical scale on both axes.
    title : str, optional
        Panel heading. A diagnostic can supply a default heading.
    figsize : pair of float, optional
        Width and height in inches, converted at 100 pixels per inch.
    hover : list of str, optional
        Columns from the labels DataFrame to show in tooltips.
    renderer : str, default "jupyterlab"
        Plotly renderer for immediate display of a regular figure.
    clickable : bool, default False
        Click a point to highlight its neighbors in the input space.
        Requires a result with dataset context, saved neighbors and a
        widget-capable notebook.
    clickable_n_neighbors : int, default 15
        Number of input neighbors to highlight.
    clickable_metric : str, default "euclidean"
        Input distance metric for the neighbor search.
    show : bool, default False
        Display immediately. Assign the return value to avoid displaying
        the figure twice in a notebook.

    Returns
    -------
    plotly.graph_objects.Figure or FigureWidget
        An editable figure, or a widget when clickable=True and the
        requested neighbors are available.

    See Also
    --------
    plot_embedding : Draw a single Matplotlib panel.
    plot_grid : Compare several embeddings side by side.
    plot_linked : Select the same observations in two interactive views.

    Examples
    --------
    >>> import numpy as np
    >>> from drnb.plot import plot_interactive
    >>> xy = np.array([[0, 0], [1, 0], [0, 1]])
    >>> fig = plot_interactive(xy, labels=np.array(["A", "B", "B"]))
    >>> [trace.name for trace in fig.data]
    ['A', 'B']
    """
    from drnb.plot.plotly import PlotlyPlotter

    coords, ctx, palette, diagnostic = _embedding_inputs(
        result, labels, palette, color_by
    )
    plotter = PlotlyPlotter(
        palette=palette,
        legend=legend,
        color_by=diagnostic,
        vmin=vmin,
        vmax=vmax,
        cex=cex,
        alpha_scale=alpha_scale,
        pc_axes=pc_axes,
        flipx=flipx,
        flipy=flipy,
        show_axes=show_axes,
        equal_axes=equal_axes,
        title=title,
        figsize=figsize,
        hover=hover,
        renderer=renderer,
        clickable=clickable,
        clickable_n_neighbors=clickable_n_neighbors,
        clickable_metric=clickable_metric,
        show=show,
    )
    return plotter.plot(coords, data, labels, ctx, fixed=fixed)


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
        Use exp.select() or supply your own rows. Each key names a row.
        Its value maps panel headings to pipeline results, saved fits
        or arrays of shape (n_points, 2). Insertion order determines
        layout. Give each row the same number of entries. Use None for
        a missing panel. Matching headings appear only once.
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
        read them from each result's context when needed. To use saved
        labels, the supplied features must match each panel in row order.
    vmin, vmax : float, optional
        Lower and upper limits of the diagnostic color scale. For a plain
        callable returning numeric scores, either bound enables a continuous
        scale. Categorical values and literal colors ignore these limits.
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
    plot_embedding : Draw a single Matplotlib panel.
    plot_interactive : Explore an embedding in Plotly.
    plot_paired : Compare two columns of scores across datasets.

    Examples
    --------
    Compare two existing results with their stored neighbor scores.

        rows = {"MNIST": {"t-SNE": tsne_result, "UMAP": umap_result}}
        fig, axes = plot_grid(rows, metrics="nnp-15", theme="paper")

    To see the original orientation of two coordinate arrays, turn off
    alignment.

    >>> import numpy as np
    >>> from drnb.plot import plot_grid
    >>> xy = np.array([[0, 0], [1, 0], [0, 2]])
    >>> row = {"": {"Original": xy, "Reflected": xy[:, ::-1]}}
    >>> fig, axes = plot_grid(row, align=False)
    >>> axes.shape
    (1, 2)
    """
    import matplotlib.pyplot as plt

    from drnb.experiment.persistence import has_coordinates
    from drnb.experiment.report import grid_scores, warn_if_inputs_differ
    from drnb.plot import themes
    from drnb.plot.grid import grid_axes, plot_row

    widths = {len(row) for row in rows.values()}
    if len(widths) != 1 or 0 in widths:
        raise ValueError(
            "Supply a non-empty grid with the same number of panels in each row"
        )
    scores = grid_scores(rows, metrics)
    first_headings = list(next(iter(rows.values())))
    shared_headings = all(list(row) == first_headings for row in rows.values())
    options = dict(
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
    )
    owns_figure = axes is None
    style = themes.resolve(theme)
    if grid_color is None:
        grid_color = "" if style.row_dividers else style.rule
    with themes.context(style):
        fig, axes = grid_axes(
            len(rows),
            len(first_headings),
            axes,
            figsize,
            theme=style,
            title=title,
            subtitle=subtitle,
            footer=footer,
        )
        try:
            for i, (dataset, row) in enumerate(rows.items()):
                visible = [
                    None if isinstance(r, Mapping) and not has_coordinates(r) else r
                    for r in row.values()
                ]
                warn_if_inputs_differ(
                    dataset,
                    {
                        name: r
                        for name, r in zip(row, visible, strict=True)
                        if isinstance(r, Mapping)
                    },
                    set(scores[i][0]) if scores[i] else set(),
                )
                plot_row(
                    axes[i],
                    (row_titles or {}).get(dataset, dataset),
                    visible,
                    headings=[(column_titles or {}).get(m, m) for m in row]
                    if i == 0 or not shared_headings
                    else None,
                    scores=scores[i],
                    align=align,
                    grid_color=grid_color,
                    theme=style,
                    metric_format=metric_format,
                    options=options,
                )
        except Exception:
            if owns_figure:
                plt.close(fig)
            raise

    if show:
        plt.show()
        return None
    return fig, axes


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
        fig = plot_interactive(embed_result, show=show, **kwargs)
        # Returning a displayed figure would render it twice at the end of a cell.
        return None if show else fig
    raise ValueError(f"Unknown plot_type {plot_type}")
