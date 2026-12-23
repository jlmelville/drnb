from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Literal, overload

import numpy as np
import pandas as pd

from drnb.embed import get_coords
from drnb.types import EmbeddingInput

if TYPE_CHECKING:
    import plotly.graph_objects as go
    from matplotlib.axes import Axes

    from drnb.plot.colorby import ColorByLike
    from drnb.plot.grid import GridAxes
    from drnb.plot.themes import ThemeSpec


def embedding_labels(result: EmbeddingInput, column: int | str = -1) -> pd.Series:
    """Read a target column in the original row order of a run or saved result.

    The default is the last column, as in a standard plot. Use a column
    name or integer position for a multi-column target. Datasets without
    a target use positional row IDs, following read_target.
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
    """Return x, y and positional row IDs (idx) for Seaborn or Plotly Express.

    Additional columns follow the coordinates in row order, even for Series
    with an unrelated index. For example, use embedding_frame(result, species=y)
    with hue="species" in Seaborn or color="species" in Plotly Express.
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
    result: EmbeddingInput, *, backend: Literal["seaborn"] = "seaborn", **kwargs
) -> Axes: ...


@overload
def plot_embedding(
    result: EmbeddingInput, *, backend: Literal["plotly"], **kwargs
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
    show: bool = False,
    **kwargs,
) -> Axes | go.Figure | go.FigureWidget:
    """Build one editable embedding plot from a pipeline result, saved result or coordinates.

    Supply an existing Matplotlib ax or select backend="plotly" for a figure
    or clickable widget. By default the caller controls display. Pass labels
    in point order to override the saved target and its palette. A diagnostic such as
    color_by="lid" uses the original data, supplied here or read from the
    result context. Use fixed to align the display to another set of
    coordinates. Diagnostics always receive the original embedding.
    Triplet accuracy, neighbor preservation and mutual occurrence use the full
    score range across panels. Pass vmin or vmax to focus on a narrower range.
    For Matplotlib use colorbar=False to suppress a diagnostic bar or pass
    a function such as lambda m: fig.colorbar(m, cax=bar_ax) to place it.
    Pass theme="paper" or "dark" to style a static plot. adaptive_points=True
    estimates missing marker size and opacity from the available panel space.
    On static plots, highlight takes label values or a mapping to colors.
    Set other_color=None to hide unselected labels, label_centers=True to
    mark group medians, and callouts to a list of Callout objects.
    Other options go to the selected plotter.
    """
    from drnb.plot.color_helpers import get_ctx_from_embed_result
    from drnb.plot.colorby import create_color_by
    from drnb.plot.factory import plotter_class

    coords = get_coords(result)
    ctx = get_ctx_from_embed_result(result)
    if color_by is not None:
        kwargs["color_by"] = create_color_by(color_by)
    elif labels is not None:
        # The saved palette describes the saved target, not new labels.
        kwargs.setdefault("palette", False)
    plotter = plotter_class(backend)(show=show, **kwargs)
    return plotter.plot(coords, data, labels, ctx, ax, fixed=fixed)


def plot_grid(
    rows: Mapping[str, Mapping[str, EmbeddingInput | None]],
    *,
    theme: ThemeSpec = "default",
    title: str = "",
    subtitle: str = "",
    footer: str = "",
    metrics: str | Sequence[str] | None = None,
    metric_format: str | None = None,
    align: bool = False,
    axes: GridAxes | None = None,
    figsize: tuple[float, float] | None = None,
    show: bool = False,
    **kwargs,
):
    """Compare named rows of results without fitting or creating an experiment.

    Each row maps panel headings to standard_run results, saved results or
    coordinates. Give each row the same number of entries, using None for
    a missing panel. Shared headings appear once. Different headings appear
    above each panel. Metrics use stored scores and accept unambiguous short
    names. Alignment is opt-in and requires corresponding points within a row.
    Pass highlight, other_color, label_centers and callouts as in plot_embedding.
    A callout mask refers to the same original rows across all panels.

    Returns (figure, 2D axes) unless show=True. Supply your own axes to embed
    the grid in an existing figure and set figure text on that figure.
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
        axes=axes,
        figsize=figsize,
        show=show,
        **kwargs,
    )


def plot_recipe(
    result: Mapping[str, object],
    *,
    axes: GridAxes | None = None,
    show: bool = False,
    **options,
):
    """Replay a pipeline plot configuration on a fresh or saved result.

    Pass the same options as in `create_pipeline(plot=options)` using
    `plot_recipe(result, **options)`. Returns the target plot, one plot per
    color_by and then the extras, as editable Matplotlib axes or Plotly figures.
    Extras always use Matplotlib. Supply a grid of axes in row-major order
    for a static recipe, or use show=True for immediate standalone display.

    Matching triplet diagnostics share one sample within this call. The
    default uses saved pairs when available and repeats uncached draws.
    """
    from drnb.plot.color_helpers import get_ctx_from_embed_result, plot_inputs
    from drnb.plot.factory import create_plotters

    ctx = get_ctx_from_embed_result(result)
    if ctx is None:
        raise ValueError("A recipe needs a pipeline or experiment result with context")
    plotters = create_plotters(dict(show=show, **options))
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
