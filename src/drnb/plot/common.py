from __future__ import annotations

from typing import TYPE_CHECKING, Literal, overload

import numpy as np
import pandas as pd

from drnb.embed import get_coords
from drnb.types import EmbeddingInput

if TYPE_CHECKING:
    import plotly.graph_objects as go
    from matplotlib.axes import Axes

    from drnb.plot.colorby import ColorByLike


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
    Other options go to the selected plotter.
    """
    from drnb.plot.color_helpers import get_ctx_from_embed_result
    from drnb.plot.colorby import create_color_by

    coords = get_coords(result)
    ctx = get_ctx_from_embed_result(result)
    if color_by is not None:
        kwargs["color_by"] = create_color_by(color_by)
    elif labels is not None:
        # The saved palette describes the saved target, not new labels.
        kwargs.setdefault("palette", False)
    if backend == "seaborn":
        from drnb.plot.seaborn import SeabornPlotter

        return SeabornPlotter(show=show, **kwargs).plot(
            coords, data, labels, ctx, ax, fixed=fixed
        )
    if backend == "plotly":
        from drnb.plot.plotly import PlotlyPlotter

        return PlotlyPlotter(show=show, **kwargs).plot(
            coords, data, labels, ctx, ax, fixed=fixed
        )
    raise ValueError(f"Unknown plot backend {backend!r}")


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
