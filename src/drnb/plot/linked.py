"""Compare the same observations in two interactive plots."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import numpy as np
import pandas as pd

from drnb.embed import get_coords
from drnb.plot.align import kabsch_best_align
from drnb.plot.color_helpers import get_ctx_from_embed_result
from drnb.plot.common import plot_interactive
from drnb.types import EmbeddingInput

if TYPE_CHECKING:
    from collections.abc import Sequence

    import plotly.graph_objects as go

    from drnb.plot.palette import Palette

    RowIds = Sequence | np.ndarray | pd.Index | pd.Series


def _match_rows(left, right, n, row_ids):
    if row_ids is None:
        if (
            left is None
            or not left.input_digest
            or right is None
            or (left.input_digest != right.input_digest)
        ):
            raise ValueError(
                "Cannot verify a shared input. Supply row_ids for both fits."
            )
        return np.arange(n).astype(str), np.arange(n)

    first, second = (pd.Index(ids) for ids in row_ids)
    for ids in (first, second):
        if len(ids) != n or ids.hasnans or not ids.is_unique:
            raise ValueError("Expected one unique, nonmissing row_ids value per point")
    order = second.get_indexer(first)
    if (order < 0).any():
        raise ValueError("Both sets of row_ids must identify the same observations")
    # Plotly serializes point IDs as strings.
    names = first.astype(str)
    if not names.is_unique:
        raise ValueError("row_ids must also be unique as displayed strings")
    return names.to_numpy(), order


def _link_selection(widget: go.FigureWidget) -> None:
    def highlight(ids):
        with widget.batch_update():
            for trace in widget.data:
                trace.selectedpoints = (
                    [i for i, key in enumerate(trace.ids) if key in ids]
                    if ids
                    else None
                )

    def selected_ids():
        return {t.ids[i] for t in widget.data for i in t.selectedpoints or ()}

    pending = None

    def remove_outline(layout, selections):
        nonlocal pending
        # Plotly adds hits from a retained box or lasso to the next brush
        # in the other panel. Clearing it sends an empty selection event.
        if layout.to_plotly_json().get("selections"):
            pending = selected_ids()
            widget.plotly_relayout({"selections": []})

    def select(trace, points, selector):
        nonlocal pending
        # Plotly reports each trace, including those with no hits.
        if trace is widget.data[-1]:
            highlight(selected_ids() or pending)
            pending = None

    def click(trace, points, state):
        if points.point_inds:
            i = points.point_inds[0]
            highlight(set() if i in (trace.selectedpoints or ()) else {trace.ids[i]})

    widget.layout.on_change(remove_outline, "selections")
    for trace in widget.data:
        trace.on_selection(select)
        trace.on_click(click)


def plot_linked(
    left: EmbeddingInput,
    right: EmbeddingInput,
    *,
    row_ids: tuple[RowIds, RowIds] | None = None,
    align: bool = True,
    labels: pd.DataFrame | pd.Series | np.ndarray | range | None = None,
    hover: list[str] | None = None,
    palette: Palette | Literal[False] | None = None,
    titles: tuple[str, str] | None = None,
) -> go.FigureWidget:
    """Select observations in either fit and highlight them in both.

    Use a live notebook kernel. Drag a box or lasso around points, or
    click one point. Use Clear selection or click a highlighted point
    to restore both panels.

    Parameters
    ----------
    left, right : ndarray or mapping
        Two sets of 2D coordinates, pipeline results or saved fits.
        The default matches positions only for fits with the same saved
        digest of the ordered input features.
    row_ids : pair of sequences, optional
        One sequence per fit in its own row order. Use the same unique,
        nonmissing IDs in both. Supply these for arrays, older fits or
        reordered rows. These IDs take precedence over saved digests.
    align : bool, default True
        Rotate, reflect and translate the right view to match the left.
        Neither input changes.
    labels : array-like or DataFrame, optional
        Colors for both views in left row order. Defaults to the left
        result's saved target. A table's last column controls color.
        Missing categorical labels hide the point in both panels.
    hover : list of str, optional
        Additional columns from that table to show alongside the row ID.
    palette : str, sequence, mapping or False, optional
        Passed to plot_interactive for both views.
    titles : pair of str, optional
        Panel headings. Defaults to method names when available.

    Returns
    -------
    plotly.graph_objects.FigureWidget
        Display the widget in a notebook. No neighbor graph is needed.

    Examples
    --------
    >>> import numpy as np
    >>> from drnb.plot import plot_linked
    >>> xy = np.array([[0, 0], [1, 0], [0, 2]])
    >>> ids = ["a", "b", "c"]
    >>> fig = plot_linked(xy, xy[::-1], row_ids=(ids, ids[::-1]))
    >>> list(fig.data[1].ids)
    ['a', 'b', 'c']
    """
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    x, y = get_coords(left), get_coords(right)
    if x.ndim != 2 or x.shape[1] != 2 or not len(x) or y.shape != x.shape:
        raise ValueError("Expected two nonempty 2D fits with the same number of rows")
    a, b = get_ctx_from_embed_result(left), get_ctx_from_embed_result(right)
    ids, order = _match_rows(a, b, len(x), row_ids)
    aligned = kabsch_best_align(x if align else None, y[order])
    if titles is None:
        titles = (
            a.embed_method_name if a else "Left",
            b.embed_method_name if b else "Right",
        )

    # Split into categories just once. Reuse the colors and hover fields
    # after joining the right coordinates to the left rows.
    base = plot_interactive(left, labels=labels, hover=hover, palette=palette)
    fig = make_subplots(rows=1, cols=2, subplot_titles=titles, horizontal_spacing=0.04)
    for trace in base.data:
        rows = np.asarray(trace.customdata)[:, 0].astype(int)
        trace.ids = ids[rows]
        trace.hovertemplate = "ID=%{id}<br>" + trace.hovertemplate
        trace.selected.marker.opacity = 1
        trace.unselected.marker.opacity = 0.12
        fig.add_trace(trace, row=1, col=1)
        trace.update(x=aligned[rows, 0], y=aligned[rows, 1], showlegend=False)
        fig.add_trace(trace, row=1, col=2)
    fig.update_layout(
        dragmode="select",
        hoverdistance=6,
        coloraxis=base.layout.coloraxis,
        showlegend=base.layout.showlegend,
        legend=dict(orientation="h", y=-0.02),
        updatemenus=[
            dict(
                type="buttons",
                showactive=False,
                x=1,
                xanchor="right",
                y=-0.02,
                yanchor="top",
                buttons=[
                    dict(
                        label="Clear selection",
                        method="update",
                        args=[{"selectedpoints": [None]}, {"selections": []}],
                    )
                ],
            )
        ],
        margin=dict(t=45, l=8, r=8, b=45),
        plot_bgcolor=base.layout.plot_bgcolor,
    )
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False, scaleanchor="x", col=1)
    fig.update_yaxes(visible=False, scaleanchor="x2", col=2)
    widget = go.FigureWidget(fig)
    _link_selection(widget)
    return widget
