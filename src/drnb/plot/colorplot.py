from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from drnb.embed import get_coords
from drnb.plot.common import plot_embedding, plot_interactive
from drnb.types import EmbedResult


def plot_color(
    embed_result: EmbedResult | dict[str, Any],
    values: np.ndarray | Sequence[float],
    *,
    backend: str = "seaborn",
    label: str | None = None,
    palette: str = "magma",
    vmin: float | None = None,
    vmax: float | None = None,
    show: bool = True,
    **kwargs,
):
    """Color an embedding by one numeric value per point.

    Parameters
    ----------
    embed_result : ndarray or mapping
        Coordinates or a result containing them.
    values : array-like
        Numeric values in the same order as the coordinates.
    backend : {"seaborn", "plotly"}, default "seaborn"
        Draw a static or interactive plot.
    label : str, optional
        Name of the quantity being plotted.
    palette : str, default "magma"
        Name of the continuous color map.
    vmin, vmax : float, optional
        Color limits. Use the same limits to compare different embeddings.
    show : bool, default True
        Display the standalone plot immediately.
    **kwargs
        Options for plot_embedding or plot_interactive, e.g. title,
        cex or alpha_scale. The supplied values determine color_by.

    Returns
    -------
    matplotlib.axes.Axes or plotly.graph_objects.Figure or FigureWidget
        Editable panel, interactive figure or clickable widget.
    """
    from drnb.plot.color_helpers import FixedVectorColorBy, normalize_color_values
    from drnb.plot.scale import ColorScale

    values = normalize_color_values(values, len(get_coords(embed_result)))
    kwargs.update(palette=palette, vmin=vmin, vmax=vmax, show=show)
    kwargs["color_by"] = FixedVectorColorBy(
        values, scale=ColorScale(palette=palette), label=label
    )
    backend = backend.lower()
    if backend == "seaborn":
        return plot_embedding(embed_result, **kwargs)
    if backend == "plotly":
        return plot_interactive(embed_result, **kwargs)
    raise ValueError(f"Unknown plot backend {backend!r}")
