from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from drnb.embed import get_coords
from drnb.plot.common import plot_embedding
from drnb.types import EmbedResult


def plot_color(
    embed_result: EmbedResult | dict[str, Any],
    values: np.ndarray | Sequence[float],
    *,
    backend: str = "seaborn",
    **kwargs,
):
    """Color an embedding by a numeric vector and attach a matching colorbar.

    Set show=False to edit the result before displaying it. Supply the same
    vmin and vmax to compare the scale across panels.
    """
    from drnb.plot.color_helpers import FixedVectorColorBy, normalize_color_values
    from drnb.plot.scale import ColorScale

    values = normalize_color_values(values, len(get_coords(embed_result)))
    palette = kwargs.setdefault("palette", "magma")
    kwargs.setdefault("show", True)
    kwargs["color_by"] = FixedVectorColorBy(
        values, scale=ColorScale(palette=palette), label=kwargs.pop("label", None)
    )
    backend = backend.lower()
    if backend == "seaborn":
        return plot_embedding(embed_result, **kwargs)
    if backend == "plotly":
        return plot_embedding(embed_result, backend="plotly", **kwargs)
    raise ValueError(f"Unknown plot backend {backend!r}")
