from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from drnb.embed.context import EmbedContext, read_features_from_ctx
from drnb.io.dataset import read_palette, read_target
from drnb.plot.scale import ColorScale
from drnb.types import EmbeddingInput


@dataclass
class FixedVectorColorBy:
    """Treat a precomputed numeric vector as a color-by input."""

    needs_features = False
    values: np.ndarray
    scale: ColorScale = field(default_factory=ColorScale)
    label: str | None = None
    color_limits: tuple[float | None, float | None] = (None, None)

    def __call__(
        self,
        _: np.ndarray | None,
        __: pd.DataFrame | pd.Series | np.ndarray | range | None,
        ___: np.ndarray,
        ____: EmbedContext | None = None,
    ) -> np.ndarray:
        return self.values

    def __str__(self) -> str:
        if self.label is not None:
            return self.label
        return "color-by-vector"


def normalize_color_values(
    values: np.ndarray | Sequence[float], n_points: int
) -> np.ndarray:
    """Convert color values to a numpy array and validate the length."""
    arr = np.asarray(values)
    if arr.shape[0] != n_points:
        raise ValueError(
            f"Length mismatch: {arr.shape[0]} color values for {n_points} embedded points"
        )
    return arr


def get_ctx_from_embed_result(
    embed_result: EmbeddingInput,
) -> EmbedContext | None:
    """Extract an EmbedContext from an embedding result if present."""
    if isinstance(embed_result, Mapping):
        ctx = embed_result.get("context")
        if isinstance(ctx, EmbedContext):
            return ctx
    return None


def plot_inputs(
    coords: np.ndarray,
    data: np.ndarray | None,
    y: pd.DataFrame | pd.Series | np.ndarray | range | None,
    ctx: EmbedContext | None,
    color_by,
    *,
    hover: bool = False,
):
    """Load only the missing inputs required to color points or show tooltips."""
    needs_features = callable(color_by) and getattr(color_by, "needs_features", True)
    if y is None and ctx is not None and (color_by is None or hover or needs_features):
        if data is not None and len(data) != len(coords):
            raise ValueError("Expected one feature row per embedded point")
        ctx.check_input()
        ctx.check_cached_input(data)
        y = read_target(
            ctx.dataset_name,
            drnb_home=ctx.drnb_home,
            sub_dir=ctx.data_sub_dir,
            target_suffix=ctx.target_suffix,
            data=coords,
        )
    if data is None and needs_features:
        if ctx is None:
            raise ValueError("Must provide data or context to compute a diagnostic")
        data = read_features_from_ctx(ctx)
    return data, y


def diagnostic_scale(color_by, values, vmin: float | None, vmax: float | None):
    """Respect explicit bounds for numeric callables without a built-in scale."""
    scale = getattr(color_by, "scale", None)
    if scale is None and (vmin is not None or vmax is not None):
        if pd.api.types.is_any_real_numeric_dtype(pd.Series(values).dtype):
            return ColorScale()
    return scale


def diagnostic_limits(
    color_by, vmin: float | None, vmax: float | None
) -> tuple[float | None, float | None]:
    """Fill unspecified limits from the score's range for comparable panels."""
    low, high = getattr(color_by, "color_limits", (None, None))
    return low if vmin is None else vmin, high if vmax is None else vmax


def get_palette(ctx: EmbedContext | None) -> dict | None:
    """Read a saved palette if one is available."""
    if ctx is None:
        return None
    try:
        return read_palette(
            ctx.dataset_name, drnb_home=ctx.drnb_home, sub_dir=ctx.data_sub_dir
        )
    except FileNotFoundError:
        return None


def row_plot_options(
    result: EmbeddingInput, options: dict, prepared: dict[tuple, dict]
) -> dict:
    """Prepare one plotting recipe per input source in an experiment row.

    Methods can come from different homes, feature files or graph directories.
    Leave arbitrary callables alone as they may depend on method-specific data.
    """
    from drnb.embed import get_coords

    ctx = get_ctx_from_embed_result(result)
    coords = get_coords(result)
    source = (
        (
            ctx.drnb_home,
            ctx.dataset_name,
            ctx.input_digest,
            ctx.data_sub_dir,
            ctx.data_suffix,
            ctx.target_suffix,
            ctx.nn_sub_dir,
            ctx.triplet_sub_dir,
        )
        if ctx is not None
        else ()
    )
    key = (*source, len(coords))
    if key not in prepared:
        prepared[key] = _prepare_row_options(coords, ctx, options)
    return prepared[key]


def _prepare_row_options(
    coords: np.ndarray, ctx: EmbedContext | None, options: dict
) -> dict:
    from drnb.plot.colorby import create_color_by
    from drnb.plot.palette import prepare_colors

    spec = options.get("color_by")
    data = options.get("data")
    labels = options.get("labels")
    if spec is None:
        if labels is not None or ctx is None:
            return options
        _, labels = plot_inputs(coords, data, None, ctx, None)
        palette = options.get("palette")
        if palette is None:
            palette = get_palette(ctx)
        labels, palette = prepare_colors(
            labels, palette or None, highlight=options.get("highlight")
        )
        return options | {"labels": labels, "palette": palette or False}

    from drnb.plot.scale.lid import ColorByLid
    from drnb.plot.scale.occurrence import ColorByOccurrence
    from drnb.plot.scale.rte import ColorByRte

    color = create_color_by(spec)
    if not isinstance(color, (ColorByLid, ColorByOccurrence, ColorByRte)):
        return options | {"color_by": color}
    if isinstance(color, ColorByRte):
        return options | {"color_by": color.for_input(data, ctx)}
    values = color(data, labels, coords, ctx)
    fixed = FixedVectorColorBy(
        values,
        scale=color.scale,
        label=str(color),
        color_limits=diagnostic_limits(color, None, None),
    )
    return options | {"color_by": fixed}
