from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from drnb.embed.context import EmbedContext, read_dataset_from_ctx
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
    if data is not None:
        return data, y
    if callable(color_by) and getattr(color_by, "needs_features", True):
        if ctx is None:
            raise ValueError("Must provide data or context to compute a diagnostic")
        features, target = read_dataset_from_ctx(ctx)
        return np.asarray(features), target if y is None else y
    if y is None and ctx is not None and (color_by is None or hover):
        y = read_target(
            ctx.dataset_name,
            drnb_home=ctx.drnb_home,
            sub_dir=ctx.data_sub_dir,
            target_suffix=ctx.target_suffix,
            data=coords,
        )
    return data, y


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
