import math
from typing import TypeGuard

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes

# Keep one unit the same length in both directions on embedding plots.
DEFAULT_EQUAL_AXES = True


def plot_axes(ax: Axes | None, figsize: tuple[float, float] | None = None) -> Axes:
    """Only reuse axes when the caller supplies them explicitly."""
    if ax is None:
        _, ax = plt.subplots(figsize=figsize)
    return ax


def plot_coordinates(
    coords: np.ndarray, *, pc_axes: bool, flipx: bool, flipy: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Project first, then reflect only the displayed coordinates."""
    if pc_axes:
        from sklearn.decomposition import PCA

        coords = PCA(n_components=2).fit_transform(coords)
    x, y = coords[:, 0], coords[:, 1]
    return -x if flipx else x, -y if flipy else y


def panel_point_style(
    ax: Axes, n: int, area: float | None, alpha: float | None
) -> tuple[float, float]:
    """Estimate marker area (pt²) and opacity from the available panel space.

    A square embedding uses the shorter side of the initial axes box.
    Scale marker area more slowly than space per point, then reduce opacity
    as the markers increasingly overlap.
    """
    span = min(ax.bbox.size) * 72 / ax.figure.dpi
    space = max(span**2 / max(n, 1), 1e-6)
    if area is None:
        area = min(40.0, max(0.5, 1.6 * math.sqrt(space)))
    if alpha is None:
        alpha = min(0.85, max(0.15, 0.9 / (1 + 0.5 * area / space)))
    return area, alpha


def point_style(
    n: int, area: float | None, alpha: float | None, *, opaque_legend: bool = False
) -> tuple[float, float]:
    """Estimate marker area and opacity from the mean 15-neighbor spacing."""
    if area is None or alpha is None:
        spacing = 10.0 ** (0.4591008 - 0.3722813 * math.log10(n))
        if area is None:
            area = 100.0 * spacing
        if alpha is None:
            # Plotly's interactive legend uses the opacity of the points.
            low, high = (0.8, 1.0) if opaque_legend else (0.05, 0.8)
            alpha = min(high, max(low, 2.0 * spacing))
    return area, alpha


def preservation_bins(total: int, normalize: bool) -> np.ndarray:
    """Center a bar on every possible count or fraction, including both endpoints."""
    edges = np.arange(total + 2) - 0.5
    return edges / total if normalize else edges


def rgb_to_hex(rgb: tuple[float, float, float]) -> str:
    """Convert an RGB tuple of floats in (0, 1) to a hex code."""
    return matplotlib.colors.to_hex(rgb)


def hex_to_rgb(
    hexcode: str, scale: bool = False
) -> tuple[float, float, float] | tuple[int, int, int]:
    """Convert a hex code to an RGB tuple in (0.0, 1.0) if scale is True or (0, 255)
    otherwise."""
    r, g, b = (int(hexcode[i : i + 2], 16) for i in (1, 3, 5))
    if scale:
        return r / 255, g / 255, b / 255
    return r, g, b


# https://stackoverflow.com/a/67001213
def is_string_series(s: pd.Series) -> bool:
    """Check if a series is a string series."""
    if isinstance(s.dtype, pd.StringDtype):
        # The series was explicitly created as a string series (Pandas>=1.0.0)
        return True
    if s.dtype == "object":
        # Object series, check each value
        return all((v is None) or isinstance(v, str) for v in s)
    return False


def is_hex(col: object) -> TypeGuard[pd.Series | list[str] | tuple[str, ...]]:
    """Check if a column is a hex color column."""
    if isinstance(col, (list, tuple)):
        col = pd.Series(col)
    if not isinstance(col, pd.Series):
        return False
    if not is_string_series(col):
        return False
    return bool(col.str.fullmatch(r"#[A-Fa-f0-9]{6}", na=False).all())
