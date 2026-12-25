"""Annotations in the displayed coordinates of a static embedding."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from matplotlib.axes import Axes


@dataclass(frozen=True)
class Callout:
    """Point to the median position of a group of rows in each panel.

    Parameters
    ----------
    text : str
        Label at the tail of the arrow.
    mask : array-like of bool
        Select at least one visible point in original row order. In a grid
        the same mask applies to every panel, including after alignment.
    offset : pair of float, default (0, 32)
        Horizontal and vertical text offsets in points from the arrow tip.
        Positive offsets move the label right and up.
    color : color, optional
        Arrow and text color. Defaults to the theme's text color.
    """

    text: str
    mask: np.ndarray | pd.Series | Sequence[bool]
    offset: tuple[float, float] = (0, 32)
    color: str | None = None

    def position(
        self, x: np.ndarray, y: np.ndarray, visible: np.ndarray | None
    ) -> tuple[float, float]:
        """Keep the same group even when the plot hides other labels."""
        mask = np.asarray(self.mask)
        if mask.dtype != bool or mask.shape != (len(x),):
            raise ValueError("A callout needs one boolean per original point")
        if not mask.any():
            raise ValueError("A callout must select at least one point")
        if visible is not None and np.any(mask & ~visible):
            raise ValueError("The callout includes hidden points")
        return np.median(x[mask]), np.median(y[mask])

    def draw(self, ax: Axes, position: tuple[float, float]) -> None:
        """Draw the arrow using the current theme's text color by default."""
        from matplotlib import rcParams

        color = self.color or rcParams["text.color"]
        ax.annotate(
            self.text,
            xy=position,
            xytext=self.offset,
            textcoords="offset points",
            ha="center",
            va="center",
            color=color,
            bbox=dict(facecolor=ax.get_facecolor(), edgecolor="none", alpha=0.9, pad=2),
            arrowprops=dict(arrowstyle="->", color=color, shrinkB=4),
        )


def label_groups(
    ax: Axes, x: np.ndarray, y: np.ndarray, labels: pd.Series, colors: dict
) -> None:
    """Put each displayed label at its coordinate-wise median."""
    from matplotlib.patheffects import withStroke

    for label, rows in labels.groupby(labels, observed=True).indices.items():
        ax.text(
            np.median(x[rows]),
            np.median(y[rows]),
            str(label),
            ha="center",
            va="center",
            weight="bold",
            fontsize="large",
            color="white",
            path_effects=[withStroke(linewidth=3, foreground=colors[label])],
        )
