"""Compose static and interactive embedding plots."""

from drnb.plot import themes
from drnb.plot.annotations import Callout
from drnb.plot.colorplot import plot_color
from drnb.plot.common import (
    embedding_frame,
    embedding_labels,
    plot_embedding,
    plot_grid,
    plot_recipe,
)

__all__ = [
    "Callout",
    "embedding_frame",
    "embedding_labels",
    "plot_color",
    "plot_embedding",
    "plot_grid",
    "plot_recipe",
    "themes",
]
