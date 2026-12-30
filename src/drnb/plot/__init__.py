"""Compose static and interactive embedding plots."""

from drnb.plot import themes
from drnb.plot.annotations import Callout
from drnb.plot.colorplot import plot_color
from drnb.plot.common import (
    embedding_frame,
    embedding_labels,
    plot_embedding,
    plot_grid,
    plot_interactive,
    plot_recipe,
)
from drnb.plot.linked import plot_linked
from drnb.plot.paired import plot_paired

__all__ = [
    "Callout",
    "embedding_frame",
    "embedding_labels",
    "plot_color",
    "plot_embedding",
    "plot_grid",
    "plot_interactive",
    "plot_linked",
    "plot_paired",
    "plot_recipe",
    "themes",
]
