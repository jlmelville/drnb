from __future__ import annotations

from abc import abstractmethod
from typing import TYPE_CHECKING, Protocol

import numpy as np
import pandas as pd
from matplotlib.axes import Axes

from drnb.embed.context import EmbedContext
from drnb.types import EmbedResult

if TYPE_CHECKING:
    import plotly.graph_objects as go


class PlotterProtocol(Protocol):
    """A protocol for a plotting results of an embedding. Usually the result is
    a scatterplot of the embedded data, but it could be a histogram or other plot."""

    @abstractmethod
    def requires(self) -> dict:
        """Return data needed for plotting when exporting the embedding."""

    @abstractmethod
    def plot(
        self,
        embedding_result: EmbedResult,
        /,
        data: np.ndarray | None = None,
        y: pd.DataFrame | pd.Series | np.ndarray | range | None = None,
        ctx: EmbedContext | None = None,
        ax: Axes | None = None,
    ) -> Axes | go.Figure | go.FigureWidget | np.ndarray | None:
        """Plot the embedding result.

        Args:
            embedding_result: Result of the embedding
            data: Original input data
            y: Target variables/labels
            ctx: Optional embedding context
            ax: Existing Matplotlib axes for plotters that support them.
        """


class NoPlotter:
    """A do-nothing plotter object."""

    def requires(self) -> dict:
        return {}

    @classmethod
    def new(cls, **kwargs):
        """Create a new NoPlotter object."""
        return cls(**kwargs)

    def plot(
        self,
        _: tuple | dict | np.ndarray,
        __: np.ndarray | None = None,
        ___: pd.DataFrame | pd.Series | np.ndarray | range | None = None,
        ____: EmbedContext | None = None,
        _____: Axes | None = None,
    ) -> Axes | None:
        """Do nothing."""
