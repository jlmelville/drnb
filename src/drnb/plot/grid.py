"""Matplotlib composition for rows of embedding results."""

from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes

type GridAxes = Axes | Sequence[Axes] | Sequence[Sequence[Axes]] | np.ndarray


def grid_axes(
    nrows: int,
    ncols: int,
    axes: GridAxes | None,
    figsize: tuple[float, float] | None,
):
    """Create a figure or normalize a selection of subplots without changing it."""
    shape = (nrows, ncols)
    if axes is None:
        return plt.subplots(
            *shape,
            figsize=figsize or (ncols * 6, nrows * 4),
            squeeze=False,
            layout="constrained",
            subplot_kw={"anchor": "N"},
        )
    if figsize is not None:
        raise ValueError("Set figsize on the figure when supplying axes")
    panels = np.asarray(axes, dtype=object)
    # Accept the scalar and vector results of plt.subplots(squeeze=True).
    if panels.ndim < 2 and 1 in shape and panels.size == nrows * ncols:
        panels = panels.reshape(shape)
    if panels.shape != shape or not all(isinstance(ax, Axes) for ax in panels.flat):
        raise ValueError(f"Expected a Matplotlib axes grid of shape {shape}")
    figure = panels[0, 0].figure
    if len(set(panels.flat)) != panels.size or any(
        ax.figure is not figure for ax in panels.flat
    ):
        raise ValueError("Supply distinct axes from the same figure")
    return figure, panels
