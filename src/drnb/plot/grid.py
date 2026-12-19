"""Matplotlib composition for rows of embedding results."""

from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable

from drnb.embed import get_coords
from drnb.plot.color_helpers import FixedVectorColorBy, row_plot_options
from drnb.plot.common import plot_embedding
from drnb.plot.scale.nbrpres import ColorByNbrPres
from drnb.plot.scale.rte import ColorByRte
from drnb.types import EmbeddingInput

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
            figsize=figsize or (ncols * 4.5, nrows * 3.5),
            squeeze=False,
            layout="constrained",
            # Align the boxes while preserving equal units on both dimensions.
            subplot_kw={"adjustable": "datalim"},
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


def _caption(ax: Axes, scores: dict[str, float | None]) -> None:
    if not scores:
        return
    caption = "\n".join(
        f"{label}  {value:.3f}" if value is not None else f"{label}  —"
        for label, value in scores.items()
    )
    if ax.axison:
        ax.set_xlabel(caption, fontsize="small")
    else:
        ax.annotate(
            caption,
            (0.5, 0),
            xycoords="axes fraction",
            xytext=(0, -5),
            textcoords="offset points",
            ha="center",
            va="top",
            fontsize="small",
        )


def _panel_options(
    axes: np.ndarray, results: list[EmbeddingInput | None], options: dict
) -> dict[int, dict]:
    """Share a guide only when the row has one compatible color mapping."""
    prepared = {}
    panels = {
        col: row_plot_options(result, options, prepared)
        for col, result in enumerate(results)
        if result is not None
    }
    if not panels:
        return panels

    last = max(panels)
    color = panels[last].get("color_by")
    same_source = len(prepared) == 1
    # A fixed input vector has the same range in every panel. These two
    # embedding-dependent diagnostics have fixed units and natural bounds.
    share_bar = same_source and isinstance(
        color, (FixedVectorColorBy, ColorByNbrPres, ColorByRte)
    )

    def row_colorbar(mappable: ScalarMappable) -> None:
        bar = axes[last].figure.colorbar(mappable, ax=axes, pad=0.02)
        bar.set_label(str(color), fontsize="small")

    for col, panel in panels.items():
        legend = panel.get("legend", False)
        if legend == "row":
            legend = not same_source or color is not None or col == last
        bar = panel.get("colorbar", "row")
        if bar == "row":
            bar = True
            if share_bar:
                bar = row_colorbar if col == last else False
        panels[col] = panel | {"legend": legend, "colorbar": bar}
    return panels


def plot_row(
    axes: np.ndarray,
    dataset: str,
    results: list[EmbeddingInput | None],
    *,
    headings: list[str] | None,
    scores: list[dict[str, float | None]],
    align: bool,
    grid_color: str,
    options: dict,
) -> None:
    """Draw one dataset, aligning to the first available method in this row."""
    fixed = None
    panels = _panel_options(axes, results, options)
    for col, (ax, result, values) in enumerate(zip(axes, results, scores, strict=True)):
        if result is None:
            ax.set_axis_off()
            ax.text(
                0.5, 0.5, "No result", ha="center", va="center", transform=ax.transAxes
            )
        else:
            plot_embedding(
                result,
                ax=ax,
                title="",
                fixed=fixed,
                **panels[col],
            )
            if align and fixed is None:
                fixed = get_coords(result)
            _caption(ax, values)
        if headings:
            ax.set_title(headings[col], fontweight="semibold")
        if col == 0:
            if ax.axison:
                ax.set_ylabel(dataset, fontweight="semibold")
            else:
                ax.annotate(
                    dataset,
                    (0, 0.5),
                    xycoords="axes fraction",
                    xytext=(-8, 0),
                    textcoords="offset points",
                    ha="right",
                    va="center",
                    rotation=90,
                    fontweight="semibold",
                )
        elif grid_color:
            ax.add_artist(
                plt.Line2D(
                    [0, 0],
                    [0, 1],
                    color=grid_color,
                    linewidth=1,
                    transform=ax.transAxes,
                    clip_on=False,
                )
            )
