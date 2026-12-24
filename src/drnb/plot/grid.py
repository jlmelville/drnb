"""Matplotlib composition for rows of embedding results."""

from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable

from drnb.embed import get_coords
from drnb.plot import themes
from drnb.plot.color_helpers import FixedVectorColorBy, row_plot_options
from drnb.plot.common import plot_embedding
from drnb.plot.scale.nbrpres import ColorByNbrPres
from drnb.plot.scale.rte import ColorByRte
from drnb.types import EmbeddingInput

type GridAxes = Axes | Sequence[Axes] | Sequence[Sequence[Axes]] | np.ndarray


def annotation_height(title: str, subtitle: str, footer: str) -> float:
    """Extra figure height in inches for the shared text bands."""
    return 0.5 * bool(title) + 0.35 * bool(subtitle) + 0.4 * bool(footer)


def _new_grid(
    nrows: int,
    ncols: int,
    figsize: tuple[float, float] | None,
    theme: themes.Theme,
    title: str,
    subtitle: str,
    footer: str,
):
    """Give labels their own space in constrained layout, including on export."""
    header = bool(title or subtitle)
    dividers = theme.row_dividers and nrows > 1
    extra = annotation_height(title, subtitle, footer)
    fig = plt.figure(
        figsize=figsize or (ncols * 4.5, nrows * 3.5 + extra),
        layout="constrained",
    )
    if header or footer or dividers:
        fig.set_layout_engine("constrained", w_pad=0.18, h_pad=0.12)
    # Thin, full-width rows let Matplotlib reserve the actual text extents.
    stride = 2 if dividers else 1
    panel_rows = range(int(header), int(header) + nrows * stride, stride)
    heights = [0.01] * (panel_rows[-1] + 1 + int(bool(footer)))
    for index in panel_rows:
        heights[index] = 1.0
    grid = fig.add_gridspec(len(heights), ncols, height_ratios=heights)
    axes = np.empty((nrows, ncols), dtype=object)
    for i, j in np.ndindex(axes.shape):
        axes[i, j] = fig.add_subplot(grid[panel_rows[i], j], adjustable="datalim")

    def band(index: int):
        ax = fig.add_subplot(grid[index, :])
        ax.set_axis_off()
        return ax

    if header:
        ax = band(0)
        if title:
            ax.text(
                0,
                1,
                title,
                transform=ax.transAxes,
                wrap=True,
                va="bottom",
                fontsize=theme.title_size,
                fontweight="bold",
            )
        if subtitle:
            ax.text(
                0,
                0,
                subtitle,
                transform=ax.transAxes,
                wrap=True,
                va="top",
                fontsize=11,
                color=theme.muted or plt.rcParams["text.color"],
            )
    if footer:
        ax = band(-1)
        ax.text(
            0,
            0,
            footer,
            transform=ax.transAxes,
            wrap=True,
            va="top",
            fontsize=theme.caption_size,
            color=theme.muted or plt.rcParams["text.color"],
        )
    if dividers:
        for i in range(1, nrows):
            band(panel_rows[i] - 1).axhline(0.5, color=theme.rule, linewidth=0.8)
    return fig, axes


def grid_axes(
    nrows: int,
    ncols: int,
    axes: GridAxes | None,
    figsize: tuple[float, float] | None,
    *,
    theme: themes.Theme = themes.default,
    title: str = "",
    subtitle: str = "",
    footer: str = "",
):
    """Create a figure or normalize a selection of subplots without changing it."""
    shape = (nrows, ncols)
    if axes is None:
        return _new_grid(nrows, ncols, figsize, theme, title, subtitle, footer)
    if title or subtitle or footer:
        raise ValueError("Set figure annotations on the figure when supplying axes")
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


def _caption(
    ax: Axes,
    scores: dict[str, float | None],
    theme: themes.Theme,
    metric_format: str | None,
) -> None:
    if not scores:
        return
    template = "{label}  {value:.3f}" if metric_format is None else metric_format
    caption = "\n".join(
        template.format(label=label, value=value)
        if value is not None
        else f"{label}  —"
        for label, value in scores.items()
    )
    style: dict = {"fontsize": theme.caption_size}
    if theme.muted:
        style["color"] = theme.muted
    if ax.axison:
        ax.set_xlabel(caption, **style)
    else:
        ax.annotate(
            caption,
            (0.5, 0),
            xycoords="axes fraction",
            xytext=(0, -5),
            textcoords="offset points",
            ha="center",
            va="top",
            **style,
        )


def _panel_options(
    axes: np.ndarray, results: Sequence[EmbeddingInput | None], options: dict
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
    results: Sequence[EmbeddingInput | None],
    *,
    headings: list[str] | None,
    scores: list[dict[str, float | None]],
    align: bool,
    grid_color: str | None,
    theme: themes.Theme,
    metric_format: str | None,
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
            _caption(ax, values, theme, metric_format)
        if headings:
            ax.set_title(
                headings[col], fontweight="semibold", fontsize=theme.heading_size
            )
        if col == 0 and dataset:
            style = {"fontsize": theme.row_title_size, "fontweight": "semibold"}
            if theme.text:
                style["color"] = theme.text
            rotation = 0 if theme.horizontal_labels else 90
            if ax.axison:
                ax.set_ylabel(
                    dataset,
                    rotation=rotation,
                    ha="right" if not rotation else "center",
                    va="center" if not rotation else "bottom",
                    **style,
                )
            else:
                ax.annotate(
                    dataset,
                    (0, 0.5),
                    xycoords="axes fraction",
                    xytext=(-8, 0),
                    textcoords="offset points",
                    ha="right",
                    va="center",
                    rotation=rotation,
                    **style,
                )
        elif col and grid_color:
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
