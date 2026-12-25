"""Compare two scores for each row of a table."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import numpy as np

from drnb.plot import themes

if TYPE_CHECKING:
    import pandas as pd
    from matplotlib.axes import Axes


def plot_paired(
    df: pd.DataFrame,
    left: str,
    right: str,
    *,
    sort: Literal["difference", "left", "right"] | None = None,
    show_values: bool = True,
    value_format: str = ".3f",
    theme: themes.ThemeSpec = "default",
    title: str = "",
    subtitle: str = "",
    footer: str = "",
    figsize: tuple[float, float] | None = None,
    ax: Axes | None = None,
    show: bool = False,
) -> Axes | None:
    """Compare two numeric columns with a line joining each pair of values.

    Parameters
    ----------
    df : pandas.DataFrame
        One row per comparison. The index supplies row labels. A row with
        one missing value gets a single marker without a line.
    left, right : str
        Distinct column names for the circle and diamond, respectively.
    sort : {"difference", "left", "right"}, optional
        Sort ascending by right minus left or by the specified column.
        Missing keys come last. By default, keep the input order.
    show_values : bool, default True
        Print both numeric values alongside each row.
    value_format : str, default ".3f"
        Python format specifier for values, e.g. ".1%" for fractions.
    theme : {"default", "paper", "dark"} or Theme, optional
        Style the figure and labels.
    title, subtitle, footer : str, optional
        Figure annotations for a new figure.
    figsize : pair of float, optional
        Width and height in inches. By default, height follows row count.
    ax : Axes, optional
        Existing panel. Set size and annotations on its parent figure.
    show : bool, default False
        Display the plot immediately and return None.

    Returns
    -------
    matplotlib.axes.Axes or None
        Editable panel unless show=True.
    """
    from matplotlib import pyplot as plt
    from matplotlib.ticker import PercentFormatter

    from drnb.plot.grid import annotation_height, grid_axes

    if df.empty:
        raise ValueError("No rows to compare")
    if left == right or any(name not in df for name in (left, right)):
        raise ValueError(f"Select two distinct columns from {list(df.columns)}")
    pair = df[[left, right]]
    if pair.shape[1] != 2:
        raise ValueError("Each selected column must be unique")
    a, b = pair.to_numpy(dtype=float, na_value=np.nan).T
    if np.isinf(a).any() or np.isinf(b).any():
        raise ValueError("Expected finite values or missing scores")
    labels = df.index
    if sort is not None:
        if sort not in ("left", "right", "difference"):
            raise ValueError("sort must be 'left', 'right', 'difference' or None")
        key = a if sort == "left" else b if sort == "right" else b - a
        order = np.argsort(key, kind="stable")
        labels, a, b = labels[order], a[order], b[order]

    style = themes.resolve(theme)
    if ax is None and figsize is None:
        extra = annotation_height(title, subtitle, footer)
        figsize = (9, max(2.2, 1.1 + 0.44 * len(labels)) + extra)

    with themes.context(style):
        fig, axes = grid_axes(
            1,
            1,
            ax,
            figsize,
            theme=style,
            title=title,
            subtitle=subtitle,
            footer=footer,
        )
        panel = axes[0, 0]
        try:
            y = np.arange(len(labels))
            panel.set_yticks(y, labels=labels)
            panel.set_ylim(len(labels) - 0.5, -0.5)
            panel.spines[:].set_visible(False)
            panel.tick_params(length=0, pad=8)
            panel.set_axisbelow(True)
            panel.grid(False)
            panel.grid(axis="x", color=style.rule, linewidth=0.8)
            if value_format.endswith("%"):
                panel.xaxis.set_major_formatter(PercentFormatter(xmax=1))
            both = np.isfinite(a) & np.isfinite(b)
            panel.hlines(y[both], a[both], b[both], color="#92a8b7", linewidth=2)
            # A small diamond inside a larger circle leaves both visible at a tie.
            dark = sum(panel.get_facecolor()[:3]) < 1.5
            offset = 1.4
            for name, values, marker, symbol, size, color in (
                (left, a, "o", "●", 110, "#74baff" if dark else "#195c9c"),
                (right, b, "D", "◆", 32, "#ffac74" if dark else "#b84819"),
            ):
                valid = np.isfinite(values)
                panel.scatter(
                    values[valid],
                    y[valid],
                    marker=marker,
                    s=size,
                    color=color,
                    edgecolors=panel.get_facecolor(),
                    linewidths=0.8,
                    label=name,
                    zorder=3,
                )
                if show_values:
                    offset = _value_column(
                        panel,
                        offset,
                        f"{symbol} {name}",
                        values,
                        value_format,
                        color,
                        style,
                    )
            if not show_values:
                panel.legend(
                    loc="lower center", bbox_to_anchor=(0.5, 1), ncols=2, frameon=False
                )
        except Exception:
            if ax is None:
                plt.close(fig)
            raise

    if show:
        plt.show()
        return None
    return panel


def _value_column(
    ax: Axes,
    offset: float,
    heading: str,
    values: np.ndarray,
    spec: str,
    color: str,
    style: themes.Theme,
) -> float:
    """Position a column in font units so spacing survives resizing and export."""
    entries = ["—" if np.isnan(v) else format(v, spec) for v in values]
    width = max(map(len, [heading, *entries])) * 0.65
    for row, text in enumerate([heading, *entries], start=-1):
        ax.annotate(
            text,
            xy=(1, -0.85 if row == -1 else row),
            xycoords=ax.get_yaxis_transform(),
            xytext=(offset + width / 2, 0),
            textcoords="offset fontsize",
            ha="center",
            va="center",
            color=color if row == -1 else style.text,
            fontfamily="monospace",
            fontsize=style.caption_size,
            fontweight="bold" if row == -1 else "normal",
            annotation_clip=False,
        )
    return offset + width + 1.2
