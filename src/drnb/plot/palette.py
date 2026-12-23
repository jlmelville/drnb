from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from drnb.plot.util import is_hex, is_string_series, rgb_to_hex
from drnb.util import evenly_spaced

type Palette = dict | list | tuple | str
type Highlight = Sequence | dict


# use glasbey to extend a categorical palette if possible (or necessary)
def palettize(
    color_col: np.ndarray | pd.Series | pd.Categorical | range,
    palette: Palette | None = None,
) -> dict | list | tuple | str | np.ndarray | None:
    """Create a categorical palette for a color column, using glasbey to extend it if
    possible (or necessary)."""

    # return early if the palette maps from category level to color
    if isinstance(palette, dict):
        return palette

    if isinstance(color_col, pd.Categorical):
        n_categories = len(color_col.categories)
    elif isinstance(color_col, pd.Series) and isinstance(
        color_col.dtype, pd.CategoricalDtype
    ):
        n_categories = len(color_col.cat.categories)
    else:
        # if this isn't a categorical color column do nothing
        return palette

    if palette is None:
        # return a suitably sized categorical palette
        # returns a List[str] or ndarray
        import glasbey

        return glasbey.create_palette(n_categories)

    # a named or pre-defined palette, so check we have enough colors
    if isinstance(palette, str):
        import seaborn as sns

        # list of rgb tuples [(r, g, b), ...] where r, g, b are float in [0, 1]
        palette = sns.color_palette(palette)
    if not isinstance(palette, (list, tuple)):
        raise ValueError(f"Unknown palette {palette}")

    n_colors = len(palette)
    if n_colors < n_categories:
        import glasbey

        return glasbey.extend_palette(palette, n_categories)
    if n_colors > n_categories:
        palette = evenly_spaced(palette, n_categories)
    if palette and not isinstance(palette[0], str):
        palette = [rgb_to_hex(color) for color in palette]
    return palette


def prepare_colors(
    color_col: pd.DataFrame | pd.Series | pd.Categorical | np.ndarray | range,
    palette: Palette | None,
    *,
    highlight: Highlight | None = None,
    label_centers: bool = False,
):
    """Match colors to row positions and keep category colors stable across subsets."""
    if isinstance(color_col, pd.DataFrame):
        color_col = color_col.iloc[:, -1]
        if isinstance(palette, dict) and isinstance(palette.get(color_col.name), dict):
            palette = palette[color_col.name]
    if isinstance(color_col, range) and highlight is None and not label_centers:
        return color_col, palette

    values = pd.Series(color_col).reset_index(drop=True)
    if (
        isinstance(palette, (str, list, tuple))
        and is_string_series(values)
        and not is_hex(values)
    ):
        # A palette name is a single color scheme, not a sequence of characters.
        values = values.astype(pd.CategoricalDtype(categories=values.dropna().unique()))
    if highlight is not None:
        selected = [highlight] if isinstance(highlight, str) else list(highlight)
        if not selected:
            raise ValueError("Select at least one label to highlight")
        available = pd.Index(values.dropna().unique())
        unknown = [key for key in selected if key not in available]
        if unknown:
            raise ValueError(
                f"Unknown highlight labels {unknown!r}. Check the label values and types."
            )
        # Keep positional correspondence until alignment and callouts are complete.
        # Existing categorical levels still determine the original palette.
        if isinstance(highlight, dict):
            palette = highlight
        values = values.where(values.isin(selected))
        if not isinstance(values.dtype, pd.CategoricalDtype):
            values = values.astype(pd.CategoricalDtype(categories=selected))
    elif label_centers and not isinstance(values.dtype, pd.CategoricalDtype):
        values = values.astype("category")
    if not isinstance(values.dtype, pd.CategoricalDtype):
        return values, palette

    # Allocate the palette before hiding unused levels from the legend.
    colors = palettize(values, palette)
    assert colors is not None
    if not isinstance(colors, dict):
        colors = dict(zip(values.cat.categories, colors, strict=True))
    values = values.cat.remove_unused_categories()
    # JSON palette keys are strings, even for integer category labels.
    mapping = {
        key: colors[key] if key in colors else colors[str(key)]
        for key in values.cat.categories
    }
    return values, mapping
