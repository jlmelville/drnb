from __future__ import annotations

import numpy as np
import pandas as pd

from drnb.plot.util import rgb_to_hex
from drnb.util import evenly_spaced


# use glasbey to extend a categorical palette if possible (or necessary)
def palettize(
    color_col: np.ndarray | pd.Series | pd.Categorical | range,
    palette: dict | list | tuple | str | None = None,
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
        n_categories = color_col.nunique()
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
