from typing import Literal

import numpy as np
from matplotlib.axes import Axes

from drnb.plot.align import kabsch_best_align
from drnb.plot.plotly import plotly_result_plot
from drnb.plot.seaborn import sns_result_plot


def result_plot(
    embed_result: dict,
    plot_type: Literal["sns", "plotly"] = "sns",
    *,
    fixed: np.ndarray | None = None,
    ax: Axes | None = None,
    **kwargs,
) -> Axes | None:
    """Plot the result of an embedding using the specified plot type.

    Args:
        embed_result: The embedding result to plot.
        plot_type: Type of plot to create ("sns" or "plotly").
        fixed: Optional reference coordinates for Kabsch alignment.
        ax: Optional matplotlib axes to plot on.
        **kwargs: Additional arguments passed to the underlying plot function.

    Returns:
        The matplotlib axes if using sns plot type, None for plotly.
    """
    if fixed is not None:
        aligned = kabsch_best_align(fixed, embed_result["coords"])
        embed_result = {**embed_result, "coords": aligned}

    if plot_type == "sns":
        return sns_result_plot(embed_result, ax=ax, **kwargs)
    if plot_type == "plotly":
        plotly_result_plot(embed_result, **kwargs)
        return None
    raise ValueError(f"Unknown plot_type {plot_type}")
