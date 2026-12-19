import numpy as np
import pandas as pd
from plotly.callbacks import InputDeviceState, Points

from drnb.plot.plotly import clickable_neighbors, plotly_embed_plot


def test_hover_fields_and_missing_labels_do_not_renumber_neighbors():
    coords = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 2.0], [3.0, 2.0]])
    hover = pd.DataFrame(
        {"idx": [9, 10, 11, 12], "x": list("ABCD")}, index=[9, 4, 5, 6]
    )
    fig = plotly_embed_plot(
        coords,
        pd.Series(["A", None, "A", "B"], dtype="category"),
        palette={"A": "red", "B": "blue"},
        hover=hover,
    )
    graph = np.array([[3, 2], [0, 3], [1, 3], [0, 1]])
    widget = clickable_neighbors(fig, graph)
    first, second = widget.data
    assert list(first.customdata[1]) == [2, 5, 11, "C"]
    assert "target.x=" in first.hovertemplate
    assert "x=%{x}" in first.hovertemplate
    # Row 2's first neighbor was omitted. Row 3 is in the other trace.
    first._dispatch_on_click(Points(point_inds=[1], trace_index=0), InputDeviceState())
    assert second.marker.size[0] > first.marker.size[0]
