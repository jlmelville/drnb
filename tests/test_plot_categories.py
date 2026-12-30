import sys
from unittest.mock import Mock

import numpy as np
import pandas as pd
import seaborn as sns
from plotly.callbacks import InputDeviceState, Points

from drnb.plot.palette import palettize
from drnb.plot.plotly import clickable_neighbors, plotly_embed_plot


def test_named_palette_extends_to_all_categories(monkeypatch):
    # Exercise the lazy import without compiling Glasbey's Numba kernels.
    glasbey = Mock()
    monkeypatch.setitem(sys.modules, "glasbey", glasbey)
    labels = pd.Series(range(10), dtype="category")
    colors = palettize(labels, "viridis")
    glasbey.extend_palette.assert_called_once_with(sns.color_palette("viridis"), 10)
    assert colors is glasbey.extend_palette.return_value


def test_click_with_numeric_hover_highlights_neighbor_in_other_trace():
    fig = plotly_embed_plot(
        np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 2.0]]),
        color_col=pd.Series(["A", "B", "A"], dtype="category"),
        palette={"A": "blue", "B": "red"},
        hover=pd.DataFrame({"score": [0.1, 0.2, 0.3]}),
    )
    widget = clickable_neighbors(fig, np.array([[2], [0], [1]]))
    # The second point in trace A is row 2, whose neighbor is row 1 in B.
    points = Points(point_inds=[1], trace_index=0)
    widget.data[0]._dispatch_on_click(points, InputDeviceState())
    assert widget.data[0].marker.symbol[1] == "diamond"
    assert widget.data[1].marker.size[0] > widget.data[0].marker.size[0]
    widget.data[0]._dispatch_on_click(points, InputDeviceState())
    assert widget.data[1].marker.size[0] == widget.data[0].marker.size[0]


def test_subset_keeps_full_palette_without_showing_absent_categories():
    import matplotlib.pyplot as plt
    from matplotlib.collections import PathCollection
    from matplotlib.colors import to_rgba_array

    from drnb.plot.seaborn import sns_embed_plot

    coords = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 2.0]])
    labels = pd.Series(
        pd.Categorical(["C", "B", "C"], categories=["A", "B", "C"]), index=[9, 2, 9]
    )
    palette = ["red", "green", "blue"]
    ax = sns_embed_plot(coords, labels, palette=palette, alpha_scale=1)
    try:
        scatter = ax.collections[0]
        assert isinstance(scatter, PathCollection)
        np.testing.assert_allclose(
            np.asarray(scatter.get_facecolor()),
            to_rgba_array(["blue", "green", "blue"]),
        )
        legend = ax.get_legend()
        assert legend is not None
        assert [t.get_text() for t in legend.get_texts()] == ["B", "C"]
    finally:
        plt.close()
    fig = plotly_embed_plot(coords, labels, palette=palette)
    assert [(t.name, t.marker.color) for t in fig.data] == [
        ("B", "green"),
        ("C", "blue"),
    ]


def test_literal_point_colors_are_not_categories():
    colors = pd.Series(["#ff0000", "#0000ff", "#ff0000"])
    fig = plotly_embed_plot(np.eye(3, 2), colors)
    assert len(fig.data) == 1
    assert list(fig.data[0].marker.color) == colors.tolist()
    assert not fig.layout.showlegend
