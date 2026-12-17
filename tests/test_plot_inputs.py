import numpy as np
import pytest
from matplotlib.figure import Figure

from drnb.plot.common import result_plot
from drnb.plot.factory import create_plotters
from drnb.plot.plotly import plotly_embed_plot
from drnb.plot.seaborn import sns_embed_plot


@pytest.mark.parametrize("backend", ["seaborn", "plotly"])
def test_axis_flips_are_display_only(backend):
    original = np.array([[0.0, 2.0], [3.0, 1.0]])
    coords = original.copy()
    if backend == "seaborn":
        ax = sns_embed_plot(coords, ax=Figure().subplots(), flipx=True, flipy=True)
        displayed = ax.collections[0].get_offsets()
    else:
        fig = plotly_embed_plot(coords, flipx=True, flipy=True)
        displayed = np.column_stack((fig.data[0].x, fig.data[0].y))
    np.testing.assert_array_equal(displayed, -original)
    np.testing.assert_array_equal(coords, original)


def test_failed_plot_does_not_replace_result_coordinates():
    coords = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 2.0]])
    result = {"coords": coords, "context": None}
    with pytest.raises(ValueError, match="Must provide data"):
        result_plot(result, fixed=coords + 3)
    assert result["coords"] is coords


def test_plot_options_can_be_reused():
    options = {"backend": "plotly", "color_by": ["lid"], "extras": ["lidhist"]}
    first = create_plotters(options)
    second = create_plotters(plot_kwargs=options)
    assert len(first) == 3
    assert [type(p) for p in second] == [type(p) for p in first]
    assert options == {"backend": "plotly", "color_by": ["lid"], "extras": ["lidhist"]}
