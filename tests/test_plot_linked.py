"""Select real observations across two views of one input."""

import numpy as np
import pandas as pd
import pytest
from plotly.callbacks import InputDeviceState, Points

from drnb.embed.context import EmbedContext
from drnb.plot import plot_linked


def _selection(fig):
    return [
        {t.ids[i] for t in fig.data if t.xaxis == axis for i in t.selectedpoints or ()}
        for axis in ("x", "x2")
    ]


def _event(fig, kind, hits=()):
    # A Plotly box or lasso event covers every trace, including empty ones.
    fig._js2py_pointsCallback = {
        "event_type": kind,
        "points": {
            "xs": [0] * len(hits),
            "ys": [0] * len(hits),
            "trace_indexes": [t for t, i in hits],
            "point_indexes": [i for t, i in hits],
        },
    }


def test_link_reordered_rows_across_categories_and_clear():
    xy = np.array([[1.0, 0], [2, 1], [4, 2], [1, 3], [2, 4]])
    ids = np.array(["a", "b", "c", "d", "e"])
    labels = pd.DataFrame(
        {"idx": [10, 20, 30, 40, 50], "group": ["A", None, "B", "A", "B"]},
        index=[7, 4, 3, 2, 9],
    )
    perm = [4, 3, 1, 0, 2]
    moving = xy[perm, ::-1] + 10
    fig = plot_linked(
        xy, moving, row_ids=(ids, ids[perm]), labels=labels, hover=["idx"]
    )
    for axis in ("x", "x2"):
        assert {i for t in fig.data if t.xaxis == axis for i in t.ids} == set("acde")
        trace = next(t for t in fig.data if t.xaxis == axis and t.name == "A")
        assert list(trace.ids) == ["a", "d"]
        assert list(trace.customdata[1]) == [3, 2, 40]
        assert "target.idx" in trace.hovertemplate
        assert "%{id}" in trace.hovertemplate
        np.testing.assert_allclose(np.c_[trace.x, trace.y], xy[[0, 3]], atol=1e-12)
    np.testing.assert_array_equal(moving, xy[perm, ::-1] + 10)
    assert fig.layout.yaxis.scaleanchor == "x"
    assert fig.layout.yaxis2.scaleanchor == "x2"

    # Deliberately reorder traces so trace numbers cannot identify a category.
    fig.data = fig.data[::-1]

    def hit(axis, row):
        return next(
            (i, list(t.ids).index(row))
            for i, t in enumerate(fig.data)
            if t.xaxis == axis and row in t.ids
        )

    # The browser reports points, then stores the box. Removing the
    # outline triggers an empty selection that must preserve these hits.
    _event(fig, "plotly_selected", [hit("x2", "d"), hit("x2", "c")])
    fig.plotly_relayout({"selections": [dict(xref="x2", yref="y2", type="rect")]})
    assert not fig.layout.to_plotly_json().get("selections")
    _event(fig, "plotly_selected")
    assert _selection(fig) == [{"c", "d"}] * 2
    _event(fig, "plotly_selected", [hit("x", "e")])
    assert _selection(fig) == [{"e"}] * 2
    _event(fig, "plotly_selected")
    assert all(t.selectedpoints is None for t in fig.data)
    _event(fig, "plotly_selected", [hit("x", "a")])
    _event(fig, "plotly_deselect")
    assert all(t.selectedpoints is None for t in fig.data)
    for axis, expected in [("x2", [{"a"}] * 2), ("x", [set(), set()])]:
        i, pos = hit(axis, "a")
        fig.data[i]._dispatch_on_click(
            Points(point_inds=[pos], trace_index=i), InputDeviceState()
        )
        assert _selection(fig) == expected
    assert all(t.selectedpoints is None for t in fig.data)


def test_link_checks_saved_identity_and_can_leave_layouts_unaligned():
    def fit(method, digest, offset):
        return {
            "coords": np.eye(3, 2) + offset,
            "context": EmbedContext("toy", method, input_digest=digest),
        }

    left = fit("pca", "original", 0)
    for digest in ("reordered", None):
        with pytest.raises(ValueError, match="row_ids"):
            plot_linked(left, fit("rp", digest, 10))
    right = fit("rp", "original", 10)
    fig = plot_linked(left, right, labels=np.arange(3), align=False)
    assert [a.text for a in fig.layout.annotations] == ["pca", "rp"]
    np.testing.assert_array_equal(fig.data[1].x, right["coords"][:, 0])
    assert list(fig.data[1].ids) == ["0", "1", "2"]


@pytest.mark.parametrize(
    "ids",
    [
        None,
        ([0, 1], [0, 1, 2]),
        ([1, 1, 2], [0, 1, 2]),
        ([0, 1, 2], [1, None, 0]),
        ([0, 1, 2], [0, 1, 3]),
        ([1, "1", 2], [1, "1", 2]),
    ],
)
def test_link_rejects_ambiguous_rows(ids):
    with pytest.raises(ValueError, match="row_ids"):
        plot_linked(np.eye(3, 2), np.eye(3, 2), row_ids=ids)
