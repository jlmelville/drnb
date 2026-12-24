"""Paired plots compare rows in a table or stored scores in a checkpoint."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.collections import LineCollection, PathCollection
from matplotlib.figure import Figure

from drnb.eval.base import EvalResult
from drnb.experiment import Experiment, read_experiment
from drnb.plot import plot_paired


def _labels(ax):
    return [t.get_text() for t in ax.get_yticklabels()]


def _dots(ax):
    return [
        np.asarray(c.get_offsets()).tolist()
        for c in ax.collections
        if isinstance(c, PathCollection)
    ]


def test_sort_preserves_pairs_zeroes_and_missing_values():
    frame = pd.DataFrame(
        {"A": [0.0, None, 0.75, 0.25, None], "B": [0.5, 0, 0.25, 0.25, None]},
        index=["gain", "partial", "loss", "tie", "empty"],
    ).convert_dtypes()
    original = frame.copy()
    ax = plot_paired(frame, left="A", right="B", sort="difference", value_format=".1%")
    assert ax is not None and isinstance(ax.figure, Figure)
    try:
        ax.figure.canvas.draw()
        assert _labels(ax) == ["loss", "tie", "gain", "partial", "empty"]
        assert _dots(ax) == [
            [[0.75, 0], [0.25, 1], [0, 2]],
            [[0.25, 0], [0.25, 1], [0.5, 2], [0, 3]],
        ]
        (lines,) = [c for c in ax.collections if isinstance(c, LineCollection)]
        np.testing.assert_allclose(
            lines.get_segments(),
            [[[0.75, 0], [0.25, 0]], [[0.25, 1], [0.25, 1]], [[0, 2], [0.5, 2]]],
        )
        texts = [t.get_text() for t in ax.texts]
        assert texts.count("—") == 3 and texts.count("0.0%") == 2
        assert all("%" in t.get_text() for t in ax.get_xticklabels())
        pd.testing.assert_frame_equal(frame, original)
    finally:
        plt.close(ax.figure)


def test_two_methods_on_a_reopened_experiment_without_coordinates(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("DRNB_HOME", str(tmp_path))
    exp = Experiment(name="scores", datasets=["one", "two", "three"])
    for name, val in [("before", 0.2), ("after", 0.6)]:
        exp.add_method("pca", name=name)
        exp.results[name] = {
            "one": {
                "coords": np.zeros((4, 2)),
                "evaluations": [EvalResult("NNP", "nnp-15-noself-euclidean", val)],
            }
        }
    exp.save()
    for path in tmp_path.rglob("coords.npz"):
        path.rename(path.with_suffix(".offline"))
    saved = read_experiment("scores")
    ax = Figure().subplots()
    displayed = saved.plot_paired(
        methods=["after", "before"], metric="nnp-15", datasets=["two", "one"], ax=ax
    )
    assert displayed is ax
    assert _labels(ax) == ["two", "one"]
    assert _dots(ax) == [[[0.6, 1]], [[0.2, 1]]]


@pytest.mark.parametrize(
    "sort, order", [("left", ["a", "c", "b"]), ("right", ["c", "b", "a"])]
)
def test_compact_plot_uses_the_supplied_axis(sort, order):
    frame = pd.DataFrame({"a": [2, 0, 1], "b": [8, 9, 7]}, index=["b", "a", "c"])
    axis = Figure().subplots()
    ax = plot_paired(frame, "a", "b", ax=axis, sort=sort, show_values=False)
    assert ax is axis
    assert _labels(ax) == order
    assert not ax.texts
    handles, labels = ax.get_legend_handles_labels()
    assert labels == ["a", "b"]
    assert isinstance(handles[0], PathCollection) and isinstance(
        handles[1], PathCollection
    )
    assert not np.array_equal(
        handles[0].get_paths()[0].vertices, handles[1].get_paths()[0].vertices
    )


def test_theme_annotations_and_invalid_requests_leave_other_figures_alone():
    frame = pd.DataFrame({"a": [0.3], "b": [0.35]}, index=["sample"])
    original = plt.get_fignums()
    background = plt.rcParams["figure.facecolor"]
    ax = plot_paired(
        frame,
        "a",
        "b",
        theme="dark",
        title="Retention",
        subtitle="15 neighbors",
        footer="One run",
    )
    assert ax is not None and isinstance(ax.figure, Figure)
    try:
        fig = ax.figure
        fig.canvas.draw()
        assert plt.rcParams["figure.facecolor"] == background
        assert fig.get_facecolor() == ax.get_facecolor()
        assert {"Retention", "15 neighbors", "One run"} <= {
            t.get_text() for panel in fig.axes for t in panel.texts
        }
        with pytest.raises(ValueError, match="two distinct"):
            plot_paired(frame, "a", "a")
        with pytest.raises(ValueError, match="format"):
            plot_paired(frame, "a", "b", value_format="invalid")
        assert plt.get_fignums() == [*original, fig.number]
    finally:
        plt.close(ax.figure)


def test_method_selection_metric_identity_and_input_warning(tmp_path, caplog):
    from drnb.embed.context import EmbedContext

    exp = Experiment(name="compare", datasets=["one"], drnb_home=tmp_path)
    for name in ("a", "b"):
        exp.add_method("pca", name=name)
        exp.results[name] = {
            "one": {
                "context": EmbedContext("one", name, input_digest=name),
                "evaluations": [
                    EvalResult("NNP", "nnp-15-noself-euclidean", 0.25),
                    EvalResult("NNP", "nnp-15-noself-cosine", 0.75),
                ],
            }
        }
    axis = Figure().subplots()
    with pytest.raises(ValueError, match="two distinct methods"):
        exp.plot_paired(["a"], "nnp-15", ax=axis)
    with pytest.raises(ValueError, match="Unknown method"):
        exp.plot_paired(["a", "typo"], "nnp-15", ax=axis)
    with pytest.raises(ValueError, match="Ambiguous metric"):
        exp.plot_paired(["a", "b"], "nnp-15", ax=axis)
    with pytest.raises(ValueError, match="Unknown metric"):
        exp.plot_paired(["a", "b"], "nnp-50", ax=axis)
    assert not axis.collections
    caplog.set_level("WARNING", logger="drnb")
    exp.plot_paired(["a", "b"], "nnp-15-noself-cosine", ax=axis)
    assert _dots(axis) == [[[0.75, 0]], [[0.75, 0]]]
    assert "different inputs (a vs b)" in caplog.text
