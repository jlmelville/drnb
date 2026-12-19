"""Public composition and selection behavior of experiment grids."""

from itertools import batched

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.figure import Figure

from drnb.experiment import Experiment


@pytest.fixture
def comparison(tmp_path):
    exp = Experiment(name="grid", datasets=["one", "two", "three"], drnb_home=tmp_path)
    coords = np.array([[0.0, 0.0], [2.0, 0.0], [1.0, 3.0]])
    for method in ("a", "b"):
        exp.add_method("pca", name=method)
        exp.results[method] = {
            dataset: {"coords": coords + i} for i, dataset in enumerate(exp.datasets)
        }
    return exp


def test_pages_fit_supplied_subplots_without_displaying(comparison, monkeypatch):
    monkeypatch.setattr(plt, "show", lambda: pytest.fail("unexpected display"))
    initial = plt.get_fignums()
    for group in batched(["three", "one", "two"], 2, strict=False):
        fig = Figure()
        cells = fig.subplots(len(group), 3, squeeze=False)
        side = cells[0, -1]
        side.set_title("Notes")
        panels = cells[:, :2].squeeze()
        owner, axes = comparison.plot(datasets=group, axes=panels)
        assert owner is fig and axes.shape == (len(group), 2)
        np.testing.assert_array_equal(axes, cells[:, :2])
        assert side.get_title() == "Notes" and not side.collections
        for dataset, row in zip(group, axes, strict=True):
            np.testing.assert_array_equal(
                row[0].collections[0].get_offsets(),
                comparison.result("a", dataset)["coords"],
            )
    assert plt.get_fignums() == initial


def test_grid_validates_axes_before_drawing(comparison):
    left, right = Figure().subplots(1, 2)
    for panels in (
        [left],
        [left, left],
        [left, Figure().subplots()],
        [[left], [right]],
    ):
        with pytest.raises(ValueError, match="axes"):
            comparison.plot(datasets="one", axes=panels)
    with pytest.raises(ValueError, match="figsize"):
        comparison.plot(datasets="one", axes=[left, right], figsize=(8, 3))
    assert not left.collections and not right.collections


def test_failed_grid_closes_only_its_own_figure(comparison):
    original = plt.figure()
    try:
        open_figures = plt.get_fignums()
        with pytest.raises(ValueError, match="Unknown color_by"):
            comparison.plot(color_by="misspelled")
        assert plt.get_fignums() == open_figures
    finally:
        plt.close(original)


def test_grid_captions_distinguish_stored_scores_and_missing_values(
    comparison, tmp_path, monkeypatch
):
    from drnb.eval.base import EvalResult
    from drnb.experiment import read_experiment

    monkeypatch.setenv("DRNB_HOME", str(tmp_path))
    cosine = "rte-5-cosine-to-euclidean"
    euclidean = "rte-5-euclidean"
    comparison.add_evaluations(["rte", ("rte", {"metric": "cosine"})])
    comparison.results["b"]["two"]["evaluations"] = [
        EvalResult("RTE", euclidean, 0.0),
        EvalResult("RTE", cosine, 0.875),
    ]
    comparison.save()
    reopened = read_experiment("grid")
    with pytest.raises(ValueError, match="Ambiguous metric"):
        reopened.plot(metrics="rte-5")
    with pytest.raises(ValueError, match="Unknown metric"):
        reopened.plot(metrics="rte-50")
    fig, axes = reopened.plot(
        datasets=("two", "one"),
        methods=["b", "a"],
        metrics=[cosine, euclidean],
        show=False,
    )
    try:
        fig.canvas.draw()
        assert [ax.get_title() for ax in axes[0]] == ["b", "a"]
        assert [ax.get_title() for ax in axes[1]] == ["", ""]
        for row, dataset in zip(axes, ["two", "one"], strict=True):
            assert dataset in [text.get_text() for text in row[0].texts]
        assert f"{cosine}  0.875\n{euclidean}  0.000" in [
            t.get_text() for t in axes[0, 0].texts
        ]
        assert f"{cosine}  —\n{euclidean}  —" in [
            t.get_text() for t in axes[0, 1].texts
        ]
    finally:
        plt.close(fig)


def test_only_visible_methods_with_different_known_inputs_warn(
    comparison, tmp_path, monkeypatch, caplog
):
    from drnb.embed.context import EmbedContext
    from drnb.eval.base import EvalResult
    from drnb.experiment import read_experiment

    monkeypatch.setenv("DRNB_HOME", str(tmp_path))
    for method, digests in [("a", ["x", "x", "x"]), ("b", ["y", "x", None])]:
        for dataset, digest in zip(comparison.datasets, digests, strict=True):
            result = comparison.result(method, dataset)
            result["context"] = EmbedContext(dataset, method, input_digest=digest)
            result["evaluations"] = [EvalResult("score", "score", 0.5)]
    comparison.result("a", "one")["evaluations"].append(EvalResult("extra", "extra", 1))
    comparison.save()
    saved = read_experiment("grid")
    caplog.set_level("WARNING", logger="drnb")
    saved.to_df(datasets=["two", "three"])
    saved.to_df(methods="a")
    saved.to_df(metrics="extra")
    assert not caplog.messages

    axes = Figure().subplots(1, 2)
    saved.plot(datasets="one", axes=axes, labels=np.arange(3), metrics="score")
    assert all(ax.collections for ax in axes)
    (warning,) = caplog.messages
    assert "'one'" in warning and "different inputs (a vs b)" in warning

    caplog.clear()
    assert saved.to_df(metrics="score").shape == (3, 2)
    assert caplog.messages == [warning]


def test_row_legend_respects_different_saved_targets(comparison, tmp_path):
    from drnb.embed.context import EmbedContext

    (tmp_path / "data").mkdir()
    for suffix, labels in [("species", ["A", "B", "A"]), ("batch", ["X", "Y", "Y"])]:
        np.save(tmp_path / f"data/one-{suffix}.npy", labels)
    for method in ("a", "b"):
        comparison.results[method]["one"]["context"] = EmbedContext(
            "one", method, drnb_home=tmp_path, target_suffix="species"
        )
    for suffix, expected in [
        ("species", [[], ["A", "B"]]),
        ("batch", [["A", "B"], ["X", "Y"]]),
    ]:
        comparison.results["b"]["one"]["context"].target_suffix = suffix
        left, right = Figure().subplots(1, 2)
        comparison.plot(datasets="one", axes=[left, right], legend="row")
        labels = [
            [text.get_text() for text in ax.get_legend().get_texts()]
            if ax.get_legend()
            else []
            for ax in (left, right)
        ]
        assert labels == expected


def test_custom_diagnostics_keep_independent_color_scales(comparison):
    from drnb.plot.scale import ColorScale

    class Magnitude:
        scale = ColorScale()

        def __call__(self, data, labels, coords, ctx):
            return coords[:, 0]

    comparison.results["b"]["one"]["coords"] *= 10
    fig = Figure()
    comparison.plot(
        datasets="one", axes=fig.subplots(1, 2), color_by=Magnitude(), data=np.eye(3)
    )
    assert [bar.get_ylim() for bar in fig.axes[2:]] == [(0, 2), (0, 20)]
