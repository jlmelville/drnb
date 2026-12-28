"""Public composition and selection behavior of experiment grids."""

from inspect import Parameter, signature
from itertools import batched

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.figure import Figure

from drnb.experiment import Experiment
from drnb.plot import plot_embedding, plot_grid, plot_interactive


def test_plot_options_are_explicit_and_share_defaults():
    single = signature(plot_embedding).parameters
    grid = signature(plot_grid).parameters
    interactive = signature(plot_interactive).parameters
    for params in (single, grid, interactive):
        assert all(p.kind != Parameter.VAR_KEYWORD for p in params.values())
        assert "backend" not in params
    assert "hover" in interactive and "hover" not in single
    assert "ax" in single and "ax" not in interactive
    for params in (grid, interactive):
        shared = single.keys() & params.keys()
        assert [k for k in single if k in shared] == [k for k in params if k in shared]
        exceptions = {"legend", "colorbar", "title"} if params is grid else set()
        for name in shared - exceptions:
            assert single[name].default == params[name].default, name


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


def test_select_keeps_missing_runs_and_requested_order(comparison):
    del comparison.results["b"]["three"]
    rows = comparison.select(datasets=["three", "two"], methods=["b", "a"])
    assert list(rows) == ["three", "two"]
    assert list(rows["three"]) == ["b", "a"]
    assert rows["three"]["b"] is None
    assert rows["two"]["a"] is comparison.results["a"]["two"]
    with pytest.raises(ValueError, match="Unknown dataset"):
        comparison.select(datasets="none")
    with pytest.raises(ValueError, match="at least one"):
        comparison.select(methods=[])


def test_show_displays_the_whole_selection_once(comparison, monkeypatch):
    shown = []
    monkeypatch.setattr(plt, "show", lambda: shown.append(plt.gcf()))
    try:
        assert plot_grid(comparison.select(), show=True) is None
        (figure,) = shown
        assert len(figure.axes) == 6
    finally:
        for figure in shown:
            plt.close(figure)


def test_pages_fit_supplied_subplots_without_displaying(comparison, monkeypatch):
    monkeypatch.setattr(plt, "show", lambda: pytest.fail("unexpected display"))
    initial = plt.get_fignums()
    for group in batched(["three", "one", "two"], 2, strict=False):
        fig = Figure()
        cells = fig.subplots(len(group), 3, squeeze=False)
        side = cells[0, -1]
        side.set_title("Notes")
        panels = cells[:, :2].squeeze()
        grid = plot_grid(comparison.select(datasets=group), axes=panels)
        assert grid is not None
        owner, axes = grid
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
            plot_grid(comparison.select(datasets="one"), axes=panels)
    with pytest.raises(ValueError, match="figsize"):
        plot_grid(comparison.select(datasets="one"), axes=[left, right], figsize=(8, 3))
    assert not left.collections and not right.collections


def test_failed_grid_closes_only_its_own_figure(comparison):
    original = plt.figure()
    try:
        open_figures = plt.get_fignums()
        with pytest.raises(ValueError, match="Unknown color_by"):
            plot_grid(comparison.select(), color_by="misspelled")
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
    # No method on this page has a stored score for either metric.
    page = reopened.select(datasets="one", methods="a")
    ax = Figure().subplots()
    plot_grid(page, metrics=cosine, axes=ax)
    assert any(t.get_text().endswith("—") for t in ax.texts)
    with pytest.raises(ValueError, match="Ambiguous metric"):
        plot_grid(page, metrics="rte-5")
    with pytest.raises(ValueError, match="Unknown metric"):
        plot_grid(reopened.select(), metrics="rte-50")
    grid = plot_grid(
        reopened.select(datasets=("two", "one"), methods=["b", "a"]),
        metrics=[cosine, euclidean],
    )
    assert grid is not None
    fig, axes = grid
    try:
        fig.canvas.draw()
        assert [ax.get_title() for ax in axes[0]] == ["b", "a"]
        assert [ax.get_title() for ax in axes[1]] == ["", ""]
        for row, dataset in zip(axes, ["two", "one"], strict=True):
            assert dataset in [text.get_text() for text in row[0].texts]
        mixed = "Triplet accuracy (5 per point, cosine → euclidean)"
        assert f"{mixed}  87.5%\nTriplet accuracy (5 per point)  0.0%" in [
            t.get_text() for t in axes[0, 0].texts
        ]
        assert f"{mixed}  —\nTriplet accuracy (5 per point)  —" in [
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
    plot_grid(
        saved.select(datasets="one"), axes=axes, labels=np.arange(3), metrics="score"
    )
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
        plot_grid(comparison.select(datasets="one"), axes=[left, right])
        labels = [
            [text.get_text() for text in ax.get_legend().get_texts()]
            if ax.get_legend()
            else []
            for ax in (left, right)
        ]
        assert labels == expected


def test_grid_defaults_align_and_share_labels_but_keep_metric_variants():
    from drnb.eval.base import EvalResult

    x = np.array([[0.0, 2.0], [1.0, 0.0], [3.0, 2.0]])
    scores = [
        EvalResult("NNP", "nnp-15-noself-euclidean", 0.349),
        EvalResult("NNP", "nnp-15-noself-cosine", 0.0),
    ]
    rows = {"Digits": {"A": x, "B": {"coords": x + 4, "evaluations": scores}}}
    axes = Figure().subplots(1, 2)
    plot_grid(
        rows,
        axes=axes,
        labels=np.array(["a", "b", "b"]),
        metrics=[s.label for s in scores],
    )
    left, right = axes
    assert left.get_legend() is None and right.get_legend() is not None
    np.testing.assert_allclose(right.collections[0].get_offsets(), x, atol=1e-12)
    assert "15-NN overlap   34.9%\n15-NN overlap (cosine)   0.0%" in [
        t.get_text() for t in right.texts
    ]
    assert "15-NN overlap   —\n15-NN overlap (cosine)   —" in [
        t.get_text() for t in left.texts
    ]


def test_unmatched_panels_require_alignment_opt_out():
    x = np.eye(4, 2)
    rows = {"": {"A": x, "B": x[:3]}}
    axes = Figure().subplots(1, 2)
    with pytest.raises(ValueError, match="align=False"):
        plot_grid(rows, axes=axes)
    assert not any(ax.collections for ax in axes)
    plot_grid(rows, axes=axes, align=False)
    assert all(ax.get_legend() is None for ax in axes)
    np.testing.assert_array_equal(axes[1].collections[0].get_offsets(), x[:3])


def test_grid_reports_stored_correlations_and_preserves_custom_captions():
    from drnb.eval.base import EvalResult

    score = EvalResult("RPC", "rpc-5-euclidean", -0.375)
    rank = EvalResult("RPC", "rpc-spearman-5-euclidean", -0.5)
    rows = {"": {"A": {"coords": np.eye(3, 2), "evaluations": [score, rank]}}}
    left, right = Figure().subplots(1, 2)
    plot_grid(rows, axes=left, metrics=["rpc-5", "rpc-spearman"])
    plot_grid(rows, axes=right, metrics="rpc-5", metric_format="{label} = {value:.2f}")
    assert (
        "Pair correlation (5 triplets per point)  -0.375\n"
        "Spearman correlation (5 triplets per point)  -0.500"
    ) in [t.get_text() for t in left.texts]
    assert "rpc-5-euclidean = -0.38" in [t.get_text() for t in right.texts]


def test_custom_diagnostics_keep_independent_color_scales(comparison):
    from drnb.plot.scale import ColorScale

    class Magnitude:
        scale = ColorScale()

        def __call__(self, data, labels, coords, ctx):
            return coords[:, 0]

    comparison.results["b"]["one"]["coords"] *= 10
    fig = Figure()
    plot_grid(
        comparison.select(datasets="one"),
        axes=fig.subplots(1, 2),
        color_by=Magnitude(),
        data=np.eye(3),
    )
    assert [bar.get_ylim() for bar in fig.axes[2:]] == [(0, 2), (0, 20)]


def test_themed_experiment_uses_display_labels_without_changing_data(comparison):
    from dataclasses import replace

    from matplotlib.colors import to_rgba

    from drnb.plot import themes

    style = replace(themes.dark, accent="#e5c879", title_size=19)
    before = plt.rcParams.copy()
    grid = plot_grid(
        comparison.select(datasets=["two", "one"], methods=["b", "a"]),
        theme=style,
        title="Two projections",
        subtitle="Same points in each row",
        footer="Projection b comes first.",
        column_titles={"b": "Random"},
        row_titles={"one": "First\nsample"},
        color_by=("rte", {"random_state": 42}),
        data=np.eye(3),
    )
    assert grid is not None
    fig, axes = grid
    try:
        fig.canvas.draw()
        assert axes.shape == (2, 2)
        assert style.background is not None
        assert fig.get_facecolor() == to_rgba(style.background)
        assert axes[0, 0].title.get_color() == style.accent
        assert [ax.get_title() for ax in axes.flat] == ["Random", "a", "", ""]
        texts = {t.get_text(): t for ax in fig.axes for t in ax.texts}
        assert texts["Two projections"].get_fontsize() == 19
        assert texts["First\nsample"].get_rotation() == 0
        assert "two" in texts
        boxes = [
            texts[s].get_window_extent()
            for s in (
                "Two projections",
                "Same points in each row",
                "Projection b comes first.",
            )
        ]
        assert boxes[0].ymin > boxes[1].ymax
        assert boxes[1].ymin > axes[0, 0].title.get_window_extent().ymax
        assert boxes[2].ymax < axes[-1, 0].bbox.ymin
        bars = [a for a in fig.axes if a.get_label() == "<colorbar>"]
        assert len(bars) == 2
        assert all(bar.get_ylim() == (0, 1) for bar in bars)
        for key in ["figure.facecolor", "text.color", "axes.titlecolor"]:
            assert plt.rcParams[key] == before[key]
    finally:
        plt.close(fig)


def test_result_grid_reuses_scores_and_keeps_each_panels_coordinates():
    from drnb.eval.base import EvalResult

    x = np.eye(3, 2)
    saved = {
        "coords": x,
        "evaluations": [EvalResult("nnp", "nnp-15-noself-euclidean", 0.12254)],
    }
    rows = {"First": {"A": saved, "B": x + 2}, "Second": {"C": None, "D": saved}}
    grid = plot_grid(
        rows,
        theme="paper",
        metrics="nnp-15",
        metric_format="{value:.2%} retained",
        align=False,
    )
    assert grid is not None
    fig, axes = grid
    try:
        fig.canvas.draw()
        assert [ax.get_title() for ax in axes.flat] == list("ABCD")
        np.testing.assert_array_equal(axes[0, 1].collections[0].get_offsets(), x + 2)
        assert "12.25% retained" in [t.get_text() for t in axes[0, 0].texts]
        assert "nnp-15-noself-euclidean  —" in [t.get_text() for t in axes[0, 1].texts]
        assert "No result" in [t.get_text() for t in axes[1, 0].texts]
        assert "12.25% retained" in [t.get_text() for t in axes[1, 1].texts]
    finally:
        plt.close(fig)


def test_grid_validates_themes_layout_and_metrics_before_drawing(comparison):
    from drnb.eval.base import EvalResult

    x = np.eye(3, 2)
    axes = Figure().subplots(1, 2)
    with pytest.raises(ValueError, match="theme"):
        plot_grid(comparison.select(datasets="one"), axes=axes, theme="unknown")
    with pytest.raises(ValueError, match="figure"):
        plot_grid(comparison.select(datasets="one"), axes=axes, title="Not my figure")
    with pytest.raises(ValueError, match="same number"):
        plot_grid({"A": {"a": x}, "B": {"b": x, "c": x}}, axes=axes)
    with pytest.raises(ValueError, match="Ambiguous metric"):
        plot_grid(
            {
                "row": {
                    m: dict(
                        coords=x, evaluations=[EvalResult("rte", f"rte-5-{m}", 0.5)]
                    )
                    for m in ("cosine", "euclidean")
                }
            },
            axes=axes,
            metrics="rte-5",
        )
    assert all(not ax.collections for ax in axes)


def test_figure_text_wraps_inside_a_single_panel_export(comparison):
    grid = plot_grid(
        comparison.select(datasets="one", methods="a"),
        theme="paper",
        title="What does this comparison show?",
        subtitle="What happened to the distances as we changed the settings?",
        footer="Percentages show retained neighbors at k = 15.",
    )
    assert grid is not None
    fig, axes = grid
    try:
        fig.canvas.draw()
        notes = [t for ax in fig.axes if ax is not axes[0, 0] for t in ax.texts]
        assert len(notes) == 3
        for note in notes:
            box = note.get_window_extent()
            assert fig.bbox.contains(*box.min) and fig.bbox.contains(*box.max)
    finally:
        plt.close(fig)
