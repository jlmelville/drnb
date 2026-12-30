import numpy as np
import pandas as pd
import pytest
from matplotlib.axes import Axes
from matplotlib.collections import PathCollection
from matplotlib.container import BarContainer
from matplotlib.figure import Figure

from drnb.embed.context import EmbedContext
from drnb.neighbors.compute import get_exact_neighbors
from drnb.plot import embedding_frame, plot_embedding, plot_grid, plot_interactive
from drnb.plot.color_helpers import FixedVectorColorBy
from drnb.plot.colorplot import plot_color
from drnb.plot.common import result_plot
from drnb.plot.factory import create_plotters
from drnb.plot.plotly import plotly_embed_plot
from drnb.plot.seaborn import SeabornPlotter, sns_embed_plot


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
        assert fig.layout.yaxis.scaleanchor == "x"
    np.testing.assert_array_equal(displayed, -original)
    np.testing.assert_array_equal(coords, original)


def test_alignment_changes_positions_only_for_a_coordinate_based_diagnostic():
    fixed = np.array([[0.0, 0.0], [2.0, 0.0], [1.0, 3.0]])
    moving = fixed + [10.0, 0.0]

    def highlight_right(_, __, coords, ctx):
        return np.where(coords[:, 0] > 11, "#ff0000", "#0000ff")

    ax = plot_embedding(
        moving,
        ax=Figure().subplots(),
        data=moving,
        fixed=fixed,
        color_by=highlight_right,
        alpha_scale=1.0,
    )
    points = ax.collections[0]
    assert isinstance(points, PathCollection)
    np.testing.assert_allclose(np.asarray(points.get_offsets()), fixed, atol=1e-12)
    np.testing.assert_allclose(
        np.asarray(points.get_facecolor())[:, :3], [[0, 0, 1], [1, 0, 0], [0, 0, 1]]
    )
    fig = plot_interactive(
        moving,
        data=moving,
        fixed=fixed,
        color_by=highlight_right,
        alpha_scale=1.0,
    )
    trace = fig.data[0]
    np.testing.assert_allclose(np.column_stack((trace.x, trace.y)), fixed, atol=1e-12)
    assert list(trace.marker.color) == ["#0000ff", "#ff0000", "#0000ff"]


def test_embedding_panel_keeps_shared_ticks_and_requested_legend():
    left, right = Figure().subplots(1, 2, sharex=True)
    right.set_xticks([0, 1])
    sns_embed_plot(np.eye(3, 2), pd.Series(["A", "B", "A"]), ax=left, legend=True)
    np.testing.assert_array_equal(right.get_xticks(), [0, 1])
    assert not left.axison and right.axison
    assert [t.get_text() for t in left.get_legend().get_texts()] == ["A", "B"]


def test_failed_plot_does_not_replace_result_coordinates():
    coords = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 2.0]])
    result = {"coords": coords, "context": None}
    with pytest.raises(ValueError, match="Must provide data"):
        result_plot(result, fixed=coords + 3, color_by="lid")
    assert result["coords"] is coords


def test_compose_embedding_from_positional_labels():
    coords = np.array([[0.0, 2.0], [1.0, 1.0], [3.0, 5.0]])
    labels = pd.Series(["B", "A", "B"], index=[7, 5, 7], dtype="category")
    frame = embedding_frame(coords, species=labels)
    assert frame["species"].dtype == labels.dtype
    assert frame["species"].tolist() == ["B", "A", "B"]
    assert frame["idx"].tolist() == [0, 1, 2]

    palette = {"A": "blue", "B": "red"}
    ax = Figure().subplots()
    assert plot_embedding(coords, ax=ax, labels=labels, palette=palette) is ax
    fig = plot_interactive(coords, labels=labels, palette=palette, renderer="unused")
    fig.update_layout(title="Custom")
    assert fig.layout.title.text == "Custom"
    assert fig.data[1].name == "B"
    np.testing.assert_array_equal(fig.data[1].x, frame.loc[frame.species == "B", "x"])


def test_plot_reads_selected_labels_without_the_feature_matrix(tmp_path):
    import plotly.graph_objects as go

    ctx = EmbedContext("toy", "pca", drnb_home=tmp_path, target_suffix="species")
    (tmp_path / "data").mkdir()
    np.save(tmp_path / "data/toy-species.npy", np.array([5, 7, 4]))
    result = {"coords": np.eye(3, 2), "context": ctx}
    fig = result_plot(result, "plotly", show=False)
    assert isinstance(fig, go.Figure)
    np.testing.assert_array_equal(fig.data[0].marker.color, [5, 7, 4])


def test_snapshots_fill_supplied_panels_in_iteration_order():
    from drnb.plot.snapshotplot import plot_embedding_snapshots

    coords = np.eye(3, 2)
    panels = Figure().subplots(1, 3)
    result = {"snapshots": {"it_10": coords, "it_2": coords + 1}}
    plot_embedding_snapshots(
        result, axes=panels, labels=pd.Series(["a", "b", "a"]), align=False, legend=True
    )
    first, second, spare = panels
    assert [first.get_title(), second.get_title()] == ["Iteration 2", "Iteration 10"]
    np.testing.assert_array_equal(first.collections[0].get_offsets(), coords + 1)
    assert first.get_legend() is None
    assert [t.get_text() for t in second.get_legend().get_texts()] == ["a", "b"]
    assert spare.get_visible() and not spare.has_data()


@pytest.mark.parametrize("lazy", [False, True])
def test_unaligned_snapshots_keep_their_positions_after_reopening(
    tmp_path, monkeypatch, lazy
):
    from drnb.experiment import Experiment, read_experiment
    from drnb.plot.snapshotplot import plot_embedding_snapshots

    monkeypatch.setenv("DRNB_HOME", str(tmp_path))
    coords = np.eye(3, 2)
    result = {"coords": coords, "snapshots": {"it_0": coords + 3, "it_6": coords}}
    exp = Experiment(name="saved", datasets=["toy"])
    exp.add_method("pacmap")
    exp.results = {"pacmap": {"toy": result}}
    exp.save()

    saved = read_experiment("saved")
    if lazy:
        (final,) = (tmp_path / "experiments").rglob("coords.npz")
        final.rename(final.with_suffix(".offline"))
        fit = saved.results["pacmap"]["toy"]
    else:
        fit = saved.result("pacmap", "toy")
    panels = Figure().subplots(1, 2)
    plot_embedding_snapshots(fit, axes=panels, align=False)
    np.testing.assert_array_equal(panels[0].collections[0].get_offsets(), coords + 3)
    np.testing.assert_array_equal(panels[1].collections[0].get_offsets(), coords)


def test_supplied_features_preserve_saved_labels_and_hover(tmp_path):
    (tmp_path / "data").mkdir()
    target = pd.DataFrame({"id": [11, 12, 13], "group": ["A", "B", "A"]})
    target.to_feather(tmp_path / "data/toy-target.feather")
    data = np.eye(3)
    result = {
        "coords": data[:, :2],
        "context": EmbedContext("toy", "pca", drnb_home=tmp_path),
    }
    ax = plot_embedding(result, data=data, ax=Figure().subplots())
    legend = ax.get_legend()
    assert legend is not None
    assert [t.get_text() for t in legend.get_texts()] == ["A", "B"]
    fig = plot_interactive(result, data=data, hover=["id"])
    assert [t.name for t in fig.data] == ["A", "B"]
    np.testing.assert_array_equal(fig.data[0].customdata[:, -1], [11, 13])
    with pytest.raises(ValueError, match="one feature row"):
        plot_interactive(result, data=data[:2], hover=["id"])
    panels = Figure().subplots(1, 2)
    plot_grid({"toy": {"pca": result, "copy": result}}, data=data, axes=panels)
    assert panels[0].get_legend() is None
    assert [t.get_text() for t in panels[1].get_legend().get_texts()] == ["A", "B"]


@pytest.mark.parametrize("plot", ["static", "interactive", "grid"])
def test_saved_targets_reject_reordered_features(tmp_path, plot):
    from drnb.io.pipeline import create_data_pipeline

    data = np.array([[11, 0], [12, 1], [13, 2]], dtype=np.float32)
    target = pd.DataFrame({"id": data[:, 0], "group": ["A", "B", "A"]})
    create_data_pipeline("npy", drnb_home=tmp_path, target_export="feather").run(
        "toy", data, target=target
    )
    result = {
        "coords": np.eye(3, 2),
        "context": EmbedContext("toy", "pca", drnb_home=tmp_path),
    }

    def colors(x, labels, coords, ctx):
        return x[:, 0]

    def draw(features):
        if plot == "interactive":
            return plot_interactive(
                result, data=features, color_by=colors, hover=["id"]
            )
        ax = Figure().subplots()
        if plot == "grid":
            return plot_grid({"toy": {"pca": result}}, data=features, axes=[ax])
        return plot_embedding(result, data=features, color_by=colors, ax=ax)

    draw(data.copy())
    with pytest.raises(ValueError, match="row order"):
        draw(data[::-1].copy())


def test_plot_checks_the_selected_feature_file(tmp_path):
    (tmp_path / "data").mkdir()
    data = np.arange(6).reshape(3, 2)
    np.save(tmp_path / "data/toy-data.npy", data[::-1])
    np.save(tmp_path / "data/toy-other.npy", data)
    np.save(tmp_path / "data/toy-target.npy", [1, 2, 3])
    result = {
        "coords": np.eye(3, 2),
        "context": EmbedContext("toy", "pca", drnb_home=tmp_path, data_suffix="other"),
    }
    fig = plot_interactive(result, data=data)
    np.testing.assert_array_equal(fig.data[0].marker.color, [1, 2, 3])
    with pytest.raises(ValueError, match="row order"):
        plot_interactive(result, data=data[::-1])


def test_explicit_labels_allow_transformed_features_in_point_order(tmp_path):
    (tmp_path / "data").mkdir()
    data = np.arange(6).reshape(3, 2)
    np.save(tmp_path / "data/toy-data.npy", data)
    result = {
        "coords": np.eye(3, 2),
        "context": EmbedContext("toy", "pca", drnb_home=tmp_path),
    }
    labels = pd.DataFrame({"id": [11, 12, 13]})
    fig = plot_interactive(
        result,
        data=data + 1,
        labels=labels,
        hover=["id"],
        color_by=lambda x, y, coords, ctx: x[:, 0],
        vmin=0,
        vmax=6,
    )
    np.testing.assert_array_equal(fig.data[0].marker.color, [1, 3, 5])
    np.testing.assert_array_equal(fig.data[0].customdata[:, -1], [11, 12, 13])


def test_replacing_labels_does_not_reuse_the_saved_palette(tmp_path):
    (tmp_path / "data").mkdir()
    (tmp_path / "data/toy-target-palette.json").write_text(
        '{"animal": {"mouse": "black", "bird": "blue"}}'
    )
    result = {
        "coords": np.eye(3, 2),
        "context": EmbedContext("toy", "pca", drnb_home=tmp_path),
    }
    labels = pd.Series(["A", "B", "A"], name="treatment")
    ax = plot_embedding(result, labels=labels, ax=Figure().subplots())
    legend = ax.get_legend()
    assert legend is not None
    assert legend.get_title().get_text() == "treatment"
    fig = plot_interactive(result, labels=labels)
    assert [t.name for t in fig.data] == ["A", "B"]


def test_plot_options_can_be_reused():
    options = {"backend": "plotly", "color_by": ["lid"], "extras": ["lidhist"]}
    first = create_plotters(options)
    second = create_plotters(plot_kwargs=options)
    assert len(first) == 3
    assert [type(p) for p in second] == [type(p) for p in first]
    assert options == {"backend": "plotly", "color_by": ["lid"], "extras": ["lidhist"]}


def test_pipeline_accepts_one_configured_diagnostic_or_an_ordered_sequence(tmp_path):
    from drnb.embed.pipeline import create_pipeline

    options = {"n_triplets_per_point": 7, "metric": "cosine", "random_state": 42}
    score = ("rte", options)
    pipeline = create_pipeline(
        "pca",
        data_config={"drnb_home": tmp_path},
        eval_metrics=score,
        plot={"color_by": score, "extras": ("rthist", options)},
    )
    _, colors, histogram = pipeline.plotters
    assert (
        colors.requires() == histogram.requires() == pipeline.evaluators[0].requires()
    )
    assert colors.requires() == {"name": "triplets", **options}
    assert len(create_plotters({"color_by": ("rte", "lid")})) == 3


@pytest.mark.parametrize("extra", ["nnphist", "lidhist", "rthist"])
def test_diagnostic_histogram_uses_tuple_coords_and_supplied_axes(extra, tmp_path):
    data = np.random.default_rng(34).normal(size=(22, 4))
    ctx = EmbedContext("toy", "demo", drnb_home=tmp_path)
    if extra == "nnphist":
        get_exact_neighbors("toy", 16, data=data, drnb_home=tmp_path)
    plotter = create_plotters({"extras": extra})[-1]
    ax = Figure().subplots()
    assert plotter.plot((data[:, :2], {}), data=data, ctx=ctx, ax=ax) is ax
    bars = ax.containers[0]
    assert isinstance(bars, BarContainer)
    assert sum(bar.get_height() for bar in bars.patches) == len(data)


@pytest.mark.parametrize("show", [False, True])
def test_standalone_diagnostics_respect_display_and_leave_open_axes_alone(
    monkeypatch, show
):
    import matplotlib.pyplot as plt

    displayed = []
    monkeypatch.setattr(plt, "show", lambda: displayed.append(plt.gcf()))
    data = np.random.default_rng(34).normal(size=(22, 4))
    _, histogram, scatter = create_plotters(
        {"show": show, "extras": ["rthist", "rpscatter"]}
    )
    existing = set(plt.get_fignums())
    original, panel = plt.subplots()
    try:
        hist = histogram.plot(data[:, :2], data=data)
        pairs = scatter.plot(data[:, :2], data=data)
        assert isinstance(hist, Axes) and isinstance(pairs, Axes)
        assert len({original, hist.figure, pairs.figure}) == 3
        assert displayed == ([hist.figure, pairs.figure] if show else [])
        assert not panel.has_data()
    finally:
        for number in set(plt.get_fignums()) - existing:
            plt.close(number)


def test_colorbar_preserves_plotter_legend_option():
    data = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 2.0]])
    plotter = SeabornPlotter(color_by=FixedVectorColorBy(data[:, 0], label="score"))
    ax = plotter.plot(data, data=data, ax=Figure().subplots())
    assert ax.get_title() == "score"
    assert plotter.legend


@pytest.mark.parametrize("values", [[1.0, np.nan, 4.0], [4.0, 4.0, 4.0]])
def test_fixed_colors_match_the_colorbar_without_loading_a_dataset(values):
    from matplotlib import colormaps
    from matplotlib.colors import Normalize

    fig = Figure()
    ax = fig.subplots()
    plot_color(np.eye(3, 2), values, ax=ax, alpha_scale=1)
    low, high = fig.axes[1].get_ylim()
    finite = np.array(values)[np.isfinite(values)]
    assert low <= min(finite) <= max(finite) <= high
    points = ax.collections[0]
    assert isinstance(points, PathCollection)
    expected = colormaps["magma"](Normalize(low, high)(finite))
    np.testing.assert_allclose(np.asarray(points.get_facecolor()), expected)


def test_grid_uses_the_same_color_for_the_same_neighbor_overlap(tmp_path):
    from matplotlib import colormaps
    from matplotlib import pyplot as plt
    from scipy.spatial.distance import cdist

    from drnb.experiment import Experiment

    data = np.random.default_rng(432).normal(size=(72, 2))
    rng = np.random.default_rng(57)
    get_exact_neighbors("toy", 16, data=data, drnb_home=tmp_path)
    exp = Experiment(name="grid", datasets=["toy"], drnb_home=tmp_path)
    expected = []
    original = cdist(data, data).argsort(axis=1)[:, 1:16]
    for method, noise in [("close", 0.15), ("noisy", 0.9)]:
        coords = data + noise * rng.normal(size=data.shape)
        neighbors = cdist(coords, coords).argsort(axis=1)[:, 1:16]
        overlap = [
            np.intersect1d(a, b).size / 15
            for a, b in zip(original, neighbors, strict=True)
        ]
        expected.append(colormaps["Spectral"](overlap))
        exp.add_method("pca", name=method)
        exp.results[method] = {
            "toy": {
                "coords": coords,
                "context": EmbedContext("toy", method, drnb_home=tmp_path),
            }
        }

    grid = plot_grid(exp.select(), color_by="nbrpres", data=data, alpha_scale=1)
    assert grid is not None
    fig, axes = grid
    try:
        assert len(fig.axes) == 3
        assert fig.axes[-1].get_ylim() == (0, 1)
        for ax, colors in zip(axes[0], expected, strict=True):
            points = ax.collections[0]
            assert isinstance(points, PathCollection)
            np.testing.assert_allclose(np.asarray(points.get_facecolor()), colors)
    finally:
        plt.close(fig)


def test_numeric_callable_uses_explicit_limits_on_both_backends():
    def x_score(data, labels, coords, ctx):
        return coords[:, 0]

    coords = np.eye(3, 2)
    bars = []
    plot_embedding(
        coords,
        data=coords,
        ax=Figure().subplots(),
        color_by=x_score,
        vmin=0,
        vmax=10,
        colorbar=bars.append,
    )
    assert len(bars) == 1
    assert bars[0].get_clim() == (0, 10)
    fig = plot_interactive(coords, data=coords, color_by=x_score, vmin=0, vmax=10)
    assert (fig.layout.coloraxis.cmin, fig.layout.coloraxis.cmax) == (0, 10)


def test_limits_leave_categorical_callable_colors_alone():
    def groups(data, labels, coords, ctx):
        return pd.Categorical([1, 2, 1])

    coords = np.eye(3, 2)
    fig = plot_interactive(
        coords, data=coords, color_by=groups, palette={1: "red", 2: "blue"}, vmin=0
    )
    assert [t.marker.color for t in fig.data] == ["red", "blue"]


def test_plotly_triplet_count_scale_has_natural_limits_and_respects_overrides():
    coords = np.random.default_rng(9).normal(size=(15, 2))
    spec = ("rte", {"normalize": False, "random_state": 42, "n_triplets_per_point": 7})
    fig = plot_interactive(coords, data=coords, color_by=spec)
    assert (fig.layout.coloraxis.cmin, fig.layout.coloraxis.cmax) == (0, 7)
    zoom = plot_interactive(coords, data=coords, color_by=spec, vmin=4, vmax=8)
    assert (zoom.layout.coloraxis.cmin, zoom.layout.coloraxis.cmax) == (4, 8)


def test_static_points_respect_physical_panel_size_and_explicit_options():
    from drnb.plot import themes

    coords = np.random.default_rng(100).normal(size=(2000, 2))

    def points(size, dpi=100, **kwargs):
        ax = Figure(figsize=(size, size), dpi=dpi).subplots()
        plot_embedding(coords, ax=ax, **kwargs)
        dots = ax.collections[0]
        assert isinstance(dots, PathCollection)
        np.testing.assert_array_equal(dots.get_offsets(), coords)
        return dots.get_sizes()[0], dots.get_alpha()

    small = points(2)
    large = points(5)
    assert small[0] < large[0] and small[1] < large[1]
    np.testing.assert_allclose(points(2, dpi=200), small)
    assert points(2, cex=7)[0] == 7
    assert points(5, alpha_scale=0.4)[1] == 0.4
    assert points(2, cex=8, alpha_scale=0.3, theme=themes.paper) == (8, 0.3)


def test_standalone_theme_preserves_label_colors_and_point_defaults():
    from matplotlib import pyplot as plt
    from matplotlib.colors import to_rgba

    from drnb.plot import themes

    coords = np.eye(3, 2)
    options: dict = dict(
        labels=np.array(["a", "b", "a"]), palette="tab10", legend=False
    )
    left = plot_embedding(coords, **options)
    right = plot_embedding(coords, theme="dark", title="Groups", **options)
    try:
        assert themes.dark.background is not None
        assert right.figure.get_facecolor() == to_rgba(themes.dark.background)
        assert right.title.get_color() == themes.dark.accent
        a, b = left.collections[0], right.collections[0]
        assert isinstance(a, PathCollection) and isinstance(b, PathCollection)
        np.testing.assert_array_equal(a.get_facecolor(), b.get_facecolor())
        np.testing.assert_array_equal(a.get_sizes(), b.get_sizes())
    finally:
        plt.close(left.get_figure(root=True))
        plt.close(right.get_figure(root=True))


@pytest.mark.parametrize("constant", [-4.0, 0.0, 4.0])
def test_constant_scores_use_the_midpoint_in_both_renderers(constant):
    data = np.eye(3)
    coords = data[:, :2]

    def score(*args):
        return np.full(len(data), constant)

    figure = Figure()
    panel = plot_embedding(
        coords,
        ax=figure.subplots(),
        data=data,
        color_by=score,
        vmin=constant,
        vmax=constant,
    )
    margin = 0.1 * abs(constant) if constant else 0.1
    expected = (constant - margin, constant + margin)
    np.testing.assert_allclose(figure.axes[1].get_ylim(), expected)
    points = panel.collections[0]
    assert isinstance(points, PathCollection)
    from matplotlib import colormaps

    np.testing.assert_allclose(
        np.asarray(points.get_facecolor())[0, :3],
        colormaps["viridis"](0.5)[:3],
        atol=0.01,
    )
    interactive = plot_interactive(
        coords, data=data, color_by=score, vmin=constant, vmax=constant
    )
    bar = interactive.layout.coloraxis
    np.testing.assert_allclose([bar.cmin, bar.cmax], expected)
