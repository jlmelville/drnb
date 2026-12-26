"""Compare public scores and rendered diagnostics for the same embedding."""

import numpy as np
import pytest
from matplotlib import colormaps
from matplotlib import pyplot as plt
from matplotlib.collections import PathCollection
from matplotlib.container import BarContainer
from matplotlib.figure import Figure
from scipy.spatial.distance import cdist
from scipy.stats import rankdata

from drnb.embed.pipeline import create_pipeline
from drnb.plot import plot_grid, plot_recipe
from drnb.triplets import TripletsRequest


@pytest.mark.parametrize("replay", [False, True])
@pytest.mark.parametrize("cached", [False, True])
def test_pipeline_scores_colors_and_bars_agree_with_the_plotted_pairs(
    tmp_path, monkeypatch, cached, replay
):
    monkeypatch.setattr(plt, "show", lambda: None)
    data = np.random.default_rng(382).normal(size=(40, 5))
    (tmp_path / "data").mkdir()
    np.save(tmp_path / "data/toy-data.npy", data)
    if cached:
        TripletsRequest(seed=341).create_triplets(
            data, "toy", "triplets", drnb_home=tmp_path
        )
    recipe: dict = dict(
        color_by="rte",
        extras=[("rthist", {"normalize": False}), "rpscatter"],
        alpha_scale=1,
    )
    pipeline = create_pipeline(
        "pca",
        data_config={"drnb_home": tmp_path},
        eval_metrics=["rte", "rpc", ("rpc", {"method": "spearman"})],
        plot=False if replay else recipe,
    )
    existing = set(plt.get_fignums())
    try:
        result = pipeline.run("toy")
        if replay:
            if cached:
                (tmp_path / "data/toy-data.npy").unlink()
            axes = Figure().subplots(2, 2)
            plots = plot_recipe(result, axes=axes, **recipe)
            assert plots == list(axes.flat)
            assert set(plt.get_fignums()) == existing
            _, colors, hist, scatter = axes.flat
        else:
            _, colors, hist, scatter = [
                plt.figure(i).axes[0] for i in sorted(set(plt.get_fignums()) - existing)
            ]
        # The scatterplot exposes the actual distances, including on a later replay.
        points = np.asarray(scatter.collections[0].get_offsets())
        seed = 341 if cached else 42
        idx = np.random.default_rng(seed).choice(len(data), (len(data), 5, 2))
        for j, values in enumerate((data, result["coords"])):
            expected = cdist(values, values)[np.arange(len(data))[:, None, None], idx]
            np.testing.assert_allclose(points[:, j], expected.ravel(), rtol=1e-6)
        pairs = points.reshape(len(data), 5, 2, 2)
        closer = pairs[:, :, 0, :] < pairs[:, :, 1, :]
        counts = (closer[:, :, 0] == closer[:, :, 1]).sum(axis=1)
        rte, rpc, spearman = result["evaluations"]
        assert rte.value == pytest.approx(np.mean(counts / 5))
        assert rpc.value == pytest.approx(np.corrcoef(points.T)[0, 1], abs=1e-6)
        assert spearman.value == pytest.approx(
            np.corrcoef(rankdata(points, axis=0).T)[0, 1]
        )
        collection = colors.collections[0]
        assert isinstance(collection, PathCollection)
        np.testing.assert_allclose(
            np.asarray(collection.get_facecolor()), colormaps["Spectral"](counts / 5)
        )
        bars = hist.containers[0]
        assert isinstance(bars, BarContainer)
        np.testing.assert_array_equal(bars.datavalues, np.bincount(counts, minlength=6))
    finally:
        for i in set(plt.get_fignums()) - existing:
            plt.close(i)


def test_replot_from_saved_triplets_without_a_feature_file(tmp_path):
    from drnb.embed.context import EmbedContext
    from drnb.plot.factory import create_plotters

    coords = np.random.default_rng(184).normal(size=(48, 2))
    TripletsRequest(seed=42).create_triplets(
        coords, "toy", "triplets", drnb_home=tmp_path
    )
    ctx = EmbedContext("toy", "pca", drnb_home=tmp_path)
    _, color, hist, scatter = create_plotters(
        dict(color_by="rte", extras=["rthist", "rpscatter"], alpha_scale=1)
    )
    left, middle, right = Figure().subplots(1, 3)
    result = {"coords": coords}
    color.plot(result, ctx=ctx, ax=left)
    hist.plot(result, ctx=ctx, ax=middle)
    scatter.plot(result, ctx=ctx, ax=right)
    np.testing.assert_allclose(
        left.collections[0].get_facecolor(), colormaps["Spectral"](np.ones(len(coords)))
    )
    assert middle.patches[-1].get_height() == len(coords)
    original, embedded = np.asarray(right.collections[0].get_offsets()).T
    np.testing.assert_array_equal(original, embedded)
    with pytest.raises(ValueError, match="same number of rows"):
        scatter.plot({"coords": coords[:-1]}, ctx=ctx, ax=right)


def test_different_sampling_requests_and_repeated_runs_stay_independent(tmp_path):
    from drnb.eval.rte import random_triplet_eval
    from drnb.triplets import write_triplets

    rng = np.random.default_rng(184)
    data = rng.normal(size=(24, 5))
    (tmp_path / "data").mkdir()
    # A saved sample may differ from what its seed would generate today.
    saved = rng.integers(len(data), size=(len(data), 5, 2))
    write_triplets(saved, "toy", 5, 42, drnb_home=tmp_path)
    settings = [
        {"random_state": 42},
        {"random_state": 42, "use_precomputed_triplets": False},
        {"random_state": 17},
        {"random_state": 17, "metric": "cosine"},
        {"random_state": 17, "n_triplets_per_point": 3},
    ]
    pipeline = create_pipeline(
        "pca",
        data_config={"drnb_home": tmp_path},
        plot=False,
        eval_metrics=[("rte", options) for options in settings],
    )
    for values in (data, data[::-1]):
        np.save(tmp_path / "data/toy-data.npy", values)
        result = pipeline.run("toy")
        coords = result["coords"]
        expected = [
            random_triplet_eval(values, coords, triplets=saved),
            random_triplet_eval(values, coords, random_state=42),
            random_triplet_eval(values, coords, random_state=17),
            random_triplet_eval(values, coords, random_state=17, metric="cosine"),
            random_triplet_eval(
                values, coords, random_state=17, n_triplets_per_point=3
            ),
        ]
        assert [score.value for score in result["evaluations"]] == pytest.approx(
            expected
        )


def test_grid_compares_the_same_triplets_across_methods_and_respects_feature_files(
    tmp_path,
):
    from drnb.embed.context import EmbedContext
    from drnb.experiment import Experiment

    rng = np.random.default_rng(365)
    coords = rng.normal(size=(48, 2))
    (tmp_path / "data").mkdir()
    np.save(tmp_path / "data/toy-data.npy", rng.normal(size=(48, 5)))
    np.save(tmp_path / "data/toy-other.npy", coords)
    exp = Experiment(name="grid", datasets=["toy"], drnb_home=tmp_path)
    for name, suffix in [
        ("one", "data"),
        ("different", "other"),
        ("reversed", "data"),
        ("same", "data"),
    ]:
        exp.add_method("pca", name=name)
        ctx = EmbedContext("toy", name, drnb_home=tmp_path, data_suffix=suffix)
        exp.results[name] = {
            "toy": {
                "coords": coords[::-1].copy() if name == "reversed" else coords.copy(),
                "context": ctx,
            }
        }

    grid = plot_grid(exp.select(), color_by="rte", alpha_scale=1)
    assert grid is not None
    fig, axes = grid
    try:
        first, different, reversed_points, same = axes[0]

        def colors(ax):
            return np.asarray(ax.collections[0].get_facecolors())

        np.testing.assert_array_equal(colors(first), colors(same))
        np.testing.assert_allclose(
            colors(different), colormaps["Spectral"](np.ones(len(coords)))
        )
        assert not np.array_equal(colors(first), colors(different))
        assert not np.array_equal(colors(first), colors(reversed_points))
    finally:
        plt.close(fig)


def test_failed_evaluation_cannot_export_another_datasets_triplets(tmp_path):
    from drnb.io import read_json
    from drnb.io.pipeline import create_data_pipeline

    data = np.random.default_rng(672).normal(size=(30, 6))
    # Only the first dataset has saved triplets. Only the second can complete NNP.
    create_data_pipeline("npy", triplets={"seed": 17}, drnb_home=tmp_path).run(
        "first", data
    )
    create_data_pipeline(
        "npy", neighbors={"method": "sklearn", "n_neighbors": 5}, drnb_home=tmp_path
    ).run("second", data[::-1])
    pipeline = create_pipeline(
        "pca",
        data_config={"drnb_home": tmp_path},
        eval_metrics=[("rte", {"random_state": 17}), ("nnp", {"n_neighbors": 5})],
        plot=False,
        export=True,
    )
    with pytest.raises(ValueError, match="Recalculation of X neighbors"):
        pipeline.run("first")
    ctx = pipeline.run("second")["context"]
    report = read_json(
        "second", suffix="pca", sub_dir=ctx.experiment_name, drnb_home=tmp_path
    )
    assert "triplets" not in report
    assert len(report["evaluations"]) == 2
