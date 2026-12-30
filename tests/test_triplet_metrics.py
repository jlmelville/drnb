import numpy as np
import pytest
from numpy.testing import assert_array_equal

from drnb.embed.context import EmbedContext
from drnb.embed.pipeline import EmbedPipelineExporter
from drnb.eval.factory import create_evaluators
from drnb.eval.rpc import RandomPairCorrelEval, random_pair_correl_eval, random_pairv
from drnb.eval.rte import RandomTripletEval, random_triplet_eval, random_triplet_evalv
from drnb.triplets import TripletsRequest, find_precomputed_triplets, write_triplets

X = np.array([[0.0], [1.0], [3.0]])
Y = np.array([[0.0], [3.0], [1.0]])
IDX = np.array([[[1, 2]], [[0, 2]], [[1, 0]]])


def distances(x, idx):
    return np.abs(x[:, None, :] - x[idx, 0])


def test_rpc_ranks_all_sampled_distances_together_with_average_ranks_for_ties():
    data = np.array([[0.0], [1.0], [5.0]])
    coords = np.arange(3.0)[:, None]
    # The three edges, each sampled twice, have lengths (1, 4, 5) and (1, 1, 2).
    pearson = 5 / np.sqrt(52)
    assert random_pair_correl_eval(data, coords, triplets=IDX) == pytest.approx(pearson)
    assert random_pair_correl_eval(
        data, coords, triplets=IDX, method="pearson"
    ) == pytest.approx(pearson)

    result = random_pair_correl_eval(
        data, coords, triplets=IDX, method="spearman", return_triplets=True
    )
    assert isinstance(result, tuple)
    rho, idx, original = result
    assert rho == pytest.approx(np.sqrt(3) / 2)
    assert_array_equal(idx, IDX)
    assert_array_equal(original, distances(data, IDX))


def test_rpc_rejects_unknown_correlation_before_running():
    with pytest.raises(ValueError, match="pearson.*spearman"):
        create_evaluators(("rpc", {"method": "kendall"}))


def test_triplet_accuracy_rejects_nonfinite_distances():
    # Farther endpoint first. NaN comparisons otherwise count as agreement.
    with pytest.raises(ValueError, match="finite"):
        random_triplet_eval(X, np.full_like(X, np.nan), triplets=IDX[:, :, ::-1])
    original = distances(X, IDX)
    original[0, 0, 0] = np.inf
    with pytest.raises(ValueError, match="finite"):
        random_triplet_eval(X, X, triplets=IDX, X_dist=original)


@pytest.fixture
def ctx(tmp_path, monkeypatch):
    monkeypatch.setenv("DRNB_HOME", str(tmp_path))
    return EmbedContext("toy", "pca", drnb_home=tmp_path, experiment_name="run")


def test_triplet_reader_keeps_indices_and_distances_in_the_same_format(ctx):
    write_triplets(IDX, "toy", 1, 42, file_type="pkl", dist=distances(X, IDX))
    write_triplets(IDX[:, :, ::-1], "toy", 1, 42, file_type="npy")

    idx, dist = find_precomputed_triplets("toy", "triplets", 1)
    assert_array_equal(idx, IDX)
    assert_array_equal(dist, distances(X, IDX))


def test_csv_triplets_restore_the_sampled_pairs(ctx):
    request = TripletsRequest(n_triplets_per_point=3, seed=17, file_types=["csv"])
    request.create_triplets(X, "toy", "triplets")
    idx, dist = find_precomputed_triplets("toy", "triplets", 3)
    expected = np.random.default_rng(17).choice(3, size=(3, 3, 2))
    assert_array_equal(idx, expected)
    assert_array_equal(dist, distances(X, expected))


@pytest.mark.parametrize(
    ("cached_coords", "cached_idx"), [(X, IDX[:, :, ::-1]), (Y, IDX)]
)
def test_scores_follow_input_pairs_and_current_coordinates(
    ctx, cached_coords, cached_idx
):
    write_triplets(IDX, "toy", 1, 42, dist=distances(X, IDX))
    write_triplets(
        cached_idx,
        ctx.embed_triplets_name,
        1,
        42,
        sub_dir=ctx.experiment_name,
        dist=distances(cached_coords, cached_idx),
    )
    rte = RandomTripletEval(n_triplets_per_point=1)
    rpc = RandomPairCorrelEval(n_triplets_per_point=1)

    # Swapping the last two points reverses every comparison in this sample.
    for coords, accuracy, correlation in [(X, 1, 1), (Y, 0, -1)]:
        assert_array_equal(rte.evaluatev(X, coords, ctx), np.full(3, accuracy))
        assert rte.evaluate(X, coords, ctx).value == accuracy
        original, embedded = rpc.evaluatev(X, coords, ctx)
        assert_array_equal(original, distances(X, IDX).ravel())
        assert_array_equal(embedded, distances(coords, IDX).ravel())
        assert rpc.evaluate(X, coords, ctx).value == pytest.approx(correlation)


@pytest.mark.parametrize("evaluator", [RandomTripletEval, RandomPairCorrelEval])
def test_explicit_seed_skips_other_samples(ctx, evaluator):
    write_triplets(IDX, "toy", 1, 42, dist=distances(X, IDX))
    metric = evaluator(random_state=19, n_triplets_per_point=1)
    assert_array_equal(metric.evaluatev(X, Y, ctx), metric.evaluatev(X, Y))


@pytest.mark.parametrize("evaluator", [RandomTripletEval, RandomPairCorrelEval])
def test_seed_for_an_uncached_draw_does_not_filter_saved_triplets(ctx, evaluator):
    data = np.arange(20.0)[:, None]
    shape = (len(data), 5, 2)
    expected = np.random.default_rng(42).choice(len(data), shape)
    assert_array_equal(evaluator().input_sample(data, ctx).indices, expected)

    # A stored sample can differ from what its seed would draw today.
    saved = np.roll(expected, 1, axis=0)
    write_triplets(saved, "toy", 5, 1337)
    write_triplets(saved[::-1], "toy", 5, 42)
    assert_array_equal(evaluator().input_sample(data, ctx).indices, saved)
    assert_array_equal(
        evaluator(random_state=None).input_sample(data, ctx).indices, saved
    )
    assert_array_equal(
        evaluator(random_state=42).input_sample(data, ctx).indices, saved[::-1]
    )
    assert_array_equal(
        evaluator(random_state=0).input_sample(data, ctx).indices,
        np.random.default_rng(0).choice(len(data), shape),
    )
    uncached = evaluator(use_precomputed_triplets=False)
    assert_array_equal(uncached.input_sample(data, ctx).indices, expected)
    fresh = evaluator(random_state=None, use_precomputed_triplets=False)
    assert not np.array_equal(
        fresh.input_sample(data, ctx).indices, fresh.input_sample(data, ctx).indices
    )


def test_standalone_scores_use_the_same_default_pairs_and_allow_fresh_draws():
    data = np.arange(20.0)[:, None]
    coords = np.roll(data, 3, axis=0)
    expected = np.random.default_rng(42).choice(len(data), (len(data), 5, 2))
    result = random_pair_correl_eval(data, coords, return_triplets=True)
    assert isinstance(result, tuple)
    _, idx, original = result
    assert_array_equal(idx, expected)
    assert_array_equal(original, distances(data, expected))
    assert_array_equal(
        random_pairv(data, coords),
        (original.ravel(), distances(coords, expected).ravel()),
    )
    for score in (random_triplet_eval, random_triplet_evalv):
        result = score(data, coords, return_triplets=True)
        assert isinstance(result, tuple)
        assert_array_equal(result[1], original)
    fresh = random_pair_correl_eval(
        data, coords, random_state=None, return_triplets=True
    )
    assert isinstance(fresh, tuple)
    assert not np.array_equal(fresh[1], idx)


@pytest.mark.parametrize("normalize", [True, False])
def test_triplet_colors_and_bars_use_the_requested_units(ctx, normalize):
    from matplotlib.container import BarContainer
    from matplotlib.figure import Figure

    from drnb.plot.colorby import color_by_rte
    from drnb.plot.rthistogram import RandomTripletHistogram

    # The first comparison reverses at each anchor. The second is always tied.
    idx = np.concatenate((IDX, np.zeros_like(IDX)), axis=1)
    write_triplets(idx, "toy", 2, 42, dist=distances(X, idx))
    expected = 0.5 if normalize else 1
    colors = color_by_rte(n_triplets_per_point=2, normalize=normalize)
    assert_array_equal(colors(X, None, Y, ctx), np.full(len(X), expected))
    ax = Figure().subplots()
    histogram = RandomTripletHistogram(n_triplets_per_point=2, normalize=normalize)
    histogram.plot(Y, data=X, ctx=ctx, ax=ax)
    bars = ax.containers[0]
    assert isinstance(bars, BarContainer)
    assert_array_equal([bar.get_height() for bar in bars], [0, 3, 0])
    middle = bars[1]
    assert middle.get_x() + middle.get_width() / 2 == pytest.approx(expected)


@pytest.mark.parametrize("score", [random_triplet_eval, random_pair_correl_eval])
def test_distances_must_match_the_actual_sample(score):
    wrong_width = np.arange(12).reshape(3, 2, 2)
    with pytest.raises(ValueError, match="shape"):
        score(X, X, triplets=IDX, X_dist=wrong_width, Xnew_dist=wrong_width)
    with pytest.raises(ValueError, match="triplets or a seed"):
        score(X, X, n_triplets_per_point=1, X_dist=distances(X, IDX))


def test_cosine_inputs_use_euclidean_embedding_distances_even_after_translation(ctx):
    from scipy.spatial.distance import cdist

    data = np.array([[1.0, 0.0], [2.0, 1.0], [0.0, 2.0]])
    coords = np.array([[1.0, 0.0], [10.0, 1.0], [0.0, 2.0]])
    rows = np.arange(len(data))[:, None, None]
    original = cdist(data, data, "cosine")[rows, IDX]
    embedded = cdist(coords, coords)[rows, IDX]
    write_triplets(IDX, "toy", 1, 42, metric="cosine", dist=original)
    rte = RandomTripletEval(metric="cosine", n_triplets_per_point=1)
    rpc = RandomPairCorrelEval(metric="cosine", n_triplets_per_point=1)
    expected = (original[:, 0, 0] < original[:, 0, 1]) == (
        embedded[:, 0, 0] < embedded[:, 0, 1]
    )

    for points in (coords, coords + [11.0, -3.0]):
        assert_array_equal(rte.evaluatev(data, points, ctx), expected)
        left, right = rpc.evaluatev(data, points, ctx)
        np.testing.assert_allclose(left, original.ravel())
        np.testing.assert_allclose(right, embedded.ravel())
        assert (
            random_triplet_eval(data, points, triplets=IDX, metric="cosine")
            == expected.mean()
        )

    # Old results measured cosine in both spaces. Keep those columns distinct.
    assert str(rte) == "rte-1-cosine-to-euclidean"
    assert str(rpc) == "rpc-1-cosine-to-euclidean"
    exporter = EmbedPipelineExporter()
    exporter.cache_data([rte, rpc], {"coords": coords}, ctx)
    idx, dist = find_precomputed_triplets(ctx.embed_triplets_name, "run", 1, seed=42)
    assert_array_equal(idx, IDX)
    assert dist is not None
    np.testing.assert_allclose(dist, embedded)


def test_repeated_exports_use_the_original_pairs_and_latest_coordinates(ctx):
    write_triplets(IDX, "toy", 1, 42, dist=distances(X, IDX))
    # A new pickle beside this NumPy cache would still leave the old result visible.
    write_triplets(
        IDX,
        ctx.embed_triplets_name,
        1,
        42,
        sub_dir=ctx.experiment_name,
        dist=distances(X, IDX),
    )
    metrics = [
        RandomTripletEval(n_triplets_per_point=1),
        RandomPairCorrelEval(n_triplets_per_point=1),
    ]
    for coords in (Y, X):
        exporter = EmbedPipelineExporter()
        exporter.cache_data(metrics, {"coords": coords}, ctx)
        assert len(exporter.export_dict["triplets"]) == 1
        idx, dist = find_precomputed_triplets(
            ctx.embed_triplets_name, ctx.experiment_name, 1, seed=42
        )
        assert_array_equal(idx, IDX)
        assert_array_equal(dist, distances(coords, IDX))
