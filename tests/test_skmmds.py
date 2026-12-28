"""Check the first MDS update against the requested input graph."""

from functools import partial
from inspect import unwrap

import matplotlib.pyplot as plt
import numpy as np
import pytest
from sklearn.decomposition import PCA

import drnb.embed.skmmds as mds
from drnb.embed import embedder, get_coords
from drnb.embed.pipeline import create_pipeline
from drnb.embed.skmmds import Rsikmmds, Sikmmds, Skmmds, lcmmds, sikmmds, skmmds
from drnb.neighbors.compute import calculate_neighbors
from drnb.neighbors.nbrinfo import NearestNeighbors
from drnb.sampling import create_sample_plan
from drnb.yinit import landmark_isomap_init


def test_rsikmmds_local_pca_is_independent_of_plotting(monkeypatch):
    x = np.random.default_rng(191).normal(size=(20, 5)).astype(np.float32)
    graph = calculate_neighbors(x, 6, method="sklearn")
    monkeypatch.setattr(plt, "show", lambda: None)

    def fit(local_pca, plot_high):
        try:
            params = dict(
                n_epochs=4,
                init="pca",
                random_state=42,
                local_pca=local_pca,
                plot_high=plot_high,
            )
            return get_coords(Rsikmmds(params=params, precomputed_knn=graph).embed(x))
        finally:
            plt.close("all")

    ambient = fit(False, False)
    local = fit(True, False)
    np.testing.assert_allclose(ambient, fit(False, True))
    np.testing.assert_allclose(local, fit(True, True))
    assert not np.allclose(ambient, local)


@pytest.mark.parametrize("pca", [None, 2, 1], ids=["off", "skipped", "reduced"])
def test_sikmmds_keeps_the_closest_other_point(tmp_path, pca):
    # Two mutual pairs at distances 1 and 3. Projecting this line to one
    # component leaves both distances unchanged.
    data = np.array([[0, 0], [1, 0], [5, 0], [8, 0]], dtype=np.float32)
    (tmp_path / "data").mkdir()
    np.save(tmp_path / "data/toy-data.npy", data)
    init = np.array([[0, 0], [3, 0], [6, 0], [7, 0]], dtype=np.float32)
    method = embedder(
        "sikmmds",
        precomputed_init=init,
        params=dict(
            pca=pca,
            n_neighbors=1,
            n_samples=0,
            init_scale=None,
            opt="steepd",
            learning_rate=0.25,
            n_epochs=1,
        ),
    )
    pipeline = create_pipeline(method, data_config={"drnb_home": tmp_path}, plot=False)
    coords = pipeline.run("toy")["coords"]
    # Both pairs start two units off. Each end moves half a unit before centering.
    np.testing.assert_allclose(coords[:, 0], [-3.5, -1.5, 1.5, 3.5], atol=1e-6)
    np.testing.assert_array_equal(coords[:, 1], 0)


def test_sikmmds_landmark_scale_defaults_and_overrides():
    x = np.random.default_rng(17).normal(size=(24, 3)).astype(np.float32)
    graph = calculate_neighbors(x, 6, method="sklearn")
    peers = graph.peers()
    distances = peers.require_distances()
    expected = landmark_isomap_init(mds.symmetrize_nn(peers.idx, distances))

    def start(init="landmark", **options):
        params = dict(init=init, n_epochs=0, **options)
        return get_coords(Sikmmds(params=params, precomputed_knn=graph).embed(x))

    np.testing.assert_array_equal(start(), expected)
    np.testing.assert_array_equal(start(init_scale=None), expected)
    assert np.abs(start(init_scale=10.0)).max() == pytest.approx(10.0)
    assert np.abs(start(init_scale="knn")).max() == pytest.approx(distances.mean())
    # Even the same coordinates, passed as an array, keep the usual scale.
    assert np.abs(start(init=expected)).max() == pytest.approx(10.0)
    np.testing.assert_array_equal(start(init=expected, init_scale=None), expected)
    np.testing.assert_array_equal(start(init="rand"), start(init="rand", init_scale=10))


def test_sikmmds_landmarks_use_post_pca_distances_before_overrides():
    x = np.random.default_rng(13).normal(size=(20, 6)).astype(np.float32)
    # The supplied graph is disconnected. PCA replaces it with a connected one.
    idx = (np.arange(20)[:, None] + np.arange(1, 5)) % 10
    idx[10:] += 10
    dist = np.linalg.norm(x[:, None] - x[idx], axis=2)
    reduced, j, d = mds.knn_pca(x, idx, dist, n_components=2, random_state=73)
    init = landmark_isomap_init(mds.symmetrize_nn(j, d), n_landmarks=5, random_state=73)
    fit = partial(sikmmds, random_state=73, n_epochs=2, nbr_dist_strategy="mean")
    expected = fit(reduced, j, d, init=init, init_scale=None)
    actual = fit(x, idx, dist, pca=2, init="landmark", n_landmarks=5)
    np.testing.assert_allclose(actual, expected, atol=1e-6)


def test_sikmmds_landmark_rejects_disconnected_graph():
    x = np.arange(10, dtype=np.float32)[:, None]
    idx = (np.arange(10) ^ 1)[:, None]
    with pytest.raises(ValueError, match="connected.*5 components"):
        sikmmds(x, idx, np.ones_like(x), init="landmark", n_epochs=0)


@pytest.mark.parametrize("pca", [None, 2])
def test_sikmmds_knn_rate_uses_directed_distances_after_pca(pca):
    x = np.random.default_rng(13).normal(size=(20, 6)).astype(np.float32)
    graph = calculate_neighbors(x, 5, method="sklearn")
    peers = graph.peers()
    _, _, dist = mds.knn_pca(
        x, peers.idx, peers.require_distances(), pca, random_state=42
    )

    def fit(**options):
        params = dict(
            init="rand", pca=pca, n_epochs=3, nbr_dist_strategy="mean", **options
        )
        return Sikmmds(params=params, precomputed_knn=graph).embed(x)

    np.testing.assert_array_equal(fit(), fit(learning_rate=1.0))
    expected = fit(learning_rate=float(dist.mean()))
    np.testing.assert_array_equal(fit(learning_rate="knn"), expected)
    with pytest.raises(ValueError, match="learning_rate"):
        fit(learning_rate="unknown")


def test_sikmmds_respects_the_requested_width_of_a_supplied_graph():
    data = np.array([[0, 0], [1, 0], [5, 0], [8, 0]], dtype=np.float32)
    graph = calculate_neighbors(data, 4, method="sklearn")
    params = dict(n_samples=0, init="rand", random_state=42, n_epochs=1)

    def fit(neighbors, **options):
        return Sikmmds(precomputed_knn=neighbors, params=params | options).embed(data)

    one = fit(None, n_neighbors=1)
    np.testing.assert_allclose(fit(graph, n_neighbors=1), one)
    np.testing.assert_allclose(fit(graph), fit(None, n_neighbors=3))
    # A peer-only graph can be used as is, but cannot supply extra neighbors.
    first = NearestNeighbors(graph.idx[:, 1:2], dist=graph.require_distances()[:, 1:2])
    np.testing.assert_allclose(fit(first, n_neighbors=1), one)
    with pytest.raises(ValueError, match="2.*non-self"):
        fit(first, n_neighbors=2)


def test_seeded_pca_matches_reducing_once_before_the_first_neighbor_update():
    # A short, wide matrix exercises randomized PCA. With no sampled pairs
    # these two methods have the same neighbor update.
    data = np.random.default_rng(101).normal(size=(48, 512)).astype(np.float32)
    reduced = PCA(n_components=5, random_state=73).fit(data).transform(data)
    params = dict(
        n_neighbors=4,
        n_samples=0,
        init="rand",
        init_scale="knn",
        random_state=73,
        opt="steepd",
        n_epochs=1,
    )
    expected = get_coords(Skmmds(params=params).embed(reduced))
    for method in (Skmmds, Sikmmds):
        actual = get_coords(method(params={**params, "pca": 5}).embed(data))
        np.testing.assert_allclose(actual, expected, atol=1e-5)


def test_sikmmds_sampling_on_column_major_data(tmp_path):
    # Strided rows from column-major storage must work for sampled distances.
    data = np.random.default_rng(42).normal(size=(16, 3)).astype(np.float32)
    method = embedder(
        "sikmmds",
        params=dict(
            n_neighbors=3, n_samples=2, n_epochs=2, init="rand", random_state=42
        ),
    )
    pipeline = create_pipeline(method, data_config={"drnb_home": tmp_path}, plot=False)
    (tmp_path / "data").mkdir()
    np.save(tmp_path / "data/rows-data.npy", data)
    np.save(
        tmp_path / "data/columns-data.npy", np.asfortranarray(data, dtype=np.float64)
    )
    expected = pipeline.run("rows")["coords"]
    actual = pipeline.run("columns")["coords"]
    np.testing.assert_allclose(actual, expected, atol=1e-5)


def test_sikmmds_pulls_distinct_observations_at_distance_zero_together():
    x = np.array([[0, 0], [0, 0], [10, 0], [11, 0]], dtype=np.float32)
    init = np.array([[0, 0], [2, 0], [5, 0], [6, 0]], dtype=np.float32)
    coords = sikmmds(
        x,
        np.array([[1], [0], [3], [2]]),
        np.array([[0], [0], [1], [1]]),
        init=init,
        init_scale=None,
        opt="steepd",
        learning_rate=0.25,
        n_epochs=1,
        n_samples=0,
    )
    # The first two points each move half a unit. The other pair already fits.
    expected = np.array([0.5, 1.5, 5, 6])
    np.testing.assert_allclose(coords[:, 0], expected - expected.mean(), atol=1e-6)


@pytest.mark.parametrize("method", [skmmds, sikmmds, lcmmds])
def test_local_mean_counts_zero_distances_and_skips_isolated_rows(method):
    x = np.array([[0, 0], [0, 0], [4, 0], [9, 0], [14, 0]], dtype=np.float32)
    idx = np.array([[1, 2], [0, 3], [0, 3], [0, 4], [0, 1]])
    dist = np.linalg.norm(x[:, None] - x[idx], axis=2)
    init = np.array([[0, 0], [1, 0], [4, 0], [7, 0], [9, 0]], dtype=np.float32)
    with np.errstate(invalid="raise", divide="raise"):
        coords = method(
            x,
            idx,
            dist,
            symmetrize="and",
            nbr_dist_strategy="localmean",
            init=init,
            init_scale=None,
            opt="steepd",
            learning_rate=0.25,
            n_epochs=1,
            n_samples=0,
        )
    # Only 0–1 and 0–2 are mutual. Their targets from row 0 are both 2.
    # Rows 1 and 2 keep targets 0 and 4. Rows 3 and 4 have no edges.
    forces = np.array([-1, 2, -1])
    if method is lcmmds:
        forces = np.tanh(forces)
    a, b, c = forces
    expected = init[:, 0] + 0.25 * np.array([a + b, c, 0, 0, 0])
    np.testing.assert_allclose(coords[:, 0], expected - expected.mean(), atol=1e-6)


@pytest.mark.parametrize("method", [skmmds, sikmmds, lcmmds])
@pytest.mark.parametrize("samples", [0, 1])
def test_mds_fixed_negatives_reach_every_row(method, samples):
    # Two positive edges per point. One sample per edge covers the entire
    # fixed graph. Only the first pair is closer than its target distance.
    x = np.array([[0, 0], [2, 0], [8, 0]], dtype=np.float32)
    init = np.array([[0, 0], [1, 0], [9, 0]], dtype=np.float32)
    coords = method(
        x,
        np.array([[1, 2], [0, 2], [1, 0]]),
        np.array([[2, 8], [2, 6], [6, 8]]),
        init=init,
        init_scale=None,
        opt="steepd",
        learning_rate=0.25,
        n_epochs=1,
        n_samples=samples,
        n_random_neighbors=2,
    )
    # Signed displacements of the left endpoints of pairs 01, 02 and 12.
    a, b, c = -1, 1, 2
    if method is lcmmds:
        a, b, c = np.tanh([a, b, c])
    positive = np.array([a + b, c - a, -b - c])
    fixed = np.array([-1, 1, 0]) if method is sikmmds else positive
    expected = init[:, 0] + 0.25 * (positive + samples * fixed)
    np.testing.assert_allclose(coords[:, 0], expected - expected.mean(), atol=1e-6)


@pytest.mark.parametrize("normalize", [False, True])
@pytest.mark.parametrize("strength, weight", [(None, 1), (0, 0), (1.5, 0.5), (5, 1)])
def test_sikmmds_fixed_and_dynamic_share_the_row_budget(strength, weight, normalize):
    x = np.array([[0, 0], [2, 0], [8, 0], [10, 0]], dtype=np.float32)
    init = x / 2
    # The fixed graph for seed 42 is a star centered on row 1. Even a
    # large multiplier leaves at most three attempts per row in total.
    coords = sikmmds(
        x,
        np.array([[1], [0], [3], [2]]),
        np.full((4, 1), 2.0),
        init=init,
        init_scale=None,
        opt="steepd",
        learning_rate=0.25,
        n_epochs=1,
        n_samples=5,
        repulsion_strength=strength,
        normalize_grad=normalize,
        n_random_neighbors=1,
        random_state=42,
    )
    # Remaining draws are [0, 0], [], [3, 3], [3, 0]. Repetitions and
    # self draws count against the budget even when no force is applied.
    positive = np.array([-1, 1, -1, 1])
    fixed = np.array([-1, -6, 3, 4])
    dynamic = np.array([0, 0, -2, 5])
    # Each row has one positive edge. Repeated active draws count separately.
    active = np.array([1, 3, 3, 2])
    denom = 1 + weight * active if normalize else 1
    expected = init[:, 0] + 0.25 * (positive + weight * (fixed + dynamic)) / denom
    np.testing.assert_allclose(coords[:, 0], expected - expected.mean(), atol=1e-6)


def test_sikmmds_repulsion_schedule_weights_only_negative_pairs():
    x = np.array([[0, 0], [4, 0]], dtype=np.float32)
    coords = sikmmds(
        x,
        np.array([[1], [0]]),
        np.full((2, 1), 4.0),
        init=x / 2,
        init_scale=None,
        opt="steepd",
        learning_rate=0.25,
        n_epochs=2,
        n_samples=np.array([0, 1]),
        repulsion_strength=np.array([0, 0.5]),
        n_random_neighbors=1,
    )
    # The first neighbor update increases the distance from 2 to 3.
    # Each end then moves (1 + 0.5) * 0.125 with the fixed pair included.
    np.testing.assert_allclose(coords[:, 0], [-1.6875, 1.6875])


@pytest.mark.parametrize("normalize", [False, True])
def test_sikmmds_caps_repulsion_per_row_before_weighting(normalize):
    x = np.array([[0, 0], [3, 0], [1, 0], [5, 0]], dtype=np.float32)
    y = np.array([[0, 0], [1, 0], [4, 0], [5, 0]], dtype=np.float32)
    ptr = np.array([0, 2, 3, 3, 3])
    fixed = (ptr, np.array([1, 2, 0]), np.array([3.0, 1.0, 3.0]))
    grads = np.zeros_like(y)
    mds._sample_negatives(
        x,
        y,
        ptr,
        fixed,
        1,
        mds.setup_rngn(4),
        1e-10,
        grads,
        isometric=True,
        repulsion_strength=2.0,
        normalize_grad=normalize,
    )
    # Pair 0-1 contributes +/-2. Row 0 has two attempts (one inactive)
    # and hits the cap, giving weight 3/2. Row 1 gets the full weight 2.
    expected = [3 / 3.5, -4 / 3, 0, 0] if normalize else [3, -4, 0, 0]
    np.testing.assert_allclose(grads[:, 0], expected)


def test_sikmmds_normalizes_neighbors_before_nesterov_with_no_samples():
    x = np.array([[-2, 0], [0, 0], [2, 0]], dtype=np.float32)
    coords = sikmmds(
        x,
        np.array([[1, 2], [0, 2], [1, 0]]),
        np.array([[2, 4], [2, 2], [2, 4]]),
        init=x / 2,
        init_scale=None,
        n_samples=0,
        n_epochs=1,
        normalize_grad=True,
        opt="mom",
        optargs=dict(nesterov=True, beta=0.5),
        learning_rate=0.25,
    )
    # Each endpoint moves by the mean residual (1 + 2) / 2 times 0.25 * 1.5.
    np.testing.assert_allclose(coords[:, 0], [-1.5625, 0, 1.5625], atol=1e-6)


def test_sikmmds_matching_schedules_preserve_seeded_fit():
    x = np.random.default_rng(42).normal(size=(32, 5)).astype(np.float32)
    graph = calculate_neighbors(x, 4, method="sklearn")

    def fit(**kwargs):
        params = dict(n_epochs=5, init="rand", init_scale=0.1, **kwargs)
        return Sikmmds(precomputed_knn=graph, params=params).embed(x)

    ramp = create_sample_plan(5, 5, "inc")
    expected = fit(sample_strategy="inc")
    np.testing.assert_array_equal(fit(n_samples=ramp), expected)
    np.testing.assert_array_equal(
        fit(n_samples=ramp, repulsion_strength=ramp), expected
    )


@pytest.mark.parametrize(
    "samples, strength, strategy, message",
    [
        (np.array([1]), None, None, "n_samples"),
        (np.array([1, -1]), None, None, "n_samples"),
        (np.array([1, 1.5]), None, None, "n_samples"),
        (np.array([1, 2]), None, "inc", "sample_strategy"),
        (1, np.array([1]), None, "repulsion_strength"),
        (1, np.array([1, np.nan]), None, "repulsion_strength"),
        (1, -1, None, "repulsion_strength"),
        (np.array([0, 1]), 1, None, "repulsion_strength"),
    ],
)
def test_sikmmds_rejects_invalid_schedules(samples, strength, strategy, message):
    x = np.array([[0, 0], [4, 0]], dtype=np.float32)
    with pytest.raises(ValueError, match=message):
        sikmmds(
            x,
            np.array([[1], [0]]),
            np.full((2, 1), 4.0),
            n_epochs=2,
            n_samples=samples,
            sample_strategy=strategy,
            repulsion_strength=strength,
        )


def test_isometric_bound_skips_only_inactive_dynamic_distances(monkeypatch):
    x = np.zeros((4, 50), dtype=np.float32)
    x[:, 0] = [0, 1, 2, 3]
    y = np.array([[0, 0], [20, 0], [40, 0], [1, 0]], dtype=np.float32)
    radii = mds._centroid_radii(x, x.mean(axis=0, dtype=np.float64))
    # Row 0 has a fixed target of 30, then draws 2 (inactive) and 3 (active).
    fixed = (np.array([0, 1, 1, 1, 1]), np.array([1]), np.array([30.0]))
    draws = iter([2, 3])
    reads = []
    euclidean = mds.euclidean

    def record_distance(a, b):
        if len(a) == x.shape[1]:
            reads.append(b[0])
        return euclidean(a, b)

    # Observe ambient reads directly, since skipping none gives the same gradient.
    monkeypatch.setattr(mds, "euclidean", record_distance)
    monkeypatch.setattr(mds, "tau_rand_int", lambda _: next(draws))
    grads = np.zeros_like(y)
    unwrap(mds._sample_negatives)(
        x,
        y,
        fixed[0],
        fixed,
        3,
        mds.setup_rngn(4),
        1e-10,
        grads,
        isometric=True,
        radii=radii,
    )
    assert reads == [3]
    np.testing.assert_allclose(grads[0], [12, 0])


def test_sikmmds_screening_preserves_seeded_fit(monkeypatch):
    rng = np.random.default_rng(74)
    x = rng.standard_normal((48, 50)).astype(np.float32)
    j = np.roll(np.arange(len(x)), 1)[:, None]
    d = np.linalg.norm(x[:, None] - x[j], axis=2)
    init = rng.uniform(-20, 20, (len(x), 2)).astype(np.float32)

    def fit():
        return sikmmds(
            x,
            j,
            d,
            init=init.copy(),
            init_scale=None,
            n_epochs=5,
            n_random_neighbors=1,
            n_samples=5,
            random_state=17,
        )

    sample = mds._sample_negatives

    def without_bound(*args, **kwargs):
        assert kwargs["radii"] is not None
        kwargs["radii"] = None
        return sample(*args, **kwargs)

    screened = fit()
    monkeypatch.setattr(mds, "_sample_negatives", without_bound)
    np.testing.assert_array_equal(screened, fit())


@pytest.mark.parametrize("strategy", ["inc", "dec"])
def test_sample_schedule_respects_zero_and_single_epoch(strategy):
    np.testing.assert_array_equal(create_sample_plan(0, 4, strategy), [0] * 4)
    np.testing.assert_array_equal(create_sample_plan(3, 1, strategy), [3])


def test_lcmmds_large_sampled_distances_have_bounded_force():
    x = np.array([[0, 0], [1, 0], [1000, 0], [1001, 0]], dtype=np.float32)
    init = np.array([[0, 0], [1, 0], [2, 0], [3, 0]], dtype=np.float32)
    coords = lcmmds(
        x,
        np.array([[1], [0], [3], [2]]),
        np.ones((4, 1)),
        init=init,
        init_scale=None,
        opt="steepd",
        learning_rate=1.0,
        n_epochs=1,
        n_samples=3,
        random_state=42,
    )
    # Near pairs are already correct. The only long draws are 1 -> 3
    # twice and 3 -> 0 once, each contributing a unit step.
    np.testing.assert_allclose(coords[:, 0], [-1.25, -2.25, 0.75, 2.75], atol=1e-6)
