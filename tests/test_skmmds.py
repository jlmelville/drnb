"""Check the first MDS update against the requested input graph."""

import matplotlib.pyplot as plt
import numpy as np
import pytest
from sklearn.decomposition import PCA

from drnb.embed import embedder, get_coords
from drnb.embed.pipeline import create_pipeline
from drnb.embed.skmmds import Rsikmmds, Sikmmds, Skmmds, lcmmds, sikmmds, skmmds
from drnb.neighbors.compute import calculate_neighbors
from drnb.neighbors.nbrinfo import NearestNeighbors
from drnb.sampling import create_sample_plan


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


def test_sikmmds_fixed_and_dynamic_share_the_row_budget():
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
        n_random_neighbors=1,
        random_state=42,
    )
    # Remaining draws are [0, 0], [], [3, 3], [3, 0]. Repetitions and
    # self draws count against the budget even when no force is applied.
    positive = np.array([-1, 1, -1, 1])
    fixed = np.array([-1, -6, 3, 4])
    dynamic = np.array([0, 0, -2, 5])
    expected = init[:, 0] + 0.25 * (positive + fixed + dynamic)
    np.testing.assert_allclose(coords[:, 0], expected - expected.mean(), atol=1e-6)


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
