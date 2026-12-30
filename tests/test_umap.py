"""Check the input geometry and initial coordinates delivered to UMAP."""

import numpy as np
import pytest
from scipy.sparse import coo_matrix, csr_matrix
from scipy.spatial.distance import cdist

from drnb.embed.context import EmbedContext, read_neighbors_with_ctx
from drnb.embed.umap import Umap
from drnb.embed.umap.umap import umap_knn
from drnb.synthetic import ortho_curve, simplex


@pytest.mark.filterwarnings("error:compatibility_layout was not set:FutureWarning")
@pytest.mark.parametrize(
    ("options", "classic"),
    [
        ({}, True),
        ({"compatibility_layout": False}, False),
        ({"optimizer": "adam"}, False),
    ],
)
def test_umap_layout_matches_explicit_upstream_fit(options, classic):
    from umap import UMAP

    from drnb.embed.pipeline import embed

    x = np.random.default_rng(61).normal(size=(96, 6)).astype(np.float32)
    params = dict(n_neighbors=8, n_epochs=30, random_state=42, n_jobs=1)
    expected = UMAP(compatibility_layout=classic, **params).fit_transform(x)
    actual = embed(x, "umap", params | options)
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("densmap", [False, True])
def test_density_output_survives_scoring_and_reopen(tmp_path, monkeypatch, densmap):
    from drnb.eval.globalscore import global_score
    from drnb.experiment import Experiment, read_experiment

    monkeypatch.setenv("DRNB_HOME", str(tmp_path))
    x = np.random.default_rng(31).normal(size=(40, 5)).astype(np.float32)
    (tmp_path / "data").mkdir()
    np.save(tmp_path / "data/toy-data.npy", x)
    exp = Experiment(name="density", datasets=["toy"], evaluations=["gs"])
    exp.add_method(
        "umap",
        params=dict(
            output_dens=True,
            densmap=densmap,
            n_neighbors=5,
            n_epochs=10,
            random_state=42,
        ),
    )
    exp.run()

    saved = read_experiment("density").result("umap", "toy")
    assert saved["coords"].shape == (len(x), 2)
    assert saved["evaluations"][0].value == pytest.approx(
        global_score(x, saved["coords"])
    )
    for key in ("dens_ro", "dens_re"):
        assert saved[key].shape == (len(x),)
        np.testing.assert_array_equal(saved[key], exp.result("umap", "toy")[key])


@pytest.mark.parametrize(("seed", "jobs"), [(None, 2), (0, 1)])
def test_umap_preserves_parallelism_for_unseeded_fits(monkeypatch, seed, jobs):
    from umap import UMAP

    def check_jobs(model, x):
        assert model.n_jobs == jobs
        return x

    monkeypatch.setattr(UMAP, "fit_transform", check_jobs)
    Umap(params={"random_state": seed, "n_jobs": 2}).embed(np.ones((8, 2)))


@pytest.mark.parametrize("generate", [ortho_curve, simplex])
def test_square_synthetic_features_keep_euclidean_geometry(generate):
    x, _ = generate(50)
    model = Umap()
    assert model.update_params(x, {}).get("metric", "euclidean") == "euclidean"
    explicit = model.update_params(x, {"metric": "precomputed"})
    assert explicit["metric"] == "precomputed"


def test_distance_detection_tolerates_roundoff_and_checks_the_last_rows():
    points = np.arange(300, dtype=np.float32)
    distances = np.abs(points[:, None] - points)
    distances[-1, -2] += np.finfo(np.float32).eps
    model = Umap()
    assert model.update_params(distances, {})["metric"] == "precomputed"
    distances[-1, -2] = distances[-2, -1] = -1
    assert model.update_params(distances, {}).get("metric", "euclidean") == "euclidean"


def test_square_features_and_distances_use_distinct_graphs(tmp_path):
    rng = np.random.default_rng(117)
    points = rng.normal(size=(24, 3))
    square = cdist(points, points).astype(np.float32)
    # A zero column keeps all Euclidean distances and removes the square shape.
    features = np.pad(square, ((0, 0), (0, 1)))
    ctx = EmbedContext("toy", "umap", drnb_home=tmp_path)

    def graph(x, context=None, **kwargs):
        params = dict(transform_mode="graph", n_neighbors=5, n_jobs=1, **kwargs)
        result = Umap(params=params).embed(x, ctx=context)
        return csr_matrix(result).toarray()

    reference = graph(features, metric="euclidean")
    np.testing.assert_allclose(graph(square, metric="euclidean"), reference)

    def precomputed_graph(context=None, **kwargs):
        with pytest.warns(UserWarning, match="precomputed metric"):
            return graph(square, context, **kwargs)

    direct = precomputed_graph(metric="precomputed")
    assert not np.allclose(reference, direct)
    np.testing.assert_allclose(precomputed_graph(ctx), direct)
    np.testing.assert_allclose(precomputed_graph(ctx, metric="precomputed"), direct)


@pytest.mark.parametrize("source", ["metric_kwds", "precomputed_knn"])
def test_explicit_geometry_takes_priority_over_name_only_cache(tmp_path, source):
    from drnb.io.pipeline import create_data_pipeline

    x = np.random.default_rng(7441).normal(size=(40, 7)).astype(np.float32)
    create_data_pipeline(
        "npy", neighbors=dict(metric="minkowski", n_neighbors=6), drnb_home=tmp_path
    ).run("toy", x)
    # UMAP counts self and uses the union of directed edges by default.
    distances = cdist(x, x, "cityblock")
    idx = distances.argsort(axis=1)[:, :6]
    expected = np.zeros((len(x), len(x)), dtype=bool)
    expected[np.arange(len(x))[:, None], idx[:, 1:]] = True
    ctx = EmbedContext("toy", "umap", drnb_home=tmp_path)
    params: dict[str, object] = dict(
        metric="minkowski", n_neighbors=6, n_jobs=1, transform_mode="graph"
    )
    if source == "metric_kwds":
        params["metric_kwds"] = {"p": 1}
    else:
        params["precomputed_knn"] = umap_knn(
            idx, np.take_along_axis(distances, idx, axis=1)
        )
    graph = Umap(params=params).embed(x, ctx)
    np.testing.assert_array_equal(
        csr_matrix(graph).toarray() > 0, expected | expected.T
    )


def test_umap_can_reuse_a_supplied_graph_after_filtering_distant_edges():
    x = np.arange(16, dtype=np.float32)[:, None]
    distances = cdist(x, x)
    idx = distances.argsort(axis=1)[:, :6]
    dist = np.take_along_axis(distances, idx, axis=1)
    knn = umap_knn(idx.copy(), dist.copy())
    params = dict(precomputed_knn=knn, n_neighbors=6, n_jobs=1, transform_mode="graph")

    Umap(params=params | {"disconnection_distance": 1.5}).embed(x)
    np.testing.assert_array_equal(knn[0], idx)
    np.testing.assert_array_equal(knn[1], dist)


def test_umap_uses_requested_neighbor_options_for_every_dataset(tmp_path):
    model = Umap(
        use_precomputed_knn={"method": "sklearn", "cache": True},
        params={"n_neighbors": 5, "transform_mode": "graph", "n_jobs": 1},
    )
    rng = np.random.default_rng(7)
    for name in ("first", "second"):
        ctx = EmbedContext(name, "umap", drnb_home=tmp_path)
        x = rng.normal(size=(20, 4))
        model.embed(x, ctx)
        graph = read_neighbors_with_ctx("euclidean", 5, ctx, method="sklearn")
        assert graph is not None
        np.testing.assert_array_equal(graph.idx, cdist(x, x).argsort(axis=1)[:, :5])


def test_custom_umap_accepts_the_warm_spectral_initializer():
    from drnb.embed.umap.custom import Umap as CustomUmap

    x = np.random.default_rng(75).normal(size=(36, 5))
    coords = CustomUmap(
        params=dict(
            init="tswspectral", n_neighbors=8, n_epochs=10, random_state=42, n_jobs=1
        )
    ).embed(x)
    assert isinstance(coords, np.ndarray)
    assert coords.shape == (len(x), 2)
    assert np.isfinite(coords).all()


def test_custom_umap_jitters_fully_paired_starts():
    from drnb.embed.umap.custom import initialize_coords

    initial = np.repeat([[1.0, 2.0], [3.0, 4.0], [5.0, 7.0]], 2, axis=0)
    x = np.eye(len(initial))
    coords = initialize_coords(
        x, coo_matrix(x), 2, initial, np.random.RandomState(42), "euclidean", {}
    )
    assert len(np.unique(coords, axis=0)) == len(initial)


@pytest.mark.parametrize(
    ("initial", "reason"),
    [
        (np.arange(6).reshape(3, 2), "shape"),
        (np.column_stack([np.arange(4), np.ones(4)]), "range"),
        (np.zeros((4, 2)), "range"),
    ],
)
def test_custom_umap_rejects_invalid_starts_before_optimization(initial, reason):
    from drnb.embed.umap.custom import initialize_coords

    # Check the boundary before a compiled layout can index a short array.
    x = np.eye(4)
    with pytest.raises(ValueError, match=reason):
        initialize_coords(
            x, coo_matrix(x), 2, initial, np.random.RandomState(42), "euclidean", {}
        )
