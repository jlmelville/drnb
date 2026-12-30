"""Check neighbor identities and distances across fresh searches and cache reads."""

from unittest.mock import patch

import numpy as np
import pytest

from drnb.embed.context import EmbedContext
from drnb.embed.pipeline import EmbedPipelineExporter
from drnb.eval.base import EmbeddingEval, evaluate_embedding
from drnb.eval.nbrpres import NbrPreservationEval
from drnb.eval.rpc import RandomPairCorrelEval
from drnb.eval.rte import RandomTripletEval
from drnb.eval.soccur import SOccurrenceEval
from drnb.eval.unbrpres import UndirectedNbrPreservationEval
from drnb.io import dataset
from drnb.io.pipeline import DatasetPipeline, create_data_pipeline
from drnb.neighbors import compute, nbrinfo
from drnb.neighbors.hubness import get_nbrs
from drnb.neighbors.pcaoverlap import create_overlap_curve
from drnb.nnplugins import registry

X = np.array([[0.0], [0.0], [2.0], [5.0]])


def test_cached_evaluations_check_input_order_once_per_run(tmp_path, monkeypatch):
    monkeypatch.setattr(
        compute, "_preferred_exact_methods", lambda: {"euclidean": ["sklearn"]}
    )
    rows = np.arange(8, dtype=np.float32)[:, None] ** 2
    create_data_pipeline(
        "npy",
        neighbors={"n_neighbors": 2, "method": "sklearn"},
        triplets={"seed": 42},
        drnb_home=tmp_path,
    ).run("toy", rows)
    ctx = EmbedContext("toy", "identity", drnb_home=tmp_path)
    metrics: list[EmbeddingEval] = [
        NbrPreservationEval(n_neighbors=1),
        RandomTripletEval(random_state=42),
        RandomPairCorrelEval(random_state=42),
    ]
    with patch.object(
        dataset, "matches_dataset", wraps=dataset.matches_dataset
    ) as check:
        scores = evaluate_embedding(metrics, rows, rows, ctx)
        assert [score.value for score in scores] == pytest.approx([1, 1, 1])
        check.assert_called_once()

    reordered = rows[[4, 0, 6, 2, 3, 7, 1, 5]]
    for metric in metrics:
        with pytest.raises(ValueError, match="supplied rows.*toy"):
            metric.evaluate(reordered, reordered, ctx)


@pytest.mark.parametrize("fmt", ["npy", "csv", "legacy"])
def test_reordered_rows_neither_read_nor_replace_a_named_graph(tmp_path, fmt):
    x = np.array([[0.0], [2.0], [5.0], [12.0]])
    if fmt == "legacy":
        (tmp_path / "data").mkdir()
        np.save(tmp_path / "data/toy-data.npy", x)
    else:
        create_data_pipeline(fmt, convert=False, drnb_home=tmp_path).run("toy", x)

    def graph(data=None):
        return compute.get_neighbors(
            "toy", 2, data=data, method="sklearn", drnb_home=tmp_path
        ).idx[:, 1]

    np.testing.assert_array_equal(graph(x[::-1]), [1, 2, 3, 2])
    with pytest.raises(ValueError, match="please provide data"):
        graph()
    np.testing.assert_array_equal(graph(x), [1, 0, 1, 2])
    np.testing.assert_array_equal(graph(x[::-1]), [1, 2, 3, 2])
    np.testing.assert_array_equal(graph(), [1, 0, 1, 2])


def test_default_search_reopens_its_exact_graph_without_features(tmp_path, monkeypatch):
    monkeypatch.setenv("DRNB_HOME", str(tmp_path))
    # An automatic search can use an exhaustive backend such as Faiss.
    monkeypatch.setattr(
        compute, "_preferred_fast_methods", lambda: {"euclidean": ["sklearn"]}
    )
    fresh = compute.get_neighbors("toy", 3, data=X)
    assert fresh.info and fresh.info.exact
    cached = compute.get_neighbors("toy", 2)
    assert cached.info and cached.info.method == fresh.info.method
    np.testing.assert_array_equal(cached.idx, fresh.idx[:, :2])
    np.testing.assert_array_equal(cached.dist, fresh.require_distances()[:, :2])
    with pytest.raises(ValueError, match="please provide data"):
        compute.get_neighbors("toy", 2, method="faiss")


def test_default_search_can_reuse_approximate_graph_but_exact_cannot(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("DRNB_HOME", str(tmp_path))
    path = tmp_path / "nn" / "toy.2.euclidean.approximate.hnsw.idx.npy"
    path.parent.mkdir()
    np.save(path, [[0, 1], [1, 0], [2, 1], [3, 2]])
    np.save(nbrinfo.idx_to_dist(path), [[0, 0], [0, 0], [0, 2], [0, 3]])
    graph = compute.get_neighbors("toy", 2)
    assert graph.info and graph.info.method == "hnsw"
    with pytest.raises(ValueError, match="please provide data"):
        compute.get_exact_neighbors("toy", 2)


def test_versioned_pynndescent_cache_is_opt_in(tmp_path, monkeypatch):
    monkeypatch.setenv("DRNB_HOME", str(tmp_path))
    name = "toy.v1"
    legacy = "pynndescent0.7.0"

    def save(method, idx):
        info = nbrinfo.NbrInfo(name, 3, "euclidean", False, method, True, None, None)
        graph = nbrinfo.NearestNeighbors(idx, info, np.abs(X - X[idx, 0]))
        nbrinfo.write_neighbors(tmp_path / "nn", graph)

    old = np.array([[0, 1, 2], [1, 0, 2], [2, 0, 1], [3, 2, 0]])
    save(legacy, old)
    for method in ("approximate", "pynndescent"):
        with pytest.raises(ValueError, match="please provide data"):
            compute.get_neighbors(name, 2, method=method, return_distance=False)

    new = np.array([[0, 1, 3], [1, 0, 3], [2, 1, 3], [3, 2, 1]])
    save("pynndescent", new)
    for method, idx in ((legacy, old), ("pynndescent", new), ("approximate", new)):
        graph = compute.get_neighbors(name, 3, method=method)
        assert graph.info and graph.info.idx_path and not graph.info.exact
        assert graph.info.method == (legacy if method == legacy else "pynndescent")
        np.testing.assert_array_equal(graph.idx, idx)
        np.testing.assert_array_equal(graph.dist, np.abs(X - X[idx, 0]))
        path = graph.info.idx_path
        assert path.name == f"{name}{graph.info.idx_suffix}.npy"
        assert nbrinfo.replace_n_neighbors_in_path(path, 2).name.startswith("toy.v1.2.")


def test_default_search_checks_coordinates_before_reusing_an_embedding(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("DRNB_HOME", str(tmp_path))
    request = compute.NeighborsRequest(
        method="sklearn", n_neighbors=[2], file_types=["npy"]
    )
    request.create_neighbors(X, "layout", embedding=True)
    saved = compute.get_neighbors("layout", 2, data=X)
    assert saved.info and saved.info.idx_path

    # The automatic search on a replacement layout can fall back to an
    # approximate backend. It must leave the earlier exact graph usable.
    fresh = compute.calculate_neighbors(X[::-1], 2, method="sklearn", name="layout")
    assert fresh.info
    fresh.info.method = "hnsw"
    fresh.info.exact = False
    monkeypatch.setattr(compute, "calculate_neighbors", lambda **kwargs: fresh)
    assert compute.get_neighbors("layout", 2, data=X[::-1]) is fresh
    reopened = compute.get_exact_neighbors("layout", 2, data=X)
    assert reopened.info and reopened.info.idx_path == saved.info.idx_path
    np.testing.assert_array_equal(reopened.idx, saved.idx)


def test_exact_preference_applies_only_to_usable_files(tmp_path):
    for suffix in ("2.euclidean.exact.sklearn", "4.euclidean.approximate.hnsw"):
        (tmp_path / f"toy.{suffix}.idx.npy").touch()
        (tmp_path / f"toy.{suffix}.dist.npy").touch()

    def lookup(**kwargs):
        return nbrinfo.find_candidate_neighbors_info(
            tmp_path, "toy", metric="euclidean", **kwargs
        )

    assert lookup(n_neighbors=2).method == "sklearn"
    assert lookup(n_neighbors=3).method == "hnsw"
    assert lookup(n_neighbors=3, exact=True) is None
    assert lookup(method="hnsw").method == "hnsw"
    assert lookup(method="annoy") is None
    (tmp_path / "toy.2.euclidean.exact.sklearn.dist.npy").unlink()
    assert lookup(n_neighbors=2).method == "hnsw"
    assert lookup(n_neighbors=2, require_distance=False).method == "sklearn"


def test_request_does_not_publish_an_impossible_width(tmp_path, monkeypatch):
    monkeypatch.setenv("DRNB_HOME", str(tmp_path))
    request = compute.NeighborsRequest(
        method="sklearn", n_neighbors=[2, 5], file_types=["npy"]
    )
    paths = request.create_neighbors(X, "toy")
    assert {p.name for p in paths} == {
        "toy.2.euclidean.exact.sklearn.idx.npy",
        "toy.2.euclidean.exact.sklearn.dist.npy",
    }
    assert len(list((tmp_path / "nn").iterdir())) == 2

    request.file_types = ["csv", "unknown"]
    with pytest.raises(ValueError, match="unknown"):
        request.create_neighbors(X, "toy")
    assert not list((tmp_path / "nn").glob("*.csv"))


def test_equal_width_prefers_a_complete_numpy_pair(tmp_path):
    request = compute.NeighborsRequest(
        method="sklearn", n_neighbors=[3], file_types=["pkl", "npy"]
    )
    request.create_neighbors(X, "toy", drnb_home=tmp_path)

    def read():
        graph = compute.get_exact_neighbors("toy", 3, drnb_home=tmp_path)
        assert graph.info and graph.info.idx_path and graph.info.dist_path
        return graph.info.idx_path, graph.info.dist_path

    idx, dist = read()
    assert idx.suffix == dist.suffix == ".npy"
    dist.unlink()
    assert read() == (idx.with_suffix(".pkl"), dist.with_suffix(".pkl"))


@pytest.mark.parametrize("fmt", ["csv", "npz"])
def test_cached_graph_keeps_integer_ids_and_paired_distances(tmp_path, fmt):
    request = compute.NeighborsRequest(
        method="sklearn", n_neighbors=[1, 3], file_types=[fmt]
    )
    request.create_neighbors(X, "toy", drnb_home=tmp_path)
    for width in (1, 3):
        graph = compute.get_exact_neighbors("toy", width, drnb_home=tmp_path)
        assert graph.idx.shape == (len(X), width)
        assert np.issubdtype(graph.idx.dtype, np.integer)
        np.testing.assert_array_equal(graph.idx[:, 0], np.arange(len(X)))
        np.testing.assert_allclose(
            graph.require_distances(), np.abs(X - X[graph.idx, 0])
        )


def test_csv_neighbor_ids_accept_legacy_exponents_without_truncation(tmp_path):
    path = tmp_path / "toy.2.euclidean.exact.sklearn.idx.csv"

    def read(value):
        np.savetxt(path, [[0, value], [1, 0]], delimiter=",")
        return nbrinfo.read_neighbors(
            tmp_path, "toy", n_neighbors=2, metric="euclidean", require_distance=False
        )

    graph = read(1)
    assert graph is not None
    np.testing.assert_array_equal(graph.idx, [[0, 1], [1, 0]])
    for bad in (0.5, -1, 2):
        with pytest.raises(ValueError, match="indices"):
            read(bad)


def test_active_embedding_graph_prefers_numpy_regardless_of_export_order(tmp_path):
    request = compute.NeighborsRequest(
        method="sklearn", n_neighbors=[3], file_types=["csv", "npy"]
    )
    request.create_neighbors(X, "toy", drnb_home=tmp_path, embedding=True)
    info = nbrinfo.find_candidate_neighbors_info(
        tmp_path / "nn", "toy", metric="euclidean", embedding_coords=X, prefer_npy=True
    )
    assert info and info.idx_path and info.idx_path.suffix == ".npy"


def test_short_legacy_file_is_a_cache_miss(tmp_path):
    np.save(tmp_path / "toy.5.euclidean.exact.sklearn.idx.npy", np.zeros((4, 4)))
    assert (
        nbrinfo.read_neighbors(
            tmp_path, "toy", n_neighbors=5, metric="euclidean", require_distance=False
        )
        is None
    )


@pytest.mark.parametrize("distances", [True, False])
def test_self_is_identified_by_row_even_when_distances_tie(distances):
    nearest = compute.calculate_neighbors(
        X, 1, method="sklearn", include_self=False, return_distance=distances
    )
    assert nearest.idx[0, 0] == 1
    assert nearest.idx[1, 0] == 0
    if distances:
        assert nearest.dist is not None
        np.testing.assert_allclose(nearest.dist[:, 0], [0, 0, 2, 3])
    else:
        assert nearest.dist is None
    for k in (1, 10):
        result = compute.calculate_neighbors(X, k, method="sklearn")
        assert result.info is not None and result.dist is not None
        assert result.info.n_nbrs == result.idx.shape[1] == min(k, len(X))
        np.testing.assert_array_equal(result.idx[:, 0], np.arange(len(X)))
        np.testing.assert_allclose(result.dist, np.abs(X - X[result.idx, 0]))


def test_legacy_ties_match_fresh_self_queries_without_rewriting_files(tmp_path):
    path = tmp_path / "toy.2.euclidean.exact.sklearn.idx.npy"
    np.save(path, [[0, 1], [0, 1], [2, 0], [3, 2]])
    # A tiny positive self-distance can become UMAP's first positive distance.
    dist = np.array([[0, 0], [0, 0], [1e-7, 2], [0, 3]])
    np.save(nbrinfo.idx_to_dist(path), dist)
    cached = nbrinfo.read_neighbors(tmp_path, "toy", n_neighbors=2, metric="euclidean")
    assert cached is not None and cached.dist is not None
    np.testing.assert_array_equal(cached.idx[1], [1, 0])
    np.testing.assert_allclose(cached.dist, np.abs(X - X[cached.idx, 0]))
    np.testing.assert_array_equal(np.load(path)[1], [0, 1])
    np.testing.assert_array_equal(np.load(nbrinfo.idx_to_dist(path)), dist)


def test_cached_dot_ranking_only_drops_self_when_peers_are_requested(tmp_path):
    (tmp_path / "nn").mkdir()
    path = tmp_path / "nn/toy.3.dot.exact.pynndescentbf.idx.npy"
    values = np.array([0.1, 0.4, 0.8, 0.2])
    # The largest dot product belongs to row 2 for every query.
    idx = np.tile([2, 1, 3], (len(values), 1))
    dist = 1 - values[:, None] * values[idx]
    np.save(path, idx)
    np.save(nbrinfo.idx_to_dist(path), dist)
    raw = compute.get_exact_neighbors("toy", 3, metric="dot", drnb_home=tmp_path)
    np.testing.assert_array_equal(raw.idx, idx)
    np.testing.assert_array_equal(raw.dist, dist)
    peers = get_nbrs("toy", 2, metric="dot", drnb_home=tmp_path)
    np.testing.assert_array_equal(peers.idx, [[2, 1], [2, 3], [1, 3], [2, 1]])
    np.testing.assert_array_equal(peers.dist, 1 - values[:, None] * values[peers.idx])


def test_dataset_neighbors_stay_in_the_selected_home(tmp_path, monkeypatch):
    monkeypatch.setenv("DRNB_HOME", str(tmp_path))
    selected = tmp_path / "selected"
    selected.mkdir()
    pipeline = DatasetPipeline(
        drnb_home=str(selected),
        neighbors_request=compute.NeighborsRequest(method="sklearn", n_neighbors=[2]),
    )
    pipeline.calculate_neighbors(X, "toy")
    assert not (tmp_path / "nn").exists()
    result = compute.get_exact_neighbors("toy", n_neighbors=2, drnb_home=selected)
    assert result.idx.shape == (4, 2)


@pytest.mark.parametrize("narrow_cache", [False, True])
def test_embedding_cache_reopens_with_room_for_self(
    tmp_path, monkeypatch, narrow_cache
):
    monkeypatch.setenv("DRNB_HOME", str(tmp_path))
    selected = tmp_path / "selected"
    selected.mkdir()
    ctx = EmbedContext("toy", "demo", drnb_home=selected, experiment_name="run")
    require = {"n_neighbors": 2, "metric": "manhattan"}
    compute.get_exact_neighbors(
        "toy", 3, metric="manhattan", data=X, drnb_home=selected
    )
    if narrow_cache:
        compute.get_exact_neighbors(
            ctx.embed_nn_name,
            2,
            metric="manhattan",
            data=X,
            drnb_home=selected,
            sub_dir="run",
        )
    first = EmbedPipelineExporter()
    first.cache_neighbors(require, X, ctx)
    assert "neighbors" in first.export_dict
    assert not (tmp_path / "run").exists()
    cached = compute.get_exact_neighbors(
        ctx.embed_nn_name, 3, metric="manhattan", drnb_home=selected, sub_dir="run"
    )
    assert cached.idx.shape == (4, 3)
    second = EmbedPipelineExporter()
    second.cache_neighbors(require, X, ctx)
    assert not second.export_dict


@pytest.mark.parametrize(
    "evaluator", [NbrPreservationEval, UndirectedNbrPreservationEval, SOccurrenceEval]
)
def test_embedding_cache_uses_the_same_metric_as_uncached_evaluation(
    tmp_path, monkeypatch, evaluator
):
    monkeypatch.setenv("DRNB_HOME", str(tmp_path))
    monkeypatch.setenv("DRNB_NN_PLUGINS_ROOT", str(tmp_path / "absent"))
    monkeypatch.setattr(registry, "_registry", None)
    x = np.random.default_rng(123).normal(size=(24, 3))
    ctx = EmbedContext("toy", "identity", drnb_home=tmp_path, experiment_name="run")
    evaluation = evaluator(n_neighbors=3, metric="manhattan")
    compute.get_exact_neighbors("toy", 4, metric="manhattan", data=x)
    cold = evaluation.evaluate(x, x, ctx)[0].value
    assert cold < 1.0

    # Even identical coordinates have different rankings under these two metrics.
    compute.get_exact_neighbors(
        ctx.embed_nn_name, 4, metric="manhattan", data=x, sub_dir="run"
    )
    assert evaluation.evaluate(x, x, ctx)[0].value == pytest.approx(cold)
    EmbedPipelineExporter().cache_neighbors(evaluation.requires(), x, ctx)
    cached = compute.get_exact_neighbors(ctx.embed_nn_name, 4, sub_dir="run")
    assert cached.info is not None
    assert cached.info.metric == "euclidean"
    assert evaluation.evaluate(x, x, ctx)[0].value == pytest.approx(cold)


def test_unnamed_search_ignores_cache_named_none(tmp_path):
    data = np.array([[0.0], [2.0], [5.0], [12.0]])
    compute.get_exact_neighbors("None", 2, data=data[::-1], drnb_home=tmp_path)
    result = compute.get_exact_neighbors(data=data, n_neighbors=2, drnb_home=tmp_path)
    assert result.dist is not None
    np.testing.assert_allclose(result.dist[:, 1], [2, 2, 3, 7])


def test_overlap_curve_defaults_to_supplied_neighbor_width():
    raw_idx = np.array([[0, 1], [1, 0], [2, 1], [3, 0]])
    scores = np.array([[0.0], [2.0], [5.0], [12.0]])
    curve = create_overlap_curve(raw_idx, scores, components=[1])
    # The last row shares only self. The other three match both neighbors.
    assert curve["overlap_big_big"].tolist() == [7 / 8]


@pytest.mark.parametrize("fmt", ["npy", "npz", "pkl", "csv"])
def test_old_annoy_cosine_cache_is_only_a_source_of_ids(tmp_path, fmt):
    # The unversioned files store angular distances. The IDs are still valid.
    name = "toy.v1"
    idx = np.array([[0, 1, 2], [1, 0, 2], [2, 1, 0]])
    cosine = np.array([[0, 0.5, 1.5], [0, 0.5, 1], [0, 1, 1.5]])
    legacy = tmp_path / "toy.v1.3.cosine.approximate.annoy.idx.npy"
    np.save(legacy, idx)
    np.save(nbrinfo.idx_to_dist(legacy), np.sqrt(2 * cosine))
    before = {p: p.read_bytes() for p in tmp_path.iterdir()}

    def read(**options):
        return nbrinfo.read_neighbors(
            tmp_path, name, n_neighbors=2, metric="cosine", **options
        )

    ids = read(method="annoy", require_distance=False)
    assert ids and ids.dist is None
    np.testing.assert_array_equal(ids.idx, idx[:, :2])
    assert read(method="annoy") is None
    assert read(exact=False) is None

    info = nbrinfo.NbrInfo(name, 3, "cosine", False, "annoy", True, None, None)
    corrected = nbrinfo.NearestNeighbors(idx, info, cosine)
    nbrinfo.write_neighbors(tmp_path, corrected, file_types=[fmt])
    for path, contents in before.items():
        assert path.read_bytes() == contents
    # Even an ID-only read should use the corrected pair once available.
    ids = read(method="annoy", require_distance=False)
    assert ids and ids.info and ids.info.idx_path != legacy
    for graph in (read(method="annoy"), read(exact=False)):
        assert graph and graph.info and graph.info.method == "annoy"
        np.testing.assert_array_equal(graph.idx, idx[:, :2])
        np.testing.assert_array_equal(graph.dist, cosine[:, :2])
