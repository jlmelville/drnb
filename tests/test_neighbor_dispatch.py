"""Exercise search selection without depending on installed optional plugins."""

import json
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from drnb.neighbors import compute
from drnb.neighbors.store import read_neighbors
from drnb.nnplugins import external, registry

X = np.array([[0.0], [1.0], [4.0], [10.0]])


@pytest.fixture(autouse=True)
def isolated_search(tmp_path, monkeypatch):
    monkeypatch.setenv("DRNB_HOME", str(tmp_path))
    monkeypatch.setenv("DRNB_NN_PLUGINS_ROOT", str(tmp_path / "absent"))
    monkeypatch.setenv("DRNB_NN_FAISS", "1")
    monkeypatch.delenv("DRNB_NN_PREFER_FAISS", raising=False)
    monkeypatch.setattr(registry, "_registry", None)


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"method": "sklearn"},
        {"method": "approximate", "params": {"method": "sklearn"}},
    ],
)
def test_request_saves_exact_neighbors_for_reuse(options):
    config = {"metric": "manhattan", "n_neighbors": 1, **options}
    request = compute.create_neighbors_request(config)
    assert request is not None
    request.create_neighbors(X, "toy")
    cached = compute.get_exact_neighbors("toy", n_neighbors=2, metric="manhattan")
    assert cached.info is not None and cached.dist is not None
    assert cached.info.method == "sklearn"
    np.testing.assert_array_equal(cached.idx, [[0, 1], [1, 0], [2, 1], [3, 2]])
    np.testing.assert_allclose(cached.dist[:, 1], [1, 1, 3, 6])
    assert config == {"metric": "manhattan", "n_neighbors": 1, **options}


@pytest.mark.parametrize(
    "options, retained", [({}, 0), ({"quiet_plugin_failures": False}, 1)]
)
def test_data_pipeline_can_keep_a_failed_plugin_request(
    tmp_path, monkeypatch, options, retained
):
    import tempfile

    from drnb.io.pipeline import create_data_pipeline

    spec = registry.NNPluginSpec(
        "hnsw", tmp_path, [sys.executable, "-c", "raise SystemExit(3)"]
    )
    monkeypatch.setattr(compute, "_lookup_nn_plugin", lambda method: spec)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.delenv("DRNB_NN_PLUGIN_KEEP_TMP", raising=False)
    monkeypatch.delenv("DRNB_NN_PLUGIN_SANDBOX_INPUTS", raising=False)
    pipeline = create_data_pipeline(
        "npy", neighbors={"method": "hnsw", "n_neighbors": 2} | options
    )
    pipeline.data_sub_dir = "alternate"
    with pytest.raises(ValueError, match="plugin exit 3"):
        pipeline.run("toy", X)
    requests = list(tmp_path.glob("drnb-nn-hnsw-*/request.json"))
    assert len(requests) == retained
    if retained:
        inputs = json.loads(requests[0].read_text())["input"]
        assert inputs["x_path"] == str(tmp_path / "alternate/toy-data.npy")


def test_automatic_search_without_registry_keeps_the_requested_mode(monkeypatch):
    from drnb.neighbors import pynndescent

    def approximate(data, n_neighbors, **kwargs):
        assert n_neighbors == 1
        return np.arange(len(data))[:, None], np.zeros((len(data), 1))

    monkeypatch.setattr(pynndescent, "pynndescent_neighbors", approximate)
    exact = compute.calculate_neighbors(X, 1, method="exact")
    fast = compute.calculate_neighbors(X, 1, method="approximate")
    assert exact.info is not None and fast.info is not None
    assert exact.info.method == "sklearn" and exact.info.exact
    assert fast.info.method == "pynndescent" and not fast.info.exact


@pytest.mark.parametrize(
    "options",
    [
        {},
        {
            "metric_kwds": {"p": 3},
            "random_state": 720,
            "low_memory": False,
            "n_trees": 2,
            "tree_init": False,
            "n_iters": 3,
            "max_candidates": 12,
            "n_jobs": 1,
            "verbose": True,
        },
    ],
)
def test_pynndescent_versions_receive_the_same_graph_request(monkeypatch, options):
    from drnb.neighbors import pynndescent

    legacy = "pynndescent0.7.0"
    assert legacy not in compute._preferred_fast_methods()["euclidean"]
    x = np.arange(1600)[:, None]
    idx = np.column_stack((x, np.roll(x, 1)))
    calls = []

    def build(data, **kwargs):
        calls.append(kwargs)
        return SimpleNamespace(neighbor_graph=(idx, None))

    def plugin(method, n_neighbors, metric, params, **kwargs):
        assert method == legacy
        calls.append(dict(params, n_neighbors=n_neighbors, metric=metric))
        return compute.NearestNeighbors(idx)

    monkeypatch.setattr(pynndescent.pynndescent, "NNDescent", build)
    monkeypatch.setattr(compute, "_lookup_nn_plugin", lambda method: object())
    monkeypatch.setattr(external, "run_external_neighbors", plugin)
    for method in ("pynndescent", legacy):
        result = compute.calculate_neighbors(
            x,
            1,
            metric="minkowski",
            method=method,
            method_kwds=options,
            include_self=False,
            return_distance=False,
        )
        assert result.dist is None
        np.testing.assert_array_equal(result.idx, idx[:, 1:])
    assert (
        calls[0]
        == calls[1]
        == {
            "metric": "minkowski",
            "n_neighbors": 2,
            "compressed": False,
            "metric_kwds": None,
            "random_state": 42,
            "low_memory": True,
            "n_trees": 7,
            "tree_init": True,
            "n_iters": 11,
            "max_candidates": 60,
            "n_jobs": -1,
            "verbose": False,
            **options,
        }
    )


@pytest.mark.parametrize("metric", ["euclidean", "cosine"])
@pytest.mark.parametrize(
    "method, prefer_faiss, expected",
    [
        ("exact", False, ["torchknn"]),
        ("exact", False, ["torchknn", "faiss"]),
        ("exact", True, ["faiss"]),
        ("exact", True, ["faiss", "torchknn"]),
        ("torchknn", True, ["torchknn"]),
        ("faiss", False, ["faiss"]),
        ("approximate", False, ["faiss"]),
    ],
)
def test_prepared_plugin_order(
    tmp_path, monkeypatch, metric, method, prefer_faiss, expected
):
    if prefer_faiss:
        monkeypatch.setenv("DRNB_NN_PREFER_FAISS", "true")
    launches = []

    def lookup(method):
        return registry.NNPluginSpec(method, tmp_path, [sys.executable])

    def run_plugin(*, spec, **kwargs):
        launches.append(spec.method)
        if len(expected) > 1 and spec.method == expected[0]:
            raise external.NNPluginWorkspaceError("unavailable")
        return compute.NearestNeighbors(
            idx=np.arange(len(X))[:, None], dist=np.zeros((len(X), 1))
        )

    monkeypatch.setattr(compute, "_lookup_nn_plugin", lookup)
    monkeypatch.setattr(external, "run_external_neighbors", run_plugin)
    result = compute.calculate_neighbors(X, 1, metric=metric, method=method)
    assert result.info is not None and result.info.method == expected[-1]
    assert launches == expected


def test_prepared_and_unprepared_plugins(tmp_path, monkeypatch):
    spec = registry.NNPluginSpec("torchknn", tmp_path)
    plugins = {
        "torchknn": spec,
        "faiss": registry.NNPluginSpec("faiss", tmp_path, [sys.executable]),
    }
    monkeypatch.setattr(compute, "_lookup_nn_plugin", plugins.get)
    monkeypatch.setenv("DRNB_NN_PREFER_FAISS", "true")
    monkeypatch.setenv("DRNB_NN_FAISS", "0")
    launches = []

    def run_plugin(*, spec, **kwargs):
        launches.append(spec.runner)
        return compute.NearestNeighbors(
            idx=np.arange(4)[:, None], dist=np.zeros((4, 1))
        )

    monkeypatch.setattr(external, "run_external_neighbors", run_plugin)
    result = compute.calculate_exact_neighbors(X, 1)
    assert result.info is not None and result.info.method == "sklearn"
    assert launches == []
    python = (
        tmp_path / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    )
    python.parent.mkdir(parents=True)
    python.touch()
    result = compute.calculate_exact_neighbors(X, 1)
    assert result.info is not None and result.info.method == "torchknn"
    assert launches == [[str(python), "drnb-nn-plugin-run.py"]]
    assert spec.runner is None


@pytest.mark.parametrize(
    "runner, error",
    [
        ([sys.executable, "-c", "raise SystemExit(3)"], "exit 3"),
        (["missing-drnb-runner"], "Cannot launch"),
    ],
)
def test_failed_runner_only_falls_back_for_automatic_requests(
    tmp_path, monkeypatch, runner, error
):
    spec = registry.NNPluginSpec("faiss", tmp_path, runner)
    monkeypatch.setattr(
        compute, "_lookup_nn_plugin", lambda m: spec if m == spec.method else None
    )
    result = compute.calculate_exact_neighbors(X, 2, quiet_plugin_failures=True)
    assert result.info is not None
    assert result.info.method == "sklearn"
    with pytest.raises(ValueError, match=f"faiss.*{error}"):
        compute.calculate_neighbors(X, 2, method="faiss", quiet_plugin_failures=True)


def test_no_backend_gives_a_specific_error(monkeypatch):
    with pytest.raises(ValueError, match="bogus"):
        compute.calculate_exact_neighbors(X, metric="bogus")
    with pytest.raises(ValueError, match="torchknn"):
        compute.calculate_neighbors(X, method="torchknn")
    monkeypatch.setenv("DRNB_NN_FAISS", "false")
    with pytest.raises(ValueError, match="DRNB_NN_FAISS"):
        compute.calculate_neighbors(X, method="faiss")


def test_brute_force_metric_alias_is_cached_as_exact(tmp_path):
    result = compute.get_exact_neighbors(
        "toy", n_neighbors=2, metric="l2", data=X, drnb_home=tmp_path
    )
    assert result.info is not None
    assert result.info.method == "pynndescentbf"
    cached = read_neighbors("toy", n_neighbors=2, metric="l2", exact=True)
    assert cached is not None and cached.info is not None and cached.dist is not None
    assert cached.info.exact
    np.testing.assert_allclose(cached.dist[:, 1], [1, 1, 3, 6])
