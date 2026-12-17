"""Exercise search selection without depending on installed optional plugins."""

import os
import sys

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


def test_prepared_and_unprepared_plugins(tmp_path, monkeypatch):
    spec = registry.NNPluginSpec("torchknn", tmp_path)
    monkeypatch.setattr(
        compute, "_lookup_nn_plugin", lambda m: spec if m == spec.method else None
    )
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
