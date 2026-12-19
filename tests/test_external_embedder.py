import numpy as np
import pytest

from drnb.embed.context import EmbedContext
from drnb.neighbors.compute import NeighborsRequest, get_exact_neighbors
from drnb.plugins.external import (
    ExternalEmbedder,
    PluginNeighbors,
    PluginWorkspace,
    _prepare_neighbor_paths,
)


def test_prepare_neighbor_paths_missing_neighbors(monkeypatch, tmp_path) -> None:
    def missing_neighbors(*args, **kwargs):
        raise FileNotFoundError("not found")

    monkeypatch.setattr(
        "drnb.embed.context.get_neighbors_with_ctx", missing_neighbors, raising=False
    )

    neighbors = _prepare_neighbor_paths(
        tmp_path,
        use_knn=True,
        source_neighbors=None,
        params={},
        x=np.zeros((2, 2), dtype=np.float32),
        ctx=None,
        method="demo",
    )

    assert neighbors == PluginNeighbors()


def test_prepare_neighbor_paths_unexpected_error(monkeypatch, tmp_path) -> None:
    def explode(*args, **kwargs):
        raise RuntimeError("bad knn")

    monkeypatch.setattr(
        "drnb.embed.context.get_neighbors_with_ctx", explode, raising=False
    )

    with pytest.raises(RuntimeError):
        _prepare_neighbor_paths(
            tmp_path,
            use_knn=True,
            source_neighbors=None,
            params={},
            x=np.zeros((2, 2), dtype=np.float32),
            ctx=None,
            method="demo",
        )


def test_decode_plugin_result_captures_version(tmp_path) -> None:
    embedder = ExternalEmbedder(method="demo")
    coords = np.zeros((2, 2), dtype=np.float32)
    npz_path = tmp_path / "result.npz"
    np.savez_compressed(npz_path, coords=coords)

    response = {
        "ok": True,
        "result_npz": str(npz_path),
        "version": {
            "package": "demo-lib",
            "version": "1.0.0",
        },
    }

    workspace = PluginWorkspace(path=tmp_path, remove_on_exit=True, method="demo")
    request, _ = embedder.build_plugin_workspace(
        workspace=workspace,
        x=coords,
        params={},
        ctx=None,
        use_knn=False,
        use_sandbox=True,
        keep_tmp=False,
    )
    result = embedder.decode_plugin_result(workspace, request, response)
    assert result["version_info"]["package"] == "demo-lib"
    assert result["version_info"]["version"] == "1.0.0"


@pytest.mark.parametrize("sandbox", [False, True])
def test_plugin_receives_only_a_readable_neighbor_pair(tmp_path, sandbox, caplog):
    x = np.array([[0.0], [1.0], [3.0], [7.0]])
    (tmp_path / "data").mkdir()
    np.save(tmp_path / "data/toy-data.npy", x)
    ctx = EmbedContext("toy", "demo", drnb_home=tmp_path)
    embedder = ExternalEmbedder(method="demo")
    workspace = PluginWorkspace(tmp_path / "work", True, "demo")
    workspace.path.mkdir()

    def inputs():
        request, _ = embedder.build_plugin_workspace(
            workspace=workspace,
            x=x,
            params={},
            ctx=ctx,
            use_knn=True,
            use_sandbox=sandbox,
            keep_tmp=False,
        )
        assert request.options.use_precomputed_knn == bool(
            request.input.neighbors.idx_path
        )
        return request.input.neighbors

    def export(width, file_type):
        graph = NeighborsRequest(
            n_neighbors=[width], method="sklearn", file_types=[file_type]
        )
        graph.create_neighbors(x, "toy", drnb_home=tmp_path)

    if not sandbox:
        assert inputs() == PluginNeighbors()

    # The host can use the wider legacy cache, but runners load with allow_pickle=False.
    export(4, "pkl")
    assert inputs() == PluginNeighbors()
    assert ".npy" in caplog.text
    legacy = get_exact_neighbors("toy", 4, drnb_home=tmp_path)
    assert legacy.idx.shape == (4, 4)

    export(3, "npy")
    pair = inputs()
    assert pair.idx_path and pair.dist_path
    np.testing.assert_array_equal(np.load(pair.idx_path), legacy.idx[:, :3])
    np.testing.assert_allclose(
        np.load(pair.dist_path), legacy.require_distances()[:, :3]
    )


def test_zero_copy_respects_selected_features_and_ignores_default_graph(tmp_path):
    default = np.arange(6.0).reshape(3, 2)
    selected = default[::-1]
    (tmp_path / "data").mkdir()
    np.save(tmp_path / "data/toy-data.npy", default)
    np.save(tmp_path / "data/toy-alt.npy", selected)
    get_exact_neighbors("toy", 3, data=default, drnb_home=tmp_path)
    ctx = EmbedContext("toy", "demo", drnb_home=tmp_path, data_suffix="alt")
    workspace = PluginWorkspace(tmp_path / "work", True, "demo")
    workspace.path.mkdir()
    request, _ = ExternalEmbedder(method="demo").build_plugin_workspace(
        workspace=workspace,
        x=selected,
        params={},
        ctx=ctx,
        use_knn=True,
        use_sandbox=False,
        keep_tmp=False,
    )
    np.testing.assert_array_equal(np.load(request.input.x_path), selected)
    assert not request.options.use_precomputed_knn
