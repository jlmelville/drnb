from pathlib import Path

import numpy as np
import pytest

from drnb.embed.context import EmbedContext
from drnb.neighbors.compute import NeighborsRequest, get_exact_neighbors
from drnb.plugins.external import (
    ExternalEmbedder,
    PluginNeighbors,
    PluginWorkspace,
    PluginWorkspaceError,
)
from drnb.plugins.registry import PluginSpec


@pytest.mark.parametrize(
    "options",
    [
        {"use_precomputed_knn": True},
        {"drnb_init": "start.npy"},
        {"precomputed_init": np.zeros((3, 2))},
    ],
)
def test_anchormap_rejects_external_inputs(options):
    model = ExternalEmbedder(method="anchormap", **options)
    with pytest.raises(ValueError, match="anchormap builds its own"):
        model.embed(np.zeros((3, 2)))


def test_missing_runner_reports_the_method_and_retains_the_request(
    tmp_path, monkeypatch
):
    runner = tmp_path / "missing-runner"
    spec = PluginSpec("demo", tmp_path, runner=[str(runner)])
    monkeypatch.setattr(ExternalEmbedder, "_require_plugin_spec", lambda self: spec)
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    model = ExternalEmbedder(method="demo", use_precomputed_knn=False)

    with pytest.raises(PluginWorkspaceError, match="demo.*Cannot launch") as error:
        model.embed(np.zeros((3, 2)))

    (request,) = tmp_path.glob("drnb-demo-*/request.json")
    assert str(runner) in str(error.value)
    assert str(request.parent) in str(error.value)


def test_sandbox_only_falls_back_on_missing_neighbors(tmp_path, monkeypatch):
    def prepare():
        request, _ = ExternalEmbedder(method="demo").build_plugin_workspace(
            workspace=PluginWorkspace(tmp_path, True, "demo"),
            x=np.zeros((2, 2)),
            params={},
            ctx=None,
            use_knn=True,
            use_sandbox=True,
            keep_tmp=False,
        )
        return request.options.use_precomputed_knn

    def unavailable(*args, **kwargs):
        raise error

    monkeypatch.setattr("drnb.embed.context.get_neighbors_with_ctx", unavailable)
    error = FileNotFoundError("not found")
    assert not prepare()
    error = RuntimeError("bad knn")
    with pytest.raises(RuntimeError, match="bad knn"):
        prepare()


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


@pytest.mark.parametrize("suffix", ["alt", "data"])
def test_reordered_features_never_use_the_default_graph(tmp_path, suffix):
    default = np.arange(6.0).reshape(3, 2) + 0.1
    selected = default[::-1]
    (tmp_path / "data").mkdir()
    np.save(tmp_path / "data/toy-data.npy", default)
    np.save(tmp_path / "data/toy-alt.npy", selected)
    get_exact_neighbors("toy", 3, data=default, drnb_home=tmp_path)
    ctx = EmbedContext("toy", "demo", drnb_home=tmp_path, data_suffix=suffix)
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
    expected = (
        tmp_path / "data/toy-alt.npy" if suffix == "alt" else workspace.path / "x.npy"
    )
    assert Path(request.input.x_path) == expected
    np.testing.assert_array_equal(np.load(expected), selected, strict=True)
    assert not request.options.use_precomputed_knn


def test_embedding_plugin_cannot_receive_legacy_annoy_distances(tmp_path):
    x = np.eye(3)
    (tmp_path / "data").mkdir()
    np.save(tmp_path / "data/toy-data.npy", x)
    ctx = EmbedContext("toy", "demo", drnb_home=tmp_path)
    workspace = PluginWorkspace(tmp_path / "work", True, "demo")
    workspace.path.mkdir()

    def inputs():
        request, _ = ExternalEmbedder(method="demo").build_plugin_workspace(
            workspace=workspace,
            x=x,
            params={"metric": "cosine"},
            ctx=ctx,
            use_knn=True,
            use_sandbox=False,
            keep_tmp=False,
        )
        return request.input.neighbors

    folder = tmp_path / "nn"
    folder.mkdir()
    idx = np.array([[0, 1, 2], [1, 2, 0], [2, 0, 1]])
    dist = np.array([[0.0, 1.0, 1.0]] * 3)
    np.save(folder / "toy.3.cosine.approximate.annoy.idx.npy", idx)
    np.save(folder / "toy.3.cosine.approximate.annoy.dist.npy", np.sqrt(2 * dist))
    assert inputs() == PluginNeighbors()

    # Plugins prefer the widest available pair, so leave the old pair in place.
    np.save(folder / "toy.2.cosine.approximate.annoy-v2.idx.npy", idx[:, :2])
    np.save(folder / "toy.2.cosine.approximate.annoy-v2.dist.npy", dist[:, :2])
    pair = inputs()
    assert pair.idx_path and pair.dist_path
    np.testing.assert_array_equal(np.load(pair.idx_path), idx[:, :2])
    np.testing.assert_array_equal(np.load(pair.dist_path), dist[:, :2])


@pytest.mark.parametrize("sandbox", [False, True])
@pytest.mark.parametrize("row", [0, 3])
def test_trimap_cache_keeps_zero_distance_peer_after_self(tmp_path, sandbox, row):
    x = np.arange(6, dtype=np.float32)[:, None]
    x[row + 1] = x[row]
    (tmp_path / "data").mkdir()
    np.save(tmp_path / "data/toy-data.npy", x)
    nn = tmp_path / "nn"
    nn.mkdir()
    dist = np.abs(x - x.T)
    idx = np.argsort(dist, kind="stable")[:, :5].copy()
    # Put the tied peer first in just one row, including TriMap's sentinel row.
    idx[row, :2] = [row + 1, row]
    idx[row + 1, :2] = [row + 1, row]
    paths = [
        nn / f"toy.5.euclidean.exact.sklearn.{part}.npy" for part in ("idx", "dist")
    ]
    np.save(paths[0], idx)
    np.save(paths[1], np.take_along_axis(dist, idx, axis=1))
    original = [p.read_bytes() for p in paths]
    workspace = PluginWorkspace(tmp_path / "work", True, "trimap")
    workspace.path.mkdir()
    request, _ = ExternalEmbedder(method="trimap").build_plugin_workspace(
        workspace=workspace,
        x=x,
        params={"n_inliers": 4},
        ctx=EmbedContext("toy", "trimap", drnb_home=tmp_path),
        use_knn=True,
        use_sandbox=sandbox,
        keep_tmp=False,
    )
    pair = request.input.neighbors
    assert pair.idx_path and pair.dist_path
    idx[row, :2] = [row, row + 1]
    np.testing.assert_array_equal(np.load(pair.idx_path), idx)
    np.testing.assert_array_equal(
        np.load(pair.dist_path), np.take_along_axis(dist, idx, axis=1)
    )
    assert [p.read_bytes() for p in paths] == original
