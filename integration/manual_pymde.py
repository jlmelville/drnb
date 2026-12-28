"""Opt-in host checks. Running this file installs the locked PyMDE/Torch stack."""

import numpy as np
import pytest

from drnb.embed import embedder
from drnb.embed.pipeline import create_pipeline, embed
from drnb.neighbors.compute import get_exact_neighbors
from drnb.plugins.external import PluginWorkspaceError


@pytest.mark.parametrize("penalty", ["Log", "InvPower", "LogRatio", "lOgRaTiO", None])
def test_pymde_repulsive_penalty(penalty):
    x = np.random.default_rng(237).normal(size=(80, 4)).astype(np.float32)
    params = {"seed": 17, "init": "random", "repulsive_penalty": penalty}
    coords = embed(x, "pymde", params=params)["coords"]
    assert coords.shape == (len(x), 2)
    assert np.isfinite(coords).all()


def test_pymde_rejects_attractive_penalty_for_repulsion(tmp_path, monkeypatch):
    # The host retains a failed plugin's workspace for diagnosis.
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    with pytest.raises(PluginWorkspaceError, match="Repulsive penalty 'Quadratic'"):
        embed(np.eye(8), "pymde", params={"repulsive_penalty": "Quadratic"})


@pytest.mark.parametrize("params, k", [({}, 5), ({"n_neighbors": 3}, 3)])
def test_pymde_uses_requested_peers_from_wider_graph(tmp_path, caplog, params, k):
    x = np.random.default_rng(237).normal(size=(80, 4)).astype(np.float32)
    (tmp_path / "data").mkdir()
    np.save(tmp_path / "data/toy-data.npy", x)
    get_exact_neighbors("toy", 12, data=x, drnb_home=tmp_path)
    method = embedder("pymde", params={"seed": 17, "init": "random", **params})
    pipeline = create_pipeline(
        method, data_config={"drnb_home": tmp_path}, plot=False, verbose=True
    )
    with caplog.at_level("INFO"):
        coords = pipeline.run("toy")["coords"]
    assert coords.shape == (len(x), 2)
    assert np.isfinite(coords).all()

    # Count undirected attractive edges independently, before adding repulsion.
    order = np.argsort(np.linalg.norm(x[:, None] - x[None, :], axis=2))
    peers = order[:, 1 : k + 1]
    edges = {tuple(sorted((i, j))) for (i, _), j in np.ndenumerate(peers)}
    assert (
        f"PyMDE using {k} cached neighbors per point ({len(edges)} edges)"
        in caplog.text
    )
