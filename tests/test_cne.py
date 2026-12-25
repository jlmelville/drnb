"""Exercise CNE's actual host request and graph conversion without PyTorch."""

import runpy
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from drnb.embed.context import EmbedContext
from drnb.plugins.external import ExternalEmbedder, PluginWorkspace


@pytest.fixture
def fit(tmp_path, monkeypatch):
    model = Mock()
    model.return_value.k = 2
    x = np.eye(5, dtype=np.float32)
    model.return_value.fit_transform.return_value = x[:, :2]
    monkeypatch.setitem(sys.modules, "cne", SimpleNamespace(CNE=model))
    runner = Path(__file__).parents[1] / "plugins/cne/drnb-plugin-run.py"
    run = runpy.run_path(str(runner))["run_cne"]
    (tmp_path / "data").mkdir()
    np.save(tmp_path / "data/toy-data.npy", x)
    (tmp_path / "nn").mkdir()
    work = tmp_path / "work"
    work.mkdir()

    def embed(*, sandbox=False, use_knn=True, **params):
        req, _ = ExternalEmbedder(method="cne").build_plugin_workspace(
            workspace=PluginWorkspace(work, True, "cne"),
            x=x,
            ctx=EmbedContext("toy", "cne", drnb_home=tmp_path),
            params={"k": 2, **params},
            use_knn=use_knn,
            use_sandbox=sandbox,
            keep_tmp=False,
        )
        run(req)
        model.assert_called_with(k=2, **params)
        return model.return_value.fit_transform.call_args.kwargs.get("graph")

    return embed


@pytest.mark.parametrize("sandbox", [False, True])
def test_cne_uses_exact_euclidean_peers_even_for_cosine_loss(fit, tmp_path, sandbox):
    # A tied point can precede self. Row 2 has no self among the candidates.
    idx = np.array(
        [[1, 0, 2, 3], [1, 0, 3, 4], [3, 1, 4, 0], [3, 4, 1, 0], [4, 0, 3, 2]]
    )
    folder = tmp_path / "nn"
    np.save(folder / "toy.4.euclidean.exact.sklearn.idx.npy", idx)
    np.save(
        folder / "toy-cne-nn.5.euclidean.exact.sklearn.idx.npy",
        np.tile(np.arange(5), (5, 1)),
    )
    for other in ("cosine.exact.sklearn", "euclidean.approximate.annoy"):
        np.save(folder / f"toy.5.{other}.idx.npy", np.tile(np.arange(5), (5, 1)))
        np.save(folder / f"toy.5.{other}.dist.npy", np.zeros((5, 5)))

    graph = fit(metric="cosine", sandbox=sandbox)
    expected = np.zeros((5, 5))
    expected[np.arange(5)[:, None], [[1, 2], [0, 3], [3, 1], [4, 1], [0, 3]]] = 1
    np.testing.assert_array_equal(graph.toarray(), np.maximum(expected, expected.T))


@pytest.mark.parametrize(
    "options", [{"use_knn": False}, {"use_keops": False}, {"use_keops": True}]
)
def test_cne_honors_explicit_search(fit, tmp_path, options):
    np.save(
        tmp_path / "nn/toy.5.euclidean.exact.sklearn.idx.npy",
        np.tile(np.arange(5), (5, 1)),
    )
    assert fit(**options) is None


def test_cne_leaves_search_to_library_without_enough_exact_peers(fit, tmp_path):
    assert fit(sandbox=True) is None
    for other in ("cosine.exact.sklearn", "euclidean.approximate.annoy"):
        np.save(tmp_path / f"nn/toy.5.{other}.idx.npy", np.tile(np.arange(5), (5, 1)))
    assert fit(metric="cosine") is None
    np.save(
        tmp_path / "nn/toy.2.euclidean.exact.sklearn.idx.npy",
        np.column_stack((np.arange(5), (np.arange(5) + 1) % 5)),
    )
    assert fit() is None


def test_cne_rejects_duplicate_peers(fit, tmp_path):
    peers = (np.arange(5) + 1) % 5
    np.save(
        tmp_path / "nn/toy.3.euclidean.exact.sklearn.idx.npy",
        np.column_stack((np.arange(5), peers, peers)),
    )
    with pytest.raises(ValueError, match="duplicate peers"):
        fit()
