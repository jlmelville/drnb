"""Pass schedules through the host JSON request and the NCVis runner."""

import runpy
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from drnb_plugin_sdk.protocol import load_request

from drnb.plugins.external import ExternalEmbedder, PluginWorkspace


@pytest.fixture
def fit(tmp_path, monkeypatch):
    model = Mock()
    model.return_value.fit_transform.return_value = np.zeros((8, 2))
    monkeypatch.setitem(sys.modules, "ncvis", SimpleNamespace(NCVis=model))
    runner = Path(__file__).parents[1] / "plugins/ncvis/drnb-plugin-run.py"
    run = runpy.run_path(str(runner))["run_ncvis"]

    def embed(params):
        _, path = ExternalEmbedder(method="ncvis").build_plugin_workspace(
            workspace=PluginWorkspace(tmp_path, True, "ncvis"),
            x=np.eye(8),
            ctx=None,
            params=params,
            use_knn=False,
            use_sandbox=False,
            keep_tmp=False,
        )
        run(load_request(path))
        return model.call_args.kwargs

    return embed


@pytest.mark.parametrize(
    "noise", [[1, 0, 3, 5], np.array([1, 0, 3, 5], dtype=np.int32)]
)
def test_ncvis_noise_schedule(fit, noise):
    params = {"n_noise": noise, "n_epochs": 50}
    actual = fit(params)["n_noise"]
    assert isinstance(actual, np.ndarray)
    np.testing.assert_array_equal(actual, [1, 0, 3, 5])
    assert params["n_noise"] is noise


@pytest.mark.parametrize("params", [{}, {"n_noise": None}, {"n_noise": 5}])
def test_ncvis_scalar_noise_unchanged(fit, params):
    assert fit(params) == params


@pytest.mark.parametrize(
    "noise", [[], [-1, 2], [1.5, 2], [True], [[1, 2]], np.array(5)]
)
def test_ncvis_rejects_invalid_schedules(fit, noise):
    with pytest.raises(ValueError, match="n_noise"):
        fit({"n_noise": noise})
