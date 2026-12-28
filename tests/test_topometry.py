"""Check the request passed to TopOMetry without installing the optional runner."""

import runpy
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest


@pytest.fixture
def topometry(monkeypatch, tmp_path):
    graph = Mock()
    graph.return_value.project.return_value = np.zeros((8, 2))
    monkeypatch.setitem(sys.modules, "topo", SimpleNamespace(TopOGraph=graph))
    runner = Path(__file__).parents[1] / "plugins/topometry/drnb-plugin-run.py"
    run = runpy.run_path(str(runner))["run_topometry"]
    x_path = tmp_path / "data.npy"
    np.save(x_path, np.ones((8, 4)))

    def project(params):
        run(
            SimpleNamespace(
                params=params,
                input=SimpleNamespace(x_path=x_path),
                output=SimpleNamespace(result_path=tmp_path / "result.npz"),
            )
        )
        return graph

    return project


@pytest.mark.parametrize(
    "params, expected",
    [({}, True), ({"multiscale": True}, True), ({"multiscale": False}, False)],
)
def test_topometry_projects_only_the_requested_scale(topometry, params, expected):
    graph = topometry({"projection_method": "Isomap", **params})
    assert graph.call_args.kwargs["projection_methods"] is None
    assert "multiscale" not in graph.call_args.kwargs
    graph.return_value.project.assert_called_once_with(
        projection_method="Isomap", multiscale=expected
    )


def test_topometry_defaults_for_narrow_input(topometry):
    graph = topometry({})
    graph.assert_called_once_with(projection_methods=None, min_eigs=3)
    graph.return_value.project.assert_called_once_with(
        projection_method="MAP", multiscale=True
    )


@pytest.mark.parametrize("cache", [True, False])
def test_topometry_passes_through_cache_and_explicit_min_eigs(topometry, cache):
    graph = topometry({"cache": cache, "min_eigs": 2})
    graph.assert_called_once_with(projection_methods=None, cache=cache, min_eigs=2)


def test_topometry_rejects_projection_methods(topometry):
    with pytest.raises(ValueError, match="projection_methods"):
        topometry({"projection_methods": ["MAP"]})
