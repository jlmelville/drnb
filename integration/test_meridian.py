"""Exercise the locked Meridian runner through drnb."""

import tempfile

import numpy as np
import pytest

from drnb.embed.pipeline import embed
from drnb.plugins.external import PluginWorkspaceError


def test_meridian_coordinates_and_version(monkeypatch):
    def unexpected_graph(*args, **kwargs):
        pytest.fail("The host tried to supply a neighbor graph to Meridian")

    monkeypatch.setattr(
        "drnb.plugins.external._prepare_neighbor_paths", unexpected_graph
    )
    x = np.random.default_rng(42).normal(size=(128, 8)).astype(np.float32)
    result = embed(x, "meridian", params={"seed": 7})
    assert isinstance(result, dict)
    coords = result["coords"]
    assert coords.shape == (len(x), 2)
    assert coords.dtype == np.float32
    assert np.isfinite(coords).all()
    assert result["version_info"]["package"] == "meridian-embed"
    assert result["version_info"]["version"] not in (None, "", "unknown")


def test_meridian_rejects_precomputed_metric(tmp_path, monkeypatch):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    with pytest.raises(PluginWorkspaceError, match="requires a feature matrix"):
        embed(np.eye(8, dtype=np.float32), "meridian", params={"metric": "precomputed"})
