"""Exercise the locked AnchorMap runner through drnb."""

import numpy as np
import pytest

from drnb.embed.pipeline import embed


def test_anchormap_coordinates_and_version(monkeypatch):
    def unexpected_graph(*args, **kwargs):
        pytest.fail("The host tried to supply a neighbor graph to AnchorMap")

    monkeypatch.setattr(
        "drnb.plugins.external._prepare_neighbor_paths", unexpected_graph
    )
    x = np.random.default_rng(42).normal(size=(128, 8)).astype(np.float32)
    result = embed(
        x,
        "anchormap",
        params={"n_components": 3, "random_state": 42, "n_jobs": 1},
    )
    assert isinstance(result, dict)
    coords = result["coords"]
    assert coords.shape == (len(x), 3)
    assert coords.dtype == np.float32
    assert np.isfinite(coords).all()
    assert result["version_info"]["package"] == "anchormap"
    assert result["version_info"]["version"] not in (None, "", "unknown")
