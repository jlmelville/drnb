"""Check UMATO initialization through the host and the locked runner."""

import numpy as np

from drnb.embed import embedder
from drnb.embed.factory import create_single_embedder


def test_umato_uses_precomputed_hub_coordinates():
    x = np.random.default_rng(42).normal(size=(96, 8)).astype(np.float32)
    # Disable both updates. Non-hubs start near the mean of nearby hubs
    # with a little jitter, so the map should retain the supplied diagonal.
    t = np.linspace(-1, 1, len(x))
    init = np.column_stack((t, -t))
    params = {
        "hub_num": 32,
        "random_state": 42,
        "global_learning_rate": 0,
        "local_learning_rate": 0,
    }
    method = embedder("umato", precomputed_init=init, params=params)
    result = create_single_embedder(method).embed(x)
    assert isinstance(result, dict)
    assert result["version_info"]["package"] == "umato"
    assert result["version_info"]["version"] not in (None, "", "unknown")
    coords = result["coords"]
    assert np.isfinite(coords).all()
    assert np.corrcoef(coords.T)[0, 1] < -0.99
