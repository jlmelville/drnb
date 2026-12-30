"""Exercise TriMap through the host and its locked runner."""

import numpy as np
import pytest

from drnb.embed import embedder, get_coords
from drnb.embed.pipeline import create_pipeline, embed
from drnb.neighbors.compute import get_exact_neighbors
from drnb.plugins.external import PluginWorkspaceError


@pytest.mark.parametrize("width", [4, 5])
def test_trimap_requires_room_for_self_and_each_inlier(tmp_path, caplog, width):
    x = np.random.default_rng(124).normal(size=(96, 12)).astype(np.float32)
    (tmp_path / "data").mkdir()
    np.save(tmp_path / "data/toy-data.npy", x)
    get_exact_neighbors("toy", width, data=x, drnb_home=tmp_path)
    params = {"n_inliers": 4, "n_outliers": 2, "n_random": 1, "n_iters": 4}
    pipeline = create_pipeline(
        ("trimap", {"params": params}),
        data_config={"drnb_home": tmp_path},
        plot=False,
        verbose=True,
    )
    with caplog.at_level("INFO"):
        coords = pipeline.run("toy")["coords"]
    assert coords.shape == (len(x), 2)
    assert np.isfinite(coords).all()
    assert ("TriMap needs at least 5 columns" in caplog.text) == (width == 4)
    assert ("Using precomputed KNN data for TriMap" in caplog.text) == (width == 5)


def test_trimap_starts_from_the_preceding_pca_map(tmp_path):
    x = np.random.default_rng(124).normal(size=(96, 12)).astype(np.float32)
    (tmp_path / "data").mkdir()
    np.save(tmp_path / "data/toy-data.npy", x)
    pipeline = create_pipeline(
        ["pca", embedder("trimap", params={"n_iters": 10, "return_seq": True})],
        data_config={"drnb_home": tmp_path},
        plot=False,
    )
    result = pipeline.run("toy")
    # TriMap's own PCA start scales the coordinates by 0.01.
    np.testing.assert_array_equal(
        result["snapshots"]["it_0"], get_coords(embed(x, "pca"))
    )
    assert np.isfinite(result["coords"]).all()


def test_trimap_last_snapshot_is_the_final_iteration():
    x = np.random.default_rng(124).normal(size=(96, 12)).astype(np.float32)
    params = {"n_iters": 4, "return_seq": True, "return_every": 2}
    result = embed(x, "trimap", params)
    assert result["version_info"]["package"] == "trimap"
    assert result["version_info"]["version"] not in (None, "", "unknown")
    assert set(result["snapshots"]) == {"it_0", "it_2", "it_4"}
    np.testing.assert_array_equal(result["coords"], result["snapshots"]["it_4"])


@pytest.mark.parametrize("interval", [2, 0, None])
def test_trimap_rejects_intervals_that_miss_the_final_iteration(interval):
    x = np.random.default_rng(124).normal(size=(96, 12)).astype(np.float32)
    params = {"n_iters": 5, "return_seq": True, "return_every": interval}
    with pytest.raises(PluginWorkspaceError, match="return_every.*n_iters"):
        embed(x, "trimap", params)
