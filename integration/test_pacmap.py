"""Run this host-to-runner test explicitly with the root environment."""

import numpy as np

from drnb.embed import embedder
from drnb.embed.pipeline import create_pipeline


def test_pacmap_snapshots(tmp_path):
    data = np.random.default_rng(42).normal(size=(32, 5)).astype(np.float32)
    (tmp_path / "data").mkdir()
    np.save(tmp_path / "data/toy-data.npy", data)
    pipeline = create_pipeline(
        embedder(
            "pacmap",
            params={
                "n_neighbors": 4,
                "random_state": 42,
                "num_iters": [2, 2, 2],
                "intermediate_snapshots": [0, 6],
            },
        ),
        data_config={"drnb_home": tmp_path},
        plot=False,
    )

    result = pipeline.run("toy")
    coords = result["coords"]
    assert result["version_info"]["package"] == "pacmap"
    assert coords.shape == (len(data), 2)
    assert np.isfinite(coords).all()
    assert not np.array_equal(coords, result["snapshots"]["it_0"])
    np.testing.assert_array_equal(coords, result["snapshots"]["it_6"])
