"""Run this host-to-runner test explicitly with the root environment."""

import numpy as np

from drnb.embed import embedder
from drnb.embed.pipeline import create_pipeline


def _run_pacmap(tmp_path, **options):
    pipeline = create_pipeline(
        embedder(
            "pacmap",
            params={
                "n_neighbors": 4,
                "random_state": 42,
                "num_iters": [2, 2, 2],
                "intermediate_snapshots": [0, 6],
            },
            **options,
        ),
        data_config={"drnb_home": tmp_path},
        plot=False,
    )

    return pipeline.run("toy")


def test_pacmap_snapshots_and_local_scaling_after_pca(tmp_path):
    # Above 100 features, PaCMAP searches for neighbors after reducing the input.
    data = np.random.default_rng(42).normal(size=(128, 101)).astype(np.float32)
    (tmp_path / "data").mkdir()
    np.save(tmp_path / "data/toy-data.npy", data)
    result = _run_pacmap(tmp_path)
    coords = result["coords"]
    assert result["version_info"]["package"] == "pacmap"
    assert coords.shape == (len(data), 2)
    assert np.isfinite(coords).all()
    assert not np.array_equal(coords, result["snapshots"]["it_0"])
    np.testing.assert_array_equal(coords, result["snapshots"]["it_6"])

    plain = _run_pacmap(tmp_path, local_scale=False)
    np.testing.assert_allclose(
        plain["snapshots"]["it_0"], result["snapshots"]["it_0"], atol=1e-6
    )
    assert np.isfinite(plain["coords"]).all()
    assert not np.allclose(plain["coords"], coords)
