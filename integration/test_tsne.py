"""Exercise the t-SNE affinity request through the host and the locked runner."""

import numpy as np
import pytest

from drnb.embed import embedder
from drnb.embed.pipeline import create_pipeline
from drnb.neighbors.compute import get_exact_neighbors


@pytest.fixture
def features(tmp_path):
    x = np.random.default_rng(107).normal(size=(120, 6)).astype(np.float32)
    (tmp_path / "data").mkdir()
    np.save(tmp_path / "data/toy-data.npy", x)
    return x


def _tsne(**params):
    return embedder(
        "tsne",
        params={
            "random_state": 42,
            "n_jobs": 1,
            "early_exaggeration_iter": 4,
            "n_iter": 4,
            **params,
        },
    )


@pytest.mark.parametrize(
    ("width", "source"), [(None, "features"), (4, "features"), (91, "supplied graph")]
)
def test_uniform_neighborhood_survives_cache_selection(
    tmp_path, features, caplog, width, source
):
    if width is not None:
        get_exact_neighbors("toy", width, data=features, drnb_home=tmp_path)
    runs = []
    for k in (15, 30):
        pipeline = create_pipeline(
            _tsne(affinity="uniform", n_neighbors=k),
            data_config={"drnb_home": tmp_path},
            plot=False,
            verbose=True,
        )
        with caplog.at_level("INFO"):
            coords = pipeline.run("toy")["coords"]
        assert np.isfinite(coords).all()
        assert f"Uniform with {k} nonself neighbors from {source}" in caplog.text
        runs.append(coords)
    # The same seed and start used to produce identical fits for both requests.
    assert not np.allclose(*runs)


def test_annealing_accepts_a_rescaled_start_without_a_cache(tmp_path, features, caplog):
    pipeline = create_pipeline(
        [
            "pca",
            embedder("rescale", params={"max_coord": 40}),
            _tsne(anneal_exaggeration=True),
        ],
        data_config={"drnb_home": tmp_path},
        plot=False,
        verbose=True,
    )
    with caplog.at_level("INFO"):
        coords = pipeline.run("toy")["coords"]
    assert coords.shape == (len(features), 2)
    assert np.isfinite(coords).all()
    assert "PerplexityBasedNN with 90 nonself neighbors from features" in caplog.text
    assert "Initial embedding standard deviation" in caplog.text
