"""Exercise the t-SNE affinity request through the host and the locked runner."""

import numpy as np
import pytest

from drnb.embed import embedder
from drnb.embed.pipeline import create_pipeline
from drnb.io.pipeline import create_data_pipeline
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


def test_csv_features_keep_their_prepared_graph(tmp_path, features, caplog):
    create_data_pipeline("csv", drnb_home=tmp_path).run("table", features)
    get_exact_neighbors("table", 91, data=features, drnb_home=tmp_path)
    pipeline = create_pipeline(
        _tsne(), data_config={"drnb_home": tmp_path}, plot=False, verbose=True
    )
    with caplog.at_level("INFO"):
        coords = pipeline.run("table")["coords"]
    assert np.isfinite(coords).all()
    assert "90 nonself neighbors from supplied graph" in caplog.text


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
        result = pipeline.run("toy")
    assert [v["package"] for v in result["version_info"]] == [
        "scikit-learn",
        "drnb",
        "openTSNE",
    ]
    coords = result["coords"]
    assert coords.shape == (len(features), 2)
    assert np.isfinite(coords).all()
    assert "PerplexityBasedNN with 90 nonself neighbors from features" in caplog.text
    assert "Initial embedding standard deviation" in caplog.text


def test_plugin_version_survives_a_final_host_step_and_reopen(
    tmp_path, features, monkeypatch
):
    from drnb.experiment import Experiment, read_experiment

    monkeypatch.setenv("DRNB_HOME", str(tmp_path))
    exp = Experiment(name="chain", datasets=["toy"])
    exp.add_method([_tsne(), "rescale"], name="scaled")
    exp.run()
    saved = read_experiment("chain")
    versions = saved.versions()["scaled"]
    assert versions == saved.result("scaled", "toy")["version_info"]
    assert [v["package"] for v in versions] == ["openTSNE", "drnb"]
    assert versions[0]["version"] not in ("", "unknown")
