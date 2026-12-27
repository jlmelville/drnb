"""Check the frozen UMAP runner through the public host and experiment store."""

from importlib.metadata import version

import numpy as np
from scipy.spatial.distance import cdist

from drnb.embed import embedder, get_coords
from drnb.embed.factory import create_single_embedder
from drnb.experiment import Experiment, read_experiment
from drnb.neighbors.compute import get_exact_neighbors

LEGACY = "umap0.5.12"


def test_versions_share_an_experiment_and_survive_reopen(tmp_path, monkeypatch):
    monkeypatch.setenv("DRNB_HOME", str(tmp_path))
    x = np.random.default_rng(42).normal(size=(96, 8)).astype(np.float32)
    (tmp_path / "data").mkdir()
    np.save(tmp_path / "data/toy-data.npy", x)
    get_exact_neighbors("toy", n_neighbors=24, metric="cosine", data=x)

    exp = Experiment(name="compare", datasets=["toy"], evaluations=["gs"])
    params = dict(metric="cosine", n_neighbors=8, n_epochs=30, random_state=42)
    for method in ("umap", LEGACY):
        exp.add_method(method, params=params)
    exp.add_method(
        "umap", name="modern", params=params | {"compatibility_layout": False}
    )
    exp.run()

    saved = read_experiment("compare")
    versions = saved.versions()
    assert versions[LEGACY] == {"package": "umap-learn", "version": "0.5.12"}
    assert (
        versions["umap"]
        == versions["modern"]
        == {
            "package": "umap-learn",
            "version": version("umap-learn"),
        }
    )
    assert saved.to_df().equals(exp.to_df())
    for method in ("umap", LEGACY, "modern"):
        coords = saved.result(method, "toy")["coords"]
        assert coords.shape == (len(x), 2) and np.isfinite(coords).all()
        np.testing.assert_array_equal(coords, exp.result(method, "toy")["coords"])
    assert not np.array_equal(
        saved.result("umap", "toy")["coords"], saved.result("modern", "toy")["coords"]
    )


def test_supplied_graph_and_start_reach_the_estimator():
    rng = np.random.default_rng(71)
    x = rng.normal(size=(64, 6))
    start = rng.normal(size=(len(x), 2)).astype(np.float32)
    # Only the supplied graph isolates the last point at the cutoff.
    distances = cdist(x, x)
    distances[-1, :-1] = distances[:-1, -1] = 100
    ids = np.argsort(distances, axis=1)[:, :8]
    dist = np.take_along_axis(distances, ids, axis=1)
    method = embedder(
        LEGACY,
        params=dict(
            precomputed_knn=(ids, dist),
            disconnection_distance=50,
            n_neighbors=8,
            n_epochs=1,
            random_state=42,
        ),
        precomputed_init=start,
    )
    coords = get_coords(create_single_embedder(method).embed(x))
    assert np.isnan(coords[-1]).all()
    # At epoch one no edges have been sampled yet.
    expected = 10 * (start - start.min(axis=0)) / np.ptp(start, axis=0)
    np.testing.assert_allclose(coords[:-1], expected[:-1], atol=1e-6)
    assert (ids >= 0).all() and np.isfinite(dist).all()
