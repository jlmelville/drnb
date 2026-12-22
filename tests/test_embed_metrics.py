"""Check which neighbors reach the fit, including after PCA reduction."""

from unittest.mock import patch

import numpy as np
import pytest
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA

from drnb.embed import embedder, ivhd, leopold, skmmds, spacemap
from drnb.embed.factory import create_single_embedder
from drnb.embed.pipeline import embed
from drnb.neighbors.compute import calculate_neighbors
from drnb.neighbors.nbrinfo import NearestNeighbors
from drnb.nnplugins import registry

MDS_METHODS = ("skmmds", "sikmmds", "rsikmmds", "mrsikmmds", "lcmmds")


@pytest.fixture
def points(monkeypatch, tmp_path):
    monkeypatch.setenv("DRNB_HOME", str(tmp_path))
    monkeypatch.setenv("DRNB_NN_PLUGINS_ROOT", str(tmp_path / "absent"))
    monkeypatch.setattr(registry, "_registry", None)
    # Row 0 is closest to row 1 in Euclidean distance and row 2 in cosine.
    return np.array([[1, 0], [1, 0.75], [4, 0.5], [0, 2]], dtype=np.float32)


def nearest_two(points, metric):
    distances = cdist(points, points, metric=metric)
    np.fill_diagonal(distances, np.inf)
    peers = distances.argsort(axis=1)[:, :2]
    return peers, np.take_along_axis(distances, peers, axis=1)


@pytest.mark.parametrize(
    "module, method",
    [(ivhd, "ivhd"), (ivhd, "xvhd"), (leopold, "leopold"), (spacemap, "spacemap")],
)
@pytest.mark.parametrize("metric", [None, "euclidean", "cosine"])
def test_metric_selects_graph(points, module, method, metric):
    params = dict(n_neighbors=2, n_epochs=2, init="rand")
    if metric is not None:
        params["metric"] = metric
    with patch.object(module, method, wraps=getattr(module, method)) as fit:
        embed(points, method, params)

    inputs = fit.call_args.kwargs
    peers, distances = nearest_two(points, metric or "euclidean")
    np.testing.assert_array_equal(inputs["knn_idx"], peers)
    if method in ("ivhd", "xvhd"):
        assert "knn_dist" not in inputs
    else:
        np.testing.assert_allclose(inputs["knn_dist"], distances, atol=1e-6)


@pytest.mark.parametrize("method", MDS_METHODS)
@pytest.mark.parametrize("pca", [None, 1])
def test_mds_fits_euclidean_distances(points, method, pca):
    params = dict(metric="euclidean", n_neighbors=2, n_epochs=2, init="rand", pca=pca)
    # Inspect the actual graph construction after any PCA neighbor recomputation.
    with patch.object(skmmds, "symmetrize_nn", wraps=skmmds.symmetrize_nn) as build:
        embed(points, method, params)

    idx, dist = build.call_args_list[0].args
    if pca is not None:
        points = PCA(n_components=pca).fit_transform(points)
    peers, distances = nearest_two(points, "euclidean")
    np.testing.assert_array_equal(idx, peers)
    np.testing.assert_allclose(dist, distances, atol=1e-6)


@pytest.mark.parametrize("method", MDS_METHODS)
def test_mds_rejects_incompatible_request_or_graph(points, method):
    with pytest.raises(ValueError, match="Euclidean.*cosine"):
        embed(points, method, dict(metric="cosine", pca=1))

    graph = calculate_neighbors(points, 3, metric="cosine", method="sklearn")
    model = create_single_embedder(embedder(method, precomputed_knn=graph))
    with pytest.raises(ValueError, match="Euclidean.*cosine"):
        model.embed(points)


def test_mds_keeps_supplied_euclidean_peers(points):
    # Use the next row, even where a different point is closer.
    peers = np.array([[1], [2], [3], [0]])
    distances = np.linalg.norm(points[:, None] - points[peers], axis=2)
    graph = NearestNeighbors(idx=peers, dist=distances)
    model = skmmds.Skmmds(
        params=dict(metric="l2", n_epochs=2, init="rand"), precomputed_knn=graph
    )
    with patch.object(skmmds, "symmetrize_nn", wraps=skmmds.symmetrize_nn) as build:
        model.embed(points)
    idx, dist = build.call_args_list[0].args
    np.testing.assert_array_equal(idx, peers)
    np.testing.assert_array_equal(dist, distances)
