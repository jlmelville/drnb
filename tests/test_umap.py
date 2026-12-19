"""Check the input geometry delivered to UMAP, before stochastic layout."""

import numpy as np
import pytest
from scipy.sparse import csr_matrix
from scipy.spatial.distance import cdist

from drnb.embed.context import EmbedContext, read_neighbors_with_ctx
from drnb.embed.umap import Umap


def test_square_features_and_distances_use_distinct_graphs(tmp_path):
    rng = np.random.default_rng(117)
    points = rng.normal(size=(24, 3))
    square = cdist(points, points).astype(np.float32)
    # A zero column keeps all Euclidean distances and removes the square shape.
    features = np.pad(square, ((0, 0), (0, 1)))
    ctx = EmbedContext("toy", "umap", drnb_home=tmp_path)

    def graph(x, context=None, **kwargs):
        params = dict(transform_mode="graph", n_neighbors=5, n_jobs=1, **kwargs)
        result = Umap(params=params).embed(x, ctx=context)
        return csr_matrix(result).toarray()

    reference = graph(features, metric="euclidean")
    np.testing.assert_allclose(graph(square, metric="euclidean"), reference)
    with pytest.warns(UserWarning, match="precomputed metric"):
        inferred = graph(square, ctx)
        supplied = graph(square, ctx, metric="precomputed")
        direct = graph(square, metric="precomputed")
    assert not np.allclose(reference, direct)
    np.testing.assert_allclose(inferred, direct)
    np.testing.assert_allclose(supplied, direct)


def test_umap_uses_requested_neighbor_options_for_every_dataset(tmp_path):
    model = Umap(
        use_precomputed_knn={"method": "sklearn", "cache": True},
        params={"n_neighbors": 5, "transform_mode": "graph", "n_jobs": 1},
    )
    rng = np.random.default_rng(7)
    for name in ("first", "second"):
        ctx = EmbedContext(name, "umap", drnb_home=tmp_path)
        x = rng.normal(size=(20, 4))
        model.embed(x, ctx)
        graph = read_neighbors_with_ctx("euclidean", 5, ctx, method="sklearn")
        assert graph is not None
        np.testing.assert_array_equal(graph.idx, cdist(x, x).argsort(axis=1)[:, :5])
