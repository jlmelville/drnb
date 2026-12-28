import runpy
import sys
from pathlib import Path

import numpy as np
import pacmap
import pytest

sys.path.append(str(Path(__file__).parent.parent))
from localscale import locally_scaled_neighbors
from neighbor_pairs import _repair_self_neighbors, create_neighbor_pairs, make_pacmap
from pacmap.pacmap import compute_nearest_neighbors


@pytest.fixture
def fit():
    runner = runpy.run_path(str(Path(__file__).parents[1] / "drnb-plugin-run.py"))
    return runner["_fit"]


@pytest.mark.parametrize("model", [pacmap.PaCMAP, pacmap.LocalMAP])
@pytest.mark.parametrize(
    "iterations, requested, expected",
    [
        (5, [0, 5], [0, 5, 205]),
        ((2, 2, 2), [1, 3, 6], [1, 3, 6]),
        ((2, 2, 2), None, [0, 6]),
        (300, None, [0, 10, 30, 60, 100, 120, 140, 170, 200, 250, 300, 350, 450, 500]),
    ],
)
def test_snapshots_follow_the_schedule(fit, model, iterations, requested, expected):
    embedder = model(
        n_neighbors=4, num_iters=iterations, intermediate=requested is None
    )
    data = np.random.default_rng(7).standard_normal((60, 5)).astype(np.float32)
    coords, snaps = fit(embedder, data, None, requested)
    assert coords is embedder.embedding_
    assert list(snaps) == [f"snap_{i}" for i in expected]
    np.testing.assert_array_equal(coords, snaps[f"snap_{expected[-1]}"])
    if requested == [1, 3, 6]:
        np.testing.assert_array_equal(snaps["snap_1"], embedder.intermediate_states[1])


@pytest.mark.parametrize("steps", [[], [-1], [1, 1], [5, 4], [7], [1.5], [True]])
def test_invalid_snapshots(fit, steps):
    model = pacmap.PaCMAP(num_iters=(2, 2, 2))
    with pytest.raises(ValueError, match="intermediate_snapshots"):
        fit(model, np.empty((0, 0)), None, steps)


def test_plain_neighbors_without_precomputed_pairs():
    data = np.random.default_rng(271).standard_normal((40, 5)).astype(np.float32)
    model = make_pacmap(
        local_scale=False, n_neighbors=4, random_state=42, num_iters=(2, 2, 2)
    )
    model.fit(data)

    distances = np.linalg.norm(data[:, None] - data[None, :], axis=2)
    expected = distances.argsort(axis=1)[:, 1:5]
    actual = model.pair_neighbors[:, 1].reshape(len(data), 4)
    np.testing.assert_array_equal(np.sort(actual), np.sort(expected))


@pytest.mark.parametrize(
    "model, scaled",
    [(pacmap.PaCMAP, True), (pacmap.PaCMAP, False), (pacmap.LocalMAP, True)],
)
def test_duplicate_after_pca_keeps_the_other_row(model, scaled):
    data = np.random.default_rng(42).normal(size=(128, 101)).astype(np.float32)
    data[-1] = data[4]
    embedder = make_pacmap(
        model=model, local_scale=scaled, random_state=42, num_iters=(2, 2, 2)
    )
    embedder.fit(data)
    peers = embedder.pair_neighbors[:, 1].reshape(len(data), -1)
    assert not np.any(peers == np.arange(len(data))[:, None])
    assert peers[4, 0] == 127
    assert peers[127, 0] == 4


@pytest.mark.parametrize("metric", ["euclidean", "manhattan", "angular"])
def test_repaired_distances_match_the_returned_peers(metric):
    data = np.random.default_rng(12).normal(size=(80, 8)).astype(np.float32)
    data[-2:] = data[0]
    tree, ids, distances = compute_nearest_neighbors(data, 10, metric, "faiss", 42)
    _repair_self_neighbors(tree, data, ids, distances, metric)
    assert not np.any(ids == np.arange(len(data))[:, None])
    assert set(ids[79, :2]) == {0, 78}
    if metric == "angular":
        data /= np.linalg.norm(data, axis=1, keepdims=True)
    expected = np.linalg.norm(
        data[:, None] - data[ids], ord=1 if metric == "manhattan" else 2, axis=2
    )
    # Compare squared chord distances to avoid amplifying roundoff near zero.
    np.testing.assert_allclose(distances**2, expected**2, atol=1e-6, rtol=1e-6)


def test_create_neighbor_pairs():
    """Test create_neighbor_pairs function with a small example."""
    # Create a simple 4x3 neighbor index array (4 points, 3 neighbors each including self)
    nbr_idx = np.array(
        [
            [0, 1, 2],  # neighbors of point 0: self, 1, 2
            [0, 1, 3],  # tied peer precedes self
            [2, 0, 3],  # neighbors of point 2: self, 0, 3
            [3, 1, 2],  # neighbors of point 3: self, 1, 2
        ]
    )

    # Create pairs using 2 neighbors (excluding self)
    pairs = create_neighbor_pairs(nbr_idx, n_neighbors=2)

    # Expected pairs (each point paired with its non-self neighbors)
    expected_pairs = np.array(
        [
            [0, 1],
            [0, 2],
            [1, 0],
            [1, 3],
            [2, 0],
            [2, 3],
            [3, 1],
            [3, 2],
        ]
    )

    # Test shape and content
    assert pairs.shape == (8, 2), "Incorrect shape of output pairs"
    assert np.array_equal(pairs, expected_pairs), "Incorrect pair content"

    # Verify no self-pairs exist in output
    assert not np.any(pairs[:, 0] == pairs[:, 1]), "Self-pairs found in output"


def test_create_neighbor_pairs_invalid_input():
    """Test create_neighbor_pairs with invalid inputs."""
    # Test with n_neighbors larger than input width
    nbr_idx = np.array([[0, 1], [1, 0]])
    with pytest.raises(ValueError, match="neighbor count must fit"):
        create_neighbor_pairs(nbr_idx, n_neighbors=3)


def test_scaled_pairs_keep_the_neighbor_selected_by_fractional_scales():
    x = np.array([0, 1, 3, 5, 11, 17])
    distances = np.abs(x[:, None] - x)
    idx = np.argsort(distances, axis=1)[:, :5]
    scaled, _ = locally_scaled_neighbors(
        idx, np.take_along_axis(distances, idx, axis=1), l=3, scale_from=1, scale_to=3
    )
    pairs = create_neighbor_pairs(scaled, 2)
    np.testing.assert_array_equal(pairs[pairs[:, 0] == 3, 1], [2, 4])
