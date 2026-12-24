import runpy
import sys
from pathlib import Path

import numpy as np
import pacmap
import pytest

sys.path.append(str(Path(__file__).parent.parent))
from localscale import locally_scaled_neighbors
from neighbor_pairs import create_neighbor_pairs, make_pacmap


@pytest.mark.parametrize("model", [pacmap.PaCMAP, pacmap.LocalMAP])
@pytest.mark.parametrize("iterations, final", [(5, 205), ((2, 2, 2), 6)])
def test_snapshots_include_the_end_of_all_phases(model, iterations, final):
    runner = runpy.run_path(str(Path(__file__).parents[1] / "drnb-plugin-run.py"))
    requested = [0, 5]
    embedder = model(
        n_neighbors=4, num_iters=iterations, intermediate_snapshots=requested
    )
    steps = runner["_configure_snapshots"](embedder, requested)
    assert steps == [0, 5, final]
    assert requested == [0, 5]
    data = np.random.default_rng(7).standard_normal((60, 5)).astype(np.float32)
    snapshots = embedder.fit_transform(data)
    np.testing.assert_array_equal(snapshots[-1], embedder.embedding_)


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
