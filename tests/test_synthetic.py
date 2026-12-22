"""Ground truth, sampling and row alignment for drnb.synthetic."""

import numpy as np
import pandas as pd
import pytest
from scipy.spatial.distance import cdist, pdist
from sklearn.datasets import make_s_curve, make_swiss_roll

import drnb.synthetic as syn
from drnb.io.dataset import read_dataset
from drnb.io.pipeline import create_data_pipeline
from drnb.plot.palette import prepare_colors


def test_tree_attachments_survive_shuffle_and_pipeline(tmp_path):
    # With drift alone each path is straight. Extrapolate one step to find
    # its attachment independently of the reported parent and step.
    x, target = syn.tree(d=4, branches=6, per=13, step_scale=0, noise=0)
    writer = create_data_pipeline("npy", target_export="feather", drnb_home=tmp_path)
    writer.run("tree", x, target=target)
    data, labels = read_dataset("tree", drnb_home=tmp_path)
    assert isinstance(labels, pd.DataFrame)
    pd.testing.assert_frame_equal(labels, target.reset_index())
    colors, _ = prepare_colors(labels, None)
    np.testing.assert_array_equal(colors, target.branch)
    np.testing.assert_array_equal(data, x)
    assert x.shape == (78, 4)
    ordered = target.sort_values(["branch", "step"])
    paths = x[ordered.index].reshape(6, 13, 4)
    for branch, path in enumerate(paths):
        group = ordered[ordered.branch == branch]
        np.testing.assert_array_equal(group["step"], np.arange(13))
        origins = group[["parent", "attachment_step"]].drop_duplicates()
        assert len(origins) == 1
        parent, step = origins.iloc[0]
        if branch:
            assert 0 <= parent < branch and 6 <= step < 13
            origin = paths[parent, step]
        else:
            assert parent == step == -1
            origin = np.zeros(4)
        np.testing.assert_allclose(2 * path[0] - path[1], origin, atol=2e-7)


@pytest.mark.parametrize(
    "generate", [syn.random_walk, syn.gaussian_mixture, syn.scurve]
)
def test_seeded_calls_are_local_and_repeatable(generate):
    # Check the legacy process-wide RNG that a stray np.random call would advance.
    before = np.random.get_state()  # noqa: NPY002
    x, target = generate(21)
    y, again = generate(21)
    np.testing.assert_array_equal(x, y)
    pd.testing.assert_frame_equal(target, again)
    assert not np.array_equal(x, generate(21, seed=17)[0])
    np.testing.assert_equal(np.random.get_state(), before)  # noqa: NPY002


def test_walk_resets_and_jumps_do_not_accumulate():
    x, target = syn.random_walk(4, 3, walks=2, seed=42)
    rng = np.random.RandomState(42)
    increments = rng.standard_normal((2, 4, 3))
    np.testing.assert_array_equal(x.reshape(2, 4, 3), increments.cumsum(axis=1))
    np.testing.assert_array_equal(target.walk_id, [0] * 4 + [1] * 4)
    np.testing.assert_array_equal(target.step, [0, 1, 2, 3] * 2)
    jumps, labels = syn.random_jump(4, 3, walks=2, seed=42)
    pd.testing.assert_frame_equal(labels, target)
    np.testing.assert_allclose(jumps - x, rng.standard_normal(x.shape) * np.sqrt(3))


def test_orthogonal_steps_and_diagonal_simplex_hub():
    x, t = syn.ortho_curve(8)
    np.testing.assert_array_equal(x[0], 0)
    np.testing.assert_array_equal(np.diff(x, axis=0), np.eye(7, 8))
    np.testing.assert_array_equal(t.step, np.arange(8))

    x, t = syn.simplex(20)
    np.testing.assert_array_equal(x, np.diag(t.diagonal))
    np.testing.assert_array_equal(np.linalg.norm(x, axis=1), t.radius)
    distances = cdist(x, x)
    np.fill_diagonal(distances, np.inf)
    hub = t.radius.idxmin()
    assert (distances.argmin(axis=1) == hub).sum() == 19


def test_parameterized_gaussians():
    x, _ = syn.gaussian(7, 4)
    long, _ = syn.gaussian(7, 4, elongated=True)
    np.testing.assert_allclose(long * [1, 2, 3, 4], x)
    x, t = syn.gaussian_clusters(3, (2, 4, 3), centers=(0, 10, 50), spreads=0)
    np.testing.assert_array_equal(x[:, 0], np.repeat([0, 10, 50], 3))
    np.testing.assert_array_equal(x[:, 1:], 0)
    np.testing.assert_array_equal(t.dimension, np.repeat([2, 4, 3], 3))
    x, _ = syn.gaussian_clusters(4, (1, 2), centers=(0, 0), spreads=(1, 50))
    np.testing.assert_array_equal(x[:4, 1], 0)
    reference, _ = syn.gaussian_clusters(4, (1, 2), centers=(0, 0))
    np.testing.assert_allclose(x[4:], reference[4:] * 50)


def test_parallel_and_background_clusters():
    x, t = syn.parallel_clusters(5, noise=0)
    np.testing.assert_array_equal(x[:, 0] - x[:, 1], 2 * t.cluster)
    np.testing.assert_array_equal(x.mean(axis=1), t.step)
    x, t = syn.embdensity(10, per=3, spread=0)
    assert np.all(np.abs(x[t.cluster == 0]) <= 5)
    np.testing.assert_array_equal(x[t.cluster > 0, 1], [2.5] * 3 + [-2.5] * 3)


def test_ordered_means_and_density_labels():
    x, t = syn.gauss_line(100, 5, spread=0)
    np.testing.assert_allclose(np.linalg.norm(x, axis=1), 6 * t.cluster, rtol=1e-6)
    assert np.linalg.matrix_rank(x) == 1

    # Independent rounding of the eight sizes would lose a row.
    x, t = syn.blobs_density(1_000, 4)
    assert x.shape == (1_000, 4)
    groups = t.groupby("cluster")
    np.testing.assert_array_equal(groups.size(), groups.first()["size"])
    np.testing.assert_allclose(groups.first()["spread"], np.geomspace(0.25, 5, 8))
    assert x[t.cluster == 0].std(axis=0).max() < x[t.cluster == 7].std(axis=0).min()


def test_scaling_mixture_reuses_centers_across_sample_sizes():
    small, labels = syn.gaussian_mixture(20, 3, clusters=3, spread=0)
    large, target = syn.gaussian_mixture(50, 3, clusters=3, spread=0)
    centers = np.random.default_rng(0).normal(0, 6, (3, 3)).astype(np.float32)
    np.testing.assert_array_equal(small, centers[labels.cluster])
    np.testing.assert_array_equal(large, centers[target.cluster])


def test_rare_hierarchy_families_and_midpoints():
    x, t = syn.hierarchy(5_000, 8)
    assert set(t.cluster) == set(range(24))
    np.testing.assert_array_equal(t.rare, t.cluster >= 20)
    info = (
        t[["cluster", "family", "other_family"]]
        .drop_duplicates()
        .sort_values("cluster")
    )
    np.testing.assert_array_equal(
        info.family, [i // 4 for i in range(20)] + [0, 3, 1, 2]
    )
    np.testing.assert_array_equal(info.other_family, [-1] * 22 + [2, 4])
    families = np.random.default_rng(0).normal(0, 10, (5, 8))
    for cluster, a, b in [(22, 1, 2), (23, 2, 4)]:
        center = x[t.cluster == cluster].mean(axis=0)
        np.testing.assert_allclose(center, (families[a] + families[b]) / 2, atol=3)


def test_balanced_hierarchy_labels_and_leaf_sizes():
    x, t = syn.balanced_hierarchy(4, 7, widths=(2, 3, 2))
    assert x.shape == (48, 7)
    assert t.nunique().tolist() == [2, 6, 12]
    assert t.iloc[-1].tolist() == ["1", "1_2", "1_2_1"]
    assert (t.micro_label.value_counts() == 4).all()
    assert np.linalg.norm(x[0] - x[1]) < np.linalg.norm(x[0] - x[24])


@pytest.mark.parametrize(
    ("generator", "reference", "angle"),
    [(syn.scurve, make_s_curve, "t"), (syn.swissroll, make_swiss_roll, "phi")],
)
def test_rolled_sheets_keep_clean_coordinates(generator, reference, angle):
    x, target = generator(48, noise=0.3, seed=7)
    noisy, t = reference(48, noise=0.3, random_state=7)
    clean, _ = reference(48, random_state=7)
    np.testing.assert_array_equal(x, noisy.astype(np.float32))
    np.testing.assert_array_equal(target[angle], t)
    np.testing.assert_array_equal(target.height, clean[:, 1])
    np.testing.assert_array_equal(
        target.band.iloc[t.argsort()], np.repeat(np.arange(8), 6)
    )


def test_unrolling_and_hole_mask():
    x, t = syn.swissroll(50, height=10, noise=0)
    phi = t.phi.to_numpy()
    np.testing.assert_allclose(x[:, 1], t.height)
    assert t.height.between(0, 10).all()
    # Integrate the spiral speed independently of its closed form.
    u = np.linspace(0, phi, 1001)
    np.testing.assert_allclose(
        t.arc_length, np.trapezoid(np.hypot(1, u), u, axis=0), rtol=1e-6
    )
    full, target = syn.scurve(500, noise=0.2)
    cut, labels = syn.scurve(500, noise=0.2, hole=True)
    keep = np.sum((full - [0, 1, 0]) ** 2, axis=1) > 0.3
    assert 0 < len(cut) < len(full)
    np.testing.assert_array_equal(cut, full[keep])
    pd.testing.assert_frame_equal(labels, target[keep].reset_index(drop=True))


def test_torus_angles_and_isometric_lift():
    x, t = syn.torus(32, 7, noise=0)
    width = 3 + np.cos(t.v)
    xyz = np.column_stack((width * np.cos(t.u), width * np.sin(t.u), np.sin(t.v)))
    np.testing.assert_allclose(pdist(x), pdist(xyz), atol=5e-7)
    np.testing.assert_array_equal(t.band, np.floor(4 * t.u / np.pi))


def test_link_and_unlink_differ_by_one_translation():
    x, t = syn.linked_rings(8)
    y, labels = syn.linked_rings(8, linked=False)
    pd.testing.assert_frame_equal(t, labels)
    np.testing.assert_array_equal(x[:, 1:], y[:, 1:])
    np.testing.assert_allclose(y[:, 0] - x[:, 0], 2 * t.ring)
    # Ring two crosses the first ring's plane once inside and once outside.
    np.testing.assert_allclose(x[[8, 12]], [[2, 0, 0], [0, 0, 0]], atol=1e-15)


def test_outer_ring_and_two_linked_planes():
    x, t = syn.rings(100, 3, noise=0)
    outer = t.ring == 2
    np.testing.assert_array_equal(x[t.ring == 0, 2], 0)
    np.testing.assert_array_equal(x[t.ring == 1, 1], 0)
    np.testing.assert_array_equal(x[outer, 2], 0.5)
    np.testing.assert_allclose(
        np.linalg.norm(x[outer, :2] - [0.5, 0], axis=1), 4, rtol=1e-6
    )


def test_circles_and_closed_curves():
    centers, t = syn.circle(7)
    x, labels = syn.circle_clusters(7, per=3, spread=0)
    np.testing.assert_array_equal(x, centers[labels.cluster])
    np.testing.assert_array_equal(labels.theta, np.repeat(t.theta, 3))
    x, t = syn.helix(48, winds=3)
    np.testing.assert_allclose(x[:, 2], np.sin(3 * t.u))
    np.testing.assert_allclose(np.linalg.norm(x[:, :2], axis=1), 2 + np.cos(t.v))
    x, t = syn.trefoil(12)
    np.testing.assert_allclose(x[0], [0, -1, 0])
    np.testing.assert_allclose(x[:, 2], -np.sin(3 * t.theta))


def test_grid_and_polynomial_notebook_coordinates():
    x, t = syn.grid(3, d=3)
    np.testing.assert_array_equal(x[:3], [[1, 1, 0], [2, 1, 0], [3, 1, 0]])
    assert t.color.iloc[[0, 2, 8]].tolist() == ["#140000", "#14FF00", "#14FFFF"]
    x, t = syn.curve2d(noise=0)
    assert x.shape == (1450, 2)
    np.testing.assert_array_equal(t.t, x[:, 0])
    np.testing.assert_allclose(x[[50, 350, 750, 1150, 1350], 1], 0, atol=1e-9)


def test_uniform_volume_and_surface():
    x, t = syn.ball(100, 5, radius=2)
    np.testing.assert_allclose(np.linalg.norm(x, axis=1), t.radius)
    np.testing.assert_allclose(
        (t.radius / 2) ** 5, np.random.default_rng(0).random(100)
    )
    x, _ = syn.sphere(100, 5, radius=2)
    np.testing.assert_allclose(np.linalg.norm(x, axis=1), 2)
    x, t = syn.cube(100, 5)
    assert np.all((0 <= x) & (x < 1))
    np.testing.assert_allclose(np.linalg.norm(x - 0.5, axis=1), t.radius)


@pytest.mark.parametrize("sampling", ["anchormap", "drnb"])
def test_nested_sphere_radii_and_counts(sampling):
    x, t = syn.spheres(7, per=9, big=23, inner=2, sampling=sampling)
    np.testing.assert_array_equal(np.bincount(t.sphere), [9, 9, 23])
    np.testing.assert_allclose(np.linalg.norm(x[t.sphere == 2], axis=1), 25, rtol=1e-6)
    np.testing.assert_array_equal(t.radius, np.where(t.sphere == 2, 25, 5))
    if sampling == "drnb":
        np.testing.assert_array_equal(t.sphere, np.repeat([0, 1, 2], [9, 9, 23]))


def test_reject_invalid_parameters():
    with pytest.raises(ValueError, match="per"):
        syn.tree(per=0)
    with pytest.raises(ValueError, match="spread"):
        syn.gaussian_clusters(spreads=(1, -1))
    with pytest.raises(ValueError, match="at least 3"):
        syn.torus(5, 2)
