"""Contracts for the Euclidean custom optimizer."""

import numpy as np
import pytest

from drnb.embed.pipeline import embed
from drnb.embed.umap.htumap import HTUMAP, htumap_grad_coeff_attr
from drnb.embed.umap.negtsne import NegTSNE, negtsne_epoch_func
from drnb.embed.umap.pacumap import PacUMAP
from drnb.rng import setup_rng


@pytest.mark.filterwarnings("error:compatibility_layout was not set:FutureWarning")
def test_zero_repulsion_leaves_only_attractive_updates():
    # Starts span [0, 10] on each axis. With a=b=1 and alpha <= 0.25,
    # each attraction moves at most halfway towards the other point.
    x = np.random.default_rng(17).normal(size=(18, 4))
    y = embed(
        x,
        "umap2",
        params=dict(
            a=1.0,
            b=1.0,
            repulsion_strength=0.0,
            learning_rate=0.25,
            init="random",
            n_neighbors=5,
            random_state=1,
            n_jobs=1,
            n_epochs=8,
        ),
    )
    assert np.all((y >= 0) & (y <= 10))


def test_heavy_tail_attraction_uses_precision():
    x = np.random.default_rng(22).normal(size=(12, 3))
    a, b = 0.5, 2.0
    model = HTUMAP(
        a=a, b=b, n_neighbors=3, random_state=7, init="random", n_jobs=1, n_epochs=1
    ).fit(x)

    # The coefficient multiplies the displacement in the descent direction.
    def loss(distance):
        return a * np.log1p(b / a * distance**2)

    r, h = 2.0, 1e-5
    descent = (loss(r - h) - loss(r + h)) / (2 * h)
    step = htumap_grad_coeff_attr(r**2, model.get_gradient_args()) * r
    assert step == pytest.approx(descent, rel=1e-8)


@pytest.mark.parametrize("layout", [HTUMAP, PacUMAP])
def test_repulsion_strength_scales_only_the_repulsive_gradient(layout):
    x = np.random.default_rng(22).normal(size=(12, 3))
    a, b = 0.5, 2.0
    model = layout(
        a=a, b=b, n_neighbors=3, random_state=7, init="random", n_jobs=1, n_epochs=1
    ).fit(x)

    def repulsive_loss(distance):
        if layout is HTUMAP:
            w = (1 + b / a * distance**2) ** -a
            return -np.log(1.001 - w)
        return 1 / (2 + distance**2)

    r, h = 2.0, 1e-5
    descent = (repulsive_loss(r - h) - repulsive_loss(r + h)) / (2 * h)
    attraction = model.custom_attr_func(r**2, model.get_gradient_args())
    for strength in (1.0, 0.0, 2.5):
        model.repulsion_strength = strength
        args = model.get_gradient_args()
        step = model.custom_rep_func(r**2, args) * r
        assert step == pytest.approx(strength * descent, rel=1e-8)
        assert model.custom_attr_func(r**2, args) == attraction


@pytest.mark.parametrize(
    "option, reason",
    [
        ({"output_metric": "manhattan"}, "Euclidean output"),
        ({"densmap": True}, "densMAP"),
        ({"output_dens": True}, "density output"),
        ({"compatibility_layout": False}, "classic SGD"),
        ({"optimizer": "adam"}, "classic SGD"),
    ],
)
def test_custom_umap_rejects_unsupported_layouts(option, reason):
    x = np.random.default_rng(19).normal(size=(12, 3))
    params = dict(n_neighbors=4, n_epochs=2, random_state=1, n_jobs=1)
    with pytest.raises(ValueError, match=reason):
        embed(x, "negumap", params=params | option)


def test_short_verbose_layout_matches_quiet_layout():
    x = np.random.default_rng(15).normal(size=(12, 3))
    params = dict(n_neighbors=4, n_epochs=4, init="random", random_state=7, n_jobs=1)
    quiet = embed(x, "umap2", params=params)
    verbose = embed(x, "umap2", params=params | {"verbose": True})
    np.testing.assert_array_equal(verbose, quiet)


def test_negtsne_separates_coincident_points_without_changing_shared_weights():
    # The public initializer jitters duplicates. Start at the epoch where
    # two distinct points coincide and the one negative draw selects row 1.
    coords = np.zeros((2, 2), dtype=np.float32)
    model = NegTSNE()
    args = model.get_gradient_args()
    negtsne_epoch_func(
        head_embedding=coords,
        tail_embedding=coords,
        head=np.array([0]),
        tail=np.array([1]),
        n_vertices=2,
        epochs_per_sample=np.array([1.0]),
        rng_state=setup_rng(1),
        dim=2,
        move_other=True,
        epochs_per_negative_sample=np.array([0.5]),
        epoch_of_next_negative_sample=np.array([0.5]),
        epoch_of_next_sample=np.array([1.0]),
        n=1,
        alpha=0.5,
        grad_coeff_attr=model.custom_attr_func,
        grad_coeff_rep=model.custom_rep_func,
        grad_args=args,
    )
    np.testing.assert_array_equal(coords, [[2, 2], [0, 0]])
    assert args.gamma == 0
