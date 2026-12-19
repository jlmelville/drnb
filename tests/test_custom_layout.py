"""Contracts for the Euclidean custom optimizer."""

import numpy as np
import pytest

from drnb.embed.pipeline import embed
from drnb.embed.umap.htumap import HTUMAP, htumap_grad_coeff_attr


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


@pytest.mark.parametrize(
    "option, reason",
    [
        ({"output_metric": "manhattan"}, "Euclidean output"),
        ({"densmap": True}, "densMAP"),
        ({"output_dens": True}, "density output"),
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
