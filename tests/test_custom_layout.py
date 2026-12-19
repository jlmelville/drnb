"""Contracts for the Euclidean custom optimizer."""

import numpy as np
import pytest

from drnb.embed.pipeline import embed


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
