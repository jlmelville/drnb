"""Check sampled updates for stochastic MDS."""

import numpy as np

from drnb.embed.smmds import snmds


def test_snmds_skips_only_samples_with_zero_total_input_distance():
    # Row 0 draws row 4 three times. Their indices differ but their features
    # coincide. Other rows still have distances to match during this epoch.
    x = np.repeat(np.array([[0, 0, 0], [1, 2, 3]], dtype=np.float32), 6, axis=0)
    init = np.random.default_rng(7).normal(size=(len(x), 2)).astype(np.float32)
    coords = snmds(x, init=init, n_epochs=1, n_samples=3, random_state=42)
    assert np.isfinite(coords).all()
    assert not np.allclose(coords, init - init.mean(axis=0))


def test_snmds_self_draws_do_not_create_distances_between_identical_rows():
    x = np.ones((12, 3), dtype=np.float32)
    init = np.random.default_rng(7).normal(size=(len(x), 2)).astype(np.float32)
    coords = snmds(x, init=init, n_epochs=1, n_samples=3, random_state=42)
    np.testing.assert_allclose(coords, init - init.mean(axis=0), atol=1e-6)
