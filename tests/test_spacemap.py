from inspect import unwrap

import numpy as np
import pytest

from drnb.embed.spacemap import _spacemap_nbrs, _spacemap_non_nbrs
from drnb.rng import setup_rngn


@pytest.mark.parametrize("compiled", [False, True])
def test_distant_spacemap_pair_has_finite_gradients(compiled):
    # With two degrees of freedom the weight exp(-distance**2) rounds to zero.
    # Check the arithmetic even when fast-math doesn't cancel log(exp(x)).
    neighbors = _spacemap_nbrs if compiled else unwrap(_spacemap_nbrs)
    samples = _spacemap_non_nbrs if compiled else unwrap(_spacemap_non_nbrs)
    points = np.array([[40, 0.25], [0, 0]], dtype=np.float32)
    grads = np.zeros_like(points)
    neighbors(points, np.array([1]), np.array([0, 1, 1]), 2.0, grads)
    # Attraction clips on the first axis only.
    np.testing.assert_allclose(grads[0], [4, 0.5], atol=1e-6)

    grads.fill(0)
    samples(points, 8, np.array([1, 0]), setup_rngn(2), 2.0, grads)
    np.testing.assert_array_equal(grads, 0)
