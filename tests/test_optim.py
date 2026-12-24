"""Check momentum against updates expressed in terms of positions."""

import numpy as np
import pytest

from drnb.optim import Momentum, create_opt


def test_momentum_defaults_to_classical_velocity():
    opt = Momentum(1, 2, alpha=0.5, beta=0.75, decay_alpha=False)
    y = np.array([[2, -4]], dtype=np.float32)
    y = opt.opt(y, y, 0, 2)
    np.testing.assert_array_equal(y, [[1, -2]])
    np.testing.assert_array_equal(opt.opt(y, np.zeros_like(y), 1, 2), [[0.25, -0.5]])


@pytest.mark.parametrize("n_epochs", [1, 4])
def test_nesterov_extrapolates_every_step_from_current_gradient(n_epochs):
    opt = create_opt(
        1, "mom", dict(beta=0.75, nesterov=True, decay_alpha=True), learning_rate=0.5
    )
    y = np.array([[2, -4]], dtype=np.float32)
    previous = y.copy()
    for epoch in range(n_epochs):
        grads = y * np.array([[1, 0.5]], dtype=np.float32)
        rate = 0.5 * (1 - epoch / n_epochs)
        descent = y - rate * grads
        # The first step includes momentum, even for a single-epoch run.
        expected = descent + 0.75 * (descent - previous)
        y = opt.opt(y, grads, epoch, n_epochs)
        np.testing.assert_array_equal(y, expected)
        previous = descent
