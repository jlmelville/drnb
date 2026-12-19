import numpy as np
import pytest

from drnb.eval.globalscore import GlobalScore, global_loss


def test_global_score_uses_the_span_of_the_embedding():
    axes = np.diag([3.0, 2.0, 1.0])
    x = np.vstack([axes, -axes])
    score = GlobalScore()
    # PCA loses only the third axis. Repeating the first loses both others.
    assert score.evaluate(x, x[:, :2]).value == pytest.approx(1.0)
    repeated = x[:, [0, 0]] + 5
    assert score.evaluate(x, repeated).value == pytest.approx(np.exp(-4))
    assert global_loss(x, np.zeros_like(repeated)) == pytest.approx(28 / 18)


def test_global_score_is_undefined_when_pca_reconstructs_the_input():
    coords = np.random.default_rng(42).normal(size=(40, 2))
    x = np.column_stack((coords, coords))
    assert np.isnan(GlobalScore().evaluate(x, coords).value)
