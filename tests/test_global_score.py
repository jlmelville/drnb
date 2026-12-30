import numpy as np
import pytest

from drnb.eval.globalscore import GlobalScore, global_loss, global_score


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


def test_float32_translation_preserves_global_score_and_identity_loss():
    rng = np.random.default_rng(42)
    x = rng.integers(-10, 11, (50_000, 3)).astype(np.float32)
    y = rng.standard_normal((len(x), 2)).astype(np.float32)
    # The offset changes neither the geometry nor the precision of these integers.
    shifted = x + np.float32(100_000)
    assert global_score(shifted, y) == pytest.approx(global_score(x, y), abs=1e-5)
    assert global_loss(shifted, shifted) == pytest.approx(0, abs=1e-8)


def test_global_score_keeps_float32_tolerance_for_nearly_exact_pca():
    axes = np.diag(np.array([3, 2, 0.0001], dtype=np.float32))
    x = np.vstack([axes, -axes])
    assert np.isnan(global_score(x, x[:, :2]))
