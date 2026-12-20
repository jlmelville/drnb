import numpy as np
import pytest

from drnb.eval.astress import approx_stress
from drnb.eval.base import evaluate_embedding
from drnb.eval.factory import create_evaluators
from drnb.eval.stress import stress


def test_stress_divides_the_pair_sum_by_the_number_of_points():
    points = np.array([[0.0], [1.0], [3.0], [6.0]])
    # Six squared errors, four observations.
    assert stress(points, np.zeros_like(points)) == pytest.approx(np.sqrt(84 / 4))


def test_sampled_stress_sums_draws_before_averaging_over_rows():
    points = np.array([[0.0], [1.0], [3.0], [6.0]])
    coords = np.arange(4.0)[:, None]
    # Seed 42 draws [0, 0], [3, 3], [3, 3], [3, 0]. Repeats count twice
    # and self draws contribute zero, giving row sums of 0, 18, 8 and 9.
    assert approx_stress(points, coords, n_samples=2) == pytest.approx(np.sqrt(35 / 4))


def test_astress_reuses_the_standalone_draws_by_default():
    points = np.random.default_rng(7).normal(size=(16, 4))
    coords = points[:, :2].copy()
    expected = approx_stress(points, coords)
    evaluators = create_evaluators("astress")
    for _ in range(2):
        (result,) = evaluate_embedding(evaluators, points, {"coords": coords})
        assert result.value == pytest.approx(expected)


@pytest.mark.parametrize("score", [stress, approx_stress])
def test_stress_requires_corresponding_rows(score):
    with pytest.raises(ValueError, match="same number of rows"):
        score(np.ones((4, 3)), np.zeros((5, 2)))


def test_zero_samples_cannot_report_perfect_stress():
    with pytest.raises(ValueError, match="At least one sample"):
        approx_stress(np.arange(4.0)[:, None], np.zeros((4, 2)), n_samples=0)
