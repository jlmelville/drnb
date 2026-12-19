import numpy as np
import pytest

from drnb.eval.astress import approx_stress
from drnb.eval.stress import stress


def test_stress_divides_the_pair_sum_by_the_number_of_points():
    points = np.array([[0.0], [1.0], [3.0], [6.0]])
    # Six squared errors, four observations.
    assert stress(points, np.zeros_like(points)) == pytest.approx(np.sqrt(84 / 4))


@pytest.mark.parametrize("score", [stress, approx_stress])
def test_stress_requires_corresponding_rows(score):
    with pytest.raises(ValueError, match="same number of rows"):
        score(np.ones((4, 3)), np.zeros((5, 2)))


def test_zero_samples_cannot_report_perfect_stress():
    with pytest.raises(ValueError, match="At least one sample"):
        approx_stress(np.arange(4.0)[:, None], np.zeros((4, 2)), n_samples=0)
