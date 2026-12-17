import numpy as np
import pytest

from drnb.plot.align import kabsch, kabsch_align, kabsch_best_align


def test_proper_rotation_and_reflected_alignment():
    fixed = np.array([[1.0, 0.0], [3.0, 2.0], [0.0, 4.0]])
    moving = fixed @ np.array([[0.0, -1.0], [1.0, 0.0]]) + 7
    aligned = kabsch_align(fixed, moving)
    assert isinstance(aligned, np.ndarray)
    np.testing.assert_allclose(aligned, fixed, atol=1e-12)
    reflected = moving * [-1, 1]
    assert np.linalg.det(kabsch(fixed, reflected)) == pytest.approx(1)
    np.testing.assert_allclose(kabsch_best_align(fixed, reflected), fixed, atol=1e-12)
