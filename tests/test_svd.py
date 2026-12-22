import matplotlib.pyplot as plt
import numpy as np

from drnb import svd


def test_svd_shuffle_marks_the_dominant_component(monkeypatch):
    rng = np.random.default_rng(21)
    signal = rng.normal(size=(100, 1))
    rows = signal + 0.01 * rng.normal(size=(100, 5))
    monkeypatch.setattr(svd, "shuffle_data", lambda x: rng.permuted(x, axis=0))
    try:
        svd.svd_shuffle(rows)
        p_values = np.asarray(plt.gca().lines[0].get_ydata())
        assert p_values[0] < 0.05
        np.testing.assert_array_equal(p_values[1:], 1.0)
    finally:
        plt.close("all")


def test_shuffle_p_values_count_ties_in_the_upper_tail():
    real = np.array([0.8, 0.1])
    shuffled = np.array([[0.6, 0.2], [0.8, 0.1], [0.5, 0.3]])
    np.testing.assert_array_equal(svd._shuffle_p_values(real, shuffled), [0.5, 1.0])
