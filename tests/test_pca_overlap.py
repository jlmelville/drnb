"""A plotted scale must describe the score columns and neighbors actually used."""

import matplotlib.pyplot as plt
import numpy as np
import pytest

from drnb.io import write_npy
from drnb.neighbors.compute import NeighborsRequest
from drnb.neighbors.pcaoverlap import create_overlap_curve, pca_nn_overlap

SCORES = np.array([[0, 0], [1, 6], [3, 7], [7, 11], [12, 1]], dtype=float)


def test_overlap_uses_the_requested_prefix_and_the_smaller_denominator():
    raw = np.array([[0, 1, 2], [1, 2, 0], [2, 1, 3], [3, 2, 1], [4, 2, 3]])
    curve = create_overlap_curve(raw, SCORES, n_neighbors_small=2, components=[1, 2, 5])
    assert curve["n_components"].tolist() == [1, 2]
    # In one dimension rows 1 and 4 change nearest peer, but both new peers
    # are still in the corresponding three-entry raw lists (including self).
    np.testing.assert_allclose(curve["overlap_small_small"], [8 / 10, 1])
    np.testing.assert_allclose(curve["overlap_big_small"], [1, 1])
    np.testing.assert_allclose(curve["overlap_big_big"], [13 / 15, 1])


def test_overlap_rejects_incompatible_raw_graphs():
    raw = np.arange(len(SCORES))[:, None]
    with pytest.raises(ValueError, match="rows"):
        create_overlap_curve(raw[:-1], SCORES)
    with pytest.raises(ValueError, match="neighbors"):
        create_overlap_curve(raw, SCORES, n_neighbors=2)
    with pytest.raises(ValueError, match="self"):
        create_overlap_curve(raw[::-1], SCORES)


def test_saved_graph_and_plot_use_only_available_scales(tmp_path, monkeypatch):
    monkeypatch.setenv("DRNB_HOME", str(tmp_path))
    monkeypatch.setenv("DRNB_NN_PLUGINS_ROOT", str(tmp_path / "absent"))
    monkeypatch.setattr(plt, "show", lambda: None)
    write_npy(SCORES, "toy", sub_dir="data")
    NeighborsRequest(
        method="sklearn", n_neighbors=[3], file_types=["npy"]
    ).create_neighbors(SCORES, "toy")
    previous, ax = plt.subplots()
    try:
        curve = pca_nn_overlap("toy", n_neighbors=3, n_neighbors_small=4)
        assert list(curve) == ["n_components", "overlap_big_big"]
        assert curve["n_components"].tolist() == [1, 2]
        assert curve["overlap_big_big"].iloc[-1] == 1
        assert not ax.lines
        (line,) = plt.gca().lines
        np.testing.assert_array_equal(line.get_xdata(), [1, 2])
        np.testing.assert_array_equal(line.get_ydata(), curve["overlap_big_big"])
        assert line.get_label() == "k=3"
    finally:
        plt.close(plt.gcf())
        plt.close(previous)
