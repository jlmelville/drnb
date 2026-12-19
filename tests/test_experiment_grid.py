"""Public composition and selection behavior of experiment grids."""

from itertools import batched

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.figure import Figure

from drnb.experiment import Experiment


@pytest.fixture
def comparison(tmp_path):
    exp = Experiment(name="grid", datasets=["one", "two", "three"], drnb_home=tmp_path)
    coords = np.array([[0.0, 0.0], [2.0, 0.0], [1.0, 3.0]])
    for method in ("a", "b"):
        exp.add_method("pca", name=method)
        exp.results[method] = {
            dataset: {"coords": coords + i} for i, dataset in enumerate(exp.datasets)
        }
    return exp


def test_pages_fit_supplied_subplots_without_displaying(comparison, monkeypatch):
    monkeypatch.setattr(plt, "show", lambda: pytest.fail("unexpected display"))
    initial = plt.get_fignums()
    for group in batched(["three", "one", "two"], 2, strict=False):
        fig = Figure()
        cells = fig.subplots(len(group), 3, squeeze=False)
        side = cells[0, -1]
        side.set_title("Notes")
        panels = cells[:, :2].squeeze()
        owner, axes = comparison.plot(datasets=group, axes=panels)
        assert owner is fig and axes.shape == (len(group), 2)
        np.testing.assert_array_equal(axes, cells[:, :2])
        assert side.get_title() == "Notes" and not side.collections
        for dataset, row in zip(group, axes, strict=True):
            np.testing.assert_array_equal(
                row[0].collections[0].get_offsets(),
                comparison.result("a", dataset)["coords"],
            )
    assert plt.get_fignums() == initial


def test_grid_validates_axes_before_drawing(comparison):
    left, right = Figure().subplots(1, 2)
    for panels in (
        [left],
        [left, left],
        [left, Figure().subplots()],
        [[left], [right]],
    ):
        with pytest.raises(ValueError, match="axes"):
            comparison.plot(datasets="one", axes=panels)
    with pytest.raises(ValueError, match="figsize"):
        comparison.plot(datasets="one", axes=[left, right], figsize=(8, 3))
    assert not left.collections and not right.collections


def test_failed_grid_closes_only_its_own_figure(comparison):
    original = plt.figure()
    try:
        open_figures = plt.get_fignums()
        with pytest.raises(ValueError, match="Unknown color_by"):
            comparison.plot(color_by="misspelled")
        assert plt.get_fignums() == open_figures
    finally:
        plt.close(original)
