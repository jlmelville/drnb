"""Verify neighbor statistics from the saved graph through the table and colors."""

import os

import numpy as np
import pytest

from drnb.embed.context import EmbedContext
from drnb.io import write_json
from drnb.neighbors.compute import NeighborsRequest
from drnb.neighbors.distances import neighbor_distances
from drnb.neighbors.hubness import (
    fetch_nbr_stats,
    k_occurrences,
    nbr_stats_summary,
    read_nbr_stats,
    s_occurrences,
)
from drnb.neighbors.nbrinfo import idx_to_dist
from drnb.plot.colorby import color_by_ko, color_by_so

X = np.array([[0.0], [1.0], [4.0], [10.0], [22.0]])


@pytest.mark.parametrize("count", [k_occurrences, s_occurrences])
def test_missing_neighbor_is_not_the_last_point(count):
    idx = np.array([[1, -1], [0, 2], [0, 1]])
    with pytest.raises(ValueError, match="indices"):
        count(idx)
    assert count(idx, n_neighbors=1)[2] == 0


def test_transferred_distances_follow_the_supplied_graph():
    idx = np.array([[2, 1], [0, 2], [1, 0]])
    np.testing.assert_array_equal(
        neighbor_distances(X[:3], idx), [[4, 1], [1, 3], [3, 4]]
    )
    with pytest.raises(ValueError, match="one neighbor row"):
        neighbor_distances(X[:2], idx)


@pytest.fixture
def graphs(tmp_path, monkeypatch):
    monkeypatch.setenv("DRNB_HOME", str(tmp_path))
    write_json(
        {"data_shape": X.shape, "pipeline": {}},
        "toy",
        suffix="pipeline",
        sub_dir="data",
    )
    request = NeighborsRequest(method="sklearn", n_neighbors=[4, 5], file_types=["npy"])
    request.create_neighbors(X, "toy")
    return tmp_path


def test_dimension_uses_all_nonself_distances(graphs):
    radii = np.array([[1, 4, 10], [1, 3, 9], [3, 4, 6], [6, 9, 10], [12, 18, 21]])
    expected = 1 / np.log(radii[:, -1:] / radii[:, :-1]).mean()
    stats = fetch_nbr_stats("toy", 3, cache=False)
    assert stats["dint"] == pytest.approx(expected)
    assert not list((graphs / "nn").glob("*stats*"))
    assert np.isnan(fetch_nbr_stats("toy", 1)["dint"])


def test_stats_reopen_at_the_requested_width(graphs):
    fetch_nbr_stats("toy", 4)
    table = nbr_stats_summary(3, names="toy")
    assert table.loc["toy", "dint"] == "1.12"
    three = read_nbr_stats("toy", 3)
    np.testing.assert_array_equal(three["ko"], [3, 4, 4, 4, 0])
    np.testing.assert_array_equal(three["so"], [3, 3, 3, 3, 0])
    assert read_nbr_stats("toy", 4)["ko"].sum() == 20
    # Both widths below use the same four-column graph, including self.
    fetch_nbr_stats("toy", 2)
    assert read_nbr_stats("toy", 2)["idx_path"] == three["idx_path"]
    assert read_nbr_stats("toy", 3)["ko"].sum() == 15


def test_summary_omits_an_impossible_neighborhood(graphs):
    # A padded legacy file can have enough columns but too few observations.
    for part in ("idx", "dist"):
        path = graphs / "nn" / f"toy.6.euclidean.exact.sklearn.{part}.npy"
        np.save(path, np.zeros((5, 6), dtype=np.int32))
    assert nbr_stats_summary(5, names="toy").empty


def test_replacing_either_graph_file_refreshes_statistics(graphs):
    stats = fetch_nbr_stats("toy", 3)
    idx = stats["idx_path"]
    dist = idx_to_dist(idx)
    # Squaring the distances doubles each log ratio. Set explicit timestamps
    # so this also exercises cache invalidation on coarse filesystems.
    np.save(dist, np.square(np.load(dist)))
    os.utime(dist, (1, 1))
    assert fetch_nbr_stats("toy", 3)["dint"] == pytest.approx(stats["dint"] / 2)
    np.save(idx, np.argsort(np.abs(X[::-1] - X[::-1].T))[:, :4])
    os.utime(idx, (1, 1))
    np.testing.assert_array_equal(fetch_nbr_stats("toy", 3)["ko"], [0, 4, 4, 4, 3])


def test_colors_use_the_selected_index_even_without_distances(graphs):
    other = graphs / "other"
    folder = other / "graphs"
    folder.mkdir(parents=True)
    data = X[::-1]
    indices = np.argsort(np.abs(data - data.T))[:, :4]
    np.save(folder / "toy.4.euclidean.exact.sklearn.idx.npy", indices)
    ctx = EmbedContext("toy", "pca", drnb_home=other, nn_sub_dir="graphs")
    args = (data, None, data, ctx)
    np.testing.assert_allclose(color_by_ko(3)(*args), [0, 4 / 3, 4 / 3, 4 / 3, 1])
    np.testing.assert_allclose(color_by_so(3)(*args), [0, 1, 1, 1, 1])


def test_diagnostic_colors_use_the_requested_graph_without_loading_features(tmp_path):
    from scipy.spatial.distance import cdist

    from drnb.embed.pipeline import diag_plots
    from drnb.neighbors.compute import get_exact_neighbors
    from drnb.plot import plot_embedding

    data = np.random.default_rng(432).normal(size=(40, 3))
    get_exact_neighbors("toy", 16, metric="cosine", data=data, drnb_home=tmp_path)
    result = {
        "coords": data[:, :2],
        "context": EmbedContext("toy", "pca", drnb_home=tmp_path),
    }
    nearest = cdist(data, data, "cosine").argsort(axis=1)[:, 1:16]
    edges = np.zeros((len(data), len(data)), dtype=bool)
    edges[np.arange(len(data))[:, None], nearest] = True
    expected = {"ko": edges.sum(axis=0), "so": (edges & edges.T).sum(axis=0)}
    specs = {spec[0]: spec for spec in diag_plots("cosine") if isinstance(spec, tuple)}
    for name, counts in expected.items():
        fig = plot_embedding(result, backend="plotly", color_by=specs[name])
        np.testing.assert_allclose(fig.data[0].marker.color, counts / 15)
