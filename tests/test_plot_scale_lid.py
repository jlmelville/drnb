import numpy as np
from sklearn.neighbors import NearestNeighbors

from drnb.dimension import mle_local
from drnb.plot.scale.lid import ColorByLid


def _lid_expected(data: np.ndarray, n_neighbors: int, remove_self: bool) -> np.ndarray:
    n_neighbors_adj = min(n_neighbors + (1 if remove_self else 0), data.shape[0])
    distances, _ = (
        NearestNeighbors(n_neighbors=n_neighbors_adj).fit(data).kneighbors(data)
    )
    effective_neighbors = min(n_neighbors, data.shape[0] - (1 if remove_self else 0))
    return mle_local(
        distances,
        n_neighbors=effective_neighbors,
        remove_self=remove_self,
    )


def test_color_by_lid_matches_direct_mle():
    rng = np.random.default_rng(0)
    data = rng.normal(size=(60, 5))
    coords = rng.normal(size=(60, 2))

    color_by = ColorByLid(n_neighbors=10, knn_params={"method": "sklearn"})
    lid_values = color_by(data, None, coords, ctx=None)

    expected = _lid_expected(data, n_neighbors=10, remove_self=True)
    np.testing.assert_allclose(lid_values, expected)


def test_color_by_lid_clamps_neighbor_count():
    rng = np.random.default_rng(1)
    data = rng.normal(size=(5, 3))
    coords = rng.normal(size=(5, 2))

    color_by = ColorByLid(n_neighbors=10, knn_params={"method": "sklearn"})
    lid_values = color_by(data, None, coords, ctx=None)

    expected = _lid_expected(data, n_neighbors=4, remove_self=True)
    np.testing.assert_allclose(lid_values, expected)


def test_saved_input_distances_suffice_for_both_lid_plots(tmp_path):
    from matplotlib import colormaps
    from matplotlib.colors import Normalize
    from matplotlib.figure import Figure

    from drnb.embed.context import EmbedContext
    from drnb.embed.pipeline import EmbedPipelineExporter
    from drnb.neighbors.compute import get_neighbors
    from drnb.plot.factory import create_plotters

    # Reopen with the input graph but no feature file on this machine.
    data = np.random.default_rng(66).normal(size=(60, 5))
    coords = data[:, :2]
    ctx = EmbedContext("toy", "pca", drnb_home=tmp_path, experiment_name="run")
    get_neighbors("toy", 16, data=data, method="sklearn", drnb_home=tmp_path)
    ctx = ctx.for_diagnostics(None, coords)
    options = {"knn_params": {"method": "annoy"}}
    _, colors, histogram = create_plotters(
        {
            "color_by": ("lid", options),
            "extras": ("lidhist", options),
            "alpha_scale": 1,
        }
    )
    result = {"coords": coords}
    left, right = Figure().subplots(1, 2)
    colors.plot(result, ctx=ctx, ax=left)
    histogram.plot(result, ctx=ctx, ax=right)
    assert left.get_title() == right.get_title() == "lid-15-euclidean-sklearn"
    expected = _lid_expected(data, 15, True)
    np.testing.assert_allclose(
        left.collections[0].get_facecolor(),
        colormaps["Spectral"](Normalize()(expected)),
    )
    np.testing.assert_array_equal(
        [p.get_height() for p in right.patches], np.histogram(expected, bins="auto")[0]
    )
    exporter = EmbedPipelineExporter()
    exporter.cache_data([colors, histogram], result, ctx)
    assert not exporter.export_dict
