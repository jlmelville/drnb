"""Check individual points as well as averages at each neighborhood size."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose

from drnb.embed.context import EmbedContext
from drnb.embed.pipeline import EmbedPipelineExporter
from drnb.eval.labelpres import get_nbr_idxs
from drnb.eval.nbrpres import (
    NbrPreservationEval,
    nbr_pres,
    nbr_presv,
    nn_accv,
    require_nnp_graphs,
)
from drnb.eval.soccur import SOccurrenceEval
from drnb.eval.unbrpres import (
    UndirectedNbrPreservationEval,
    unbr_pres,
    unbr_presv,
    unn_accv,
)
from drnb.neighbors.compute import get_exact_neighbors
from drnb.neighbors.nbrinfo import NearestNeighbors
from drnb.nnplugins import registry

X = np.array([[0.0], [1.0], [3.0], [7.0], [15.0]])
Y = np.roll(X, -1, axis=0)


def neighbors(points):
    # Only the two nearest other points and self are available.
    return NearestNeighbors(idx=np.argsort(np.abs(points - points.T), axis=1)[:, :3])


@pytest.mark.parametrize(
    ("pointwise", "scalar", "one", "two"),
    [
        # Both directed means are 0.6, although the first two points change.
        (nbr_presv, nbr_pres, [0, 1, 1, 1, 0], [0.5, 0.5, 1, 1, 0]),
        (unbr_presv, unbr_pres, [0.5, 1, 1, 0.5, 0], [2 / 3, 3 / 4, 3 / 4, 2 / 3, 0]),
    ],
)
def test_each_scale_uses_its_own_neighbors(pointwise, scalar, one, two):
    args = (X, Y, [2, 1, 2], neighbors(X), neighbors(Y))
    values = pointwise(*args)
    assert_allclose(values, [two, one, two])
    assert_allclose(np.mean(values, axis=1), scalar(*args))


def test_raw_overlaps_and_self_inclusion():
    args = (X, Y, [1, 2], neighbors(X), neighbors(Y))
    assert_allclose(
        nbr_presv(*args, normalize=False), [[0, 1, 1, 1, 0], [1, 1, 2, 2, 0]]
    )
    assert_allclose(nbr_presv(*args, include_self=True), [[1] * 5, [0.5, 1, 1, 1, 0.5]])
    assert_allclose(
        unbr_presv(*args, include_self=True), [[1] * 5, [2 / 3, 1, 1, 2 / 3, 1 / 3]]
    )


def test_direct_graphs_exclude_self_by_id_without_reordering_peers():
    # Self may be first, later or absent at the cutoff.
    raw = np.array([[1, 0, 2], [0, 3, 1], [2, 4, 3], [2, 1, 0], [2, 4, 1]])
    peers = np.array([[1, 2], [0, 3], [4, 3], [2, 1], [2, 1]])
    supplied = NearestNeighbors(raw.copy())
    assert_allclose(get_nbr_idxs(X, 2, nbrs=supplied), peers)
    assert_allclose(
        nbr_presv(X, X, [1, 2], NearestNeighbors(peers), supplied), np.ones((2, 5))
    )
    np.testing.assert_array_equal(supplied.idx, raw)


def test_overlap_counts_distinct_ids_and_uses_the_reference_width():
    candidates = np.array([[1, 1, 2], [2, 0, 0], [1, 1, 0]], dtype=np.int32)
    reference = np.array([[1, 2], [2, 2], [1, 0]])
    assert_allclose(nn_accv(candidates, reference), [1, 0.5, 1])
    assert_allclose(nn_accv(reference, candidates), [2 / 3, 1 / 3, 2 / 3])
    assert_allclose(nn_accv(candidates[:1], reference[:1]), [1])


@pytest.mark.parametrize(
    ("pointwise", "scalar"), [(nbr_presv, nbr_pres), (unbr_presv, unbr_pres)]
)
def test_impossible_scales_keep_one_nan_per_point(pointwise, scalar):
    args = (X, Y, [5, 6])
    assert_allclose(pointwise(*args), np.full((2, len(Y)), np.nan))
    assert_allclose(scalar(*args), [np.nan, np.nan])


@pytest.mark.parametrize("sizes", [[], [0], [-1, 1]])
def test_invalid_sizes_raise(sizes):
    with pytest.raises(ValueError, match="positive"):
        nbr_presv(X, Y, sizes, neighbors(X), neighbors(Y))


def test_undirected_overlap_counts_zero_distance_edges():
    # The common edge 0-1 connects two coincident points.
    distances = np.array([[0.0], [0.0], [1.0]])
    a = (np.array([[1], [0], [0]]), distances)
    b = NearestNeighbors(idx=np.array([[1], [0], [1]]), dist=distances)
    assert_allclose(unn_accv(a, b), [0.5, 0.5, 0])


@pytest.fixture
def context(tmp_path, monkeypatch):
    monkeypatch.setenv("DRNB_HOME", str(tmp_path))
    monkeypatch.setenv("DRNB_NN_PLUGINS_ROOT", str(tmp_path / "absent"))
    monkeypatch.setattr(registry, "_registry", None)
    return EmbedContext("toy", "demo", drnb_home=tmp_path, experiment_name="run")


def test_nnp_preflight_checks_only_feasible_widths(tmp_path, monkeypatch):
    monkeypatch.setenv("DRNB_HOME", str(tmp_path))
    get_exact_neighbors("toy", 2, data=X)
    require_nnp_graphs(["toy"], [1, 2])  # Legacy input without a row count.
    (tmp_path / "data").mkdir()
    (tmp_path / "data/toy-pipeline.json").write_text('{"data_shape": [5, 1]}')
    require_nnp_graphs(["toy"], [1, 5])
    with pytest.raises(FileNotFoundError, match=r"toy \(2 neighbors\).*other"):
        require_nnp_graphs(["toy", "other"], [1, 2, 5])


@pytest.mark.parametrize(
    "evaluator", [NbrPreservationEval, UndirectedNbrPreservationEval, SOccurrenceEval]
)
def test_only_feasible_sizes_need_a_cached_graph(context, evaluator):
    get_exact_neighbors("toy", 2, data=X)
    evaluation = evaluator(n_neighbors=[1, len(X)])
    scores = evaluation.evaluate(X, X, context)
    assert_allclose([s.value for s in scores], [1, np.nan])
    assert [s.info["n_neighbors"] for s in scores] == [1, len(X)]
    with pytest.raises(ValueError, match="Recalculation of X"):
        evaluator(n_neighbors=2).evaluate(X, X, context)


@pytest.mark.parametrize(
    "evaluator", [NbrPreservationEval, UndirectedNbrPreservationEval, SOccurrenceEval]
)
def test_cache_opt_out_uses_supplied_data(context, evaluator):
    # A cache hit would compare Y to X and give less than perfect agreement.
    get_exact_neighbors("toy", 2, data=Y)
    evaluation = evaluator(n_neighbors=1, use_precomputed_knn=False)
    assert evaluation.evaluate(X, X, context)[0].value == pytest.approx(1)
    assert evaluation.evaluate(X, X)[0].value == pytest.approx(1)
    assert not evaluation.requires()
    assert evaluator(n_neighbors=1).evaluate(X, X, context)[0].value < 1


def test_one_run_reuses_only_matching_overlap_counts(context):
    # The input cache intentionally describes Y. Opting out must use X instead.
    get_exact_neighbors("toy", 3, data=Y)
    run = context.for_diagnostics(X, X)
    both = NbrPreservationEval(n_neighbors=[2, 1, 2])
    assert_allclose([s.value for s in both.evaluate(X, X, run)], [0.6] * 3)
    two = replace(both, n_neighbors=2)
    assert_allclose(two.evaluatev(X, X, run, normalize=False), [[1, 1, 2, 2, 0]])
    assert_allclose(
        replace(two, include_self=True).evaluatev(X, X, run), [[0.5, 1, 1, 1, 0.5]]
    )
    assert_allclose(
        replace(two, use_precomputed_knn=False).evaluatev(X, X, run), [[1] * 5]
    )
    assert_allclose(two.evaluatev(X, Y, run), [[1] * 5])


def test_graphs_must_match_the_number_of_points():
    for a, b in [(X, X[:-1]), (X[:-1], X)]:
        with pytest.raises(ValueError, match="one neighbor row"):
            nbr_presv(X[:-1], X[:-1], 1, neighbors(a), neighbors(b))
    invalid = neighbors(X)
    invalid.idx[0, 1] = len(X)
    with pytest.raises(ValueError, match="indices"):
        nbr_pres(X, Y, 1, invalid, neighbors(Y))


def test_approximate_input_is_only_a_fallback_for_directed_overlap(context):
    cache = context.drnb_home / "nn"
    cache.mkdir()
    np.save(cache / "toy.3.euclidean.approximate.hnsw.idx.npy", neighbors(X).idx)
    evaluation = NbrPreservationEval(n_neighbors=[2, 1, len(X)])
    assert_allclose(
        evaluation.evaluatev(None, Y, context),
        [[0.5, 0.5, 1, 1, 0], [0, 1, 1, 1, 0], [np.nan] * 5],
    )
    for evaluator in [UndirectedNbrPreservationEval, SOccurrenceEval]:
        with pytest.raises(ValueError, match="Recalculation of X"):
            evaluator(n_neighbors=1).evaluate(X, Y, context)

    # Adding a wider request must not replace the exact reference at k=1.
    np.save(cache / "toy.2.euclidean.exact.sklearn.idx.npy", neighbors(Y).idx[:, :2])
    standalone = NbrPreservationEval(n_neighbors=1).evaluate(X, Y, context)
    assert standalone[0].value == 1
    scores = evaluation.evaluate(X, Y, context)
    assert_allclose([score.value for score in scores], [0.6, 1, np.nan])

    np.save(cache / "toy.3.euclidean.exact.sklearn.idx.npy", neighbors(Y).idx)
    assert_allclose(evaluation.evaluatev(None, Y, context)[:2], np.ones((2, 5)))


@pytest.mark.parametrize("normalize", [True, False])
def test_color_and_histogram_use_the_requested_units(context, normalize):
    from matplotlib.container import BarContainer
    from matplotlib.figure import Figure

    from drnb.plot.colorby import color_by_nbr_pres
    from drnb.plot.nphistogram import NbrPreservationHistogram

    get_exact_neighbors("toy", 3, data=X)
    colors = color_by_nbr_pres(n_neighbors=2, normalize=normalize)
    counts = np.array([1, 1, 2, 2, 0])
    assert_allclose(colors(X, None, Y, context), counts / 2 if normalize else counts)

    ax = Figure().subplots()
    histogram = NbrPreservationHistogram(n_neighbors=2, normalize=normalize)
    histogram.plot({"coords": Y}, ctx=context, ax=ax)
    bars = ax.containers[0]
    assert isinstance(bars, BarContainer)
    assert_allclose([bar.get_height() for bar in bars], [1, 2, 2])
    centers = [bar.get_x() + bar.get_width() / 2 for bar in bars]
    assert_allclose(centers, [0, 0.5, 1] if normalize else [0, 1, 2])
    assert ax.get_xlabel() == (
        "neighbor preservation" if normalize else "preserved neighbors"
    )


@pytest.mark.parametrize("include_self", [False, True])
def test_export_uses_largest_feasible_size(context, include_self):
    width = 2 if include_self else 3
    get_exact_neighbors("toy", width, data=X)
    evaluation = NbrPreservationEval(n_neighbors=[2, 6, 1], include_self=include_self)
    cold = evaluation.evaluatev(X, Y, context)
    exporter = EmbedPipelineExporter()
    exporter.cache_neighbors(evaluation.requires(), Y, context)
    assert "neighbors" in exporter.export_dict
    cached = get_exact_neighbors(context.embed_nn_name, width, sub_dir="run")
    assert_allclose(cached.idx, neighbors(Y).idx[:, :width])
    assert_allclose(evaluation.evaluatev(X, Y, context), cold)
    again = EmbedPipelineExporter()
    again.cache_neighbors(evaluation.requires(), Y, context)
    assert not again.export_dict


def test_changed_fit_refreshes_neighbors_and_earlier_fit_still_scores(context):
    get_exact_neighbors("toy", 3, data=X)
    evaluation = NbrPreservationEval(n_neighbors=[1, 2])
    for coords in (Y, X):
        EmbedPipelineExporter().cache_data([evaluation], {"coords": coords}, context)
        cached = get_exact_neighbors(context.embed_nn_name, 3, sub_dir="run")
        assert_allclose(cached.idx, neighbors(coords).idx)
        assert_allclose(
            cached.require_distances(), np.abs(coords - coords[cached.idx, 0])
        )

    # A new reader can score either set of coordinates under the same name.
    reopened = replace(context)
    assert_allclose(evaluation.evaluatev(X, Y, reopened)[0], [0, 1, 1, 1, 0])
    assert_allclose(evaluation.evaluatev(X, X, reopened), np.ones((2, len(X))))


def test_direct_lookup_replaces_only_a_complete_cached_pair(context):
    get_exact_neighbors("toy", 3, data=X)
    require = NbrPreservationEval(n_neighbors=2).requires()
    EmbedPipelineExporter().cache_neighbors(require, Y, context)

    def lookup(data=None, **kwargs):
        return get_exact_neighbors(
            context.embed_nn_name, 3, sub_dir="run", data=data, **kwargs
        ).idx

    assert_allclose(lookup(X, cache=False), neighbors(X).idx)
    assert_allclose(lookup(), neighbors(Y).idx)
    assert_allclose(lookup(X, return_distance=False), neighbors(X).idx)
    assert_allclose(lookup(), neighbors(Y).idx)
    assert_allclose(lookup(X), neighbors(X).idx)
    assert_allclose(lookup(), neighbors(X).idx)


def test_legacy_graphs_cannot_shadow_a_new_fit(context):
    get_exact_neighbors("toy", 3, data=X)
    for width in (2, 3):
        get_exact_neighbors(context.embed_nn_name, width, data=Y, sub_dir="run")

    evaluation = NbrPreservationEval(n_neighbors=[1, 2])
    assert_allclose(evaluation.evaluatev(X, X, context), np.ones((2, len(X))))
    EmbedPipelineExporter().cache_neighbors(evaluation.requires(), X, context)
    # A narrow request would normally prefer the smaller file from the old fit.
    cached = get_exact_neighbors(context.embed_nn_name, 2, sub_dir="run")
    assert_allclose(cached.idx, neighbors(X).idx[:, :2])
