"""Notebook output for scores and collections, including saved evaluations."""

import numpy as np
from IPython.core.formatters import DisplayFormatter

from drnb.eval.base import EvalResult, evaluate_embedding
from drnb.eval.nbrpres import NbrPreservationEval
from drnb.eval.rte import RandomTripletEval
from drnb.experiment import Experiment, read_experiment
from drnb.experiment.common import merge_eval_results_by_label


def html(obj):
    return DisplayFormatter().format(obj)[0]["text/html"]


def test_evaluation_displays_grouped_by_default_and_compact_on_request():
    x = np.random.default_rng(24).normal(size=(8, 3))
    nnp = NbrPreservationEval(n_neighbors=[3, 1, 8], use_precomputed_knn=False)
    scores = evaluate_embedding([RandomTripletEval(), nnp], x, x[:, :2])
    assert isinstance(scores, list)
    assert [s.info.get("n_neighbors") for s in scores] == [None, 3, 1, 8]
    assert np.isnan(scores[-1].value)
    original = repr(scores)
    grouped = html(scores)
    assert "Random triplet accuracy" in grouped
    assert grouped.count("Neighbor preservation") == 1
    assert 'rowspan="3"' in grouped
    assert grouped.count("Euclidean distance") == 1
    assert "5 triplets per point" in grouped
    assert "—" in grouped and "unavailable" in grouped
    assert "Neighbor preservation" in html(nnp.evaluate(x, x[:, :2]))
    assert "Random triplet accuracy" in html(scores[0])

    compact = html(scores.compact())
    assert compact.index("RTE") < compact.index("NNP@3") < compact.index("NNP@1")
    assert compact.count("<tr>") == 2
    cells = [f"<td>{s.value:.3f}</td>" for s in scores[:-1]] + ["<td>—</td>"]
    assert "".join(cells) in compact
    assert all(cell in grouped for cell in cells)
    assert html(scores) == grouped
    assert repr(scores) == original


def test_mixed_settings_and_untrusted_strings_survive_both_layouts():
    neighbors = {"metric": "euclidean", "n_neighbors": 5}
    scores = [
        EvalResult("NNP", "nnp-5-self-euclidean", 0, neighbors),
        EvalResult("NNP", "nnp-5-noself-euclidean", 0.75, neighbors),
        EvalResult("LP", "lpb-5-col=<b>", 1, dict(neighbors, label_id="<b>")),
        EvalResult("LP", "lp-5-index=1", 0.3, dict(neighbors, label_id=1)),
        EvalResult(
            "RPC",
            "rpc-1-cosine-to-euclidean",
            -0.25,
            dict(ntpp=1, metric="cosine", embedding_metric="euclidean"),
        ),
        EvalResult("RPC", "rpc-7-euclidean", 0.2, dict(ntpp=7, metric="euclidean")),
        EvalResult(
            "RPC",
            "rpc-spearman-7-euclidean",
            0.3,
            dict(ntpp=7, metric="euclidean", method="spearman"),
        ),
        EvalResult("custom", "<script>custom</script>", 1.2),
    ]
    merged = merge_eval_results_by_label(scores, [], [s.label for s in scores])
    assert merged == scores
    for view in (html(merged), html(merged.compact())):
        assert "self included" in view and "self excluded" in view
        assert "balanced" in view and "unweighted" in view
        assert "index 1" in view and "&lt;b&gt;" in view and "<b>" not in view
        assert "Cosine → Euclidean" in view and "Euclidean distance" in view
        assert "1 triplet per point" in view and "7 triplets per point" in view
        assert "Pearson" in view and "Spearman" in view
        assert "0.000" in view and "-0.250" in view
        assert "&lt;script&gt;" in view and "<script>" not in view


def test_saved_scores_keep_their_settings_and_layouts(tmp_path, monkeypatch):
    monkeypatch.setenv("DRNB_HOME", str(tmp_path))
    neighbors = {"metric": "euclidean", "n_neighbors": 4}
    scores = [
        EvalResult("UNNP", "unnp-4-noself-euclidean", 0.34567, neighbors),
        EvalResult("SOccur", "so-4-noself-euclidean", -0.12345, neighbors),
        EvalResult("GS", "Global Score Evaluation", 1.0),
        EvalResult("Stress", "stress-euclidean", 9.25, {"metric": "euclidean"}),
        EvalResult(
            "ApproxStress",
            "astress-euclidean-6",
            2.1,
            {"metric": "euclidean", "n_samples": 6},
        ),
    ]
    exp = Experiment(name="tables", datasets=["toy"])
    exp.add_method("pca")
    exp.results = {"pca": {"toy": {"coords": np.eye(2), "evaluations": scores}}}
    exp.save()
    saved = read_experiment("tables").result("pca", "toy")["evaluations"]
    assert saved == scores
    table = html(saved)
    assert "Undirected neighbor preservation" in table
    assert "S-occurrence correlation" in table
    assert "Global score" in table
    assert "Exact stress" in table and "Sampled stress" in table
    assert "6 draws per point" in table
    compact = html(saved.compact())
    assert "UNNP@4" in compact and "SOccur@4" in compact
    assert "6 draws per point" in compact
