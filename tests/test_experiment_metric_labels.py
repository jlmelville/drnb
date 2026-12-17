import numpy as np
import pandas as pd
import pytest

from drnb.eval.base import EvalResult
from drnb.experiment import Experiment, merge_experiments, read_experiment
from drnb.experiment.report import results_to_df


def _nnp(metric):
    return ("nnp", {"n_neighbors": [15], "metric": metric})


EUCLIDEAN = "nnp-15-noself-euclidean"
COSINE = "nnp-15-noself-cosine"


def _save(name, metric, value, dataset="toy", offset=0):
    exp = Experiment(name=name, datasets=[dataset], evaluations=[_nnp(metric)])
    exp.add_method("pca")
    result = EvalResult("NNP", f"nnp-15-noself-{metric}", value)
    exp.results = {
        "pca": {
            dataset: {
                "coords": np.arange(40).reshape(20, 2) + offset,
                "evaluations": [result],
            }
        }
    }
    exp.save()
    return read_experiment(name)


def test_merge_preserves_distinct_scores_for_the_same_embedding(tmp_path, monkeypatch):
    monkeypatch.setenv("DRNB_HOME", str(tmp_path))
    first = _save("one", "euclidean", 0.25)
    second = _save("two", "cosine", 0.5)
    assert first.to_df().loc["toy", ("pca", "nnp-15")] == 0.25
    comparison = merge_experiments(first, second, name="both")
    comparison.save()
    reopened = read_experiment("both")
    assert reopened.status().loc["toy", "pca"] == "completed"
    reopened.run()  # No source dataset is available to fit again.
    df = reopened.to_df()["pca"]
    assert df.loc["toy"].to_dict() == {EUCLIDEAN: 0.25, COSINE: 0.5}
    assert reopened.to_df(metrics=[COSINE]).loc["toy", ("pca", COSINE)] == 0.5
    with pytest.raises(ValueError, match="nnp-15"):
        reopened.to_df(metrics=["nnp-15"])
    assert read_experiment("one").to_df().loc["toy", ("pca", "nnp-15")] == 0.25


def test_partial_rows_use_the_same_columns_across_datasets(tmp_path, monkeypatch):
    monkeypatch.setenv("DRNB_HOME", str(tmp_path))
    first = _save("one", "euclidean", 0.25)
    second = _save("two", "cosine", 0.5, dataset="other")
    comparison = merge_experiments(first, second)
    assert comparison.status()["pca"].tolist() == ["evals_partial(1/2)"] * 2
    for df in (comparison.to_df()["pca"], results_to_df(comparison.results["pca"])):
        assert df.loc["toy", EUCLIDEAN] == 0.25
        assert pd.isna(df.loc["toy", COSINE])
        assert pd.isna(df.loc["other", EUCLIDEAN])
        assert df.loc["other", COSINE] == 0.5


def test_merge_cannot_mix_scores_from_different_coordinates(tmp_path, monkeypatch):
    monkeypatch.setenv("DRNB_HOME", str(tmp_path))
    first = _save("one", "euclidean", 0.25)
    second = _save("two", "cosine", 0.5, offset=1)
    with pytest.raises(ValueError, match="coordinates"):
        merge_experiments(first, second)


def test_run_rejects_duplicate_full_labels_before_embedding(tmp_path):
    exp = Experiment(name="test", datasets=["toy"], drnb_home=tmp_path)
    exp.add_method("pca")
    exp.add_evaluations([_nnp("euclidean"), ("nnp", {"n_neighbors": 15})])
    with pytest.raises(ValueError, match=EUCLIDEAN):
        exp.run()
    assert not (tmp_path / "experiments" / "test").exists()


@pytest.mark.parametrize("scores", [[0.25], [0.25, 0.5]])
def test_reporting_refuses_ambiguous_stored_labels(tmp_path, scores):
    exp = Experiment(name="old", datasets=["toy"], drnb_home=tmp_path)
    exp.add_method("pca")
    exp.add_evaluations([_nnp("euclidean"), _nnp("cosine")])
    evaluations = [EvalResult("NNP", "nnp-15", score) for score in scores]
    exp.results = {"pca": {"toy": {"evaluations": evaluations}}}
    with pytest.raises(ValueError, match="nnp-15"):
        exp.to_df()
