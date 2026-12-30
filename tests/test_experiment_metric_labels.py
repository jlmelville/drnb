import numpy as np
import pandas as pd
import pytest

from drnb.embed.context import EmbedContext
from drnb.eval.base import EvalResult
from drnb.experiment import Experiment, merge_experiments, read_experiment
from drnb.experiment.report import results_to_df
from drnb.io.pipeline import create_data_pipeline


def _pairs(home, name, *, evaluations=(), target=None):
    # Three well separated pairs. Every point votes for its partner at k=1.
    rows = np.c_[
        np.repeat([1.0, 5.0, 13.0], 2),
        np.tile([0.0, 0.1], 3),
        [0.01, 0, 0, 0.01, 0, 0],
    ]
    home.mkdir(exist_ok=True)
    if target is None:
        target = pd.DataFrame(
            {"first": np.repeat([0, 1, 2], 2), "second": np.tile([0, 1], 3)}
        )
    create_data_pipeline("npy", drnb_home=home, target_export="feather").run(
        "pairs", rows, target=target
    )
    exp = Experiment(name=name, datasets=["pairs"], drnb_home=home)
    exp.add_evaluations(list(evaluations))
    exp.add_method("pca")
    exp.run()
    return exp


@pytest.mark.parametrize("size", [1, [1]])
def test_label_columns_survive_reopen_and_selection(tmp_path, monkeypatch, size):
    monkeypatch.setenv("DRNB_HOME", str(tmp_path))
    target = pd.DataFrame(
        {
            "fine": [0, 0, 1, 1, 2, 2],
            "coarse": [0, 1, 0, 1, 0, 1],
            "1": [0, 1, 0, 1, 0, 1],
        }
    )
    # Feather also stores the row index, so position 1 selects fine.
    metrics = [
        ("lp", {"n_neighbors": size, "label_id": column})
        for column in ("fine", "coarse", "1", 1, -1)
    ]
    _pairs(tmp_path, "labels", evaluations=metrics, target=target)
    saved = read_experiment("labels")
    assert saved.status().loc["pairs", "pca"] == "completed"
    assert saved.to_df()["pca"].loc["pairs"].to_dict() == {
        "lpb-1-col=fine": 1,
        "lpb-1-col=coarse": 0,
        "lpb-1-col=1": 0,
        "lpb-1-index=1": 1,
        "lpb-1": 0,
    }
    selected = saved.to_df(metrics=["lpb-1-col=coarse", "lpb-1-col=fine"])
    assert selected.loc["pairs"].tolist() == [0, 1]


def test_merge_checks_each_target_column_separately(tmp_path, monkeypatch):
    left, right = tmp_path / "left", tmp_path / "right"
    monkeypatch.setenv("DRNB_HOME", str(left))
    evaluations = [
        ("lp", {"n_neighbors": 1, "label_id": col}) for col in ("first", "second")
    ]
    source = _pairs(left, "source", evaluations=evaluations)
    changed = pd.DataFrame({"first": [0, 0, 1, 1, 2, 2], "second": [0, 0, 1, 1, 2, 2]})
    other = _pairs(right, "other", target=changed)
    assert source.to_df()["pca"].loc["pairs"].tolist() == [1, 0]
    merge_experiments(read_experiment("source"), other, name="combined")
    saved = read_experiment("combined")
    assert saved.status().loc["pairs", "pca"] == "evals_partial(1/2)"
    assert saved.to_df()["pca"].loc["pairs"].to_dict() == {"lpb-1-col=first": 1}
    saved.run()
    complete = read_experiment("combined")
    assert complete.to_df()["pca"].loc["pairs"].to_dict() == {
        "lpb-1-col=first": 1,
        "lpb-1-col=second": 1,
    }
    np.testing.assert_array_equal(
        complete.result("pca", "pairs")["coords"],
        other.result("pca", "pairs")["coords"],
    )


def test_adding_a_column_preserves_saved_scores_from_a_partial_evaluator(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("DRNB_HOME", str(tmp_path))
    first = ("lp", {"n_neighbors": [1, 2], "label_id": "first"})
    exp = _pairs(tmp_path, "source", evaluations=[first])
    scores = exp.result("pca", "pairs")["evaluations"]
    scores.pop()
    # Repeating the evaluator to fill k=2 also produces a new k=1 result.
    scores[0].info["note"] = "original"
    exp.save()
    pending = read_experiment("source")
    pending.add_evaluations(("lp", {"n_neighbors": 1, "label_id": "second"}))
    assert pending.status().iloc[0, 0] == "evals_partial(1/3)"
    pending.run()
    saved = read_experiment("source").result("pca", "pairs")["evaluations"]
    assert saved[0] == scores[0]
    assert saved[1].label == "lpb-2-col=first"
    assert saved[2].label == "lpb-1-col=second"
    assert saved[2].value == 0


def test_adding_a_size_checks_the_saved_class_assignments(tmp_path):
    lp = ("lp", {"n_neighbors": 1, "label_id": "first"})
    _pairs(tmp_path, "original", evaluations=[lp])
    path = tmp_path / "data/pairs-target.feather"
    target = pd.read_feather(path)
    target.assign(first=target["second"]).to_feather(path)
    saved = read_experiment("original", drnb_home=tmp_path)
    saved.run()  # A completed task keeps its historical score.
    saved.add_evaluations(("lp", {"n_neighbors": 2, "label_id": "first"}))
    with pytest.raises(ValueError, match="first.*new experiment"):
        saved.run()

    original = read_experiment("original", drnb_home=tmp_path)
    assert original.to_df()["pca"].loc["pairs"].to_dict() == {"lpb-1-col=first": 1}
    assert original.status().iloc[0, 0] == "completed"
    assert saved.status().iloc[0, 0] == "evals_partial(1/2)"

    # Restoring the selected column is sufficient to retry the same request.
    target.assign(second=target["first"]).to_feather(path)
    saved.run()
    updated = read_experiment("original", drnb_home=tmp_path)
    scores = updated.result("pca", "pairs")["evaluations"]
    assert [s.label for s in scores] == ["lpb-1-col=first", "lpb-2-col=first"]
    assert scores[0].info["label_digest"] == scores[1].info["label_digest"]


def test_merge_checks_retained_scores_even_if_the_live_target_matches_the_donor(
    tmp_path,
):
    first = ("lp", {"n_neighbors": 1, "label_id": "first"})
    second = ("lp", {"n_neighbors": 2, "label_id": "first"})
    retained = _pairs(tmp_path, "old", evaluations=[first])
    changed = pd.DataFrame({"first": [0, 1, 0, 1, 0, 1]})
    donor = _pairs(tmp_path, "new", evaluations=[second], target=changed)
    with pytest.raises(ValueError, match="first.*new experiment"):
        merge_experiments(donor, retained, name="mixed")
    assert not (tmp_path / "experiments/mixed").exists()


def test_single_fit_warns_only_for_visible_conflicting_label_scores(tmp_path, caplog):
    exp = _pairs(
        tmp_path,
        "history",
        evaluations=[
            ("lp", {"n_neighbors": [1, 2], "label_id": "first"}),
            ("lp", {"n_neighbors": 1, "label_id": "second"}),
        ],
    )
    first, other_size, second = exp.result("pca", "pairs")["evaluations"]
    other_size.info["label_digest"] = second.info["label_digest"]
    exp.save()
    (tmp_path / "data/pairs-target.feather").unlink()
    saved = read_experiment("history", drnb_home=tmp_path)
    saved.to_df(metrics=[first.label, second.label])
    assert "different ordered labels" not in caplog.text
    assert saved.to_df().shape == (1, 3)
    assert "different ordered labels" in caplog.text
    caplog.clear()
    results_to_df(saved.results["pca"])
    assert "different ordered labels" in caplog.text


def test_old_label_headings_use_the_recorded_selector(tmp_path, monkeypatch):
    monkeypatch.setenv("DRNB_HOME", str(tmp_path))
    for column in ("first", "second"):
        lp = ("lp", {"n_neighbors": [1], "label_id": column})
        source = _pairs(tmp_path, column, evaluations=[lp])
        source.result("pca", "pairs")["evaluations"][0].label = "lpb-1"
        source.save()
    first, second = read_experiment("first"), read_experiment("second")
    assert first.status().loc["pairs", "pca"] == "completed"
    assert first.to_df(metrics="lpb-1").iloc[0, 0] == 1
    merge_experiments(first, second, name="combined")
    saved = read_experiment("combined")
    assert saved.status().loc["pairs", "pca"] == "completed"
    assert saved.to_df()["pca"].loc["pairs"].to_dict() == {
        "lpb-1-col=first": 1,
        "lpb-1-col=second": 0,
    }
    with pytest.raises(ValueError, match="Ambiguous metric"):
        saved.to_df(metrics="lpb-1")


def test_old_score_without_selector_cannot_satisfy_default(tmp_path, monkeypatch):
    monkeypatch.setenv("DRNB_HOME", str(tmp_path))
    exp = _pairs(tmp_path, "old", evaluations=[("lp", {"n_neighbors": [1]})])
    score = exp.result("pca", "pairs")["evaluations"][0]
    score.info.pop("label_id")
    score.info.pop("label_digest")
    score.value = 0.5
    exp.save()
    saved = read_experiment("old")
    assert saved.status().loc["pairs", "pca"] == "evals_partial(0/1)"
    assert saved.to_df()["pca"].loc["pairs"].to_dict() == {"lpb-1-unverified": 0.5}
    saved.run()
    assert read_experiment("old").to_df()["pca"].loc["pairs"].to_dict() == {
        "lpb-1": 0,
        "lpb-1-unverified": 0.5,
    }


@pytest.mark.parametrize("route", ["save", "merge", "donor", "recipient"])
def test_edited_label_request_survives_checkpoint(monkeypatch, tmp_path, route):
    monkeypatch.setenv("DRNB_HOME", str(tmp_path))
    lp = ("lp", {"n_neighbors": [1], "label_id": "first"})
    exp = _pairs(tmp_path, "source", evaluations=[lp])
    assert exp.to_df().iloc[0, 0] == 1
    exp.evaluations[0][1]["label_id"] = "second"
    if route == "merge":
        exp = merge_experiments(exp, Experiment(name="empty"))
    elif route == "donor":
        exp = merge_experiments(exp, _pairs(tmp_path, "other"))
    elif route == "recipient":
        exp = merge_experiments(_pairs(tmp_path, "other"), exp)
    exp.save()
    saved = read_experiment(exp.name)
    saved.run()
    assert read_experiment(exp.name).to_df().iloc[0, 0] == 0


def test_merged_partial_fit_resumes_without_rescoring_offline_labels(
    monkeypatch, tmp_path
):
    monkeypatch.setenv("DRNB_HOME", str(tmp_path))
    lp = ("lp", {"n_neighbors": [1], "label_id": "first"})
    source = _pairs(tmp_path, "source", evaluations=[lp, "gs"])
    scores = source.result("pca", "pairs")["evaluations"]
    expected = scores.pop().value
    source.save()
    (tmp_path / "data/pairs-target.feather").rename(tmp_path / "offline.feather")
    merged = merge_experiments(read_experiment("source"), Experiment(name="empty"))
    assert merged.status().loc["pairs", "pca"] == "evals_partial(1/2)"
    merged.run()
    label, global_score = read_experiment(merged.name).result("pca", "pairs")[
        "evaluations"
    ]
    assert label.value == 1
    assert global_score.value == pytest.approx(expected)


@pytest.mark.parametrize("change", ["order", "unrelated", "legacy", "selector"])
def test_merge_checks_the_labels_used_to_score_the_fit(monkeypatch, tmp_path, change):
    left, right = tmp_path / "left", tmp_path / "right"
    monkeypatch.setenv("DRNB_HOME", str(left))
    lp = ("lp", {"n_neighbors": [1], "label_id": "first"})
    source = _pairs(left, "source", evaluations=[lp, "gs"])
    scores = source.result("pca", "pairs")["evaluations"]
    assert scores[0].value == 1
    if change == "legacy":
        scores[0].info.pop("label_digest", None)
        source.save()
    elif change == "selector":
        scores[0].info["label_id"] = "second"
        source.save()

    # Identical class counts. Only the selected column and row order matter.
    paired = [0, 0, 1, 1, 2, 2]
    permuted = change in ("order", "selector")
    target = pd.DataFrame(
        {
            "first": [0, 1, 0, 2, 1, 2] if permuted else paired,
            "second": paired if change == "selector" else np.arange(6),
        }
    )
    other = _pairs(right, "other", target=target)
    merged = merge_experiments(read_experiment("source"), other, name="both")
    merged.save()
    saved = read_experiment("both")
    assert saved.status().loc["pairs", "pca"] == (
        "completed" if change == "unrelated" else "evals_partial(1/2)"
    )
    saved.run()
    result = read_experiment("both").result("pca", "pairs")
    assert result["context"].drnb_home == right
    np.testing.assert_array_equal(
        result["coords"], other.result("pca", "pairs")["coords"]
    )
    label, global_score = result["evaluations"]
    assert label.value == (0 if permuted else 1)
    assert global_score.value == scores[1].value


def _nnp(metric):
    return ("nnp", {"n_neighbors": [15], "metric": metric})


EUCLIDEAN = "nnp-15-noself-euclidean"
COSINE = "nnp-15-noself-cosine"


def _save(name, metric, value, dataset="toy", offset=0, *, input_digest=None):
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
    if input_digest is not None:
        exp.results["pca"][dataset]["context"] = EmbedContext(
            dataset, "pca", input_digest=input_digest
        )
    exp.save()
    return read_experiment(name)


def test_merge_preserves_distinct_scores_for_the_same_embedding(tmp_path, monkeypatch):
    monkeypatch.setenv("DRNB_HOME", str(tmp_path))
    first = _save("one", "euclidean", 0.25, input_digest="a")
    second = _save("two", "cosine", 0.5, input_digest="a")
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
        merge_experiments(first, second, assume_same_input=True)


@pytest.mark.parametrize("inputs", [(None, "a"), ("a", None), (None, None)])
def test_pooling_scores_requires_verified_inputs_or_confirmation(
    tmp_path, monkeypatch, inputs
):
    monkeypatch.setenv("DRNB_HOME", str(tmp_path))
    first = _save("one", "euclidean", 0.25, input_digest=inputs[0])
    second = _save("two", "cosine", 0.5, input_digest=inputs[1])
    with pytest.raises(ValueError, match="assume_same_input"):
        merge_experiments(first, second, name="both")
    merge_experiments(first, second, name="both", assume_same_input=True).save()
    scores = read_experiment("both").to_df()["pca"]
    assert scores.loc["toy"].to_dict() == {EUCLIDEAN: 0.25, COSINE: 0.5}


def test_merge_checks_features_even_when_coordinates_match(tmp_path, monkeypatch):
    monkeypatch.setenv("DRNB_HOME", str(tmp_path))
    first = _save("one", "euclidean", 0.25, input_digest="a")
    second = _save("two", "cosine", 0.5, input_digest="b")
    # The first dataset can be copied. The conflict is in the second dataset.
    early = _save("early", "euclidean", 0.125, dataset="other")
    left = merge_experiments(early, first)
    _save("dest", "euclidean", 0.75, dataset="other")
    with pytest.raises(ValueError, match="different inputs"):
        merge_experiments(left, second, name="dest", overwrite=True)
    assert read_experiment("dest").to_df().iloc[0, 0] == 0.75

    with pytest.raises(ValueError, match="different inputs"):
        merge_experiments(first, second, name="retry", assume_same_input=True)
    same = _save("another", "cosine", 0.5, input_digest="a")
    assert merge_experiments(first, same, name="retry").to_df().shape == (1, 2)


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


def test_legacy_scores_with_equal_counts_need_new_labels_without_refitting(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("DRNB_HOME", str(tmp_path))
    data = np.random.default_rng(432).normal(size=(21, 3))
    (tmp_path / "data").mkdir()
    np.save(tmp_path / "data/toy-data.npy", data)
    coords = data[:, :2]
    exp = Experiment(
        name="legacy",
        datasets=["toy"],
        evaluations=[("rte", {"metric": "cosine", "random_state": 42})],
    )
    exp.add_method("pca")
    old = "rte-5-cosine"
    exp.results = {
        "pca": {
            "toy": {"coords": coords, "evaluations": [EvalResult("RTE", old, 0.75)]}
        }
    }
    exp.save()

    reopened = read_experiment("legacy")
    # A previous version considered its one cosine score complete.
    reopened.run_info["pca"]["toy"].update(status="completed", evals_completed=1)
    assert reopened.status().loc["toy", "pca"] == "evals_partial(0/1)"
    reopened.run()
    updated = read_experiment("legacy")
    assert updated.status().loc["toy", "pca"] == "completed"
    np.testing.assert_array_equal(updated.results["pca"]["toy"]["coords"], coords)
    scores = updated.to_df()["pca"].loc["toy"]
    assert scores[old] == 0.75
    assert 0 <= scores["rte-5-cosine-to-euclidean"] <= 1


def test_scores_remain_available_when_coordinates_are_offline(tmp_path, monkeypatch):
    monkeypatch.setenv("DRNB_HOME", str(tmp_path))
    exp = _save("summary", "cosine", 0.75)
    # Metadata is readable even when the coordinates are offline.
    (path,) = (tmp_path / "experiments" / "summary").rglob("coords.npz")
    path.rename(path.with_suffix(".offline"))
    assert exp.to_df().loc["toy", ("pca", "nnp-15")] == 0.75
    assert exp.status().loc["toy", "pca"] == "missing"
