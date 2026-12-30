"""Adding evaluations must keep the exact fit and scores that were saved."""

from typing import assert_type
from unittest.mock import patch

import numpy as np
import pytest

from drnb.embed.pipeline import EmbedderPipeline
from drnb.eval.globalscore import GlobalScore
from drnb.eval.rpc import random_pair_correl_eval
from drnb.eval.rte import RandomTripletEval, random_triplet_eval
from drnb.experiment import Experiment, merge_experiments, read_experiment
from drnb.io.pipeline import create_data_pipeline
from drnb.types import PipelineResult


@pytest.fixture
def rows(tmp_path, monkeypatch):
    monkeypatch.setenv("DRNB_HOME", str(tmp_path))
    data = np.random.default_rng(44).normal(size=(40, 9)).astype(np.float32)
    create_data_pipeline("npy").run("toy", data)
    return data


def fit(evaluations):
    exp = Experiment(name="original", datasets=["toy"], evaluations=evaluations)
    exp.add_method("randproj", params={"random_state": 11})
    exp.run()
    return exp.result("randproj", "toy")


@pytest.mark.parametrize("route", ["direct", "save-as", "merge"])
def test_add_score_on_reopen(rows, tmp_path, monkeypatch, route):
    original = fit(["gs"])
    exp = read_experiment("original")
    if route == "merge":
        # The destination has the same name for a different row order.
        other = tmp_path / "other"
        other.mkdir()
        monkeypatch.setenv("DRNB_HOME", str(other))
        create_data_pipeline("npy").run("toy", rows[::-1])
        merge_experiments(Experiment(drnb_home=other), exp, name="both")
        exp = read_experiment("both")

    exp.add_evaluations(("rte", {"random_state": 42}))
    if route == "save-as":
        exp.save("copy")
        exp = read_experiment("copy")
    assert exp.status().iloc[0, 0] == "evals_partial(1/2)"

    with (
        patch.object(EmbedderPipeline, "run", side_effect=AssertionError("refit")),
        patch.object(GlobalScore, "evaluate", side_effect=AssertionError("rescored")),
        patch.object(
            RandomTripletEval,
            "evaluate",
            autospec=True,
            side_effect=RandomTripletEval.evaluate,
        ) as score,
    ):
        exp.run()
        saved = read_experiment(exp.name)
        assert saved.status().iloc[0, 0] == "completed"
        saved.run()
        score.assert_called_once()

    result = saved.result("randproj", "toy")
    assert_type(result, PipelineResult)
    np.testing.assert_array_equal(result["coords"], original["coords"])
    assert result["version_info"] == original["version_info"]
    old, added = result["evaluations"]
    assert old == original["evaluations"][0]
    assert added.value == pytest.approx(
        random_triplet_eval(rows, original["coords"], random_state=42)
    )
    if route == "save-as":
        assert read_experiment("original").to_df().shape == (1, 1)


def test_uncached_pairs_match_across_methods_and_later_scores(rows):
    exp = Experiment(name="comparison", datasets=["toy"], evaluations=["rte"])
    exp.add_method("pca")
    exp.add_method("randproj", params={"random_state": 11})
    exp.run()
    saved = read_experiment("comparison")
    saved.add_evaluations("rpc")
    saved.run()

    pairs = np.random.default_rng(42).choice(len(rows), (len(rows), 5, 2))
    for method in ("pca", "randproj"):
        coords = exp.result(method, "toy")["coords"]
        rte, rpc = saved.result(method, "toy")["evaluations"]
        assert rte.value == pytest.approx(
            random_triplet_eval(rows, coords, triplets=pairs)
        )
        assert rpc.value == pytest.approx(
            random_pair_correl_eval(rows, coords, triplets=pairs)
        )


def test_spearman_can_be_added_alongside_saved_pearson(rows):
    original = fit(["rpc"])
    exp = read_experiment("original")
    exp.add_evaluations(("rpc", {"method": "spearman"}))
    with patch.object(EmbedderPipeline, "run", side_effect=AssertionError("refit")):
        exp.run()

    saved = read_experiment("original")
    pearson, spearman = saved.result("randproj", "toy")["evaluations"]
    assert pearson == original["evaluations"][0]
    assert pearson.label == "rpc-5-euclidean"
    assert spearman.label == "rpc-spearman-5-euclidean"
    assert spearman.info["method"] == "spearman"
    assert spearman.value == pytest.approx(
        random_pair_correl_eval(rows, original["coords"], method="spearman")
    )
    scores = saved.to_df()["randproj"]
    assert scores.loc["toy", "rpc-5"] == pearson.value
    assert scores.loc["toy", "rpc-spearman"] == spearman.value


def test_pending_seed_edit_cannot_inherit_a_score_with_the_same_label(rows):
    original = fit([("rte", {"random_state": 11})])
    exp = read_experiment("original")
    exp.evaluations[0][1]["random_state"] = 42
    exp.save()
    pending = read_experiment("original")
    pending.add_evaluations("gs")
    assert pending.status().iloc[0, 0] == "stale"
    pending.run()
    changed = read_experiment("original").result("randproj", "toy")
    score = changed["evaluations"][0]
    previous = original["evaluations"][0]
    assert score.label == previous.label
    assert score.value != previous.value
    assert score.value == pytest.approx(
        random_triplet_eval(rows, changed["coords"], random_state=42)
    )


def test_merge_keeps_a_pending_addition_when_the_union_changes_order(rows):
    original = fit(["gs"])
    pending = read_experiment("original")
    pending.add_evaluations(("rte", {"random_state": 42}))
    first = Experiment(evaluations=[("rpc", {"random_state": 42})])
    merge_experiments(first, pending, name="merged")
    merged = read_experiment("merged")
    assert merged.status().iloc[0, 0] == "evals_partial(1/3)"
    with patch.object(EmbedderPipeline, "run", side_effect=AssertionError("refit")):
        merged.run()
    scores = read_experiment("merged").result("randproj", "toy")["evaluations"]
    assert [s.eval_type for s in scores] == ["RPC", "GS", "RTE"]
    assert scores[1] == original["evaluations"][0]


def test_resume_after_only_one_dataset_received_its_first_score(rows):
    create_data_pipeline("npy").run("other", rows[::-1])
    exp = Experiment(name="two", datasets=["toy", "other"])
    exp.add_method("pca")
    exp.run()
    pending = read_experiment("two")
    pending.add_evaluations("gs")
    evaluate = GlobalScore.evaluate

    def interrupt(self, x, coords, ctx):
        if ctx.dataset_name == "other":
            raise RuntimeError("interrupted")
        return evaluate(self, x, coords, ctx)

    with patch.object(EmbedderPipeline, "run", side_effect=AssertionError("refit")):
        with (
            patch.object(GlobalScore, "evaluate", interrupt),
            pytest.raises(RuntimeError, match="interrupted"),
        ):
            pending.run()
        resumed = read_experiment("two")
        assert resumed.status()["pca"].tolist() == ["completed", "evals_partial(0/1)"]
        with patch.object(
            GlobalScore, "evaluate", autospec=True, side_effect=evaluate
        ) as score:
            resumed.run()
        score.assert_called_once()
        assert score.call_args.kwargs["ctx"].dataset_name == "other"
    assert read_experiment("two").status().eq("completed").all().all()


def test_missing_signature_cannot_certify_an_addition(rows):
    fit(["gs"])
    exp = read_experiment("original")
    del exp.run_info["randproj"]["toy"]["signature"]
    exp.add_evaluations("rte")
    exp.save("copy")
    assert read_experiment("copy").status().iloc[0, 0] == "stale"


def test_unrecorded_fit_requires_save_before_reuse(rows):
    exp = Experiment(name="trial", datasets=["toy"])
    exp.add_method("pca")
    supplied = np.ones((len(rows), 2))
    exp.results["pca"] = {"toy": {"coords": supplied}}

    # Only an explicit save associates supplied coordinates with the settings.
    assert exp.status().iloc[0, 0] == "stale"
    exp.save("accepted")
    assert exp.status().iloc[0, 0] == "completed"
    with patch.object(EmbedderPipeline, "run", side_effect=AssertionError("refit")):
        exp.run()
    np.testing.assert_array_equal(
        read_experiment("accepted").result("pca", "toy")["coords"], supplied
    )


def test_missing_saved_signature_requires_a_refit_even_after_save(rows):
    fit([])
    exp = read_experiment("original")
    del exp.run_info["randproj"]["toy"]["signature"]
    exp.result("randproj", "toy")["coords"][:] = 0
    exp.save()
    saved = read_experiment("original")
    assert saved.status().iloc[0, 0] == "stale"
    saved.run()
    assert saved.status().iloc[0, 0] == "completed"
    assert saved.result("randproj", "toy")["coords"].any()
