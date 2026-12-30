import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from drnb.embed.context import EmbedContext
from drnb.embed.pipeline import create_pipeline
from drnb.eval.labelpres import (
    LabelPreservationEval,
    count_integers,
    get_counts,
    label_pres,
    label_presv,
    majority_vote,
)
from drnb.experiment import Experiment, read_experiment
from drnb.nnplugins import registry


def test_majority_vote_all_ties():
    true_labels = np.array([0, 1, 2, 3, 4])
    predicted_labels = np.array(
        [
            [0, 1, 0, 1, 2],
            [1, 2, 1, 2, 3],
            [2, 3, 2, 3, 4],
            [3, 4, 3, 4, 0],
            [4, 1, 4, 1, 2],
        ]
    )

    assert_allclose(
        majority_vote(true_labels, predicted_labels),
        [0.5, 0.5, 0.5, 0.5, 0.5],
        rtol=1e-3,
        atol=1e-6,
    )


def test_majority_vote_ties_with_one_failure():
    true_labels = np.array([0, 1, 2, 3, 4])
    predicted_labels = np.array(
        [
            [0, 1, 0, 1, 2],
            [1, 2, 1, 2, 3],
            [2, 3, 2, 3, 4],
            [3, 4, 4, 4, 2],
            [4, 0, 4, 0, 1],
        ]
    )

    assert_allclose(
        majority_vote(true_labels, predicted_labels),
        [0.5, 0.5, 0.5, 0.0, 0.5],
        rtol=1e-3,
        atol=1e-6,
    )


def test_mixed_results():
    true_labels = np.array([1, 0, 2, 3, 4, 0])
    predicted_labels = np.array(
        [
            [2, 1, 2],  # Incorrect classification (Majority is 2)
            [0, 0, 1],  # Correct classification (Majority is 0)
            [2, 2, 3],  # Correct classification (Majority is 2)
            [3, 4, 4],  # Incorrect classification (Majority is 4)
            [
                4,
                1,
                2,
            ],  # Tie (No majority vote, multiple labels have the same highest count)
            [0, 4, 1],  # Tie
        ]
    )
    assert_allclose(
        majority_vote(true_labels, predicted_labels),
        [0.0, 1.0, 1.0, 0.0, 1 / 3, 1 / 2],
        rtol=1e-3,
        atol=1e-6,
    )


def test_count_integers():
    numbers = np.array([1, 2, 3, 2, 1, 2, 3, 1, 1, 2])
    counts = count_integers(numbers)
    assert_array_equal(counts, np.array([0, 4, 4, 2]))


def test_get_counts():
    numbers = [1, 2, 3, 2, 1, 2, 3, 1, 1, 2]
    counts = get_counts(numbers)
    assert_array_equal(counts, np.array([4, 4, 2, 4, 4, 4, 2, 4, 4, 4]))


def test_label_scores():
    labels = np.array([0, 1, 2, 3, 0])
    idx = np.array([[1, 2], [2, 3], [3, 4], [4, 0], [0, 1]])
    sizes = [1, 2, 3]
    # Only the last point earns credit. The third neighbor is unavailable.
    assert_allclose(
        label_presv(labels, idx, sizes),
        [[0, 0, 0, 0, 1], [0, 0, 0, 0, 2 / 3], [np.nan] * 5],
    )
    assert_allclose(label_pres(labels, idx, sizes), [1 / 8, 1 / 12, np.nan])
    assert_allclose(
        label_pres(labels, idx, sizes, balanced=False), [1 / 5, 2 / 15, np.nan]
    )


@pytest.mark.parametrize("order", [[0, 1, 2, 3, 4], [2, 3, 4, 0, 1]])
def test_label_scores_follow_classes_across_permutations(order):
    # Gaps in categorical codes do not represent additional classes.
    labels = np.array([3, 3, 1, 1, 1], dtype=np.int8)
    idx = np.array([[1, 2], [0, 2], [3, 0], [4, 1], [2, 1]])
    labels = labels[order]
    idx = np.argsort(order)[idx[order]]

    # Perfect at k=1. At k=2 every vote ties, with class frequencies 2 and 3.
    tied = np.where(labels == 3, 2 / 5, 3 / 5)
    assert_allclose(label_presv(labels, idx, [1, 2]), [np.ones(5), tied])
    assert_allclose(label_pres(labels, idx, [1, 2]), [1, 1 / 2])
    assert_allclose(label_pres(labels, idx, [1, 2], balanced=False), [1, 13 / 25])


def test_equal_class_frequencies_give_equal_averages():
    labels = np.array([0, 1, 2, 3])
    idx = np.array([[0, 0], [2, 1], [3, 0], [1, 0]])
    for balanced in (True, False):
        assert_allclose(label_pres(labels, idx, [1, 2], balanced), [1 / 4, 3 / 8])


@pytest.mark.parametrize(
    ("metric", "expected"), [("euclidean", [1, 0, 0, 1]), ("cosine", [1, 1, 1, 1])]
)
def test_label_evaluator_uses_selected_target_and_metric(
    tmp_path, monkeypatch, metric, expected
):
    monkeypatch.setenv("DRNB_HOME", str(tmp_path))
    monkeypatch.setenv("DRNB_NN_PLUGINS_ROOT", str(tmp_path / "absent"))
    monkeypatch.setattr(registry, "_registry", None)
    # Centered 2D points. Full PCA preserves distances and angles.
    data = np.array([[-5.0, -5.0], [1.0, -3.0], [-1.0, 1.0], [5.0, 7.0]])
    (tmp_path / "selected").mkdir()
    np.save(tmp_path / "selected/toy-data.npy", data)
    np.save(tmp_path / "selected/toy-target.npy", [1, 2, 1, 2])
    np.save(tmp_path / "selected/toy-group.npy", [1, 1, 2, 2])
    pipeline = create_pipeline(
        "pca",
        data_config={"sub_dir": "selected", "target_suffix": "group"},
        plot=False,
        eval_metrics=[("lp", {"metric": metric, "n_neighbors": [1]})],
    )

    result = pipeline.run("toy")
    (score,) = result["evaluations"]
    assert score.info["metric"] == metric
    assert score.value == np.mean(expected)

    experiment = Experiment(name="trial", datasets=["toy"])
    experiment.add_method("pca")
    experiment.results = {"pca": {"toy": result}}
    experiment.save()
    saved = read_experiment("trial").results["pca"]["toy"]
    evaluator = LabelPreservationEval(metric=metric, n_neighbors=[1])
    assert_array_equal(
        evaluator.evaluatev(data, saved["coords"], saved["context"]), [expected]
    )


@pytest.mark.parametrize("metric", ["hamming", "jaccard"])
def test_tied_binary_rows_only_vote_for_other_samples(tmp_path, metric):
    data = np.array(
        [[1, 0, 0], [1, 0, 0], [0, 1, 1], [0, 1, 1], [0, 1, 1], [0, 1, 0]],
        dtype=np.float32,
    )
    (tmp_path / "data").mkdir()
    target = tmp_path / "data/toy-target.npy"
    ctx = EmbedContext("toy", "demo", drnb_home=tmp_path)
    evaluator = LabelPreservationEval(metric=metric, n_neighbors=[1, 2])
    np.save(target, np.arange(len(data)))
    assert_array_equal(evaluator.evaluatev(data, data, ctx), np.zeros((2, 6)))
    # Other rows at distance zero are genuine peers.
    np.save(target, [0, 0, 1, 1, 1, 2])
    assert_array_equal(evaluator.evaluatev(data, data, ctx)[0], [1, 1, 1, 1, 1, 0])


def test_integer_label_neighborhood_matches_singleton_list(tmp_path):
    coords = np.array([[0, 0], [0, 1], [5, 0], [5, 1]], dtype=np.float32)
    (tmp_path / "data").mkdir()
    np.save(tmp_path / "data/toy-target.npy", [0, 0, 1, 1])
    ctx = EmbedContext("toy", "demo", drnb_home=tmp_path)
    scalar = LabelPreservationEval(n_neighbors=1)
    sequence = LabelPreservationEval(n_neighbors=[1])
    assert scalar.requires() == sequence.requires()
    assert_array_equal(scalar.evaluatev(coords, coords, ctx), np.ones((1, 4)))
    assert scalar.evaluate(coords, coords, ctx) == sequence.evaluate(
        coords, coords, ctx
    )


def test_missing_target_does_not_score_row_ids(tmp_path):
    coords = np.eye(3)
    (tmp_path / "data").mkdir()
    np.save(tmp_path / "data/toy.npy", coords)
    ctx = EmbedContext("toy", "demo", drnb_home=tmp_path)
    evaluator = LabelPreservationEval(n_neighbors=[1, 2])

    scores = evaluator.evaluate(coords, coords, ctx)
    assert_array_equal([s.value for s in scores], np.full(2, np.nan))
    assert_array_equal(
        evaluator.evaluatev(coords, coords, ctx), np.full((2, 3), np.nan)
    )


def test_incomplete_target_is_not_an_extra_class(tmp_path):
    coords = np.eye(3)
    (tmp_path / "data").mkdir()
    np.save(tmp_path / "data/toy-target.npy", [0, 1, np.nan])
    ctx = EmbedContext("toy", "demo", drnb_home=tmp_path)
    with pytest.raises(ValueError, match="missing labels"):
        LabelPreservationEval().evaluate(coords, coords, ctx)


def test_labels_must_match_neighbor_rows():
    with pytest.raises(ValueError, match="one label"):
        label_pres(np.array([1, 1, 0]), np.array([[1], [0]]), [1])


@pytest.mark.parametrize("score", [label_pres, label_presv])
@pytest.mark.parametrize("size", [0, -1])
def test_label_scores_reject_nonpositive_sizes_in_a_list(score, size):
    with pytest.raises(ValueError, match="positive"):
        score(np.array([0, 1, 1]), np.array([[1, 2], [2, 0], [1, 0]]), [1, size])
