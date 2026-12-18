import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from drnb.eval.labelpres import (
    count_integers,
    get_counts,
    label_pres,
    label_presv,
    majority_vote,
)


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


def test_missing_labels_preserve_output_shape():
    idx = np.array([[1], [2], [0]])
    assert_array_equal(label_pres(None, idx, [1, 2]), np.full(2, np.nan))
    assert_array_equal(label_presv(None, idx, [1, 2]), np.full((2, 3), np.nan))
