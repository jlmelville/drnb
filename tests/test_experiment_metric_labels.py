import numpy as np
import pytest

from drnb.eval.base import EvalResult
from drnb.experiment import Experiment, merge_experiments
from drnb.experiment.common import expected_eval_labels


def _nnp(metric):
    return ("nnp", {"n_neighbors": [15], "metric": metric})


def test_run_rejects_ambiguous_metrics_before_embedding(tmp_path):
    exp = Experiment(name="test", datasets=["toy"], drnb_home=tmp_path)
    exp.add_method("pca")
    exp.add_evaluations([_nnp("euclidean"), _nnp("cosine")])
    with pytest.raises(ValueError, match="Ambiguous evaluation label 'nnp-15'"):
        exp.run()
    assert not (tmp_path / "experiments" / "test").exists()


def test_merge_cannot_mark_different_metrics_complete(tmp_path):
    first = Experiment(name="x", drnb_home=tmp_path, evaluations=[_nnp("euclidean")])
    second = Experiment(name="y", drnb_home=tmp_path, evaluations=[_nnp("cosine")])
    assert expected_eval_labels(first.evaluations) == ["nnp-15"]
    with pytest.raises(ValueError, match="nnp-15"):
        merge_experiments(first, second)


def test_reporting_refuses_existing_collisions(tmp_path):
    exp = Experiment(name="old", datasets=["toy"], drnb_home=tmp_path)
    exp.add_method("pca")
    exp.results = {
        "pca": {
            "toy": {
                "coords": np.zeros((2, 2)),
                "evaluations": [
                    EvalResult("NNP", "nnp-15-noself-euclidean", 0.25),
                    EvalResult("NNP", "nnp-15-noself-cosine", 0.5),
                ],
            }
        }
    }
    with pytest.raises(ValueError, match="nnp-15"):
        exp.to_df()
