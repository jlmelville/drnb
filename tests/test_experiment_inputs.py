"""A saved fit belongs to the ordered rows at its own source."""

import logging
from unittest.mock import patch

import numpy as np
import pytest

from drnb.experiment import Experiment, merge_experiments, read_experiment
from drnb.io.dataset import read_data_pipeline
from drnb.io.pipeline import create_data_pipeline


@pytest.fixture
def rows(tmp_path, monkeypatch):
    monkeypatch.setenv("DRNB_HOME", str(tmp_path))
    return np.random.default_rng(42).normal(size=(24, 4)).astype(np.float32)


def fit(home, rows, name):
    home.mkdir(exist_ok=True)
    create_data_pipeline("npy", drnb_home=home).run("toy", rows)
    exp = Experiment(name=name, drnb_home=home, datasets=["toy"], evaluations=["gs"])
    exp.add_method("pca", name=name)
    exp.run()
    return exp


def test_changed_rows_warn_without_loading_arrays_or_replacing_fit(
    tmp_path, rows, caplog
):
    original = fit(tmp_path, rows, "trial")
    saved = read_experiment("trial")
    assert saved.status().iloc[0, 0] == "completed"
    folder = tmp_path / "experiments/trial"

    def snapshot():
        return {p: p.read_bytes() for p in folder.rglob("*") if p.is_file()}

    before = snapshot()
    writer = create_data_pipeline("npy")
    writer.run("toy", rows[::-1])
    caplog.set_level(logging.WARNING, logger="drnb")
    caplog.clear()
    with (
        patch("numpy.load", side_effect=AssertionError("loaded an array")),
        patch(
            "drnb.embed.pipeline.create_pipeline", side_effect=AssertionError("refit")
        ),
    ):
        assert original.status().iloc[0, 0] == "input changed"
        assert saved.status().iloc[0, 0] == "input changed"
        saved.run()
        assert saved.to_df().equals(original.to_df())
    (warning,) = caplog.messages
    assert (
        "input changed" in warning.lower() and "trial" in warning and "toy" in warning
    )
    assert snapshot() == before

    saved.add_evaluations(("rte", {"random_state": 42}))
    assert saved.status().iloc[0, 0] == "input changed"
    with pytest.raises(ValueError, match="toy"):
        saved.run()
    assert snapshot() == before
    writer.run("toy", rows)
    assert saved.status().iloc[0, 0] == "evals_partial(1/2)"
    saved.run()
    assert read_experiment("trial").status().iloc[0, 0] == "completed"


@pytest.mark.parametrize("same_rows", [False, True])
def test_merged_fit_checks_its_source_even_after_reconnecting(
    tmp_path, rows, caplog, same_rows
):
    left = fit(tmp_path, rows[::-1] if same_rows else rows, "left")
    source = tmp_path / "other"
    right = fit(source, rows[::-1], "right")
    merge_experiments(left, right, name="merged")
    assert read_experiment("merged").status().eq("completed").all().all()

    offline = source.rename(tmp_path / "offline")
    saved = read_experiment("merged")
    caplog.set_level(logging.WARNING, logger="drnb")
    caplog.clear()
    assert saved.status().eq("completed").all().all()
    saved.run()
    assert not caplog.messages
    assert saved.to_df(methods="right").equals(right.to_df())

    # Even when a matching local copy was available, the source takes precedence.
    offline.rename(source)
    create_data_pipeline("npy", drnb_home=source).run("toy", rows)
    assert saved.status().loc["toy"].to_dict() == {
        "left": "completed",
        "right": "input changed",
    }
    saved.run()
    (warning,) = caplog.messages
    assert "right" in warning and "toy" in warning
    # A method edit must not refit in the destination even if its rows match.
    saved.methods[1] = (("randproj", {"params": {"random_state": 5}}), "right")
    assert saved.status().loc["toy", "right"] == "input changed"
    with pytest.raises(ValueError, match="toy"):
        saved.run()
    assert read_experiment("merged").methods == left.methods + right.methods


def test_absent_input_record_is_not_a_mismatch(tmp_path, rows, caplog):
    original = fit(tmp_path, rows, "trial")
    (tmp_path / "data").rename(tmp_path / "offline")
    saved = read_experiment("trial")
    caplog.set_level(logging.WARNING, logger="drnb")
    caplog.clear()
    assert saved.status().iloc[0, 0] == "completed"
    saved.run()
    assert not caplog.messages
    assert saved.to_df().equals(original.to_df())
    saved.add_evaluations("rte")
    with pytest.raises(ValueError, match="toy"):
        saved.run()


def test_check_reads_once_per_source_and_refreshes_between_calls(tmp_path, rows):
    writer = create_data_pipeline("npy")
    writer.run("toy", rows)
    exp = Experiment(name="comparison", datasets=["toy"])
    exp.add_method("pca")
    exp.add_method("randproj", params={"random_state": 42})
    exp.run()
    saved = read_experiment("comparison")
    with patch("drnb.io.dataset.read_data_pipeline", wraps=read_data_pipeline) as read:
        assert saved.status().eq("completed").all().all()
        read.assert_called_once()
        read.reset_mock()
        saved.run()
        read.assert_called_once()
    writer.run("toy", rows[::-1])
    assert saved.status().eq("input changed").all().all()
