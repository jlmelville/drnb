from pathlib import Path

import numpy as np
import pytest

from drnb.embed.context import EmbedContext
from drnb.experiment import Experiment, merge_experiments, read_experiment
from drnb.io.dataset import DatasetReader


def test_data_defaults_follow_current_home(monkeypatch, tmp_path):
    for name in ("first", "second"):
        home = tmp_path / name
        monkeypatch.setenv("DRNB_HOME", str(home))
        assert DatasetReader().drnb_home == home
        assert EmbedContext("toy", "pca").drnb_home == home


@pytest.mark.parametrize("home_type", [str, Path])
def test_experiment_reads_and_writes_in_explicit_home(monkeypatch, tmp_path, home_type):
    default = tmp_path / "default"
    selected = tmp_path / "selected"
    monkeypatch.setenv("DRNB_HOME", str(default))
    for path, n in ((default, 4), (selected, 6)):
        (path / "data").mkdir(parents=True)
        np.save(path / "data" / "toy-data.npy", np.arange(3 * n).reshape(n, 3))

    exp = Experiment(name="probe", datasets=["toy"], drnb_home=home_type(selected))
    exp.add_method("pca")
    exp.run()
    result = exp.results["pca"]["toy"]
    assert result["coords"].shape == (6, 2)
    assert result["context"].drnb_home == selected
    assert (selected / "experiments" / "probe" / "manifest.json").exists()
    assert not (default / "experiments").exists()


@pytest.mark.parametrize("home_type", [str, Path])
def test_read_experiment_selects_and_keeps_the_requested_home(
    tmp_path, monkeypatch, home_type
):
    default = tmp_path / "default"
    other = tmp_path / "other"
    monkeypatch.setenv("DRNB_HOME", str(default))
    for home, n in ((default, 5), (other, 8)):
        (home / "data").mkdir(parents=True)
        np.save(home / "data/toy-data.npy", np.arange(3 * n).reshape(n, 3))
        trial = Experiment(name="same", datasets=["toy"], drnb_home=home)
        trial.add_method("pca")
        trial.run()

    monkeypatch.chdir(tmp_path)
    selected = read_experiment("same", drnb_home=home_type("other"))
    monkeypatch.chdir(default)
    assert selected.drnb_home == other
    assert selected.result("pca", "toy")["coords"].shape == (8, 2)
    assert read_experiment("same").result("pca", "toy")["coords"].shape == (5, 2)
    selected.save("copy")
    assert (other / "experiments/copy/manifest.json").exists()
    assert not (default / "experiments/copy").exists()


def test_merged_scores_follow_each_saved_home_without_cached_triplets(
    monkeypatch, tmp_path
):
    monkeypatch.chdir(tmp_path)
    rows = np.random.default_rng(84).normal(size=(32, 2))

    def fit(name, data, metric):
        home = Path(name)
        (home / "data").mkdir(parents=True)
        # Like older preparations, these files have no recorded input digest.
        np.save(home / "data/toy-data.npy", data)
        exp = Experiment(
            name=name,
            datasets=["toy"],
            evaluations=[(metric, {"random_state": 42})],
            drnb_home=home,
        )
        exp.add_method("pca", name=name)
        exp.run()
        return exp

    left = fit("left", rows[::-1], "rte")
    right = fit("right", rows, "rpc")
    merge_experiments(left, right, name="both").save()
    monkeypatch.setenv("DRNB_HOME", str(tmp_path / "left"))
    reopened = read_experiment("both")
    monkeypatch.chdir(tmp_path / "left")
    reopened.run()
    # Each two-dimensional PCA preserves all triplets in its own row order.
    scores = read_experiment("both").to_df()
    assert scores.loc["toy", ("right", "rte-5")] == 1


@pytest.mark.parametrize("saved_home", [None, Path(".")])
def test_legacy_diagnostics_use_the_opened_home(monkeypatch, tmp_path, saved_home):
    from drnb.plot import plot_embedding

    rows = np.random.default_rng(84).normal(size=(32, 2))
    for folder, data in (("first", rows), ("second", rows[::-1])):
        (tmp_path / folder / "data").mkdir(parents=True)
        np.save(tmp_path / folder / "data/toy-data.npy", data)
    monkeypatch.setenv("DRNB_HOME", ".")
    monkeypatch.chdir(tmp_path / "first")
    exp = Experiment(name="saved", datasets=["toy"])
    exp.add_method("pca")
    ctx = EmbedContext("toy", "pca", drnb_home=saved_home)
    exp.results = {"pca": {"toy": {"coords": rows, "context": ctx}}}
    exp.save()
    reopened = read_experiment("saved")

    monkeypatch.chdir(tmp_path / "second")
    fig = plot_embedding(
        reopened.result("pca", "toy"),
        backend="plotly",
        color_by=("rte", {"random_state": 42}),
    )
    np.testing.assert_array_equal(fig.data[0].marker.color, np.ones(len(rows)))
