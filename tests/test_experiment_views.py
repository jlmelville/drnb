"""Discovery and comparisons should work without touching unrelated fits."""

import json
import os
from pathlib import Path

import numpy as np
import pytest
from matplotlib.figure import Figure

import drnb.experiment as experiments
from drnb.embed.context import EmbedContext
from drnb.eval.base import EvalResult
from drnb.experiment import Experiment, read_experiment
from drnb.plot import plot_grid


def _saved(home, name, datasets, method, offset=0):
    home.mkdir(exist_ok=True)
    exp = Experiment(name=name, datasets=datasets, drnb_home=home)
    exp.add_method("pca", name=method)
    exp.add_evaluations(("rte", {"random_state": 42}))
    exp.results[method] = {
        dataset: {
            "coords": np.array([[0, 1], [2, 4], [1, 0]], dtype=float) + i,
            "evaluations": [EvalResult("RTE", "rte-5-euclidean", i / 10)],
            "context": EmbedContext(dataset, method, input_digest=str(offset)),
            "version_info": {"package": "example", "version": "1"},
        }
        for i, dataset in enumerate(datasets, start=offset)
    }
    exp.save()
    return exp


def test_discover_by_directory_without_loading_a_result(tmp_path, monkeypatch):
    monkeypatch.setenv("DRNB_HOME", str(tmp_path))
    assert experiments.list_experiments() == []
    base = tmp_path / "experiments"
    assert not base.exists()
    exp = _saved(tmp_path, "original", ["two", "one"], "baseline")
    (base / "original").rename(base / "copy")
    (base / "unfinished").mkdir()
    (base / "alias").symlink_to(base / "copy", target_is_directory=True)
    other = tmp_path / "elsewhere"
    _saved(other, "other", ["one"], "trial")
    assert experiments.list_experiments(drnb_home=other) == ["other"]
    # A manifest with an unsupported version can be listed but cannot be read.
    (base / "bad").mkdir()
    (base / "bad/manifest.json").write_text('{"format_version": 9}')
    assert experiments.list_experiments() == ["bad", "copy"]
    for read in (experiments.experiment_info, read_experiment):
        with pytest.raises(ValueError, match="version 9"):
            read("bad")
        with pytest.raises(FileNotFoundError):
            read("unfinished")
    info = experiments.experiment_info("copy")
    assert info.name == "copy"
    assert info.methods == ["baseline"]
    assert info.datasets == exp.datasets
    assert info.evaluations == exp.evaluations
    assert info.versions == exp.versions()


def test_header_never_falls_back_to_result_versions(tmp_path):
    exp = _saved(tmp_path, "old", ["one"], "base")
    path = tmp_path / "experiments/old/manifest.json"
    manifest = json.loads(path.read_text())
    del manifest["run_info"]["base"]["one"]["version_info"]
    path.write_text(json.dumps(manifest))

    info = experiments.experiment_info("old", drnb_home=tmp_path)
    assert info.versions["base"]["version"] == "unknown"
    saved = read_experiment("old", drnb_home=tmp_path)
    assert saved.versions() == exp.versions()


def test_paths_checked_only_for_results_in_use(tmp_path, monkeypatch):
    exp = _saved(tmp_path, "left", ["one", "two"], "base")
    exp.add_method("pca", name="unused")
    exp.results["unused"] = exp.results["base"]
    exp.save()
    directory = tmp_path / "experiments/left"
    resolved = []
    resolve = Path.resolve

    def record(path, *args, **kwargs):
        if path.is_relative_to(directory) and path != directory:
            resolved.append(path.relative_to(directory))
        return resolve(path, *args, **kwargs)

    listdir = os.listdir

    def check_listing(path):
        if Path(path).is_relative_to(directory):
            pytest.fail(f"Unexpected listing under {directory}")
        return listdir(path)

    with monkeypatch.context() as m:
        m.setattr(Path, "resolve", record)
        m.setattr(os, "listdir", check_listing)
        saved = read_experiment("left", drnb_home=tmp_path)
        rows = saved.select(methods="base", datasets="two")
        assert not resolved
        experiments.experiment_info("left", drnb_home=tmp_path)
        assert not resolved
    monkeypatch.setattr(Path, "resolve", record)
    selected = rows["two"]["base"]
    assert selected is not None
    xy = selected["coords"]
    np.testing.assert_array_equal(xy, exp.result("base", "two")["coords"])
    assert resolved == [Path(exp.run_info["base"]["two"]["shard"])]


def test_symlink_rejected_on_first_access_including_copy(tmp_path):
    _saved(tmp_path, "left", ["one", "two"], "base")
    first = tmp_path / "experiments/left/results/base/one"
    first.rename(first.with_name("other"))
    first.symlink_to(first.with_name("other"), target_is_directory=True)
    saved = read_experiment("left", drnb_home=tmp_path)
    assert saved.result("base", "two")["coords"].shape == (3, 2)
    with pytest.raises(ValueError, match="symlink"):
        saved.result("base", "one")
    with pytest.raises(ValueError, match="symlink"):
        saved.save("copy")


def test_compare_different_homes_without_merging(tmp_path, monkeypatch, caplog):
    left = tmp_path / "left"
    right = tmp_path / "right"
    _saved(left, "trial", ["one", "shared"], "base")
    reference = _saved(right, "trial", ["shared", "three"], "new", offset=2)
    first = read_experiment("trial", drnb_home=left).select()
    second = read_experiment("trial", drnb_home=right).select()
    before = set(tmp_path.rglob("*"))
    with monkeypatch.context() as m:
        m.setattr(np, "load", lambda *a, **kw: pytest.fail("unexpected array read"))
        view = experiments.combine(first, second)
        assert view.datasets == ["one", "shared", "three"]
        assert view.methods == ["base", "new"]
        assert view["one"]["new"] is None and view["three"]["base"] is None
        assert view["shared"]["base"] is first["shared"]["base"]
        assert view["shared"]["new"] is second["shared"]["new"]
        scores = view.to_df(metrics="rte-5")
        assert "different inputs" in caplog.text
        assert list(scores.columns) == [("base", "rte-5"), ("new", "rte-5")]
        np.testing.assert_allclose(scores, [[0, np.nan], [0.1, 0.2], [np.nan, 0.3]])
        page = view.select(datasets="shared", methods=["new", "base"])
        assert page.to_df().equals(scores.loc[["shared"], ["new", "base"]])
        assert view.to_df(datasets="shared", methods="new").iloc[0, 0] == 0.2
        assert second.to_df().equals(reference.to_df())
    axes = Figure().subplots(1, 2)
    plot_grid(page, axes=axes, align=False, labels=np.arange(3), metrics="rte-5")
    assert [ax.get_title() for ax in axes] == ["new", "base"]
    np.testing.assert_array_equal(
        axes[0].collections[0].get_offsets(),
        reference.result("new", "shared")["coords"],
    )
    assert set(tmp_path.rglob("*")) == before
    assert not hasattr(view, "save") and not hasattr(view, "run")
    with pytest.raises(ValueError, match="Unknown method"):
        page.select(methods="other")
    with pytest.raises(ValueError, match="base"):
        experiments.combine(first, first)


def test_combined_metrics_include_missing_evaluations(tmp_path):
    first = _saved(tmp_path, "first", ["one"], "base")
    second = Experiment(name="second", datasets=["one"], drnb_home=tmp_path)
    second.add_method("pca", name="new")
    second.add_evaluations(("rte", {"metric": "cosine"}))
    view = experiments.combine(first.select(), second.select()).select(datasets="one")
    with pytest.raises(ValueError, match="Ambiguous metric"):
        view.to_df(metrics="rte-5")
    with pytest.raises(ValueError, match="Ambiguous metric"):
        plot_grid(view, metrics="rte-5")
