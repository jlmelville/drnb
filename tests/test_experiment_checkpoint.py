import json
import logging
import multiprocessing
import os
import shutil
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
import pytest

from drnb.embed.context import EmbedContext
from drnb.eval.base import EvalResult
from drnb.experiment import Experiment, merge_experiments, read_experiment
from drnb.experiment.common import expected_eval_labels, param_signature
from drnb.experiment.persistence import LazyResult
from drnb.plot import plot_grid


def _install_dummy_pipeline(monkeypatch, calls):
    def _create_pipeline(**kwargs):
        class DummyPipeline:
            def run(self, dataset):
                idx = len(calls) + 1
                calls.append(dataset)
                ctx = EmbedContext(
                    dataset_name=dataset,
                    embed_method_name="dummy",
                    experiment_name="test-exp",
                    drnb_home=Path(os.environ.get("DRNB_HOME", ".")),
                )
                return {
                    "coords": np.array([[idx, 0.0]]),
                    "evaluations": [
                        EvalResult(eval_type="dummy", label="score", value=float(idx))
                    ],
                    "context": ctx,
                }

        return DummyPipeline()

    monkeypatch.setattr("drnb.embed.pipeline.create_pipeline", _create_pipeline)


def test_manifest_and_lazy_load(monkeypatch, tmp_path):
    monkeypatch.setenv("DRNB_HOME", str(tmp_path))
    calls: list[str] = []
    _install_dummy_pipeline(monkeypatch, calls)

    exp = Experiment(name="exp-basic")
    exp.add_method(("dummy", {"params": {}}), name="dummy")
    exp.add_dataset("ds1")

    exp.run()
    assert calls == ["ds1"]

    manifest_path = tmp_path / "experiments" / "exp-basic" / "manifest.json"
    assert manifest_path.exists()

    with open(manifest_path, encoding="utf-8") as f:
        manifest = json.load(f)

    assert manifest["format_version"] == 2
    shard_rel = manifest["run_info"]["dummy"]["ds1"]["shard"]
    shard_dir = manifest_path.parent / shard_rel
    assert (shard_dir / "result.json").exists()
    assert (shard_dir / "coords.npz").exists()

    loaded = read_experiment("exp-basic")
    assert isinstance(loaded.results["dummy"]["ds1"], LazyResult)

    df = loaded.to_df()
    assert ("dummy", "score") in df.columns
    assert df.loc["ds1", ("dummy", "score")] == pytest.approx(1.0)


def test_resume_loads_only_the_incomplete_fit(tmp_path, monkeypatch):
    from drnb.io.pipeline import create_data_pipeline

    monkeypatch.setenv("DRNB_HOME", str(tmp_path))
    create_data_pipeline("npy").run(
        "toy", np.random.default_rng(5).normal(size=(24, 3))
    )
    exp = Experiment(name="trial", datasets=["toy"], evaluations=["rte"])
    exp.add_method("pca")
    exp.add_method("randproj", params={"random_state": 11})
    exp.run()
    coords = exp.result("randproj", "toy")["coords"].copy()
    exp.result("randproj", "toy")["evaluations"].clear()
    exp.save()

    reads = []
    load = np.load

    def observe(path, *args, **kwargs):
        if Path(path).name == "coords.npz":
            reads.append(Path(path).parents[1].name)
        return load(path, *args, **kwargs)

    monkeypatch.setattr(np, "load", observe)
    read_experiment("trial").run()
    assert reads == ["randproj"]
    reopened = read_experiment("trial")
    reopened.run()
    assert reopened.status().eq("completed").all().all()
    assert reads == ["randproj"]
    np.testing.assert_array_equal(reopened.result("randproj", "toy")["coords"], coords)
    assert reads == ["randproj", "randproj"]


def test_resume_writes_the_manifest_only_when_needed(tmp_path, monkeypatch):
    monkeypatch.setenv("DRNB_HOME", str(tmp_path))
    exp = Experiment(name="trial", datasets=["one", "two"])
    exp.add_method("pca")
    exp.results = {"pca": {name: {"coords": np.zeros((3, 2))} for name in exp.datasets}}
    exp.save()
    manifest = tmp_path / "experiments" / "trial" / "manifest.json"
    os.utime(manifest, (1000000000, 1000000000))
    before = manifest.stat().st_mtime_ns

    reopened = read_experiment("trial")
    reopened.run()
    assert manifest.stat().st_mtime_ns == before
    reopened.datasets.reverse()
    reopened.run()
    assert read_experiment("trial").datasets == ["two", "one"]


def _interrupt_refit():
    trial = read_experiment("trial")
    trial.methods = read_experiment("reference").methods

    def interrupt(run_info_updates, checkpoint=None):
        # Exit without running exception handlers or temporary-file cleanup.
        shard = run_info_updates["randproj"]["sample"]["shard"]
        path = Path(os.environ["DRNB_HOME"]) / "experiments/trial" / shard
        assert (path / "result.json").is_file() and (path / "coords.npz").is_file()
        os._exit(55)

    trial._write_manifest = interrupt
    trial.run()


def test_interrupted_refit_keeps_the_published_fit(tmp_path, monkeypatch):
    from drnb.embed.pipeline import EmbedderPipeline
    from drnb.io.pipeline import create_data_pipeline

    monkeypatch.setenv("DRNB_HOME", str(tmp_path))
    data = np.random.default_rng(66).normal(size=(64, 9)).astype("float32")
    create_data_pipeline("npy").run("sample", data)

    def fit(name, seed):
        exp = Experiment(name=name, datasets=["sample"], evaluations=["gs"])
        exp.add_method("randproj", params={"random_state": seed})
        exp.add_method("pca")
        exp.run()
        return exp

    original = fit("trial", 11)
    replacement = fit("reference", 22)
    assert original.to_df().iloc[0, 0] != replacement.to_df().iloc[0, 0]
    child = multiprocessing.get_context("spawn").Process(target=_interrupt_refit)
    child.start()
    child.join()
    assert child.exitcode == 55

    def check(expected):
        saved = read_experiment("trial")
        assert saved.methods == expected.methods
        assert saved.status().eq("completed").all().all()
        assert saved.to_df().equals(expected.to_df())
        for method in ("randproj", "pca"):
            np.testing.assert_array_equal(
                saved.result(method, "sample")["coords"],
                expected.result(method, "sample")["coords"],
            )

    check(original)
    fits = []
    embed = EmbedderPipeline._embed

    def count(self, *args, **kwargs):
        fits.append(self.embed_method_name)
        return embed(self, *args, **kwargs)

    monkeypatch.setattr(EmbedderPipeline, "_embed", count)
    trial = read_experiment("trial")
    trial.run()
    assert not fits
    trial.methods = replacement.methods
    trial.run()
    check(replacement)
    read_experiment("trial").run()
    assert fits == ["randproj"]


@pytest.mark.parametrize("interruption", ["array", "index"])
def test_interrupted_save_preserves_both_tasks(tmp_path, monkeypatch, interruption):
    monkeypatch.setenv("DRNB_HOME", str(tmp_path))
    exp = Experiment(name="trial", datasets=["one", "two"])
    exp.add_method("pca")
    exp.results = {"pca": {ds: {"coords": np.ones((3, 2))} for ds in exp.datasets}}
    exp.save()
    for result in exp.results["pca"].values():
        result["coords"] *= 2

    # Stop partway through the second task, after the first is fully written.
    save, dump = np.savez_compressed, json.dump

    def write_array(path, **kwargs):
        if path.parent.name == "two":
            path.write_bytes(b"PK")
            raise OSError("partial array")
        save(path, **kwargs)

    def write_index(meta, file, **kwargs):
        if Path(file.name).parent.name == "two":
            file.write("{")
            raise OSError("partial index")
        dump(meta, file, **kwargs)

    with monkeypatch.context() as patch:
        if interruption == "array":
            patch.setattr(np, "savez_compressed", write_array)
        else:
            patch.setattr(json, "dump", write_index)
        with pytest.raises(OSError, match=f"partial {interruption}"):
            exp.save()

    original = read_experiment("trial")
    for ds in exp.datasets:
        np.testing.assert_array_equal(original.result("pca", ds)["coords"], 1)
    exp.save()
    read_experiment("trial").save("copy")
    for name in ("trial", "copy"):
        saved = read_experiment(name)
        for ds in exp.datasets:
            np.testing.assert_array_equal(saved.result("pca", ds)["coords"], 2)


def test_missing_array_preserves_the_input_check(tmp_path, monkeypatch):
    from drnb.io.pipeline import create_data_pipeline

    monkeypatch.setenv("DRNB_HOME", str(tmp_path))
    data = np.random.default_rng(7).normal(size=(24, 3))
    writer = create_data_pipeline("npy")
    writer.run("toy", data)
    exp = Experiment(name="trial", datasets=["toy"])
    exp.add_method("pca")
    exp.run()
    (coords,) = (tmp_path / "experiments").rglob("coords.npz")
    coords.unlink()

    writer.run("toy", data[::-1])
    saved = read_experiment("trial")
    assert saved.status().loc["toy", "pca"] == "input changed"
    with pytest.raises(ValueError, match="toy"):
        saved.run()
    assert not coords.exists()
    writer.run("toy", data)
    read_experiment("trial").run()
    np.testing.assert_allclose(
        read_experiment("trial").result("pca", "toy")["coords"],
        exp.result("pca", "toy")["coords"],
    )


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("inspect_first", [False, True])
def test_resume_rejects_damaged_archives_without_replacing_them(
    tmp_path, monkeypatch, legacy, inspect_first
):
    monkeypatch.setenv("DRNB_HOME", str(tmp_path))
    exp = Experiment(name="trial", datasets=["toy"])
    exp.add_method("pca")
    exp.results = {"pca": {"toy": {"coords": np.zeros((3, 2))}}}
    exp.save()
    (coords,) = (tmp_path / "experiments").rglob("coords.npz")
    if legacy:
        index = coords.with_name("result.json")
        meta = json.loads(index.read_text())
        meta["entries"]["coords"] = {"type": "npz", "file": coords.name}
        index.write_text(json.dumps(meta))
    saved = read_experiment("trial")
    if inspect_first:
        saved.result("pca", "toy")
    # Keep the ZIP signature and size but destroy the archive directory.
    stat = coords.stat()
    damaged = coords.read_bytes()[:4] + bytes(stat.st_size - 4)
    coords.write_bytes(damaged)
    os.utime(coords, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**10))
    # Reporting checks file availability without opening the changed archive.
    assert saved.status().loc["toy", "pca"] == "completed"
    with pytest.raises(BadZipFile):
        saved.run()
    assert coords.read_bytes() == damaged


def test_copied_experiment_reads_and_clears_only_the_copy(monkeypatch, tmp_path):
    monkeypatch.setenv("DRNB_HOME", str(tmp_path))
    source = Experiment(name="source", datasets=["toy"])
    source.add_method("pca")
    coords = np.array([[1.0, 0.0]])
    source.results = {"pca": {"toy": {"coords": coords}}}
    source.save()

    root = tmp_path / "experiments"
    shutil.copytree(root / "source", root / "archive")
    coords[0, 0] = 2.0
    source.save()

    archive = read_experiment("archive")
    np.testing.assert_array_equal(archive.results["pca"]["toy"]["coords"], [[1.0, 0.0]])
    archive.clear_storage()
    assert not (root / "archive").exists()
    reopened = read_experiment("source")
    np.testing.assert_array_equal(reopened.results["pca"]["toy"]["coords"], coords)


def test_saved_experiment_keeps_its_home_when_default_changes(monkeypatch, tmp_path):
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    monkeypatch.setenv("DRNB_HOME", str(first))
    experiment = Experiment(name="demo", datasets=["first"])
    experiment.save()

    monkeypatch.setenv("DRNB_HOME", str(second))
    Experiment(name="demo", datasets=["second"]).save()
    experiment.clear_storage()

    assert not (first / "experiments" / "demo").exists()
    assert read_experiment("demo").datasets == ["second"]


def test_reopened_experiment_keeps_its_home_after_chdir(monkeypatch, tmp_path):
    monkeypatch.setenv("DRNB_HOME", ".")
    monkeypatch.chdir(tmp_path)
    Experiment(name="demo", datasets=["first"]).save()
    experiment = read_experiment("demo")

    other = tmp_path / "other"
    other.mkdir()
    monkeypatch.chdir(other)
    Experiment(name="demo", datasets=["second"]).save()
    experiment.clear_storage()

    assert not (tmp_path / "experiments" / "demo").exists()
    assert read_experiment("demo").datasets == ["second"]


def test_rerun_on_mismatch_and_clear(monkeypatch, tmp_path):
    monkeypatch.setenv("DRNB_HOME", str(tmp_path))
    calls: list[str] = []
    _install_dummy_pipeline(monkeypatch, calls)

    exp = Experiment(name="exp-resume")
    exp.add_method(("dummy", {"params": {}}), name="dummy")
    exp.add_dataset("ds1")

    exp.run()
    assert len(calls) == 1

    exp.run()
    assert len(calls) == 1  # skipped because signature matches

    exp.methods = [(("dummy", {"params": {"alpha": 1}}), "dummy")]
    exp.run()
    assert len(calls) == 2  # reran due to signature mismatch
    df = exp.to_df()
    assert df.loc["ds1", ("dummy", "score")] == pytest.approx(2.0)

    exp.clear_task("dummy", "ds1")
    exp.run()
    assert len(calls) == 3


def test_select_and_plot_one_reopened_result(monkeypatch, tmp_path):
    from matplotlib import pyplot as plt

    from drnb.plot import embedding_frame, plot_interactive

    monkeypatch.setenv("DRNB_HOME", str(tmp_path))
    exp = Experiment(name="saved", datasets=["toy", "other"])
    exp.add_method("pca")
    coords = np.array([[0.0, 1.0], [2.0, 3.0], [1.0, 4.0]])
    exp.results["pca"] = {
        dataset: {
            "coords": coords,
            "context": EmbedContext(dataset, "pca", target_suffix="species"),
            "evaluations": [EvalResult("score", "score", 0.5)],
        }
        for dataset in exp.datasets
    }
    (tmp_path / "data").mkdir()
    np.save(tmp_path / "data/toy-species.npy", np.array([2, 3, 5]))
    exp.save()
    # The other dataset is offline. Selecting toy must leave it alone.
    (other,) = (tmp_path / "experiments" / "saved").rglob("other/coords.npz")
    other.rename(other.with_suffix(".offline"))
    reopened = read_experiment("saved")

    rows = reopened.select()
    assert rows["other"]["pca"] is reopened.results["pca"]["other"]
    saved = rows["toy"]["pca"]
    assert saved is reopened.results["pca"]["toy"]
    np.testing.assert_array_equal(embedding_frame(saved)[["x", "y"]], coords)
    fig = plot_interactive(saved)
    np.testing.assert_array_equal(fig.data[0].marker.color, [2, 3, 5])
    result = reopened.result("pca", "toy")
    assert isinstance(result, dict) and result["context"].dataset_name == "toy"
    np.testing.assert_array_equal(result["coords"], exp.result("pca", "toy")["coords"])
    scores = reopened.to_df(methods="pca", datasets="toy", metrics="score")
    assert scores.shape == (1, 1) and scores.iloc[0, 0] == 0.5
    grid = plot_grid(reopened.select(methods="pca", datasets="toy"))
    assert grid is not None
    figure, axes = grid
    try:
        assert axes.shape == (1, 1)
        np.testing.assert_array_equal(axes[0, 0].collections[0].get_offsets(), coords)
    finally:
        plt.close(figure)
    with pytest.raises(ValueError, match="Unknown method.*missing"):
        reopened.select(methods="missing")
    with pytest.raises(ValueError, match="Unknown dataset.*typo"):
        reopened.to_df(datasets="typo")


def test_to_df_with_no_evaluations(monkeypatch, tmp_path):
    monkeypatch.setenv("DRNB_HOME", str(tmp_path))
    calls: list[str] = []

    def _create_pipeline(**kwargs):
        class DummyPipeline:
            def run(self, dataset):
                calls.append(dataset)
                return {"coords": np.array([[0.0, 0.0]])}

        return DummyPipeline()

    monkeypatch.setattr("drnb.embed.pipeline.create_pipeline", _create_pipeline)

    exp = Experiment(name="exp-no-evals")
    exp.add_method(("dummy", {"params": {}}), name="dummy")
    exp.add_dataset("ds1")
    exp.run()

    df = exp.to_df()
    assert df.empty
    assert calls == ["ds1"]


def test_to_df_respects_dataset_order(monkeypatch, tmp_path):
    monkeypatch.setenv("DRNB_HOME", str(tmp_path))
    exp = Experiment(name="exp-order")
    exp.datasets = ["ds1", "ds2"]
    exp.methods = [(("dummy", {"params": {}}), "dummy")]
    exp.results = {
        "dummy": {
            "ds2": {
                "evaluations": [EvalResult(eval_type="dummy", label="score", value=2.0)]
            },
            "ds1": {
                "evaluations": [EvalResult(eval_type="dummy", label="score", value=1.0)]
            },
        }
    }

    df = exp.to_df()
    assert list(df.index) == ["ds1", "ds2"]


def test_plot_aligns_to_first_available_result(monkeypatch, tmp_path):
    from matplotlib import pyplot as plt
    from matplotlib.collections import PathCollection

    monkeypatch.setenv("DRNB_HOME", str(tmp_path))
    coords = np.array([[0.0, 0.0], [3.0, 0.0], [0.0, 1.0]])
    (tmp_path / "data").mkdir()
    np.save(tmp_path / "data/toy-data.npy", coords)

    exp = Experiment(name="exp-partial")
    exp.results = {
        name: {"toy": {"coords": points, "context": EmbedContext("toy", name)}}
        for name, points in [("first", coords), ("second", coords[:, ::-1] + 10)]
    }
    grid = plot_grid(
        exp.select(datasets=["toy"], methods=["missing", "first", "second"])
    )
    assert grid is not None
    fig, axes = grid
    try:
        missing, first, second = axes[0]
        assert missing.texts[0].get_text() == "No result"
        for ax in (first, second):
            points = ax.collections[0]
            assert isinstance(points, PathCollection)
            np.testing.assert_allclose(
                np.asarray(points.get_offsets()), coords, atol=1e-12
            )
            assert ax.get_aspect() == 1
    finally:
        plt.close(fig)


def test_existing_name_warns_how_to_resume(tmp_path, caplog):
    caplog.set_level(logging.WARNING, logger="drnb")
    Experiment(name="exp-warn", drnb_home=tmp_path).run()

    Experiment(name="exp-warn", drnb_home=tmp_path)
    assert "overwrite" in caplog.text
    assert "read_experiment" in caplog.text


def test_clear_storage_logs(monkeypatch, tmp_path, caplog):
    monkeypatch.setenv("DRNB_HOME", str(tmp_path))
    caplog.set_level(logging.WARNING, logger="drnb")
    calls: list[str] = []
    _install_dummy_pipeline(monkeypatch, calls)

    exp = Experiment(name="exp-clear")
    exp.add_method(("dummy", {"params": {}}), name="dummy")
    exp.add_dataset("ds1")
    exp.run()

    caplog.clear()
    exp.clear_storage()
    assert any("Deleting experiment storage" in rec.message for rec in caplog.records)
    assert not (tmp_path / "experiments" / "exp-clear").exists()


def test_status_reports_completed_with_parametrized_evals(monkeypatch, tmp_path):
    monkeypatch.setenv("DRNB_HOME", str(tmp_path))

    def _create_pipeline(**kwargs):
        class DummyPipeline:
            def __init__(self):
                class Reader:
                    def read_data(self, dataset):
                        return np.zeros((1, 1)), None

                self.reader = Reader()

            def run(self, dataset):
                ctx = EmbedContext(
                    dataset_name=dataset,
                    embed_method_name="dummy",
                    experiment_name="test-exp",
                    drnb_home=tmp_path,
                )
                return {
                    "coords": np.array([[1.0, 0.0]]),
                    "evaluations": [
                        EvalResult(eval_type="RTE", label="rte-5-euclidean", value=1.0),
                        EvalResult(
                            eval_type="NNP",
                            label="nnp-15-noself-euclidean",
                            value=0.5,
                        ),
                    ],
                    "context": ctx,
                }

        return DummyPipeline()

    monkeypatch.setattr("drnb.embed.pipeline.create_pipeline", _create_pipeline)

    exp = Experiment(name="exp-status")
    exp.add_method(("dummy", {"params": {}}), name="dummy")
    exp.add_dataset("ds1")
    exp.evaluations = ["rte", ("nnp", {"n_neighbors": [15]})]

    exp.run()
    status_df = exp.status()
    assert status_df.loc["ds1", "dummy"] == "completed"


def test_expected_eval_labels_expand_parametrized_evals():
    labels = expected_eval_labels(["rte", ("nnp", {"n_neighbors": [15, 50]})])
    assert labels == [
        "rte-5-euclidean",
        "nnp-15-noself-euclidean",
        "nnp-50-noself-euclidean",
    ]


def test_merge_allows_union_and_missing(monkeypatch, tmp_path):
    monkeypatch.setenv("DRNB_HOME", str(tmp_path))
    exp1 = Experiment(name="exp1")
    exp1.add_dataset("ds1")
    exp1.evaluations = ["rte", ("nnp", {"n_neighbors": [15, 50]})]
    exp1.add_method(("dummy", {"params": {}}), name="dummy")
    sig1 = param_signature(exp1.methods[0][0], exp1.evaluations)
    exp1.results = {
        "dummy": {
            "ds1": {
                "coords": np.array([[0.0, 0.0]]),
                "evaluations": [EvalResult(eval_type="dummy", label="m1", value=1.0)],
                "context": None,
            }
        }
    }
    exp1.run_info = {
        "dummy": {"ds1": {"status": "completed", "signature": sig1, "shard": ""}}
    }

    exp2 = Experiment(name="exp2")
    exp2.add_dataset("ds2")
    exp2.evaluations = [
        "rte",
        ("nnp", {"n_neighbors": [15, 50]}),
        ("rpc", {"metric": "euclidean"}),
    ]
    exp2.add_method(("dummy", {"params": {}}), name="dummy")
    sig2 = param_signature(exp2.methods[0][0], exp2.evaluations)
    exp2.results = {
        "dummy": {
            "ds2": {
                "coords": np.array([[0.0, 0.0]]),
                "evaluations": [EvalResult(eval_type="dummy", label="m2", value=2.0)],
                "context": None,
            }
        }
    }
    exp2.run_info = {
        "dummy": {"ds2": {"status": "completed", "signature": sig2, "shard": ""}}
    }

    merged = merge_experiments(exp1, exp2, name="merged")
    df = merged.to_df()
    assert list(df.index) == ["ds1", "ds2"]
    assert ("dummy", "m1") in df.columns
    # ds2 has no m1 evaluation so should be NaN, not error
    import pandas as pd

    assert pd.isna(df.loc["ds2", ("dummy", "m1")])
    # evaluations deduped even with unhashable entries
    assert merged.evaluations == [
        "rte",
        ("nnp", {"n_neighbors": [15, 50]}),
        ("rpc", {"metric": "euclidean"}),
    ]
    # run_info signatures align with merged evaluations
    method = next(m for m, n in merged.methods if n == "dummy")
    sig = param_signature(method, merged.evaluations)
    assert merged.run_info["dummy"]["ds1"]["signature"] == sig
    assert merged.run_info["dummy"]["ds2"]["signature"] == sig


def test_merge_fails_when_dest_exists_without_overwrite(monkeypatch, tmp_path):
    monkeypatch.setenv("DRNB_HOME", str(tmp_path))
    existing = tmp_path / "experiments" / "merged" / "result.txt"
    existing.parent.mkdir(parents=True)
    existing.write_text("original")

    with pytest.raises(
        ValueError, match="Destination experiment directory already exists"
    ):
        merge_experiments(
            Experiment(name="exp1"), Experiment(name="exp2"), name="merged"
        )
    assert existing.read_text() == "original"


def test_merge_raises_on_method_config_conflict(monkeypatch, tmp_path):
    monkeypatch.setenv("DRNB_HOME", str(tmp_path))
    exp1 = Experiment(name="exp1")
    exp1.add_dataset("ds1")
    exp1.add_method(("dummy", {"params": {}}), name="dup")

    exp2 = Experiment(name="exp2")
    exp2.add_dataset("ds2")
    exp2.add_method(("dummy", {"params": {"alpha": 1}}), name="dup")

    with pytest.raises(ValueError, match="Method 'dup' has conflicting configurations"):
        merge_experiments(exp1, exp2, name="merged-conflict", overwrite=True)


def test_resume_and_replot_keep_scores_with_their_input_rows(monkeypatch, tmp_path):
    from drnb.io.pipeline import create_data_pipeline
    from drnb.plot import plot_interactive

    home = tmp_path / "original"
    home.mkdir()
    monkeypatch.setenv("DRNB_HOME", str(home))
    data = np.random.default_rng(84).normal(size=(32, 2))
    writer = create_data_pipeline("npy", triplets={"seed": 42})
    writer.run("toy", data)
    metric = ("rte", {"random_state": 42})
    exp = Experiment(name="original", datasets=["toy"], evaluations=[metric])
    exp.add_method("pca")
    exp.run()
    result = exp.result("pca", "toy")
    coords = result["coords"].copy()
    result["evaluations"].clear()
    exp.save("partial")

    # The rows and cached triplets agree with each other but no longer with PCA.
    writer.run("toy", data[::-1])
    saved = read_experiment("original")
    assert saved.to_df().iloc[0, 0] == 1
    old = saved.result("pca", "toy")
    np.testing.assert_array_equal(old["coords"], coords)
    with pytest.raises(ValueError, match="toy"):
        read_experiment("partial").run()
    with pytest.raises(ValueError, match="toy"):
        plot_grid(saved.select(), color_by=metric)
    with pytest.raises(ValueError, match="toy"):
        plot_interactive(old, color_by=metric)

    # A new score must use the same rows that produced the saved coordinates.
    saved.add_evaluations([("rpc", {"random_state": 42})])
    with pytest.raises(ValueError, match="toy"):
        saved.run()
    np.testing.assert_array_equal(
        read_experiment("original").result("pca", "toy")["coords"], coords
    )

    # The same rows work again, even after moving the entire dataset and store.
    writer.run("toy", np.asfortranarray(data))
    moved = home.rename(tmp_path / "moved")
    monkeypatch.setenv("DRNB_HOME", str(moved))
    partial = read_experiment("partial")
    assert not partial.result("pca", "toy")["evaluations"]
    partial.run()
    assert read_experiment("partial").to_df().iloc[0, 0] == 1
    restored = read_experiment("original").result("pca", "toy")
    fig = plot_interactive(restored, color_by=metric)
    np.testing.assert_array_equal(fig.data[0].marker.color, np.ones(len(data)))


def test_partial_eval_rerun_only_missing(monkeypatch, tmp_path):
    monkeypatch.setenv("DRNB_HOME", str(tmp_path))
    (tmp_path / "data").mkdir()
    np.save(tmp_path / "data/ds1-data.npy", np.zeros((1, 1)))

    calls = []

    class DummyEvaluator:
        def __init__(self, label):
            self.label = label

        def evaluate(self, X, coords, ctx=None):
            calls.append(self.label)
            return EvalResult(eval_type="dummy", label=self.label, value=1.0)

        def __str__(self):
            return self.label

    def _create_pipeline(**kwargs):
        class DummyPipeline:
            def run(self, dataset):
                return {
                    "coords": np.array([[0.0, 0.0]]),
                    "evaluations": [
                        EvalResult(eval_type="dummy", label="ev1", value=1.0)
                    ],
                    "context": None,
                }

        return DummyPipeline()

    monkeypatch.setattr(
        "drnb.experiment.create_evaluators",
        lambda _: [DummyEvaluator("ev1"), DummyEvaluator("ev2")],
    )

    exp = Experiment(name="exp-partial-evals")
    exp.add_method(("dummy", {"params": {}}), name="dummy")
    exp.add_dataset("ds1")

    with monkeypatch.context() as installed:
        installed.setattr("drnb.embed.pipeline.create_pipeline", _create_pipeline)
        exp.run()
    assert calls == []  # pipeline provided ev1; no extra evals run

    calls.clear()
    # Scoring works even when the original embedding method is unavailable.
    exp.run()
    # Only missing ev2 should be evaluated
    assert calls == ["ev2"]

    status_df = exp.status()
    assert status_df.loc["ds1", "dummy"] == "completed"


def test_add_evaluations_accepts_single_and_list():
    exp = Experiment(name="exp-add-evals")
    exp.evaluations = ["rte"]
    exp.add_evaluations(("nnp", {"n_neighbors": [15]}))
    exp.add_evaluations(["rte", ("nnp", {"n_neighbors": [15]}), "rpc"])
    assert exp.evaluations == ["rte", ("nnp", {"n_neighbors": [15]}), "rpc"]


def test_shard_dir_defaults_when_shard_path_missing(monkeypatch, tmp_path):
    monkeypatch.setenv("DRNB_HOME", str(tmp_path))
    exp = Experiment(name="exp-shard", drnb_home=tmp_path)
    exp.add_method(("dummy", {"params": {}}), name="dummy")
    exp.add_dataset("ds1")
    exp.run_info = {
        "dummy": {"ds1": {"status": "missing", "signature": "sig", "shard": ""}}
    }
    res = {"coords": np.array([[0.0, 0.0]]), "context": None}
    exp.results = {"dummy": {"ds1": res}}
    exp.save()
    shard_rel = exp.run_info["dummy"]["ds1"]["shard"]
    expected_dir = tmp_path / "experiments" / "exp-shard" / shard_rel
    assert expected_dir.is_dir()
    assert "results" in expected_dir.parts


def test_manifest_written_per_dataset_on_failure(monkeypatch, tmp_path):
    monkeypatch.setenv("DRNB_HOME", str(tmp_path))
    calls: list[str] = []

    def _create_pipeline_fail(**kwargs):
        class DummyPipeline:
            def run(self, dataset):
                calls.append(dataset)
                if dataset == "ds2":
                    raise RuntimeError("boom")
                ctx = EmbedContext(
                    dataset_name=dataset,
                    embed_method_name="dummy",
                    experiment_name="exp-crash",
                    drnb_home=tmp_path,
                )
                return {
                    "coords": np.array([[1.0, 0.0]]),
                    "evaluations": [
                        EvalResult(eval_type="dummy", label="score", value=1.0)
                    ],
                    "context": ctx,
                }

        return DummyPipeline()

    monkeypatch.setattr("drnb.embed.pipeline.create_pipeline", _create_pipeline_fail)

    exp = Experiment(name="exp-crash", drnb_home=tmp_path)
    exp.add_method(("dummy", {"params": {}}), name="dummy")
    exp.add_dataset("ds1")
    exp.add_dataset("ds2")

    with pytest.raises(RuntimeError):
        exp.run()

    manifest_path = tmp_path / "experiments" / "exp-crash" / "manifest.json"
    assert manifest_path.exists()
    with open(manifest_path, encoding="utf-8") as f:
        manifest = json.load(f)
    assert "ds1" in manifest["run_info"].get("dummy", {})

    calls.clear()

    def _create_pipeline_ok(**kwargs):
        class DummyPipeline:
            def run(self, dataset):
                calls.append(dataset)
                ctx = EmbedContext(
                    dataset_name=dataset,
                    embed_method_name="dummy",
                    experiment_name="exp-crash",
                    drnb_home=tmp_path,
                )
                return {
                    "coords": np.array([[2.0, 0.0]]),
                    "evaluations": [
                        EvalResult(eval_type="dummy", label="score", value=2.0)
                    ],
                    "context": ctx,
                }

        return DummyPipeline()

    monkeypatch.setattr("drnb.embed.pipeline.create_pipeline", _create_pipeline_ok)

    loaded = read_experiment("exp-crash")
    loaded.run()

    assert calls == ["ds2"]


def test_continued_run_keeps_its_home(monkeypatch, tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    for home, n in ((first, 4), (second, 6)):
        (home / "data").mkdir(parents=True)
        for name in ("initial", "later"):
            np.save(home / "data" / f"{name}-data.npy", np.arange(3 * n).reshape(n, 3))

    monkeypatch.setenv("DRNB_HOME", str(first))
    live = Experiment(name="same", datasets=["initial"])
    live.add_method("pca")
    live.run()

    monkeypatch.setenv("DRNB_HOME", str(second))
    peer = Experiment(name="same", datasets=["initial"])
    peer.add_method("pca")
    peer.run()
    assert peer.results["pca"]["initial"]["coords"].shape == (6, 2)
    manifest = second / "experiments" / "same" / "manifest.json"
    before = manifest.read_bytes()

    live.add_dataset("later")
    live.run()
    assert manifest.read_bytes() == before
    monkeypatch.setenv("DRNB_HOME", str(first))
    reopened = read_experiment("same")
    assert reopened.results["pca"]["later"]["coords"].shape == (4, 2)
