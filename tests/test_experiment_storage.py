import json
import os
from pathlib import Path

import numpy as np
import pytest

from drnb.embed.pca import Pca
from drnb.experiment import Experiment, merge_experiments, read_experiment
from drnb.experiment.persistence import experiment_dir, shard_dir


def _make_pca(**kwargs):
    return Pca(**kwargs)


@pytest.mark.parametrize(
    ("method", "name"),
    [
        (_make_pca, ""),
        (Pca, "named"),
        ((_make_pca, {"params": {"whiten": True}}), "configured"),
        ([_make_pca, "rescale"], ""),
        (["pca", (_make_pca, {})], "chain"),
    ],
)
def test_callable_step_rejected_before_adding_method(tmp_path, method, name):
    exp = Experiment(name="trial", drnb_home=tmp_path)
    with pytest.raises(ValueError, match="callable.*registered"):
        exp.add_method(method, name=name)
    assert not exp.methods
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("operation", ["run", "save", "save_as", "clear_task"])
def test_edited_chain_cannot_change_a_checkpoint(tmp_path, monkeypatch, operation):
    monkeypatch.setenv("DRNB_HOME", str(tmp_path))
    exp = _save_pca("saved", 1)
    # Even the first, valid method has pending work. No fit should start.
    exp.add_dataset("next")
    exp.methods.append((["pca", (_make_pca, {})], "chain"))

    def snapshot():
        return {p: p.read_bytes() if p.is_file() else None for p in tmp_path.rglob("*")}

    before = snapshot()
    with pytest.raises(ValueError, match="callable"):
        if operation == "save_as":
            exp.save("copy")
        elif operation == "clear_task":
            exp.clear_task("pca", "toy")
        else:
            getattr(exp, operation)()
    assert snapshot() == before
    np.testing.assert_array_equal(exp.result("pca", "toy")["coords"], [[1, 1]])
    np.testing.assert_array_equal(_read_coords("saved"), [[1, 1]])


def test_callable_can_still_run_in_a_direct_pipeline(tmp_path):
    from drnb.embed.pipeline import create_pipeline
    from drnb.io.pipeline import create_data_pipeline

    rows = np.random.default_rng(43).normal(size=(24, 4))
    create_data_pipeline("npy", drnb_home=tmp_path).run("toy", rows)
    direct = create_pipeline(
        [_make_pca, "rescale"], data_config={"drnb_home": tmp_path}, plot=False
    ).run("toy")
    assert direct["coords"].shape == (len(rows), 2)
    assert np.isfinite(direct["coords"]).all()
    assert not (tmp_path / "experiments").exists()


@pytest.mark.parametrize("operation", ["clear_storage", "reset"])
def test_unnamed_experiment_leaves_other_experiments_alone(tmp_path, operation):
    sibling = experiment_dir("saved", tmp_path) / "manifest.json"
    sibling.write_text("{}")
    exp = Experiment(drnb_home=tmp_path, datasets=["toy"], results={"pca": {}})
    getattr(exp, operation)()
    assert sibling.read_text() == "{}"
    assert not exp.results
    assert exp.datasets == ([] if operation == "reset" else ["toy"])


@pytest.mark.parametrize("name", ["", ".", "..", "../other", "group/run"])
def test_experiment_names_are_single_directory_names(tmp_path, name):
    with pytest.raises(ValueError, match="single directory name"):
        experiment_dir(name, tmp_path)


def test_shard_must_belong_to_the_selected_task(tmp_path):
    with pytest.raises(ValueError, match="single directory name"):
        shard_dir("exp", tmp_path, "pca", "", None)
    with pytest.raises(ValueError, match="Unexpected shard path"):
        shard_dir("exp", tmp_path, "pca", "toy", {"shard": "results/pca/other"})


def test_shard_path_cannot_follow_a_link_to_another_experiment(tmp_path):
    other = experiment_dir("other", tmp_path)
    link = experiment_dir("exp", tmp_path) / "results"
    link.symlink_to(other, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        shard_dir("exp", tmp_path, "pca", "toy", None)


def test_replacement_cannot_follow_a_link_to_another_experiment(monkeypatch, tmp_path):
    monkeypatch.setenv("DRNB_HOME", str(tmp_path))
    exp = _save_pca("trial", 1)
    _save_pca("other", 2)
    root = tmp_path / "experiments"
    (root / "trial/results-2").symlink_to(
        root / "other/results", target_is_directory=True
    )
    with pytest.raises(ValueError, match="symlink"):
        exp.save()
    np.testing.assert_array_equal(_read_coords("other"), [[2, 1]])
    np.testing.assert_array_equal(_read_coords("trial"), [[1, 1]])


def _save_pca(name, value, *, whiten=False):
    exp = Experiment(name=name, datasets=["toy"])
    exp.add_method("pca", params={"whiten": whiten})
    exp.results = {"pca": {"toy": {"coords": np.array([[value, 1.0]])}}}
    exp.save()
    return exp


def _read_coords(name):
    return read_experiment(name).results["pca"]["toy"]["coords"]


def test_method_names_must_have_separate_shards(monkeypatch, tmp_path):
    from drnb.io.pipeline import create_data_pipeline

    monkeypatch.setenv("DRNB_HOME", str(tmp_path))
    rows = np.random.default_rng(721).normal(size=(32, 8))
    create_data_pipeline("npy").run("toy", rows)
    exp = Experiment(name="compare", datasets=["toy"])
    exp.add_method("randproj", params={"random_state": 11}, name="RP")
    exp.add_method("randproj", params={"random_state": 22}, name="rp")
    if (tmp_path / "DATA").exists():
        with pytest.raises(ValueError, match="RP.*rp|rp.*RP"):
            exp.run()
        assert not (tmp_path / "experiments/compare").exists()
    else:
        exp.run()
        saved = read_experiment("compare")
        assert not np.array_equal(
            saved.result("RP", "toy")["coords"], saved.result("rp", "toy")["coords"]
        )


def test_case_alias_cannot_clear_another_task_or_experiment(monkeypatch, tmp_path):
    monkeypatch.setenv("DRNB_HOME", str(tmp_path))
    exp = _save_pca("saved", 1)
    if not (tmp_path / "experiments/Saved").exists():
        pytest.skip("Distinct filenames on this filesystem")
    with pytest.raises(ValueError, match="pca"):
        exp.clear_task("PCA", "toy")
    with pytest.raises(ValueError, match="toy"):
        exp.clear_task("pca", "Toy")
    with pytest.raises(ValueError, match="saved"):
        Experiment(name="Saved", warn_on_existing=False).clear_storage()
    np.testing.assert_array_equal(_read_coords("saved"), [[1, 1]])


def test_merge_replaces_saved_settings_alongside_results(monkeypatch, tmp_path):
    monkeypatch.setenv("DRNB_HOME", str(tmp_path))
    first = _save_pca("first", 1)
    second = Experiment(name="second", datasets=["toy"])
    second.add_method("pca", name="other")
    second.results = {"other": {"toy": {"coords": np.array([[2, 1.0]])}}}
    _save_pca("dest", 3, whiten=True)

    merge_experiments(first, second, name="dest", overwrite=True)
    saved = read_experiment("dest")
    assert saved.methods == first.methods + second.methods
    np.testing.assert_array_equal(saved.result("pca", "toy")["coords"], [[1, 1]])
    np.testing.assert_array_equal(saved.result("other", "toy")["coords"], [[2, 1]])
    saved.run()  # Both fits are complete. No source data is available to refit.


def test_failed_manifest_replacement_preserves_merge_destination(monkeypatch, tmp_path):
    monkeypatch.setenv("DRNB_HOME", str(tmp_path))
    source = _save_pca("source", 1)
    previous = _save_pca("dest", 3, whiten=True)
    empty = Experiment(name="empty")
    manifest = tmp_path / "experiments/dest/manifest.json"
    before = manifest.read_bytes()

    def fail_replace(src, dst):
        assert dst == manifest and Path(src).parent == manifest.parent
        assert (
            json.loads(Path(src).read_bytes())["methods"]
            != json.loads(before)["methods"]
        )
        raise OSError("manifest replacement failed")

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", fail_replace)
        with pytest.raises(OSError, match="manifest replacement failed"):
            merge_experiments(source, empty, name="dest", overwrite=True)

    assert manifest.read_bytes() == before
    assert read_experiment("dest").methods == previous.methods
    np.testing.assert_array_equal(_read_coords("dest"), [[3, 1]])
    merge_experiments(source, empty, name="dest", overwrite=True)
    assert read_experiment("dest").methods == source.methods
    np.testing.assert_array_equal(_read_coords("dest"), [[1, 1]])


def test_merge_checks_case_aliases_before_overwriting(monkeypatch, tmp_path):
    monkeypatch.setenv("DRNB_HOME", str(tmp_path))
    first = _save_pca("first", 1)
    second = Experiment(name="second", datasets=["toy"])
    second.add_method("pca", name="PCA")
    second.results = {"PCA": {"toy": {"coords": np.array([[2, 1.0]])}}}
    second.save()
    _save_pca("dest", 3)
    if (tmp_path / "experiments/Dest").exists():
        with pytest.raises(ValueError, match="PCA.*pca|pca.*PCA"):
            merge_experiments(first, second, name="dest", overwrite=True)
        np.testing.assert_array_equal(_read_coords("dest"), [[3, 1]])
    else:
        merge_experiments(first, second, name="dest", overwrite=True)
        saved = read_experiment("dest")
        np.testing.assert_array_equal(saved.result("pca", "toy")["coords"], [[1, 1]])
        np.testing.assert_array_equal(saved.result("PCA", "toy")["coords"], [[2, 1]])


@pytest.mark.parametrize("name", ["first", "second"])
def test_merge_cannot_overwrite_either_input(monkeypatch, tmp_path, name):
    monkeypatch.setenv("DRNB_HOME", str(tmp_path))
    first = _save_pca("first", 1)
    second = _save_pca("second", 2)

    with pytest.raises(ValueError, match="source"):
        merge_experiments(first, second, name=name, overwrite=True)
    np.testing.assert_array_equal(_read_coords("first"), [[1, 1]])
    np.testing.assert_array_equal(_read_coords("second"), [[2, 1]])


def test_merge_conflict_leaves_existing_results_intact(monkeypatch, tmp_path):
    monkeypatch.setenv("DRNB_HOME", str(tmp_path))
    first = _save_pca("first", 1)
    second = _save_pca("second", 2, whiten=True)
    _save_pca("dest", 3)

    with pytest.raises(ValueError, match="conflicting configurations"):
        merge_experiments(first, second, name="dest", overwrite=True)
    np.testing.assert_array_equal(_read_coords("dest"), [[3, 1]])


def test_merge_missing_shard_cannot_reuse_stale_destination(monkeypatch, tmp_path):
    monkeypatch.setenv("DRNB_HOME", str(tmp_path))
    first = _save_pca("first", 1)
    _save_pca("dest", 3)
    shard_dir("first", tmp_path, "pca", "toy", None).rename(tmp_path / "moved")

    with pytest.raises(FileNotFoundError):
        merge_experiments(first, Experiment(name="second"), name="dest", overwrite=True)
    np.testing.assert_array_equal(_read_coords("dest"), [[3, 1]])
