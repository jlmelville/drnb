import numpy as np
import pandas as pd
import pytest

from drnb.io import (
    FileExporter,
    read_data,
    read_feather,
    read_pandas_csv,
    read_parquet,
    write_csv,
    write_feather,
    write_json,
    write_npy,
    write_parquet,
    write_pickle,
)
from drnb.io.dataset import (
    get_available_dataset_info,
    get_dataset_info,
    list_available_datasets,
    read_data_pipeline,
    read_dataset,
    read_target,
    require_labeled_datasets,
)
from drnb.io.embed import FileEmbedExporter
from drnb.io.pipeline import create_data_pipeline, create_default_pipeline
from drnb.util import array_digest, codes_to_categories


def test_repeated_pca_preparation_preserves_input_identity(tmp_path):
    # Large enough for sklearn to select randomized PCA.
    rows = np.random.default_rng(123).normal(size=(540, 70))
    pipeline = create_data_pipeline("npy", reduce=5, drnb_home=tmp_path)
    first = pipeline.run("first", rows)
    second = pipeline.run("second", rows)

    assert first.data_shape == (540, 5)
    assert first.input_digest is not None
    assert second.input_digest == first.input_digest


def test_comparison_requires_features_and_labels_in_supported_formats(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("DRNB_HOME", str(tmp_path))
    data = tmp_path / "data"
    data.mkdir()
    np.save(data / "first-data.npy", [[1], [2]])
    (data / "first-target.txt").write_text("unrecognized format")
    (data / "second-target.csv").write_text("label\na\nb\n")
    with pytest.raises(FileNotFoundError, match="first-target.*second-data"):
        require_labeled_datasets("first", "second")

    (data / "first-target.csv").write_text("label\nc\nd\n")
    np.save(data / "second-data.npy", [[3], [4]])
    require_labeled_datasets("first", "second")


def test_exporter_inherits_the_directory_suffix_unless_explicitly_empty(tmp_path):
    rows = np.array([[2, 1], [3, 5]])
    exporter = FileExporter(drnb_home=tmp_path, sub_dir="data", file_type="npy")
    (default,) = exporter.export("toy", rows)
    (bare,) = exporter.export("toy", rows[::-1], suffix="")
    assert default.name == "toy-data.npy"
    assert bare.name == "toy.npy"
    np.testing.assert_array_equal(read_data("toy", drnb_home=tmp_path), rows)
    np.testing.assert_array_equal(
        read_data("toy", drnb_home=tmp_path, suffix=""), rows[::-1]
    )


@pytest.mark.parametrize("suffix", ["data", ""])
def test_implicit_export_requires_a_choice_when_either_name_exists(tmp_path, suffix):
    rows = np.array([[2, 1], [3, 5]])
    original = write_npy(rows, "toy", suffix=suffix, drnb_home=tmp_path, sub_dir="data")
    before = original.read_bytes()
    exporter = FileExporter(
        drnb_home=tmp_path, sub_dir="data", file_type=["csv", "npy"]
    )
    with pytest.raises(FileExistsError, match="suffix"):
        exporter.export("toy", rows[::-1])
    assert list(original.parent.iterdir()) == [original]
    assert original.read_bytes() == before

    exporter.export("toy", rows[::-1], suffix="data")
    np.testing.assert_array_equal(read_data("toy", drnb_home=tmp_path), rows[::-1])
    if suffix == "":
        assert original.read_bytes() == before


def test_embedding_name_conflict_leaves_extra_scores_with_their_coordinates(tmp_path):
    rows = np.array([[2, 1], [3, 5]])
    exporter = FileEmbedExporter.new(drnb_home=tmp_path, sub_dir="run", file_type="npy")
    exporter.export("toy", {"coords": rows, "scores": rows[:, 0]})
    with pytest.raises(FileExistsError):
        exporter.export("toy", {"coords": rows[::-1], "scores": rows[::-1, 0]})
    folder = tmp_path / "run"
    np.testing.assert_array_equal(np.load(folder / "toy-run.npy"), rows)
    np.testing.assert_array_equal(np.load(folder / "toy-run-scores.npy"), rows[:, 0])

    bare = FileEmbedExporter.new(
        drnb_home=tmp_path, sub_dir="run", file_type="npy", suffix=""
    )
    bare.export("toy", {"coords": rows[::-1], "scores": rows[::-1, 0]})
    np.testing.assert_array_equal(np.load(folder / "toy.npy"), rows[::-1])
    np.testing.assert_array_equal(np.load(folder / "toy-scores.npy"), rows[::-1, 0])


@pytest.mark.parametrize(("verbose", "override"), [(False, True), (True, False)])
def test_pipeline_verbosity_override_lasts_one_run(tmp_path, caplog, verbose, override):
    pipeline = create_data_pipeline("npy", drnb_home=tmp_path, verbose=verbose)
    rows = np.arange(12, dtype=float).reshape(4, 3)
    caplog.set_level("INFO", logger="drnb")

    def logged_info():
        return any(
            record.name == "drnb" and record.levelname == "INFO"
            for record in caplog.records
        )

    caplog.clear()
    pipeline.run("override", rows, verbose=override)
    assert logged_info() is override
    caplog.clear()
    pipeline.run("inherited", rows)
    assert logged_info() is verbose


@pytest.mark.parametrize("options", [{}, {"csv": False}, {"csv": True}])
def test_default_pipeline_adds_csv_only_on_request(tmp_path, options):
    pipeline = create_default_pipeline(drnb_home=tmp_path, verbose=False, **options)
    assert pipeline.neighbors_request is not None
    pipeline.neighbors_request.method = "sklearn"
    rows = np.random.default_rng(8).normal(size=(160, 3))
    pipeline.run("toy", rows, target=np.arange(len(rows)))

    binary = set(tmp_path.rglob("*.npy")) | set(tmp_path.rglob("*.feather"))
    assert tmp_path / "data/toy-data.npy" in binary
    assert tmp_path / "data/toy-target.feather" in binary
    for folder in ("nn", "triplets"):
        assert list((tmp_path / folder).glob("*.idx.npy"))
    expected = {p.with_suffix(".csv") for p in binary} if options.get("csv") else set()
    assert set(tmp_path.rglob("*.csv")) == expected


@pytest.mark.parametrize("existing", [False, True])
@pytest.mark.parametrize(
    ("count", "column", "error"),
    [(25, "label", "40.*25"), (80, "label", "40.*80"), (40, "absent", "absent")],
)
def test_bad_target_leaves_dataset_and_caches_intact(
    tmp_path, existing, count, column, error
):
    rows = np.arange(120, dtype=float).reshape(40, 3)
    pipeline = create_data_pipeline(
        "npy",
        target_export="feather",
        drnb_home=tmp_path,
        neighbors={"method": "sklearn", "n_neighbors": [2]},
        triplets={"n_triplets_per_point": 2, "seed": 17, "file_types": ["npy"]},
    )
    if existing:
        saved = pipeline.run("toy", rows, target=pd.Series(range(40), name="label"))
        assert saved.neighbors_output_paths and saved.triplets_output_paths
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    rows[25:] = np.nan  # Even 25 labels cannot identify the 40 original rows.
    target = pd.DataFrame({"label": np.arange(count)})
    with pytest.raises(ValueError, match=error):
        pipeline.run("toy", rows, target=target, target_cols=[column])
    assert {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()} == before


def test_object_target_is_rejected_before_any_pipeline_export(tmp_path):
    pipeline = create_data_pipeline(
        "npy", target_export=["csv", "npy"], drnb_home=tmp_path
    )
    rows = np.arange(12).reshape(4, 3)
    with pytest.raises(ValueError, match="object"):
        pipeline.run("toy", rows, target=pd.Series(list("abcd"), name="label"))
    assert not any(p.is_file() for p in tmp_path.rglob("*"))


def test_object_array_cannot_replace_readable_npy(tmp_path):
    rows = np.arange(120, dtype=np.float32).reshape(40, 3)
    path = write_npy(rows, "toy", drnb_home=tmp_path, sub_dir="data")
    before = path.read_bytes()
    with pytest.raises(ValueError, match="object"):
        write_npy(rows.astype(object), "toy", drnb_home=tmp_path, sub_dir="data")
    assert path.read_bytes() == before
    np.testing.assert_array_equal(
        read_data("toy", drnb_home=tmp_path), rows, strict=True
    )


def test_csv_distinguishes_named_columns_from_raw_rows(tmp_path):
    frame = pd.DataFrame({"x": [1, 2], "y": [3, 4]})
    for name, values in (("named", frame), ("raw", frame.to_numpy())):
        write_csv(values, name, drnb_home=tmp_path, sub_dir="data")
        result = read_data(name, drnb_home=tmp_path, as_numpy=np.float32)
        np.testing.assert_array_equal(
            result, frame.to_numpy(dtype=np.float32), strict=True
        )

    labels = np.array([["cat", "dog"], ["dog", "cat"]])
    write_csv(labels, "labels", drnb_home=tmp_path)
    np.testing.assert_array_equal(read_pandas_csv("labels", drnb_home=tmp_path), labels)
    named = pd.DataFrame(labels, columns=["first", "second"])
    write_csv(named, "named_labels", drnb_home=tmp_path)
    pd.testing.assert_frame_equal(
        read_pandas_csv("named_labels", drnb_home=tmp_path, header=0), named
    )


@pytest.mark.parametrize("columns", [None, ["a", "b"]])
def test_csv_preparation_preserves_rows_and_labels_on_refresh(tmp_path, columns):
    data = pd.DataFrame(
        np.random.default_rng(8).normal(size=(8, 2)).astype(np.float32), columns=columns
    )
    labels = pd.Series(list("abcdefgh"), index=list("ABCDEFGH"), name="class")
    writer = create_data_pipeline(
        "csv", target_export="csv", convert=False, drnb_home=tmp_path
    )
    record = writer.run("toy", data, target=labels)
    loaded, target = read_dataset("toy", drnb_home=tmp_path)
    np.testing.assert_array_equal(loaded, data, strict=True)
    assert array_digest(np.asarray(loaded)) == record.input_digest
    assert isinstance(target, pd.DataFrame)
    pd.testing.assert_frame_equal(target, labels.reset_index())

    # A feature-only refresh must keep the existing all-text target readable.
    writer.run("toy", data)
    refreshed = read_target("toy", drnb_home=tmp_path)
    assert isinstance(refreshed, pd.DataFrame)
    pd.testing.assert_frame_equal(refreshed, target)
    with pytest.raises(FileExistsError, match="stale labels"):
        writer.run("toy", data.iloc[::-1])


def test_csv_numeric_first_row_is_data_for_arrays_and_legacy_files(tmp_path):
    rows = np.array([[0, 1], [2**53 + 1, 3]], dtype=np.int64)
    create_data_pipeline("csv", convert=False, drnb_home=tmp_path).run("toy", rows)
    np.testing.assert_array_equal(
        read_data("toy", drnb_home=tmp_path), rows, strict=True
    )
    (tmp_path / "data/legacy-data.csv").write_text("0,1\n2,3\n")
    np.testing.assert_array_equal(
        read_data("legacy", drnb_home=tmp_path), [[0, 1], [2, 3]]
    )


@pytest.mark.parametrize(
    ("features", "labels", "conflict"),
    [("csv", "feather", "toy-data.npy"), ("npy", "csv", "toy-target.feather")],
)
def test_pipeline_rejects_shadowed_exports_before_writing(
    tmp_path, features, labels, conflict
):
    rows = np.array([[2, 1], [3, 5]])
    target = pd.DataFrame({"label": ["a", "b"]})
    create_data_pipeline("npy", target_export="feather", drnb_home=tmp_path).run(
        "toy", rows, target=target
    )
    folder = tmp_path / "data"
    before = {p: p.read_bytes() for p in folder.iterdir()}
    update = create_data_pipeline(features, target_export=labels, drnb_home=tmp_path)
    with pytest.raises(FileExistsError, match=conflict):
        update.run("toy", rows[::-1], target=target[::-1])
    assert {p: p.read_bytes() for p in folder.iterdir()} == before


def test_pipeline_can_refresh_the_preferred_format_after_another_export(tmp_path):
    rows = np.array([[2, 1], [3, 5]])
    create_data_pipeline("npy", drnb_home=tmp_path).run("toy", rows)
    create_data_pipeline(["csv", "npy"], drnb_home=tmp_path).run("toy", rows[::-1])
    data, _ = read_dataset("toy", drnb_home=tmp_path)
    np.testing.assert_array_equal(data, rows[::-1])


def test_failed_metadata_export_cannot_change_saved_rows(tmp_path):
    rows = np.array([[2, 1], [3, 5]])
    writer = create_data_pipeline("npy", drnb_home=tmp_path)
    writer.run("toy", rows)
    with pytest.raises(TypeError, match="JSON"):
        writer.run("toy", rows[::-1], tags=[np.int64(42)])
    np.testing.assert_array_equal(read_data("toy", drnb_home=tmp_path), rows)


def test_new_features_cannot_inherit_old_labels(tmp_path):
    rows = np.array([[2, 1], [3, 5]])
    writer = create_data_pipeline("npy", target_export="feather", drnb_home=tmp_path)
    writer.run("toy", rows, target=np.array(["a", "b"]))
    with pytest.raises(FileExistsError, match="toy-target.feather"):
        writer.run("toy", rows[::-1])
    np.testing.assert_array_equal(read_data("toy", drnb_home=tmp_path), rows)


def test_replacing_triplet_indices_does_not_refresh_every_metric(tmp_path):
    data = np.random.default_rng(11).normal(size=(12, 2))

    def prepare(rows, metric):
        writer = create_data_pipeline(
            "npy",
            triplets={"metric": metric, "seed": 42, "file_types": ["npy"]},
            drnb_home=tmp_path,
        )
        writer.data_sub_dir = "examples"
        return writer.run("toy", rows)

    prepare(data, "euclidean")
    with pytest.raises(FileExistsError, match="toy.5.42.euclidean"):
        prepare(data[::-1], "manhattan")
    result = prepare(data[::-1], ["euclidean", "manhattan"])
    folder = tmp_path / "examples" / "triplets"
    assert set(result.triplets_output_paths) == {str(p) for p in folder.iterdir()}
    idx = np.load(folder / "toy.5.42.idx.npy")
    x = data[::-1].astype(np.float32)
    np.testing.assert_allclose(
        np.load(folder / "toy.5.42.euclidean.npy"),
        np.linalg.norm(x[:, None, None] - x[idx], axis=-1),
        rtol=1e-6,
    )


@pytest.mark.parametrize(
    ("scale", "expected"),
    [
        (("standard", {"with_std": False}), [-4, -2, 0, 2, 4]),
        (("robust", {"quantile_range": (0, 100)}), [-0.5, -0.25, 0, 0.25, 0.5]),
    ],
)
def test_pipeline_exports_the_requested_scaling(tmp_path, scale, expected):
    pipeline = create_data_pipeline("npy", drnb_home=tmp_path, scale=scale)
    pipeline.run("toy", data=np.array([[1], [3], [5], [7], [9]]))
    np.testing.assert_allclose(read_data("toy", drnb_home=tmp_path)[:, 0], expected)


def test_pipeline_requires_a_writable_feature_format(tmp_path):
    frame = pd.DataFrame({"x": [1, 3], "y": [2, 5]})
    with pytest.raises(ValueError, match="convert=False"):
        create_data_pipeline("parquet", drnb_home=tmp_path).run("toy", frame)
    assert not list(tmp_path.iterdir())
    create_data_pipeline("parquet", convert=False, drnb_home=tmp_path).run("toy", frame)
    pd.testing.assert_frame_equal(
        read_parquet("toy", drnb_home=tmp_path, sub_dir="data"), frame
    )


def test_missing_targets_count_the_selected_dataset_rows(tmp_path):
    rows = np.arange(10).reshape(5, 2)
    pipeline = create_data_pipeline("npy", drnb_home=tmp_path)
    pipeline.data_sub_dir = "examples"
    pipeline.run("toy", rows)
    write_npy(rows[:2], "toy", suffix="", drnb_home=tmp_path, sub_dir="examples")

    target = read_target("toy", drnb_home=tmp_path, sub_dir="examples")
    bare = read_target("toy", drnb_home=tmp_path, sub_dir="examples", data_suffix="")
    np.testing.assert_array_equal(target, np.arange(5)[:, None])
    np.testing.assert_array_equal(bare, np.arange(2)[:, None])


def test_dataset_listing_uses_selected_folder_and_handles_no_target(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("DRNB_HOME", str(tmp_path))
    selected = tmp_path / "other"
    selected.mkdir()
    empty = get_available_dataset_info(selected, sub_dir="examples")
    assert empty.empty

    data = pd.DataFrame(
        {"id": pd.array([3, 3, 4], dtype="Int64"), "x": [1.0, 1.0, 2.0]}
    )
    pipeline = create_data_pipeline(
        "npy", drnb_home=selected, scale="center", check_for_duplicates=True
    )
    pipeline.data_sub_dir = "examples"
    pipeline.run("toy", data)
    info = get_available_dataset_info(selected, sub_dir="examples")
    assert info.columns.equals(empty.columns)
    row = info.loc["toy"]
    assert (row.n_items, row.n_dim, row.n_duplicates, row.scale) == (3, 2, 1, "center")
    assert pd.isna(row.n_target_cols)


def test_listing_matches_compressed_data_and_targets_by_full_name(tmp_path):
    rows = np.arange(6).reshape(3, 2)
    labels = np.array([1, 0, 1])
    folder = tmp_path / "samples"
    write_pickle(rows, "set.v2", "data", tmp_path, "samples", compression="gzip")
    write_pickle(rows, "set", "data", tmp_path, "samples", compression="bz2")
    write_pickle(labels, "set.v2", "target", tmp_path, "samples", compression="bz2")
    write_npy(rows, "set.v2.extra", "data", tmp_path, "samples")
    write_csv(rows, "set.v2.extra", "data", tmp_path, "samples")
    write_pickle(
        labels, "set.v2.extra", "target", tmp_path, "samples", compression="gzip"
    )
    (folder / "set-target.txt").touch()
    (folder / "backup-data.tmp").touch()
    (folder / "other-data.pkl.gz.bak").touch()
    (folder / "folder-data.npy").mkdir()
    for home in (tmp_path, str(tmp_path)):
        assert list_available_datasets(home, "samples") == [
            "set",
            "set.v2",
            "set.v2.extra",
        ]
        assert list_available_datasets(home, "samples", with_target=True) == [
            "set.v2",
            "set.v2.extra",
        ]
        data, target = read_dataset("set.v2", home, "samples")
        np.testing.assert_array_equal(data, rows)
        np.testing.assert_array_equal(target, labels)


def test_empty_suffix_parts_do_not_hide_dotted_dataset(tmp_path):
    rows = np.arange(6).reshape(3, 2)
    write_npy(rows, "v.1", ["", "data", ""], tmp_path, "data")
    assert list_available_datasets(tmp_path) == ["v.1"]
    np.testing.assert_array_equal(read_data("v.1", drnb_home=tmp_path), rows)


@pytest.mark.parametrize("selection", [None, ["index"], []])
def test_target_count_excludes_exported_index_levels(tmp_path, selection):
    rows = np.array([[0.0], [np.nan], [2.0]])
    labels = pd.DataFrame(
        {"index": [3, 4, 5], "class": ["a", "b", "c"]},
        index=pd.MultiIndex.from_tuples([(4, 1), (4, 1), (9, 2)], names=["site", "id"]),
    )
    pipeline = create_data_pipeline("npy", target_export="feather", drnb_home=tmp_path)
    pipeline.run("toy.v1", rows, target=labels, target_cols=selection)
    selected = labels if selection is None else labels[selection]
    expected = selected.iloc[[0, 2]].reset_index()
    target = read_target("toy.v1", drnb_home=tmp_path)
    assert isinstance(target, pd.DataFrame)
    pd.testing.assert_frame_equal(target, expected)
    record = read_data_pipeline("toy.v1", tmp_path)
    assert record["target_shape"] == list(expected.shape)
    assert record["n_target_cols"] == selected.shape[1]
    info = get_available_dataset_info(str(tmp_path))
    assert info.loc["toy.v1", "n_target_cols"] == selected.shape[1]


def test_legacy_target_count_uses_only_known_columns(tmp_path):
    for name, shape, cols in [
        ("selected", [3, 3], ["a", "b"]),
        ("vector", [3], None),
        ("unknown", [3, 3], None),
    ]:
        record = {
            "pipeline": {},
            "data_shape": [3, 1],
            "target_shape": shape,
            "target_cols": cols,
        }
        write_json(record, name, "pipeline", tmp_path, "data")
    info = get_dataset_info(["selected", "vector", "unknown"], tmp_path)
    assert info.loc["selected", "n_target_cols"] == 2
    assert info.loc["vector", "n_target_cols"] == 1
    assert pd.isna(info.loc["unknown", "n_target_cols"])


def test_category_codes_stay_aligned_with_their_samples():
    codes = pd.Series([1, 0, 1], index=[9, 3, 9])
    labels = codes_to_categories(codes, ["a", "b"], "label")
    assert labels.index.equals(codes.index)
    assert labels.tolist() == ["b", "a", "b"]


def test_pyarrow_backed_dataframe_roundtrips(tmp_path) -> None:
    df = pd.DataFrame({"label": ["a", "b"], "value": [1.5, 2.5]})

    write_parquet(df, "roundtrip", suffix="", drnb_home=tmp_path, sub_dir="data")
    write_feather(df, "roundtrip", suffix="", drnb_home=tmp_path, sub_dir="data")

    pd.testing.assert_frame_equal(
        read_parquet("roundtrip", suffix="", drnb_home=tmp_path, sub_dir="data"), df
    )
    pd.testing.assert_frame_equal(
        read_feather("roundtrip", suffix="", drnb_home=tmp_path, sub_dir="data"), df
    )
