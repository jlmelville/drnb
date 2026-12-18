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
    write_npy,
    write_parquet,
)
from drnb.io.dataset import get_available_dataset_info
from drnb.io.pipeline import create_data_pipeline
from drnb.util import codes_to_categories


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
