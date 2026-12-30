import numpy as np
import pandas as pd
import pytest

from drnb.embed.pipeline import create_pipeline
from drnb.io import read_json, write_json
from drnb.io.dataset import read_data_pipeline, read_dataset
from drnb.io.pipeline import create_data_pipeline
from drnb.triplets import find_precomputed_triplets


def test_pipeline_filters_targets_by_position_without_neighbors(tmp_path):
    frame = pd.DataFrame(
        {"value": [0.0, np.nan, 2.0], "label": ["a", "b", "c"]}, index=[4, 4, 9]
    )
    pipeline = create_data_pipeline(
        ("npy", {}), target_export="feather", drnb_home=tmp_path
    )
    pipeline.run("toy", frame, data_cols=["value"], target_cols=["label"])

    data, target = read_dataset("toy", drnb_home=tmp_path)
    np.testing.assert_array_equal(data, [[0.0], [2.0]])
    assert isinstance(target, pd.DataFrame)
    assert target["label"].tolist() == ["a", "c"]
    assert target["index"].tolist() == [4, 9]
    assert not (tmp_path / "nn").exists()


@pytest.mark.parametrize(
    ("method", "formats"), [("pca", ["csv", "npy"]), (["pca", "rescale"], ["npy"])]
)
def test_embedding_keeps_metadata_with_the_exported_coordinates(
    tmp_path, method, formats
):
    data = np.random.default_rng(14).normal(size=(20, 4))
    create_data_pipeline("npy", drnb_home=tmp_path).run("toy", data)
    pipeline = create_pipeline(
        method,
        data_config={"drnb_home": tmp_path},
        plot=False,
        export=formats,
        eval_metrics=["gs"],
    )
    pipeline.pipeline_name = "trial"
    result = pipeline.run("toy")
    folder = tmp_path / "trial"
    label = pipeline.embed_method_name
    if "csv" in formats:
        assert list(folder.glob("*.csv")) == [folder / "toy-pca.csv"]
        np.testing.assert_array_equal(
            np.loadtxt(folder / "toy-pca.csv", delimiter=","), result["coords"]
        )
    np.testing.assert_array_equal(
        np.load(folder / f"toy-{label}.npy"), result["coords"]
    )
    if method == "pca":
        assert np.load(folder / "toy-pca-version_info-package.npy") == "scikit-learn"
    else:
        assert len(result["version_info"]) == 2
        assert np.abs(result["coords"]).max() == pytest.approx(10.0)
    for path in folder.glob("*.npy"):
        assert not np.load(path, allow_pickle=False).dtype.hasobject
    report = read_json("toy", suffix=label, drnb_home=tmp_path, sub_dir="trial")
    assert report["version_info"] == result["version_info"]
    assert report["evaluations"][0]["value"] == result["evaluations"][0].value


def test_dataset_and_embedding_exports_use_selected_home(tmp_path, monkeypatch):
    default = tmp_path / "default"
    default.mkdir()
    monkeypatch.setenv("DRNB_HOME", str(default))
    selected = tmp_path / "selected"
    selected.mkdir()
    data = np.array([[0, 0], [2, 1], [5, 4], [12, 0]], dtype=np.float32)
    pipeline = create_data_pipeline(
        "npy",
        drnb_home=selected,
        neighbors={"method": "sklearn", "n_neighbors": [2]},
        triplets={"n_triplets_per_point": 2, "seed": 17, "file_types": ["npy", "csv"]},
    )
    pipeline.run("toy", data)
    saved = read_data_pipeline("toy", drnb_home=selected)
    assert saved["data_shape"] == [4, 2]
    assert saved["pipeline"]["drnb_home"] == str(selected)
    assert saved["pipeline"]["neighbors_request"]["n_neighbors"] == [3]
    assert saved["pipeline"]["triplets_request"]["seed"] == 17
    assert (selected / "triplets/toy.2.17.idx.csv").is_file()

    embedding = create_pipeline(
        "pca",
        data_config={"drnb_home": selected},
        plot=False,
        export=True,
        eval_metrics=[("rte", {"n_triplets_per_point": 2, "random_state": 17})],
    )
    embedding.pipeline_name = "trial"
    embedding.run("toy")
    metadata = read_json("toy", suffix="pca", drnb_home=selected, sub_dir="trial")
    assert metadata["triplets"][0]["request"]["seed"] == 17
    assert metadata["evaluations"][0]["eval_type"] == "RTE"
    for name, folder in [("toy", "triplets"), ("toy-pca-triplets", "trial")]:
        idx, dist = find_precomputed_triplets(name, folder, 2, drnb_home=selected)
        assert idx is not None and dist is not None
        assert idx.shape == dist.shape == (4, 2, 2)
    assert not list(default.iterdir())


def test_invalid_metadata_does_not_truncate_previous_json(tmp_path):
    original = {"key": "value", "number": 42}
    write_json(original, "toy", drnb_home=tmp_path)
    with pytest.raises(TypeError):
        write_json({"unknown": object()}, "toy", drnb_home=tmp_path)
    assert read_json("toy", drnb_home=tmp_path) == original
