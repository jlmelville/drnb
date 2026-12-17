from drnb.io import read_json, write_json
from drnb.io.dataset import read_data_pipeline
from drnb.io.pipeline import DatasetPipeline, DatasetPipelineResult
from drnb.neighbors.compute import NeighborsRequest
from drnb.triplets import TripletsRequest


def test_pipeline_metadata_round_trip(tmp_path):
    pipeline = DatasetPipeline(
        check_for_duplicates=True,
        neighbors_request=NeighborsRequest(n_neighbors=[10, 20], method="sklearn"),
        triplets_request=TripletsRequest(n_triplets_per_point=3, seed=17),
    )
    result = DatasetPipelineResult(pipeline=pipeline, data_shape=(50, 4))
    write_json(result, "toy", suffix="pipeline", drnb_home=tmp_path, sub_dir="data")

    saved = read_data_pipeline("toy", drnb_home=tmp_path)
    assert saved["data_shape"] == [50, 4]
    settings = saved["pipeline"]
    assert settings["check_for_duplicates"] is True
    assert settings["neighbors_request"]["n_neighbors"] == [10, 20]
    assert settings["neighbors_request"]["method"] == "sklearn"
    assert settings["triplets_request"]["n_triplets_per_point"] == 3
    assert settings["triplets_request"]["seed"] == 17


def test_plain_dict_round_trip(tmp_path):
    data = {"key": "value", "number": 42}
    write_json(data, "test-dict", drnb_home=tmp_path)
    assert read_json("test-dict", drnb_home=tmp_path) == data
