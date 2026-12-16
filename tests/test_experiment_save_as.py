import numpy as np
import pytest

from drnb.experiment import Experiment, read_experiment


def _save(name, value):
    exp = Experiment(name=name, datasets=["toy"])
    exp.add_method("pca")
    exp.results = {"pca": {"toy": {"coords": np.array([[value, 1]])}}}
    exp.save()
    return exp


def test_save_as_copies_lazy_shards(monkeypatch, tmp_path):
    monkeypatch.setenv("DRNB_HOME", str(tmp_path))
    source = _save("original", 1)
    copy = read_experiment("original")
    copy.save("copy")
    assert copy.name == "copy"
    assert copy.run_info == source.run_info
    np.testing.assert_array_equal(
        read_experiment("original").results["pca"]["toy"]["coords"], [[1, 1]]
    )
    source.clear_storage()
    for exp in (copy, read_experiment("copy")):
        np.testing.assert_array_equal(exp.results["pca"]["toy"]["coords"], [[1, 1]])
    copy.save()


def test_save_as_does_not_overwrite_another_experiment(monkeypatch, tmp_path):
    monkeypatch.setenv("DRNB_HOME", str(tmp_path))
    _save("original", 1)
    _save("other", 2)
    source = read_experiment("original")
    with pytest.raises(ValueError, match="already exists"):
        source.save("other")
    assert source.name == "original"
    np.testing.assert_array_equal(
        read_experiment("other").results["pca"]["toy"]["coords"], [[2, 1]]
    )
