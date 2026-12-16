from pathlib import Path

import numpy as np
import pytest

from drnb.embed.context import EmbedContext
from drnb.experiment import Experiment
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
