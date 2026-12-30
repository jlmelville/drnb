"""Keep the examples shown by help() executable in a fresh data home."""

import doctest

import matplotlib.pyplot as plt
from sklearn.datasets import load_iris

import drnb.embed
import drnb.embed.pipeline
import drnb.experiment
import drnb.plot.common
from drnb.io.pipeline import create_data_pipeline
from drnb.nnplugins import registry


def test_notebook_help_examples(tmp_path, monkeypatch):
    monkeypatch.setenv("DRNB_HOME", str(tmp_path))
    monkeypatch.setenv("DRNB_NN_PLUGINS_ROOT", str(tmp_path / "absent"))
    monkeypatch.setattr(registry, "_registry", None)
    create_data_pipeline("npy", neighbors={"method": "sklearn", "n_neighbors": 50}).run(
        "iris", load_iris().data
    )

    figures = set(plt.get_fignums())
    try:
        for module in (
            drnb.embed,
            drnb.embed.pipeline,
            drnb.experiment,
            drnb.plot.common,
        ):
            # A notebook user starts without the imports in the module under test.
            result = doctest.testmod(module, globs={})
            assert result.attempted and not result.failed, module.__name__
    finally:
        for number in set(plt.get_fignums()) - figures:
            plt.close(number)
