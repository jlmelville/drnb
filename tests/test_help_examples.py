"""Keep the examples shown by help() executable in a fresh data home."""

import doctest

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_iris

import drnb.embed
import drnb.embed.pipeline
import drnb.experiment
import drnb.io.pipeline
import drnb.plot.common
import drnb.plot.linked
from drnb.io.dataset import read_dataset
from drnb.nnplugins import registry


def _run_examples(module):
    # Notebook users start without the imports in the module under test.
    result = doctest.testmod(module, globs={})
    assert result.attempted and not result.failed, module.__name__


def test_notebook_help_examples(tmp_path, monkeypatch):
    monkeypatch.setenv("DRNB_HOME", str(tmp_path))
    monkeypatch.setenv("DRNB_NN_PLUGINS_ROOT", str(tmp_path / "absent"))
    monkeypatch.setattr(registry, "_registry", None)

    # Prepare Iris once using the example and check what the next fit will read.
    _run_examples(drnb.io.pipeline)
    x, target = read_dataset("iris")
    features, species = load_iris(return_X_y=True)
    np.testing.assert_allclose(x, features)
    np.testing.assert_array_equal(target["target"], species)

    figures = set(plt.get_fignums())
    try:
        _run_examples(drnb.embed)
        _run_examples(drnb.embed.pipeline)
        assert drnb.experiment.list_experiments() == []
        _run_examples(drnb.experiment)
        _run_examples(drnb.plot.common)
        _run_examples(drnb.plot.linked)
    finally:
        for number in set(plt.get_fignums()) - figures:
            plt.close(number)
