import warnings
from unittest.mock import patch

import numpy as np
import pytest
from sklearn.manifold import MDS

from drnb.embed import embedder
from drnb.embed.factory import create_single_embedder
from drnb.embed.mmds import Mmds, Nmds
from drnb.embed.pipeline import embed
from drnb.experiment import Experiment, read_experiment


def _data() -> np.ndarray:
    return np.random.default_rng(42).normal(size=(12, 4))


def _assert_no_future_warnings(embedder: Mmds | Nmds) -> None:
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        coords = embedder.embed_impl(_data(), {"random_state": 42})

    assert isinstance(coords, np.ndarray) and coords.shape == (12, 2)
    assert not [
        warning for warning in captured if issubclass(warning.category, FutureWarning)
    ]


def test_metric_mds_uses_current_sklearn_api() -> None:
    _assert_no_future_warnings(Mmds(max_iter=2))


def test_non_metric_mds_uses_current_sklearn_api() -> None:
    _assert_no_future_warnings(Nmds(max_iter=2))


@pytest.mark.parametrize(
    "method, metric", [("sklearn-mmds", True), ("sklearn-nmds", False)]
)
def test_saved_mds_options_match_the_fit(tmp_path, monkeypatch, method, metric):
    monkeypatch.setenv("DRNB_HOME", str(tmp_path))
    x = _data().astype(np.float32)
    (tmp_path / "data").mkdir()
    np.save(tmp_path / "data/toy-data.npy", x)
    params = dict(n_init=4, max_iter=5, normalized_stress=True, random_state=42)
    exp = Experiment(name="trial", datasets=["toy"])
    exp.add_method(method, params=params)
    with patch("sklearn.manifold.MDS", wraps=MDS) as constructor:
        exp.run()

    saved = read_experiment("trial")
    assert saved.methods == [((method, {"params": params}), method)]
    options = dict(n_components=2, metric_mds=metric, init="random", **params)
    constructor.assert_called_once_with(**options)
    expected = MDS(**options).fit_transform(x)
    np.testing.assert_allclose(saved.result(method, "toy")["coords"], expected)


def test_mds_estimator_options_override_wrapper_defaults():
    params = {"init": "classical_mds", "max_iter": 3, "metric": "manhattan"}
    with patch("sklearn.manifold.MDS", wraps=MDS) as constructor:
        for options in ({}, params):
            method = embedder("sklearn-mmds", max_iter=7, params=options)
            create_single_embedder(method).embed(_data())
    first, second = (call.kwargs for call in constructor.call_args_list)
    assert first == dict(
        n_components=2,
        metric_mds=True,
        init="random",
        n_init=1,
        normalized_stress=False,
        max_iter=7,
    )
    assert second == {**first, **params}


@pytest.mark.parametrize("method", ["pca", "isomap", "randproj", "sklearn-mmds"])
def test_two_dimensional_embedders_reject_conflicting_sizes(method):
    assert embed(_data(), method, {"n_components": 2}).shape == (12, 2)
    with pytest.raises(ValueError, match="n_components"):
        embed(_data(), method, {"n_components": 3})


@pytest.mark.parametrize(
    "method, conflict", [("sklearn-mmds", False), ("sklearn-nmds", True)]
)
@pytest.mark.parametrize("option", ["metric_mds", "metric"])
def test_mds_rejects_a_conflicting_mode(method, conflict, option):
    with pytest.raises(ValueError, match="metric"):
        embed(_data(), method, {option: conflict})


@pytest.mark.parametrize(
    "method, mode", [("sklearn-mmds", True), ("sklearn-nmds", False)]
)
def test_legacy_boolean_selects_the_same_mds_mode(method, mode):
    params = {"random_state": 42, "max_iter": 5}
    expected = embed(_data(), method, params)
    actual = embed(_data(), method, {**params, "metric": mode})
    np.testing.assert_allclose(actual, expected)
