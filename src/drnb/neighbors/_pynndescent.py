"""Shared graph settings. Dispatching to the plugin must not import Numba."""

from math import log2

LEGACY_PYNNDESCENT = "pynndescent0.7.0"

PYNNDESCENT_DEFAULTS: dict[str, int | bool | None] = {
    "metric_kwds": None,
    "random_state": 42,
    "low_memory": True,
    "n_trees": None,
    "tree_init": True,
    "n_iters": None,
    "max_candidates": 60,
    "n_jobs": -1,
    "verbose": False,
}


def pynndescent_params(n_items: int, **params) -> dict:
    """Resolve the same UMAP search budget for both versions of NNDescent."""
    if unknown := params.keys() - PYNNDESCENT_DEFAULTS.keys():
        raise TypeError(f"Unexpected PyNNDescent options: {sorted(unknown)}")
    if params["n_trees"] is None:
        params["n_trees"] = min(64, 5 + round(n_items**0.5 / 20.0))
    if params["n_iters"] is None:
        params["n_iters"] = max(5, round(log2(n_items)))
    return dict(params, compressed=False)
