#!/usr/bin/env python
from __future__ import annotations

import math
import sys
from contextlib import redirect_stdout
from typing import Any

import numpy as np
import openTSNE
import openTSNE.nearest_neighbors as tsnenn
from drnb_plugin_sdk import protocol as sdk_protocol
from drnb_plugin_sdk.helpers.logging import log, summarize_params
from drnb_plugin_sdk.helpers.paths import (
    resolve_init_path,
    resolve_neighbors,
    resolve_x_path,
)
from drnb_plugin_sdk.helpers.results import save_result_npz
from drnb_plugin_sdk.helpers.runner import run_plugin
from drnb_plugin_sdk.helpers.version import build_version_payload
from openTSNE import affinity

_PLUGIN_ONLY_PARAMS = {
    "use_precomputed_knn",
    "affinity",
    "symmetrize",
    "n_neighbors",
    "anneal_exaggeration",
    "n_exaggeration_iter",
    "n_anneal_steps",
    "anneal_momentum",
    "initialization",
    "gradient_descent_params",
}

VERSION_INFO = build_version_payload(package="openTSNE")


def _number(name: str, value: sdk_protocol.JSONValue) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        raise ValueError(f"{name} must be a finite number")
    return value


def _perplexity(value: sdk_protocol.JSONValue) -> float | list[float]:
    if isinstance(value, list):
        return [_number("perplexity", scale) for scale in value]
    return _number("perplexity", value)


def _check_options(params: dict[str, sdk_protocol.JSONValue]) -> None:
    """Reject accidental JSON coercions before building the graph."""
    if not isinstance(params.get("anneal_exaggeration", False), bool):
        raise ValueError("anneal_exaggeration must be a boolean")
    for key in ("early_exaggeration_iter", "n_iter", "random_state"):
        if key not in params or (key == "random_state" and params[key] is None):
            continue
        value = params[key]
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{key} must be a nonnegative integer")
    for key in ("initial_momentum", "final_momentum"):
        if key in params:
            _number(key, params[key])
    if "negative_gradient_method" in params and not isinstance(
        params["negative_gradient_method"], str
    ):
        raise ValueError("negative_gradient_method must be a string")
    if "early_exaggeration" in params and params["early_exaggeration"] != "auto":
        _number("early_exaggeration", params["early_exaggeration"])


def _load_initialization(
    req: sdk_protocol.PluginRequest, n_samples: int
) -> np.ndarray | str | None:
    init_path = resolve_init_path(req)
    if init_path:
        init = np.load(init_path, allow_pickle=False)
        if init.shape != (n_samples, 2):
            raise ValueError(
                f"Expected initialization shape ({n_samples}, 2), got {init.shape}"
            )
        return init
    init = req.params.get("initialization")
    if init is not None and (
        not isinstance(init, str) or init not in {"pca", "random", "spectral"}
    ):
        raise ValueError("initialization must be pca, random or spectral")
    return init


# https://github.com/berenslab/pubmed-landscape/blob/eb963c42627da7439dffe1e962a404f76bc905ad/scripts/BERT-based-embeddings/05-rgm-pipeline-TFIDF-1M.ipynb#L31
def _fit_annealed(
    tsne: openTSNE.TSNE,
    embedding: openTSNE.TSNEEmbedding,
    anneal_momentum: float,
) -> np.ndarray:
    """Split early exaggeration into a fixed phase and a linear ramp down to one."""
    steps = tsne.early_exaggeration_iter // 2
    log(
        f"Running early exaggeration with exaggeration = {tsne.early_exaggeration:.2f} for {steps} iterations"
    )
    embedding = embedding.optimize(
        n_iter=steps,
        exaggeration=tsne.early_exaggeration,
        momentum=tsne.initial_momentum,
    )
    log(
        f"Annealing exaggeration from {tsne.early_exaggeration:.2f} to 1.0 over {steps} iterations"
    )
    for exaggeration in np.linspace(tsne.early_exaggeration, 1, steps):
        embedding = embedding.optimize(
            n_iter=1, exaggeration=exaggeration, momentum=anneal_momentum
        )
    log(
        f"Running final optimization with momentum = {tsne.final_momentum:.2f} for {tsne.n_iter} iterations"
    )
    return embedding.optimize(
        n_iter=tsne.n_iter, exaggeration=1, momentum=tsne.final_momentum
    )


def _load_graph(
    req: sdk_protocol.PluginRequest, n_samples: int, k: int
) -> tsnenn.PrecomputedNeighbors:
    """Give openTSNE exactly k ordered peers. It takes k from the index itself."""
    paths = resolve_neighbors(req)
    if not paths.idx_path or not paths.dist_path:
        raise ValueError("expected both neighbor indices and distances")
    idx = np.load(paths.idx_path, allow_pickle=False, mmap_mode="r")
    dist = np.load(paths.dist_path, allow_pickle=False, mmap_mode="r")
    if idx.ndim != 2 or idx.shape != dist.shape or idx.shape[0] != n_samples:
        raise ValueError("incompatible neighbor array shapes")
    if idx.dtype.kind not in "iu" or dist.dtype.kind not in "iuf":
        raise ValueError("expected integer indices and numeric distances")

    idx, dist = idx[:, : k + 1], dist[:, : k + 1]
    rows = np.arange(n_samples)[:, None]
    if idx.shape[1] and np.all(idx[:, :1] == rows):
        idx, dist = idx[:, 1:], dist[:, 1:]
    else:
        # Ties may place self later in a row, or outside the prefix.
        keep = idx != rows
        keep &= keep.cumsum(axis=1) <= k
        if not np.all(keep.sum(axis=1) == k):
            raise ValueError(f"need {k} nonself neighbors per row")
        idx, dist = idx[keep].reshape(n_samples, k), dist[keep].reshape(n_samples, k)

    if idx.shape[1] != k:
        raise ValueError(f"need {k} nonself neighbors per row")
    if (
        np.any(idx < 0)
        or np.any(idx >= n_samples)
        or np.any(idx == rows)
        or np.any(np.diff(np.sort(idx, axis=1), axis=1) == 0)
        or not np.isfinite(dist).all()
    ):
        raise ValueError("invalid peer IDs or distances")
    return tsnenn.PrecomputedNeighbors(idx, dist)


def _build_affinities(
    req: sdk_protocol.PluginRequest, x: np.ndarray
) -> affinity.Affinities | None:
    params = req.params
    kind = params.get("affinity", "perplexity")
    perplexity = (
        _perplexity(params.get("perplexity", 30.0)) if kind == "perplexity" else None
    )
    custom = params.get("anneal_exaggeration") or any(
        key in params for key in ("affinity", "n_neighbors", "symmetrize")
    )
    if not custom and (
        not req.options.use_precomputed_knn or isinstance(perplexity, list)
    ):
        # Let TSNE.fit handle ordinary requests, including multiscale perplexities.
        return None

    k = params.get("n_neighbors")
    if perplexity is not None:
        if isinstance(perplexity, list):
            raise ValueError("Custom perplexity affinities need a scalar perplexity")
        if k is None:
            k = min(len(x) - 1, int(3 * perplexity))
    elif kind != "uniform":
        raise ValueError(f"Unknown affinity type '{kind}'")
    if not isinstance(k, int) or isinstance(k, bool) or not 0 < k < len(x):
        raise ValueError(f"n_neighbors must be an integer between 1 and {len(x) - 1}")

    index = None
    if req.options.use_precomputed_knn:
        try:
            index = _load_graph(req, len(x), k)
        except (OSError, ValueError, EOFError) as exc:
            log(f"Cannot reuse t-SNE graph ({exc}). Computing neighbors from features.")

    symmetrize = params.get("symmetrize", "mean")
    options = dict(
        data=x if index is None else None,
        knn_index=index,
        k_neighbors=k,
        method=params.get("neighbors", "auto"),
        metric=params.get("metric", "euclidean"),
        metric_params=params.get("metric_params"),
        n_jobs=params.get("n_jobs", 1),
        random_state=params.get("random_state"),
        verbose=params.get("verbose", False),
        knn_kwargs=params.get("knn_kwargs"),
    )
    if kind == "uniform":
        affinities = affinity.Uniform(symmetrize=symmetrize, **options)
    else:
        # PerplexityBasedNN takes a boolean. Even the string "none" is truthy.
        if symmetrize not in (True, False, "mean", "none"):
            raise ValueError("Perplexity affinities support mean or no symmetrization")
        affinities = affinity.PerplexityBasedNN(
            perplexity=perplexity,
            symmetrize=symmetrize in (True, "mean"),
            **options,
        )
    source = "supplied graph" if index is not None else "features"
    log(
        f"Using {type(affinities).__name__} with {affinities.knn_index.k} "
        f"nonself neighbors from {source}"
    )
    return affinities


def run_tsne(req: sdk_protocol.PluginRequest) -> dict[str, Any]:
    _check_options(req.params)
    x = np.load(resolve_x_path(req), allow_pickle=False)
    init = _load_initialization(req, len(x))
    params = {
        key: value
        for key, value in req.params.items()
        if key not in _PLUGIN_ONLY_PARAMS
    }
    anneal = req.params.get("anneal_exaggeration", False)
    if anneal:
        # Keep the annealed runner's historical defaults.
        params.setdefault("random_state", 42)
        params.setdefault("initial_momentum", 0.5)
        params.setdefault("early_exaggeration", 12.0)
        # Only the affinity builder needs the metric here. Passing "precomputed"
        # to prepare_initial would switch PCA on distance profiles to spectral.
        params.pop("metric", None)
    with redirect_stdout(sys.stderr):
        log(f"Running openTSNE.TSNE with params={summarize_params(params)}")
        tsne = openTSNE.TSNE(n_components=2, **params)
        affinities = _build_affinities(req, x)
        if anneal:
            momentum = _number(
                "anneal_momentum",
                req.params.get("anneal_momentum", tsne.final_momentum),
            )
            initial = tsne.prepare_initial(
                x, affinities=affinities, initialization=init
            )
            embedded = _fit_annealed(tsne, initial, momentum)
        else:
            embedded = tsne.fit(x, affinities=affinities, initialization=init)

    coords = np.asarray(embedded, dtype=np.float32, order="C")
    return save_result_npz(req.output.result_path, coords, version=VERSION_INFO)


if __name__ == "__main__":
    run_plugin({"tsne": run_tsne})
