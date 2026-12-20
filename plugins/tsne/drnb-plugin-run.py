#!/usr/bin/env python
from __future__ import annotations

import sys
from contextlib import redirect_stdout
from typing import Any, Literal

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
from openTSNE import initialization as initialization_scheme

_PLUGIN_ONLY_PARAMS = {
    "use_precomputed_knn",
    "affinity",
    "symmetrize",
    "n_neighbors",
    "anneal_exaggeration",
    "n_exaggeration_iter",
    "n_anneal_steps",
    "anneal_momentum",
    "initial_momentum",
    "final_momentum",
    "gradient_descent_params",
}

VERSION_INFO = build_version_payload(package="openTSNE")


def tsne_init(
    data: np.ndarray,
    affinities: openTSNE.affinity.Affinities,
    initialization: Literal["pca", "random", "spectral"] | np.ndarray | None = "pca",
    n_components: int = 2,
    random_state: int = 42,
    verbose: bool = False,
) -> np.ndarray:
    """t-SNE initialization using typical methods."""
    if initialization is None:
        initialization = "pca"

    n_samples = data.shape[0]

    if isinstance(initialization, np.ndarray):
        embedding = np.array(initialization)

        stddev = np.std(embedding, axis=0)
        if any(stddev > 1e-2):
            log(
                "Initial embedding standard deviation exceeds 0.01. "
                "High variance may impair convergence."
            )

    elif initialization == "pca":
        embedding = initialization_scheme.pca(
            data,
            n_components,
            random_state=random_state,
            verbose=verbose,
        )
    elif initialization == "random":
        embedding = initialization_scheme.random(
            n_samples,
            n_components,
            random_state=random_state,
            verbose=verbose,
        )
    elif initialization == "spectral":
        embedding = initialization_scheme.spectral(
            affinities.P,
            n_components,
            random_state=random_state,
            verbose=verbose,
        )
    else:
        raise ValueError(f"Unknown tsne initialization: {initialization}")
    return embedding


# https://github.com/berenslab/pubmed-landscape/blob/eb963c42627da7439dffe1e962a404f76bc905ad/scripts/BERT-based-embeddings/05-rgm-pipeline-TFIDF-1M.ipynb#L31
def tsne_annealed_exaggeration(
    data: np.ndarray,
    affinities: openTSNE.affinity.Affinities,
    random_state: int = 42,
    n_exaggeration_iter: int = 125,
    early_exaggeration: float = 12.0,
    initial_momentum: float = 0.5,
    n_anneal_steps: int = 125,
    anneal_momentum: float = 0.8,
    n_iter: int = 500,
    final_momentum: float = 0.8,
    initialization: Literal["pca", "random", "spectral"] | np.ndarray | None = "pca",
    negative_gradient_method: Literal["auto", "bh", "fft"] = "auto",
    gradient_descent_params: dict | None = None,
) -> np.ndarray:
    """t-SNE with annealed exaggeration: after early exaggeration, slowly reduce
    the exaggeration factor to 1.0."""
    # initialization
    init = tsne_init(data, affinities, initialization, random_state=random_state)

    # Calculate the actual gradient method here to prevent spamming of
    # "Automatically determined negative gradient method" message inside the annealing
    # loop
    if negative_gradient_method == "auto":
        n_samples = affinities.P.shape[0]
        if n_samples < 10_000:
            negative_gradient_method = "bh"
        else:
            negative_gradient_method = "fft"

    E = openTSNE.TSNEEmbedding(
        init,
        affinities,
        random_state=random_state,
        negative_gradient_method=negative_gradient_method,
        **(gradient_descent_params or {}),
    )

    ## early exaggeration
    log(
        f"Running early exaggeration with exaggeration = {early_exaggeration:.2f} for {n_exaggeration_iter} iterations"
    )
    E = E.optimize(
        n_iter=n_exaggeration_iter,
        exaggeration=early_exaggeration,
        momentum=initial_momentum,
    )

    ## exaggeration annealing
    log(
        f"Annealing exaggeration from {early_exaggeration:.2f} to 1.0 over {n_anneal_steps} iterations"
    )
    exs = np.linspace(early_exaggeration, 1, n_anneal_steps)
    for ex in exs:
        E = E.optimize(
            n_iter=1,
            exaggeration=ex,
            momentum=anneal_momentum,
        )

    log(
        f"Running final optimization with momentum = {final_momentum:.2f} for {n_iter} iterations"
    )
    ## final optimization without exaggeration
    E = E.optimize(
        n_iter=n_iter,
        exaggeration=1,
        momentum=final_momentum,
    )

    return np.array(E)


def _load_initialization(req: sdk_protocol.PluginRequest) -> np.ndarray | str | None:
    init_path = resolve_init_path(req)
    if init_path:
        return np.load(init_path, allow_pickle=False)
    params = req.params or {}
    return params.get("initialization")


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
) -> openTSNE.affinity.Affinities | None:
    params = req.params or {}
    perplexity = params.get("perplexity", 30.0)
    custom = params.get("anneal_exaggeration") or any(
        key in params for key in ("affinity", "n_neighbors", "symmetrize")
    )
    if not custom and (
        not req.options.use_precomputed_knn or isinstance(perplexity, list)
    ):
        # Let TSNE.fit handle ordinary requests, including multiscale perplexities.
        return None

    kind = params.get("affinity", "perplexity")
    k = params.get("n_neighbors")
    if kind == "perplexity":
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
        affinities = openTSNE.affinity.Uniform(symmetrize=symmetrize, **options)
    else:
        # PerplexityBasedNN takes a boolean. Even the string "none" is truthy.
        if symmetrize not in (True, False, "mean", "none"):
            raise ValueError("Perplexity affinities support mean or no symmetrization")
        affinities = openTSNE.affinity.PerplexityBasedNN(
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
    x = np.load(resolve_x_path(req), allow_pickle=False)
    params = dict(req.params or {})

    init = _load_initialization(req)
    with redirect_stdout(sys.stderr):
        affinities = _build_affinities(req, x)

    anneal = bool(params.get("anneal_exaggeration", False))

    with redirect_stdout(sys.stderr):
        if anneal:
            early_exaggeration_iter = params.get("early_exaggeration_iter", 250)
            n_exaggeration_iter = int(early_exaggeration_iter / 2)
            n_anneal_steps = n_exaggeration_iter
            anneal_momentum = params.get(
                "anneal_momentum", params.get("final_momentum", 0.8)
            )
            gradient_descent_params = {
                "n_jobs": params.get("n_jobs", 1),
                "dof": params.get("dof", 1),
                "learning_rate": params.get("learning_rate", "auto"),
                "verbose": params.get("verbose", False),
                "theta": params.get("theta", 0.5),
                "n_interpolation_points": params.get("n_interpolation_points", 3),
                "min_num_intervals": params.get("min_num_intervals", 50),
                "ints_in_interval": params.get("ints_in_interval", 1),
                "max_grad_norm": params.get("max_grad_norm", None),
                "max_step_norm": params.get("max_step_norm", 5),
                "callbacks": params.get("callbacks", None),
                "callbacks_every_iters": params.get("callbacks_every_iters", 50),
            }
            embedded = tsne_annealed_exaggeration(
                data=x,
                affinities=affinities,
                random_state=params.get("random_state", 42),
                n_exaggeration_iter=n_exaggeration_iter,
                early_exaggeration=params.get("early_exaggeration", 12.0),
                initial_momentum=params.get("initial_momentum", 0.5),
                n_anneal_steps=n_anneal_steps,
                anneal_momentum=anneal_momentum,
                n_iter=params.get("n_iter", 500),
                final_momentum=params.get("final_momentum", 0.8),
                initialization=init,
                negative_gradient_method=params.get("negative_gradient_method", "auto"),
                gradient_descent_params=gradient_descent_params,
            )
        else:
            tsne_params = {
                key: value
                for key, value in params.items()
                if key not in _PLUGIN_ONLY_PARAMS
            }
            log(f"Running openTSNE.TSNE with params={summarize_params(tsne_params)}")
            tsne = openTSNE.TSNE(n_components=2, **tsne_params)
            embedded = tsne.fit(x, affinities=affinities, initialization=init)

    coords = np.asarray(embedded, dtype=np.float32, order="C")
    return save_result_npz(req.output.result_path, coords, version=VERSION_INFO)


if __name__ == "__main__":
    run_plugin({"tsne": run_tsne})
