#!/usr/bin/env python
from __future__ import annotations

import numpy as np
from drnb_nn_plugin_sdk.helpers.logging import log, summarize_params
from drnb_nn_plugin_sdk.helpers.paths import resolve_x_path
from drnb_nn_plugin_sdk.helpers.results import save_neighbors_npz
from drnb_nn_plugin_sdk.helpers.runner import run_nn_plugin
from drnb_nn_plugin_sdk.protocol import NNPluginRequest


def _load_faiss():
    try:
        import faiss  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "faiss not installed in plugin env; install faiss-cpu or faiss-gpu"
        ) from exc
    return faiss


def _search_embedding(faiss, index, x, k):
    # The norm + dot product formula loses small separations in tight clusters.
    # Keep each CPU query below the BLAS crossover without changing global state.
    batch = max(1, (faiss.cvar.distance_compute_blas_threshold - 1) // x.shape[1])
    distances = np.empty((len(x), k), dtype=np.float32)
    indices = np.empty((len(x), k), dtype=np.int64)
    for start in range(0, len(x), batch):
        rows = slice(start, start + batch)
        index.search(x[rows], k, D=distances[rows], I=indices[rows])
    return distances, indices


def _handler(req: NNPluginRequest) -> dict:
    log(f"[faiss] request metric={req.metric} n_neighbors={req.n_neighbors}")
    params = req.params or {}
    log(f"[faiss] params={summarize_params(params)}")

    faiss = _load_faiss()

    x_path = resolve_x_path(req)
    X = np.load(x_path, allow_pickle=False)

    metric = req.metric
    n_neighbors = int(req.n_neighbors)
    use_gpu = bool(params.get("use_gpu", True))
    direct = metric == "euclidean" and X.shape[1] <= 3

    if metric == "cosine":
        faiss_space = faiss.IndexFlatIP
        faiss.normalize_L2(X)
    elif metric == "euclidean":
        faiss_space = faiss.IndexFlatL2
        if not direct:
            # Remove common offsets before Faiss rounds to float32 and uses
            # norms and dot products. Reuse the runner's private float32 array.
            center = X.mean(axis=0, dtype=np.float64)
            out = X if X.dtype == np.float32 else np.empty(X.shape, dtype=np.float32)
            X = np.subtract(X, center, out=out)
    else:
        raise ValueError(f"Unsupported metric for faiss: '{metric}'")

    index_flat = faiss_space(X.shape[1])

    try:
        if use_gpu and not direct:
            res = faiss.StandardGpuResources()
            index = faiss.index_cpu_to_gpu(res, 0, index_flat)
        else:
            index = index_flat
    except Exception:
        log("[faiss] falling back to CPU index")
        index = index_flat

    index.add(X)
    if direct:
        log("[faiss] using direct CPU distances for low-dimensional Euclidean search")
        distances, indices = _search_embedding(faiss, index, X, n_neighbors)
    else:
        distances, indices = index.search(X, n_neighbors)

    if metric == "euclidean":
        distances = np.sqrt(distances)
    elif metric == "cosine":
        distances = 1.0 - distances

    result = save_neighbors_npz(req.output.result_path, indices, distances)  # type: ignore[arg-type]
    return result


if __name__ == "__main__":
    run_nn_plugin({"faiss": _handler}, description="drnb FAISS NN plugin")
