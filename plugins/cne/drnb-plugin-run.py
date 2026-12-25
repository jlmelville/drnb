#!/usr/bin/env python
from __future__ import annotations

from typing import Any

import cne
import numpy as np
from drnb_plugin_sdk import protocol as sdk_protocol
from drnb_plugin_sdk.helpers.logging import log, summarize_params
from drnb_plugin_sdk.helpers.paths import resolve_neighbors, resolve_x_path
from drnb_plugin_sdk.helpers.results import save_result_npz
from drnb_plugin_sdk.helpers.runner import run_plugin
from drnb_plugin_sdk.helpers.version import build_version_payload
from scipy.sparse import csr_matrix

VERSION_INFO = build_version_payload(package="contrastive-ne")


def _neighbor_graph(path: str | None, n: int, k: int) -> csr_matrix | None:
    """Match CNE's undirected union of the first k non-self neighbors."""
    if path is None:
        return None
    idx = np.load(path, mmap_mode="r", allow_pickle=False)
    if idx.ndim != 2 or len(idx) != n or not np.issubdtype(idx.dtype, np.integer):
        raise ValueError("CNE needs one row of integer neighbor indices per point")

    # At ties self need not be first, or even present in the selected prefix.
    idx = idx[:, : k + 1]
    rows = np.arange(n)
    keep = idx != rows[:, None]
    if np.any(keep.sum(axis=1) < k):
        log(f"Cached graph has fewer than {k} peers per point. Using CNE search.")
        return None
    cols = idx[keep & (keep.cumsum(axis=1) <= k)]
    graph = csr_matrix((np.ones(n * k), (rows.repeat(k), cols)), shape=(n, n))
    if graph.nnz != n * k:
        raise ValueError("CNE neighbor indices contain duplicate peers")
    log(f"Using {k} cached Euclidean neighbors per point")
    return graph.maximum(graph.T)


def run_cne(req: sdk_protocol.PluginRequest) -> dict[str, Any]:
    x = np.load(resolve_x_path(req), allow_pickle=False)
    params = dict(req.params or {})

    log(f"Running cne with params={summarize_params(params)}")

    embedder = cne.CNE(**params)
    graph = _neighbor_graph(resolve_neighbors(req).idx_path, len(x), embedder.k)
    result = embedder.fit_transform(x, graph=graph)
    coords = result.astype(np.float32, copy=False)
    return save_result_npz(req.output.result_path, coords, version=VERSION_INFO)


if __name__ == "__main__":
    run_plugin(
        {
            "cne": run_cne,
        }
    )
