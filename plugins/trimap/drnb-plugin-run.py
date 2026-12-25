#!/usr/bin/env python
from __future__ import annotations

import logging
from typing import Any

import numpy as np
import trimap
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

VERSION_INFO = build_version_payload(package="trimap")
logger = logging.getLogger(__name__)


def _neighbor_tuple(
    neighbors: sdk_protocol.PluginNeighbors,
) -> tuple[np.ndarray, np.ndarray | None] | None:
    if neighbors is None or not neighbors.idx_path:
        return None

    idx = np.load(neighbors.idx_path, allow_pickle=False)
    dist = None
    if neighbors.dist_path:
        dist = np.load(neighbors.dist_path, allow_pickle=False)
    return idx, dist


def run_trimap(req: sdk_protocol.PluginRequest) -> dict[str, Any]:
    x = np.load(resolve_x_path(req), allow_pickle=False)
    params = dict(req.params or {})

    init_path = resolve_init_path(req)
    init = (
        np.load(init_path, allow_pickle=False)
        if init_path
        else params.pop("init", None)
    )
    return_every = params.pop("return_every", None)
    orig_return_every = trimap.trimap_._RETURN_EVERY
    if return_every is None:
        return_every = orig_return_every

    log(f"Running TriMap with params={summarize_params(params)}")
    embedder = trimap.TRIMAP(n_dims=2, **params)
    # TriMap only records complete intervals. The last snapshot supplies coords.
    if embedder.return_seq and (
        type(return_every) is not int
        or return_every <= 0
        or embedder.n_iters % return_every
    ):
        raise ValueError(
            "return_every must be a positive integer that divides n_iters "
            f"(got return_every={return_every}, n_iters={embedder.n_iters})"
        )

    try:
        if embedder.return_seq and return_every != orig_return_every:
            trimap.trimap_._RETURN_EVERY = return_every
        knn_tuple = _neighbor_tuple(resolve_neighbors(req))
        if knn_tuple is not None:
            # TriMap skips self and estimates local scale from columns 3:6.
            width = knn_tuple[0].shape[1]
            required = max(embedder.n_inliers + 1, 4)
            if width < required:
                logger.warning(
                    "TriMap needs at least %d columns including self. "
                    "The cache has %d. Searching for neighbors instead.",
                    required,
                    width,
                )
            else:
                embedder.knn_tuple = knn_tuple
                log("Using precomputed KNN data for TriMap")
        result = embedder.fit_transform(x, init=init)
    finally:
        if trimap.trimap_._RETURN_EVERY != orig_return_every:
            trimap.trimap_._RETURN_EVERY = orig_return_every

    snapshots: dict[str, np.ndarray] = {}
    if embedder.return_seq:
        coords = result[:, :, -1].astype(np.float32, copy=False)
        for i in range(result.shape[-1]):
            iteration = i * return_every
            snapshots[f"snap_{iteration}"] = result[:, :, i].astype(
                np.float32, copy=False
            )
    else:
        coords = result.astype(np.float32, copy=False)

    return save_result_npz(
        req.output.result_path, coords, snapshots=snapshots, version=VERSION_INFO
    )


if __name__ == "__main__":
    run_plugin({"trimap": run_trimap})
