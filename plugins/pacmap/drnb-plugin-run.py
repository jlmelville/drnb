#!/usr/bin/env python
from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pacmap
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
from localscale import locally_scaled_neighbors
from neighbor_pairs import create_neighbor_pairs, make_pacmap

VERSION_INFO = build_version_payload(package="pacmap")
logger = logging.getLogger(__name__)


def _load_initialization(
    req: sdk_protocol.PluginRequest, params: dict[str, Any]
) -> Any:
    init = params.pop("init", None)
    init_path = resolve_init_path(req)
    if init_path:
        array = np.load(init_path, allow_pickle=False)
        return array
    return init


def _needs_precomputed(
    use_precomputed_knn: bool, params: dict[str, Any], x: np.ndarray
) -> bool:
    if not use_precomputed_knn:
        return False
    apply_pca = params.get("apply_pca", True)
    if apply_pca and x.shape[1] > 100:
        log("Precomputed knn cannot be used: dimensionality will be reduced via PCA")
        return False
    return True


def _load_neighbors(
    neighbors: sdk_protocol.PluginNeighbors,
    metric: str,
    n_neighbors: int,
    *,
    local_scale: bool,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    if neighbors and neighbors.idx_path:
        try:
            idx = np.load(neighbors.idx_path, allow_pickle=False)
            dist = (
                np.load(neighbors.dist_path, allow_pickle=False)
                if local_scale and neighbors.dist_path
                else None
            )
            return idx, dist
        except Exception as exc:
            logger.warning(
                "Cannot read precomputed neighbors (%s). "
                "Falling back to a new search. Use .npy files for cached neighbors.",
                type(exc).__name__,
            )
    log(f"No precomputed knn available for metric={metric}, n_neighbors={n_neighbors}")
    return (None, None)


def _prepare_pair_neighbors(
    req: sdk_protocol.PluginRequest,
    params: dict[str, Any],
    x: np.ndarray,
    neighbors: sdk_protocol.PluginNeighbors,
    *,
    local_scale: bool,
    local_scale_kwargs: dict[str, Any] | None,
) -> np.ndarray | None:
    use_knn = req.options.use_precomputed_knn
    if use_knn is None:
        use_knn = True
    if not _needs_precomputed(use_knn, params, x):
        return None
    metric = params.get("distance", params.get("metric", "euclidean"))
    base_neighbors = int(params.get("n_neighbors", 10)) + 1
    scale_kwargs = {
        "l": base_neighbors,
        "m": base_neighbors + 50,
        "scale_from": 4,
        "scale_to": 6,
    }
    if local_scale_kwargs:
        scale_kwargs.update(local_scale_kwargs)
    knn_neighbors = scale_kwargs["m"] if local_scale else base_neighbors
    idx, dist = _load_neighbors(
        neighbors, metric, knn_neighbors, local_scale=local_scale
    )
    if (
        idx is None
        or idx.ndim != 2
        or len(idx) != len(x)
        or idx.shape[1] < base_neighbors
    ):
        log("No usable precomputed knn available; PaCMAP will search for neighbors")
        return None
    if not np.issubdtype(idx.dtype, np.integer) or idx.min() < 0 or idx.max() >= len(x):
        raise ValueError("Neighbor indices must be integers in range")
    if local_scale:
        if dist is None:
            logger.warning(
                "Local scaling requires distances. PaCMAP will search for neighbors."
            )
            return None
        max_cols = idx.shape[1]
        scale_kwargs["m"] = min(scale_kwargs["m"], max_cols)
        scale_kwargs["l"] = min(scale_kwargs["l"], scale_kwargs["m"])
        if scale_kwargs["m"] == scale_kwargs["l"]:
            logger.warning(
                "PaCMAP local scaling cannot change the neighbor set. "
                "Provide more than %d candidates per point excluding self.",
                scale_kwargs["l"] - 1,
            )
        idx, _ = locally_scaled_neighbors(idx, dist, **scale_kwargs)
    else:
        use_cols = min(base_neighbors, idx.shape[1])
        idx = idx[:, :use_cols]
    neighbor_count = min(base_neighbors - 1, idx.shape[1] - 1)
    if neighbor_count <= 0:
        return None
    return create_neighbor_pairs(idx, neighbor_count)


def _fit(
    embedder: pacmap.PaCMAP,
    x: np.ndarray,
    init: str | np.ndarray | None,
    requested: list[int] | None,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    if requested is None and not embedder.intermediate:
        embedder.fit(x, init=init)
        return embedder.embedding_, {}

    # The constructor expands an integer into the full three-phase schedule.
    total = sum(embedder.num_iters)
    if requested is None:
        steps = [i for i in embedder.intermediate_snapshots if i <= total]
    else:
        if (
            not isinstance(requested, list)
            or not requested
            or any(type(i) is not int or not 0 <= i <= total for i in requested)
            or requested != sorted(set(requested))
        ):
            raise ValueError(
                "intermediate_snapshots must be a nonempty list of strictly "
                f"increasing integer steps from 0 to {total}"
            )
        steps = requested.copy()
    if steps[-1] != total:
        steps.append(total)

    # PaCMAP 0.9.1 initializes its frame counter only when recording step zero.
    embedder.intermediate = True
    embedder.intermediate_snapshots = steps if steps[0] == 0 else [0, *steps]
    embedder.fit(x, init=init)
    frames = embedder.intermediate_states[-len(steps) :]
    snaps = {f"snap_{i}": frame for i, frame in zip(steps, frames, strict=True)}
    return embedder.embedding_, snaps


def run_pacmap(req: sdk_protocol.PluginRequest) -> dict[str, Any]:
    x = np.load(resolve_x_path(req), allow_pickle=False)
    params = dict(req.params or {})
    init = _load_initialization(req, params)
    neighbors = resolve_neighbors(req)

    local_scale = params.pop("local_scale", True)
    local_scale_kwargs = params.pop("local_scale_kwargs", None)

    pair_neighbors = _prepare_pair_neighbors(
        req,
        params,
        x,
        neighbors,
        local_scale=local_scale,
        local_scale_kwargs=local_scale_kwargs,
    )
    if pair_neighbors is not None:
        params["pair_neighbors"] = pair_neighbors

    requested = params.pop("intermediate_snapshots", None)
    summarized = summarize_params(params)
    log(f"Running PaCMAP with local_scale={local_scale}, params={summarized}")
    embedder = make_pacmap(local_scale=local_scale, **params)
    coords, snaps = _fit(embedder, x, init, requested)
    return save_result_npz(
        req.output.result_path, coords, snapshots=snaps, version=VERSION_INFO
    )


def run_localmap(req: sdk_protocol.PluginRequest) -> dict[str, Any]:
    x = np.load(resolve_x_path(req), allow_pickle=False)
    params = dict(req.params or {})

    init = _load_initialization(req, params)
    neighbors = resolve_neighbors(req)
    params.pop("local_scale", None)
    params.pop("local_scale_kwargs", None)

    pair_neighbors = _prepare_pair_neighbors(
        req,
        params,
        x,
        neighbors,
        local_scale=False,
        local_scale_kwargs=None,
    )
    if pair_neighbors is not None:
        params["pair_neighbors"] = pair_neighbors

    requested = params.pop("intermediate_snapshots", None)
    summarized = summarize_params(params)
    log(f"Running LocalMAP with params={summarized}")
    # LocalMAP uses PaCMAP's scaled search when no graph was supplied.
    embedder = make_pacmap(model=pacmap.LocalMAP, local_scale=True, **params)
    coords, snaps = _fit(embedder, x, init, requested)
    return save_result_npz(
        req.output.result_path, coords, snapshots=snaps, version=VERSION_INFO
    )


if __name__ == "__main__":
    run_plugin({"pacmap": run_pacmap, "localmap": run_localmap})
