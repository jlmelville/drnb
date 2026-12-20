from __future__ import annotations

from pathlib import Path

import numpy as np

import drnb.neighbors.nbrinfo as nbrinfo
from drnb.io import data_relative_path, get_path
from drnb.log import log
from drnb.neighbors.nbrinfo import (
    NbrInfo,
    NearestNeighbors,
)


def has_embedding_graph(
    name: str, metric: str, drnb_home: Path | str | None, sub_dir: str
) -> bool:
    """Recognize an exported graph without guessing from the dataset name."""
    base_dir = _resolve_base_dir(drnb_home, sub_dir)
    return (
        base_dir is not None
        and nbrinfo.embedding_marker_path(base_dir, name, metric).is_file()
    )


def find_candidate_neighbors_info(
    name: str | None = None,
    drnb_home: Path | str | None = None,
    sub_dir: str = "nn",
    n_neighbors: int | None = 1,
    metric: str = "euclidean",
    method: str | None = None,
    exact: bool | None = None,
    return_distance: bool = True,
    verbose: bool = False,
    *,
    embedding_coords: np.ndarray | None = None,
    prefer_npy: bool = False,
) -> NbrInfo | None:
    if name is None:
        if verbose:
            log.warning("No name provided to find candidate neighbors info")
        return None
    base_dir = _resolve_base_dir(drnb_home, sub_dir, verbose=verbose)
    if base_dir is None:
        return None
    info = nbrinfo.find_candidate_neighbors_info(
        base_dir,
        name,
        n_neighbors=n_neighbors,
        metric=metric,
        method=method,
        exact=exact,
        require_distance=return_distance,
        embedding_coords=embedding_coords,
        prefer_npy=prefer_npy,
    )
    if verbose:
        if info is None or info.idx_path is None:
            log.info("No suitable pre-calculated neighbors available")
        else:
            log.info(
                "Found pre-calculated neighbors file: %s",
                data_relative_path(info.idx_path),
            )
    return info


def read_neighbors(
    name: str | None,
    n_neighbors: int = 15,
    metric: str = "euclidean",
    method: str | None = None,
    exact: bool | None = False,
    drnb_home: Path | str | None = None,
    sub_dir: str = "nn",
    return_distance: bool = True,
    verbose: bool = False,
    *,
    embedding_coords: np.ndarray | None = None,
) -> NearestNeighbors | None:
    if name is None:
        return None
    base_dir = _resolve_base_dir(drnb_home, sub_dir, verbose=verbose)
    if base_dir is None:
        return None
    neighbors = nbrinfo.read_neighbors(
        base_dir,
        name,
        n_neighbors=n_neighbors,
        metric=metric,
        method=method,
        exact=exact,
        require_distance=return_distance,
        embedding_coords=embedding_coords,
    )
    if neighbors is None and verbose:
        log.info("No suitable pre-calculated neighbors available")
    return neighbors


def write_neighbors(
    neighbor_data: NearestNeighbors,
    drnb_home: Path | str | None = None,
    sub_dir: str = "nn",
    create_sub_dir: bool = False,
    file_type: str | list[str] = "pkl",
    verbose: bool = False,
    *,
    embedding_coords: np.ndarray | None = None,
) -> tuple[list[Path], list[Path]]:
    return nbrinfo.write_neighbors(
        get_path(drnb_home, sub_dir, create_sub_dir=create_sub_dir),
        neighbor_data,
        file_types=file_type,
        verbose=verbose,
        embedding_coords=embedding_coords,
    )


def _resolve_base_dir(
    drnb_home: Path | str | None, sub_dir: str, verbose: bool = False
) -> Path | None:
    try:
        return get_path(drnb_home=drnb_home, sub_dir=sub_dir)
    except FileNotFoundError as exc:
        if verbose:
            log.warning("No neighbors directory found at %s", exc.filename)
        return None
