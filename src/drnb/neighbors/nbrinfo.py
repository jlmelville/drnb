from __future__ import annotations

import pickle
from collections.abc import Sequence
from dataclasses import dataclass, replace
from glob import escape
from pathlib import Path

import numpy as np

from drnb.io import write_data
from drnb.neighbors._pynndescent import LEGACY_PYNNDESCENT
from drnb.util import array_digest

__all__ = [
    "NbrInfo",
    "NearestNeighbors",
    "idx_to_dist",
    "neighbor_index_extent",
    "nn_suffix",
    "replace_n_neighbors_in_path",
    "validate_neighbor_indices",
]


# Prefer directly reusable NumPy files when the same graph has several exports.
_FORMATS = ("npy", "pkl", "npz", "csv")

# Keep corrected pairs separate from old angular distances, including for
# embedding plugins that open both files directly.
_ANNOY_COSINE = "annoy-v2"

# Keep the version in one filename field. Older readers skip the unfamiliar
# graph type instead of returning a comparison graph for an automatic search.
_LEGACY_CACHE = ("comparison", LEGACY_PYNNDESCENT.replace(".", "-"))

# For similarities such as dot product, self need not be the best match.
_SELF_FIRST_METRICS = {
    "euclidean",
    "l2",
    "sqeuclidean",
    "manhattan",
    "l1",
    "taxicab",
    "cosine",
    "hamming",
    "jaccard",
}


@dataclass
class NbrInfo:
    name: str
    n_nbrs: int
    metric: str
    exact: bool
    method: str
    has_distances: bool
    idx_path: Path | None
    dist_path: Path | None

    @property
    def neighbor_type(self) -> str:
        return "exact" if self.exact else "approximate"

    @property
    def idx_suffix(self) -> str:
        return self._suffix("idx", self.idx_path)

    @property
    def dist_suffix(self) -> str:
        return self._suffix("dist", self.dist_path)

    def _suffix(self, nn_component: str, source: Path | None) -> str:
        if source is not None:
            # Preserve the source's format tags, including legacy Annoy IDs.
            return nn_suffix(replace_n_neighbors_in_path(source, self.n_nbrs))
        method = self.method
        neighbor_type = self.neighbor_type
        if method == "annoy" and self.metric == "cosine":
            method = _ANNOY_COSINE
        elif method == LEGACY_PYNNDESCENT:
            neighbor_type, method = _LEGACY_CACHE
        return "." + ".".join(
            [
                str(self.n_nbrs),
                self.metric,
                neighbor_type,
                method,
                nn_component,
            ]
        )


@dataclass
class NearestNeighbors:
    idx: np.ndarray
    info: NbrInfo | None = None
    dist: np.ndarray | None = None

    def require_distances(self) -> np.ndarray:
        """Return distances for operations that cannot use indices alone."""
        if self.dist is None:
            raise ValueError("Neighbor distances are required")
        return self.dist

    def peers(self, n_neighbors: int | None = None) -> NearestNeighbors:
        """Take up to n_neighbors other rows in rank order, keeping distances paired.

        Use the largest common width when no size is requested. A supplied graph
        can omit self entirely, or rank it after a tied or more similar peer.
        """
        if n_neighbors is not None and n_neighbors < 1:
            raise ValueError("Request a positive number of neighbors")
        if self.dist is not None and self.dist.shape != self.idx.shape:
            raise ValueError("Neighbor indices and distances must have the same shape")
        stop = None if n_neighbors is None else n_neighbors + 1
        idx = self.idx[:, :stop]
        dist = self.dist[:, :stop] if self.dist is not None else None
        rows = np.arange(len(idx))[:, None]
        if np.array_equal(idx[:, :1], rows):
            # The usual self-first layout only needs views.
            return NearestNeighbors(
                idx[:, 1:], self.info, dist[:, 1:] if dist is not None else None
            )

        keep = idx != rows
        width = int(keep.sum(axis=1).min(initial=idx.shape[1]))
        if n_neighbors is not None:
            width = min(width, n_neighbors)
        keep &= keep.cumsum(axis=1) <= width
        shape = (len(idx), width)
        return NearestNeighbors(
            idx[keep].reshape(shape),
            self.info,
            dist[keep].reshape(shape) if dist is not None else None,
        )


def neighbor_index_extent(idx: np.ndarray, n_items: int | None = None) -> int:
    """Check neighbor rows and return the smallest range covering their IDs."""
    if idx.ndim != 2 or (n_items is not None and len(idx) != n_items):
        raise ValueError("Expected a 2D array with one neighbor row per item")
    if not np.issubdtype(idx.dtype, np.integer) or (idx.size and idx.min() < 0):
        raise ValueError("Neighbor indices must be nonnegative integers")
    return int(idx.max()) + 1 if idx.size else 0


def validate_neighbor_indices(idx: np.ndarray, n_items: int | None = None) -> None:
    """Check a self-query graph before using its IDs as array indices."""
    if neighbor_index_extent(idx, n_items) > len(idx):
        raise ValueError("Neighbor indices must be integers in range")


def idx_to_dist(idx_path: Path) -> Path:
    dist_stem = idx_path.stem[:-3] + "dist"
    return idx_path.parent / (dist_stem + idx_path.suffix)


def nn_suffix(path: Path | None) -> str:
    if path is None:
        return ""
    # Only the five fields before the extension belong to the graph.
    return "".join(path.suffixes[-6:-1])


def replace_n_neighbors_in_path(path: Path, n_neighbors: int) -> Path:
    parts = path.name.rsplit(".", 6)
    parts[1] = str(n_neighbors)
    return path.parent / ".".join(parts)


def nbr_info_from_path(path: Path) -> NbrInfo | None:
    items = path.stem.rsplit(".", 5)
    if path.suffix[1:] not in _FORMATS or len(items) != 6 or not items[1].isdecimal():
        return None
    name = items[0]
    n_nbrs = int(items[1])
    metric = items[2]
    method = items[4]
    if items[3] == "exact":
        exact = True
    elif items[3] == "approximate":
        exact = False
    elif (items[3], method) == _LEGACY_CACHE:
        exact = False
        method = LEGACY_PYNNDESCENT
    else:
        return None
    dist_path = idx_to_dist(path)
    if not dist_path.exists():
        dist_path = None
    if metric == "cosine":
        if method == _ANNOY_COSINE:
            method = "annoy"
        elif method == "annoy":
            # An angular graph can still answer an index-only request.
            dist_path = None
    return NbrInfo(
        name=name,
        n_nbrs=n_nbrs,
        metric=metric,
        exact=exact,
        method=method,
        has_distances=dist_path is not None,
        idx_path=path,
        dist_path=dist_path,
    )


def embedding_marker_path(base_dir: Path, name: str, metric: str) -> Path:
    """One active exact graph per embedding and metric, shared across widths."""
    return base_dir / f"{name}.{metric}.exact.coords"


def write_embedding_marker(marker: Path, coords: np.ndarray, idx_path: Path) -> None:
    """Associate a completed graph with its coordinates."""
    marker.write_text(f"{array_digest(coords)}\n{idx_path.name}")


def find_candidate_neighbors_info(
    base_dir: Path,
    name: str,
    *,
    n_neighbors: int | None = None,
    metric: str,
    method: str | None = None,
    exact: bool | None = None,
    require_distance: bool = True,
    embedding_coords: np.ndarray | None = None,
    prefer_npy: bool = False,
) -> NbrInfo | None:
    base_dir = Path(base_dir)
    if not base_dir.exists():
        return None
    # A smaller graph or another backend can belong to a previous fit. Only
    # the recorded file is current, even when a reader asks for fewer columns.
    marker = embedding_marker_path(base_dir, name, metric)
    active_idx = None
    if marker.is_file():
        digest, _, active_idx = marker.read_text().partition("\n")
        if embedding_coords is not None and digest != array_digest(embedding_coords):
            return None
    elif embedding_coords is not None:
        # Older exports have no evidence that their graph matches these rows.
        return None
    nn_infos: list[NbrInfo] = []
    for file in base_dir.glob(f"{escape(name)}.*.idx.*"):
        info = nbr_info_from_path(file)
        if info is not None and info.name == name and info.metric == metric:
            if info.method == LEGACY_PYNNDESCENT and method is None:
                continue
            if info.exact and active_idx is not None and file.name != active_idx:
                continue
            nn_infos.append(info)
    if exact is not None:
        nn_infos = [info for info in nn_infos if info.exact is exact]
    if method is not None:
        nn_infos = [info for info in nn_infos if info.method == method]
    if require_distance:
        nn_infos = [info for info in nn_infos if info.has_distances]
    if n_neighbors is not None:
        nn_infos = [info for info in nn_infos if info.n_nbrs >= n_neighbors]
    if not nn_infos:
        return None

    def preference(info: NbrInfo):
        # Plugins need NumPy even when a pickle is wider. For host reads
        # the format only breaks ties between otherwise equivalent graphs.
        suffix = info.idx_path.suffix if info.idx_path else ""
        return (
            prefer_npy and suffix != ".npy",
            not info.exact,
            # Use the same IDs as distance consumers when a corrected pair exists.
            metric == "cosine" and info.method == "annoy" and not info.has_distances,
            -info.n_nbrs if n_neighbors is None else info.n_nbrs,
            _FORMATS.index(suffix[1:]),
        )

    return min(nn_infos, key=preference)


def put_self_first(
    idx: np.ndarray, dist: np.ndarray | None, metric: str, *, exclude_self: bool = False
) -> None:
    """Move each query row to column zero, preserving the order of tied peers."""
    if not idx.shape[1]:
        return
    if not exclude_self and metric not in _SELF_FIRST_METRICS:
        return
    for row in np.flatnonzero(idx[:, 0] != np.arange(len(idx))):
        matches = np.flatnonzero(idx[row] == row)
        # A tie at the cutoff can leave self out of the result entirely.
        pos = matches[0] if matches.size else idx.shape[1] - 1
        idx[row, 1 : pos + 1] = idx[row, :pos]
        idx[row, 0] = row
        if dist is not None:
            dist[row, 1 : pos + 1] = dist[row, :pos]
    if dist is not None:
        # Even when self was already first, roundoff can make it the first
        # positive distance used for local scaling. Leave all peers untouched.
        dist[:, 0] = 0.0


def read_neighbors(
    base_dir: Path,
    name: str,
    *,
    n_neighbors: int,
    metric: str,
    method: str | None = None,
    exact: bool | None = None,
    require_distance: bool = True,
    embedding_coords: np.ndarray | None = None,
) -> NearestNeighbors | None:
    info = find_candidate_neighbors_info(
        base_dir,
        name,
        n_neighbors=n_neighbors,
        metric=metric,
        method=method,
        exact=exact,
        require_distance=require_distance,
        embedding_coords=embedding_coords,
    )
    if info is None:
        return None
    idx = _load_array(info.idx_path, indices=True)[:, :n_neighbors]
    dist = None
    if require_distance:
        dist = _load_array(info.dist_path)[:, :n_neighbors]
    # Old filenames can advertise a width larger than the stored arrays.
    if idx.shape[1] != n_neighbors or (dist is not None and dist.shape != idx.shape):
        return None
    put_self_first(idx, dist, metric)
    return NearestNeighbors(idx=idx, dist=dist, info=info)


def write_neighbors(
    base_dir: Path,
    neighbor_data: NearestNeighbors,
    *,
    file_types: Sequence[str] = ("npy",),
    verbose: bool = False,
    embedding_coords: np.ndarray | None = None,
) -> tuple[list[Path], list[Path]]:
    """Cache the columns supplied, leaving any wider source graph intact.

    For metrics such as Euclidean distance, readers restore self in column
    zero. Save the full graph and call peers() after loading it.
    """
    if neighbor_data.info is None:
        raise ValueError("Cannot write neighbors without metadata")
    idx = neighbor_data.idx
    if idx.ndim != 2 or not idx.shape[1]:
        raise ValueError("Expected a 2D neighbor graph with at least one column")
    if neighbor_data.dist is not None and neighbor_data.dist.shape != idx.shape:
        raise ValueError("Neighbor indices and distances must have the same shape")
    info = replace(neighbor_data.info, n_nbrs=idx.shape[1])
    if info.metric in _SELF_FIRST_METRICS and not np.array_equal(
        idx[:, 0], np.arange(len(idx))
    ):
        raise ValueError(
            f"Cached {info.metric} graphs require self in the first column. "
            "Save with include_self=True and call peers() after reading."
        )
    if isinstance(file_types, str):
        file_types = [file_types]
    for fmt in file_types:
        if fmt not in _FORMATS:
            raise ValueError(f"Unsupported neighbor file type: {fmt}")

    base_dir.mkdir(parents=True, exist_ok=True)
    if embedding_coords is not None:
        marker = embedding_marker_path(base_dir, info.name, info.metric)
        # Invalidate before overwriting either half of a previously valid pair.
        marker.write_text("")

    def write(array: np.ndarray, suffix: str) -> list[Path]:
        paths = []
        for fmt in file_types:
            if fmt == "npz":
                path = base_dir / f"{info.name}{suffix}.npz"
                np.savez_compressed(path, array)
                paths.append(path)
            else:
                paths.extend(
                    write_data(
                        array,
                        info.name,
                        suffix,
                        drnb_home=base_dir,
                        file_type=fmt,
                        verbose=verbose,
                    )
                )
        return paths

    idx_paths = write(neighbor_data.idx, info.idx_suffix)
    dist_paths = (
        write(neighbor_data.dist, info.dist_suffix)
        if neighbor_data.dist is not None
        else []
    )
    if embedding_coords is not None and idx_paths and dist_paths:
        active = min(idx_paths, key=lambda path: _FORMATS.index(path.suffix[1:]))
        write_embedding_marker(marker, embedding_coords, active)
    return idx_paths, dist_paths


def _load_array(path: Path | None, *, indices: bool = False) -> np.ndarray:
    if path is None:
        raise FileNotFoundError("Neighbor file missing")
    path = Path(path)
    if path.suffix == ".npy":
        return np.load(path, allow_pickle=False)
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as data:
            return data[data.files[0]]
    if path.suffix == ".csv":
        # Older writers used scientific notation even for integer row IDs.
        data = np.loadtxt(path, delimiter=",", ndmin=2)
        if indices:
            if not np.isfinite(data).all() or not np.array_equal(data, np.floor(data)):
                raise ValueError(f"Expected integer neighbor indices in {path}")
            data = data.astype(np.int64)
            validate_neighbor_indices(data)
        return data
    if path.suffix == ".pkl":
        with path.open("rb") as fh:
            return pickle.load(fh)
    raise ValueError(f"Unsupported neighbor file type: {path.suffix}")
