from __future__ import annotations

import hashlib
import pickle
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

__all__ = [
    "NbrInfo",
    "NearestNeighbors",
    "idx_to_dist",
    "neighbor_index_extent",
    "nn_suffix",
    "replace_n_neighbors_in_path",
    "validate_neighbor_indices",
]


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
        return nn_suffix(self.idx_path) if self.idx_path else self._suffix("idx")

    @property
    def dist_suffix(self) -> str:
        return nn_suffix(self.dist_path) if self.dist_path else self._suffix("dist")

    def _suffix(self, nn_component: str) -> str:
        return "." + ".".join(
            [
                str(self.n_nbrs),
                self.metric,
                self.neighbor_type,
                self.method,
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
    return "".join(path.suffixes[:-1])


def replace_n_neighbors_in_path(path: Path, n_neighbors: int) -> Path:
    parts = path.name.split(".")
    parts[1] = str(n_neighbors)
    return path.parent / ".".join(parts)


def nbr_info_from_path(path: Path) -> NbrInfo | None:
    items = path.stem.split(".")
    if len(items) != 6:
        return None
    name = items[0]
    n_nbrs = int(items[1])
    metric = items[2]
    if items[3] == "exact":
        exact = True
    elif items[3] == "approximate":
        exact = False
    else:
        return None
    method = items[4]
    dist_path = idx_to_dist(path)
    return NbrInfo(
        name=name,
        n_nbrs=n_nbrs,
        metric=metric,
        exact=exact,
        method=method,
        has_distances=dist_path.exists(),
        idx_path=path,
        dist_path=dist_path if dist_path.exists() else None,
    )


def embedding_marker_path(base_dir: Path, name: str, metric: str) -> Path:
    """One active exact graph per embedding and metric, shared across widths."""
    return base_dir / f"{name}.{metric}.exact.coords"


def _coords_digest(coords: np.ndarray) -> str:
    """Identify ordered coordinates independently of array strides."""
    digest = hashlib.sha256(f"{coords.shape}:{coords.dtype.str}".encode())
    digest.update(memoryview(np.ascontiguousarray(coords)).cast("B"))
    return digest.hexdigest()


def write_embedding_marker(marker: Path, coords: np.ndarray, idx_path: Path) -> None:
    """Associate a completed graph with its coordinates."""
    marker.write_text(f"{_coords_digest(coords)}\n{idx_path.name}")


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
        if embedding_coords is not None and digest != _coords_digest(embedding_coords):
            return None
    elif embedding_coords is not None:
        # Older exports have no evidence that their graph matches these rows.
        return None
    pattern = f"{name}.*.idx.*"
    files = list(base_dir.glob(pattern))
    nn_infos: list[NbrInfo] = []
    for file in files:
        info = nbr_info_from_path(file)
        if info is not None and info.metric == metric:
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
            -info.n_nbrs if n_neighbors is None else info.n_nbrs,
            {".npy": 0, ".pkl": 1}.get(suffix, 2),
        )

    return min(nn_infos, key=preference)


def put_self_first(
    idx: np.ndarray, dist: np.ndarray | None, metric: str, *, exclude_self: bool = False
) -> None:
    """Move each query row to column zero, preserving the order of tied peers."""
    if not idx.shape[1]:
        return
    # For similarities such as dot product, self need not be the best match.
    if not exclude_self and metric not in (
        "euclidean",
        "l2",
        "sqeuclidean",
        "manhattan",
        "l1",
        "taxicab",
        "cosine",
    ):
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
    idx = _load_array(info.idx_path)[:, :n_neighbors]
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
) -> tuple[list[Path], list[Path]]:
    if neighbor_data.info is None:
        raise ValueError("Cannot write neighbors without metadata")
    idx_paths = _write_array(
        base_dir,
        neighbor_data.info.name,
        neighbor_data.info.idx_suffix,
        neighbor_data.idx,
        file_types,
    )
    dist_paths: list[Path] = []
    if neighbor_data.dist is not None:
        dist_paths = _write_array(
            base_dir,
            neighbor_data.info.name,
            neighbor_data.info.dist_suffix,
            neighbor_data.dist,
            file_types,
        )
    return idx_paths, dist_paths


def _load_array(path: Path | None) -> np.ndarray:
    if path is None:
        raise FileNotFoundError("Neighbor file missing")
    path = Path(path)
    if path.suffix == ".npy":
        return np.load(path, allow_pickle=False)
    if path.suffix == ".npz":
        data = np.load(path, allow_pickle=False)
        return data[data.files[0]]
    if path.suffix == ".pkl":
        with path.open("rb") as fh:
            return pickle.load(fh)
    raise ValueError(f"Unsupported neighbor file type: {path.suffix}")


def _write_array(
    base_dir: Path,
    name: str,
    suffix: str,
    array: np.ndarray,
    file_types: Sequence[str],
) -> list[Path]:
    paths: list[Path] = []
    base_dir.mkdir(parents=True, exist_ok=True)
    for file_type in file_types:
        path = base_dir / f"{name}{suffix}.{file_type}"
        if file_type == "npy":
            np.save(path, array)
        elif file_type == "npz":
            np.savez_compressed(path, array)
        elif file_type == "pkl":
            with path.open("wb") as fh:
                pickle.dump(array, fh)
        else:
            raise ValueError(f"Unsupported neighbor file type: {file_type}")
        paths.append(path)
    return paths
