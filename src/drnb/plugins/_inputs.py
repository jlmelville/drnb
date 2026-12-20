"""Feature files shared by the embedding and neighbor plugin hosts."""

from pathlib import Path

import numpy as np

from drnb.io import find_data_file
from drnb.io.dataset import DATA_SUFFIX, matches_npy


def matching_npy(
    data: np.ndarray,
    name: str | None,
    drnb_home: Path | None,
    sub_dir: str,
    suffix: str = DATA_SUFFIX,
) -> Path | None:
    """Reuse a feature file only if it represents the caller's ordered matrix."""
    if not name or drnb_home is None:
        return None
    path = find_data_file(name, suffix, drnb_home, sub_dir)
    if path is None or path.suffix != ".npy":
        return None
    return path.absolute() if matches_npy(path, data) else None


def write_features(tmpdir: Path, data: np.ndarray) -> Path:
    """Stage the selected values in the format all runners can read."""
    path = tmpdir / "x.npy"
    np.save(path, data, allow_pickle=False)
    return path
