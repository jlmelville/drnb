"""Feature files shared by the embedding and neighbor plugin hosts."""

from pathlib import Path

import numpy as np

from drnb.io import find_data_file
from drnb.io.dataset import DATA_SUFFIX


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
    try:
        saved = np.lib.format.open_memmap(path, mode="r")
    except (OSError, ValueError, EOFError):
        # A stale or unreadable file needn't prevent a fit on in-memory features.
        return None
    if saved.shape != data.shape or saved.dtype != data.dtype:
        return None
    # Limit the temporary boolean comparison to about 1 MiB, even for large inputs.
    rows = max(1, (1 << 20) // max(1, data.shape[1]))
    for start in range(0, len(data), rows):
        block = slice(start, start + rows)
        if not np.array_equal(saved[block], data[block]):
            return None
    return path.absolute()


def write_features(tmpdir: Path, data: np.ndarray) -> Path:
    """Stage the selected values in the format all runners can read."""
    path = tmpdir / "x.npy"
    np.save(path, data, allow_pickle=False)
    return path
