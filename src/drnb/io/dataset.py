from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from drnb.io import (
    DATA_EXTENSIONS,
    FileExporter,
    ensure_suffix,
    find_data_file,
    get_drnb_home,
    get_path,
    log,
    read_data,
    read_json,
    read_pickle,
)
from drnb.types import ActionConfig, DataSet
from drnb.util import (
    array_digest,
    get_method_and_args,
)

DATA_SUFFIX = "data"
TARGET_SUFFIX = "target"


def require_labeled_datasets(*names: str) -> None:
    """Check for prepared features and labels before fitting a comparison."""
    missing = [
        f"{name}-{suffix}"
        for name in dict.fromkeys(names)
        for suffix in (DATA_SUFFIX, TARGET_SUFFIX)
        if find_data_file(name, suffix, drnb_home=None, sub_dir="data") is None
    ]
    if missing:
        raise FileNotFoundError(
            f"Missing files in DRNB_HOME/data: {', '.join(missing)}. "
            "Prepare these datasets or shorten the dataset list."
        )


def require_new_datasets(*names: str) -> None:
    """Refuse existing features or labels before starting a fresh preparation."""
    for name in names:
        for suffix in (DATA_SUFFIX, TARGET_SUFFIX):
            existing = find_data_file(name, suffix, drnb_home=None, sub_dir="data")
            if existing is not None:
                raise FileExistsError(
                    f"{existing} already exists. Use a fresh DRNB_HOME to rebuild."
                )


def dataset_cache_dir(data_sub_dir: str, cache_dir: str) -> str:
    """Keep caches beside data/ for the default layout and inside custom folders.

    An explicit nonstandard cache path is already relative to DRNB_HOME.
    """
    if cache_dir not in ("nn", "triplets") or Path(data_sub_dir) == Path("data"):
        return cache_dir
    return str(Path(data_sub_dir) / cache_dir)


def read_target(
    dataset: str,
    drnb_home: Path | str | None = None,
    sub_dir: str = "data",
    verbose: bool = False,
    target_suffix: str = TARGET_SUFFIX,
    data: np.ndarray | pd.DataFrame | None = None,
    data_suffix: str = DATA_SUFFIX,
) -> pd.DataFrame | np.ndarray:
    """Read the target data for the given dataset with the specified `target_suffix`.
    If not found, the target is assumed to be the range of the number of items in the
    data. If the data is not provided, it is read from the data repository using the
    same default suffix as read_dataset. Use data_suffix="" for a bare filename.
    """
    try:
        target = read_data(
            dataset,
            suffix=target_suffix,
            drnb_home=drnb_home,
            sub_dir=sub_dir,
            verbose=verbose,
        )
        return target
    except FileNotFoundError:
        if data is None:
            data = read_data(
                dataset,
                suffix=data_suffix,
                drnb_home=drnb_home,
                sub_dir=sub_dir,
                verbose=False,
            )
        return pd.DataFrame({"target": range(data.shape[0])})


def read_dataset(
    dataset: str,
    drnb_home: Path | str | None = None,
    sub_dir: str = "data",
    data_suffix: str = DATA_SUFFIX,
    target_suffix: str = TARGET_SUFFIX,
    verbose: bool = False,
) -> DataSet:
    """Read the data and target for the given dataset. The data is read from the data
    repository using the specified `data_suffix`, and the target is read using the
    specified `target_suffix`. If the target is not found, it is assumed to be the
    range of the number of items in the data."""
    data = read_data(
        dataset, suffix=data_suffix, drnb_home=drnb_home, sub_dir=sub_dir, verbose=False
    )
    target = read_target(
        dataset,
        drnb_home=drnb_home,
        sub_dir=sub_dir,
        verbose=verbose,
        data=data,
        target_suffix=target_suffix,
    )
    return data, target


def read_palette(
    dataset: str,
    drnb_home: Path | str | None = None,
    sub_dir: str = "data",
    suffix: str = "target-palette",
    verbose: bool = False,
) -> dict:
    """Read the palette for the given dataset.

    Attempt JSON first for forward compatibility; fall back to pickle if the JSON file
    is not present so legacy palettes continue to load.
    """
    try:
        return read_json(
            dataset,
            suffix=suffix,
            drnb_home=drnb_home,
            sub_dir=sub_dir,
            verbose=verbose,
        )
    except FileNotFoundError:
        return read_pickle(
            dataset,
            suffix=suffix,
            drnb_home=drnb_home,
            sub_dir=sub_dir,
            verbose=verbose,
        )


@dataclass
class DatasetReader:
    """Class to read datasets from the data repository."""

    drnb_home: Path = field(default_factory=get_drnb_home)
    sub_dir: str = "data"
    data_suffix: str = DATA_SUFFIX
    target_suffix: str = TARGET_SUFFIX

    @classmethod
    def new(cls, **kwargs):
        """Create a new object from the given keyword arguments."""
        return cls(**kwargs)

    def read_data(self, name: str) -> tuple[np.ndarray, pd.DataFrame | np.ndarray]:
        """Read the data and target for the given dataset name."""
        data, target = read_dataset(
            name,
            drnb_home=self.drnb_home,
            sub_dir=self.sub_dir,
            data_suffix=self.data_suffix,
            target_suffix=self.target_suffix,
        )
        return np.asarray(data), target


def create_dataset_exporter(export_config: ActionConfig) -> FileExporter:
    """Create a dataset exporter from the given configuration. The configuration is
    either a string representing the export method (e.g. "csv") or a tuple with the
    first element being the export method and the second element being keyword
    arguments to control the export (e.g. suffix)."""
    export, export_kwargs = get_method_and_args(
        export_config, {"suffix": None, "create_sub_dir": True, "verbose": False}
    )
    if export in ("csv", "pkl", "npy", "parquet", "feather"):
        exporter_cls = FileExporter
    else:
        raise ValueError(f"Unknown exporter type {export}")

    exporter = exporter_cls.new(file_type=export, **export_kwargs)
    return exporter


def create_dataset_exporters(
    export_configs: list[ActionConfig] | ActionConfig | None,
) -> list[FileExporter]:
    """Create a list of dataset exporters from the given configuration. The
    configuration is either a list of export configurations, a single export
    configuration, or None. If None, an empty list is returned."""
    if export_configs is None:
        return []
    if isinstance(export_configs, str) or (
        isinstance(export_configs, tuple)
        and len(export_configs) == 2
        and isinstance(export_configs[1], dict)
    ):
        return [create_dataset_exporter(export_configs)]
    return [create_dataset_exporter(export_config) for export_config in export_configs]


def read_data_pipeline(
    name: str, drnb_home: Path | str | None = None, sub_dir: str | None = "data"
) -> dict:
    """Read the data pipeline for the given dataset name. The pipeline is a JSON file
    with the suffix "pipeline", and is located in the specified data repository."""
    return read_json(name=name, suffix="pipeline", drnb_home=drnb_home, sub_dir=sub_dir)


def prepared_input_digest(
    name: str,
    drnb_home: Path | str | None,
    sub_dir: str = "data",
    *,
    expected: str | None = None,
) -> str | None:
    """Read or check the prepared row identity without loading the features."""
    try:
        digest = read_data_pipeline(name, drnb_home, sub_dir).get("input_digest")
    except FileNotFoundError:
        digest = None
    if expected is not None and digest != expected:
        raise ValueError(
            f"Cannot match the current input for {name!r} to the saved embedding. "
            "Restore the original dataset or start a new experiment. "
            "Any remaining saved results are unchanged."
        )
    return digest


def matches_npy(path: Path, data: np.ndarray) -> bool:
    """Compare an ordered feature matrix without loading another copy into memory."""
    try:
        saved = np.lib.format.open_memmap(path, mode="r")
    except (OSError, ValueError, EOFError):
        # A stale or unreadable file needn't prevent a fit on in-memory features.
        return False
    if saved.shape != data.shape or saved.dtype != data.dtype:
        return False
    # Limit the temporary boolean comparison to about 1 MiB, even for large inputs.
    rows = max(1, (1 << 20) // max(1, data.shape[1]))
    for start in range(0, len(data), rows):
        block = slice(start, start + rows)
        if not np.array_equal(saved[block], data[block]):
            return False
    return True


def is_default_feature_file(data_suffix: str, sub_dir: str) -> bool:
    """Only the default feature file owns a dataset's digest and named caches."""
    return ensure_suffix(data_suffix, sub_dir) == ensure_suffix(DATA_SUFFIX)


def matches_dataset(
    data: np.ndarray,
    name: str,
    drnb_home: Path | str | None,
    sub_dir: str,
    *,
    data_suffix: str = DATA_SUFFIX,
) -> bool | None:
    """Compare ordered features, returning None when no source is available."""
    if is_default_feature_file(data_suffix, sub_dir):
        digest = prepared_input_digest(name, drnb_home, sub_dir)
        if digest is not None:
            return digest == array_digest(np.asarray(data))
    path = find_data_file(name, data_suffix, drnb_home, sub_dir)
    if path is None:
        return None
    # An older NumPy dataset can be verified directly without a pipeline record.
    return path.suffix == ".npy" and matches_npy(path, data)


def filter_bad_data(df: pd.DataFrame) -> pd.DataFrame:
    """Filter out datasets with bad data, i.e., datasets with missing values for the
    number of items."""
    bad = df["n_items"].isna()
    if bad.any():
        log.warning("Bad datasets found: %s", df.index[bad].tolist())
        return df.loc[~bad]
    return df


def get_dataset_info(
    names: str | list[str] | tuple[str, ...],
    drnb_home: Path | str | None = None,
    sub_dir: str | None = "data",
) -> pd.DataFrame:
    """Get the dataset information for the given dataset names in the data repository
    specified by drnb_home and the optional sub_dir (default is "data"). The data
    is returned as a DataFrame indexed by dataset name. A single missing
    dataset gets an empty row. Collections omit datasets without metadata.

    - n_items: the number of items in the dataset
    - n_dim: the number of dimensions in the dataset
    - n_target_cols: selected target columns excluding exported index levels, if known
    - n_na_rows: the number of rows with missing values
    - scale: the scaling method used
    - dim_red: the dimensionality reduction method used
    - n_duplicates: the number of duplicate rows
    - tags: the tags associated with the dataset
    - created_on: the creation date of the dataset
    - updated_on: the last update date of the dataset
    - url: the URL of the dataset
    """
    single = isinstance(names, str)
    requested = [names] if single else names
    rows = [_dataset_info_row(name, drnb_home, sub_dir) for name in requested]
    df = pd.DataFrame(rows, columns=_DATASET_COLUMNS).set_index("name")
    return df if single else filter_bad_data(df)


# Keep the same columns when the selected data directory is empty.
_DATASET_COLUMNS = (
    "name",
    "n_items",
    "n_dim",
    "n_target_cols",
    "n_na_rows",
    "scale",
    "dim_red",
    "n_duplicates",
    "tags",
    "created_on",
    "updated_on",
    "url",
)


def _dataset_info_row(
    name: str, drnb_home: Path | str | None, sub_dir: str | None
) -> dict:
    try:
        pipeline = read_data_pipeline(name=name, drnb_home=drnb_home, sub_dir=sub_dir)
    except FileNotFoundError:
        return {"name": name}

    config = pipeline["pipeline"]
    shape = pipeline.get("data_shape", (0, 0))
    n_target_cols = pipeline.get("n_target_cols")
    target_shape = pipeline.get("target_shape")
    if n_target_cols is None and target_shape:
        # Older tables can include one or more index columns. Their width
        # alone cannot tell us how many targets were supplied.
        selected = pipeline.get("target_cols")
        if isinstance(selected, list):
            n_target_cols = len(selected)
        elif len(target_shape) == 1:
            n_target_cols = 1

    # Current pipelines store an action name or a [name, options] pair.
    scale = config.get("scale_action")
    if isinstance(scale, list):
        scale = scale[0]
    elif "scale_action" not in config:
        scale = (config.get("scale") or {}).get("scale_type", "unknown")

    return {
        "name": name,
        "n_items": shape[0],
        "n_dim": shape[1],
        "n_target_cols": n_target_cols,
        "n_na_rows": pipeline.get("n_na_rows", 0),
        "scale": scale,
        "dim_red": pipeline.get("reduce_result", config.get("reduce")),
        "n_duplicates": pipeline.get("n_duplicates", 0),
        "tags": " ".join(pipeline.get("tags", [])),
        "created_on": pipeline.get("created_on", "unknown"),
        "updated_on": pipeline.get("updated_on", "unknown"),
        "url": pipeline.get("url", ""),
    }


def list_available_datasets(
    drnb_home: Path | str | None = None,
    sub_dir: str | None = "data",
    with_target: bool = False,
) -> list[str]:
    """List datasets in supported formats without opening the files.

    Search data/ by default or the repository root with sub_dir=None.
    Set with_target to require a matching target file.
    """
    try:
        folder = get_path(drnb_home, sub_dir)
    except FileNotFoundError:
        return []

    names: dict[str, set[str]] = {DATA_SUFFIX: set()}
    if with_target:
        names[TARGET_SUFFIX] = set()
    for path in folder.iterdir():
        # Keep dots in both the dataset name and extensions such as pkl.gz.
        name, _, tail = path.name.rpartition("-")
        kind, _, extension = tail.partition(".")
        if name and kind in names and extension in DATA_EXTENSIONS and path.is_file():
            names[kind].add(name)
    datasets = names[DATA_SUFFIX]
    if with_target:
        datasets &= names[TARGET_SUFFIX]
    return sorted(datasets)


def get_available_dataset_info(
    drnb_home: Path | str | None = None, sub_dir: str | None = "data"
) -> pd.DataFrame:
    """Get the dataset information for the available datasets in the data repository,
    specified by drnb_home and the optional sub_dir. The data is returned as a DataFrame
    with the following columns:

    - name: the dataset name
    - n_items: the number of items in the dataset
    - n_dim: the number of dimensions in the dataset
    - n_target_cols: selected target columns excluding exported index levels, if known
    - n_na_rows: the number of rows with missing values
    - scale: the scaling method used
    - dim_red: the dimensionality reduction method used
    - n_duplicates: the number of duplicate rows
    - tags: the tags associated with the dataset
    - created_on: the creation date of the dataset
    - updated_on: the last update date of the dataset
    - url: the URL of the dataset
    """
    names = list_available_datasets(
        drnb_home=drnb_home, sub_dir=sub_dir, with_target=False
    )
    return get_dataset_info(names, drnb_home=drnb_home, sub_dir=sub_dir)
