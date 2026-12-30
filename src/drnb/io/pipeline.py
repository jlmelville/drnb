import re
from collections.abc import Generator, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from glob import escape
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

import numpy as np
import pandas as pd
import sklearn.decomposition

from drnb.io import (
    FileExporter,
    check_npy,
    dataset_csv_format,
    find_data_file,
    get_path,
    read_data,
    stringify_paths,
    write_json,
)
from drnb.io.dataset import (
    DATA_SUFFIX,
    TARGET_SUFFIX,
    create_dataset_exporters,
    dataset_cache_dir,
)
from drnb.log import log, log_verbosity
from drnb.neighbors.compute import NeighborsRequest, create_neighbors_request
from drnb.preprocess import filter_columns, numpyfy, scale_data
from drnb.triplets import TripletsRequest, create_triplets_request
from drnb.types import ActionConfig
from drnb.util import array_digest, dts_to_str


def _dataset_files(folder: Path, name: str, suffix: str) -> Iterator[Path]:
    """Find dependencies and reject an alias before replacing any files."""
    for path in folder.glob(escape(name) + "*", case_sensitive=False):
        tail = path.name[len(name) :]
        # Match the whole suffix so v cannot claim v.2's caches.
        if not re.fullmatch(suffix, tail):
            continue
        if path.name.startswith(name):
            yield path
        else:
            requested = path.with_name(name + tail)
            if requested.exists() and requested.samefile(path):
                raise FileExistsError(
                    f"Dataset {name!r} would overwrite {path.name!r}. "
                    "Use the stored spelling or choose a different name."
                )


def _prepare_target(
    target: np.ndarray | pd.DataFrame | pd.Series | None,
    dropna_index: np.ndarray,
    target_cols: list[str] | None,
) -> tuple[pd.DataFrame | None, int | None]:
    """Return the export table and the target count before adding index columns."""
    if target is None:
        return None, None
    if len(target) != len(dropna_index):
        raise ValueError(
            f"Expected one target per feature row, got {len(dropna_index)} "
            f"feature rows and {len(target)} target rows"
        )
    if isinstance(target, np.ndarray):
        target = pd.DataFrame(target)
    elif isinstance(target, pd.Series):
        target = target.to_frame()
    log.info("Processing target with initial shape %s", target.shape)
    if target_cols is not None:
        missing = [col for col in target_cols if col not in target.columns]
        if missing:
            raise ValueError(f"Missing target columns: {missing}")
        target = target[target_cols]
    n_target_cols = target.shape[1]
    # Feather needs string column names and the original index as columns.
    return target.iloc[dropna_index].rename(columns=str).reset_index(), n_target_cols


@dataclass
class DatasetPipeline:
    """Prepare features and labels for reuse by dataset name. See create_data_pipeline."""

    convert_args: dict | None = field(
        default_factory=lambda: {"dtype": "float32", "layout": "c"}
    )
    scale_action: ActionConfig | None = None
    check_for_duplicates: bool = False
    reduce: int | None = None
    reduce_result: str | None = None
    drnb_home: Path | str | None = None
    data_sub_dir: str = "data"
    data_exporters: list[FileExporter] | None = field(default_factory=list)
    target_exporters: list[FileExporter] | None = field(default_factory=list)
    neighbors_request: NeighborsRequest | None = None
    triplets_request: TripletsRequest | None = None
    verbose: bool = False

    def run(
        self,
        name,
        data,
        data_cols=None,
        target=None,
        target_cols: list[str] | None = None,
        target_palette=None,
        url=None,
        tags=None,
        verbose: bool | None = None,
    ):
        """Write one named dataset and return a record of the files created.

        Select features with ``data_cols`` (column names for a DataFrame,
        positions for an array). Supply one target row per original feature
        row. If you take ``target_cols`` from the same DataFrame, exclude them
        explicitly from ``data_cols``. A missing feature drops the row and its
        target by position, even with repeated indices.

        The returned DatasetPipelineResult records the prepared shape,
        dropped row count and output paths. The target shape includes the
        original index columns. Use ``n_target_cols`` for the label count.
        Pass ``verbose`` to override logging for this run only.

        Use the exact stored spelling when updating an existing dataset.
        When changing formats, include any existing format that read_data would
        prefer to the new files, or choose a new dataset name.
        When replacing rows, refresh all saved graphs, triplets and labels.
        Unchanged features can still acquire additional caches independently.
        """
        if verbose is None:
            verbose = self.verbose
        with log_verbosity(verbose):
            return self._run(
                name,
                data,
                data_cols=data_cols,
                target=target,
                target_cols=target_cols,
                target_palette=target_palette,
                url=url,
                tags=tags,
            )

    def _run(
        self,
        name: str,
        data: np.ndarray | pd.DataFrame,
        data_cols: list[int] | list[str] | None,
        target: np.ndarray | pd.DataFrame | pd.Series | None,
        target_cols: list[str] | None,
        target_palette,
        url,
        tags,
    ):
        """Run the data pipeline on the given data. Return the pipeline result."""
        if not name or name in (".", "..") or Path(name).name != name:
            raise ValueError(f"Expected a single dataset name, got {name!r}")
        if tags is None:
            tags = []

        started_on = dts_to_str()

        data, target = self.get_target(data, target, target_cols)

        log.info("Initial data shape: %s", data.shape)

        data = self.filter_data_columns(data, data_cols)

        data, dropna_index, n_na_rows = self.dropna(data)
        target, n_target_cols = _prepare_target(target, dropna_index, target_cols)

        # as this is potentially memory intensive, it won't be done by default
        # a value of None means "don't know", not "zero duplicates"
        n_duplicates = self.duplicate_check(data)

        data = self.scale_data(data)

        data = self.convert_data(data)

        (data, reduce_result) = self.reduce_dim(data)

        # Check both before replacing features, labels or their derived graphs.
        self._check_exports(name, DATA_SUFFIX, self.data_exporters, data)
        if target is not None:
            self._check_exports(name, TARGET_SUFFIX, self.target_exporters, target)

        with self._output_writer(name, data, target is not None) as writer:
            data_output_paths = writer.export_data(data, name)
            target_shape, target_output_paths = writer._write_target(
                target, name, target_palette
            )
            neighbors_output_paths = writer.calculate_neighbors(data, name)
            triplets_output_paths = writer.calculate_triplets(data, name)

            def published(paths: list[str]) -> list[str]:
                if writer is self:
                    return paths
                return stringify_paths(self._destination(Path(p)) for p in paths)

            created_on = dts_to_str()

            values = numpyfy(data)
            result = DatasetPipelineResult(
                self,
                data_shape=data.shape,
                input_digest=None if values.dtype.hasobject else array_digest(values),
                csv_format=self._csv_format(
                    name, data, values.dtype, data_output_paths, target_output_paths
                ),
                data_output_paths=published(data_output_paths),
                target_shape=target_shape,
                n_target_cols=n_target_cols,
                target_output_paths=published(target_output_paths),
                started_on=started_on,
                created_on=created_on,
                updated_on=created_on,
                neighbors_output_paths=published(neighbors_output_paths),
                triplets_output_paths=published(triplets_output_paths),
                tags=tags,
                url=url,
                n_na_rows=n_na_rows,
                n_duplicates=n_duplicates,
                reduce_result=reduce_result,
                data_cols=data_cols,
                target_cols=target_cols,
            )
            log.info("Writing pipeline result for %s", name)
            write_json(
                result,
                name=name,
                drnb_home=writer.drnb_home,
                sub_dir=writer.data_sub_dir,
                suffix="pipeline",
            )

        return result

    def _csv_format(
        self,
        name: str,
        data: np.ndarray | pd.DataFrame,
        dtype: np.dtype,
        data_paths: list[str],
        target_paths: list[str],
    ) -> dict[str, dict]:
        """Keep headers and numeric precision explicit for prepared tables."""
        layouts: dict[str, dict] = {}
        for kind, paths in ((DATA_SUFFIX, data_paths), (TARGET_SUFFIX, target_paths)):
            if any(path.endswith(".csv") for path in paths):
                # Prepared targets always include the original index as columns.
                if kind == TARGET_SUFFIX:
                    layouts[kind] = {"header": True}
                else:
                    layouts[kind] = {"header": isinstance(data, pd.DataFrame)}
                    if dtype.kind in "biuf":
                        layouts[kind]["dtype"] = dtype.name
            elif not paths:
                # An unchanged table can acquire new labels or caches separately.
                path = (
                    get_path(self.drnb_home) / self.data_sub_dir / f"{name}-{kind}.csv"
                )
                if previous := dataset_csv_format(path):
                    layouts[kind] = previous
        return layouts

    def _destination(self, staged: Path) -> Path:
        """Map a standard layout in staging back to this pipeline's folders."""
        folder = staged.parent.name
        sub_dir = (
            self.data_sub_dir
            if folder == "data"
            else dataset_cache_dir(self.data_sub_dir, folder)
        )
        return get_path(self.drnb_home) / sub_dir / staged.name

    @contextmanager
    def _output_writer(
        self, name: str, data: np.ndarray | pd.DataFrame, has_target: bool
    ) -> Generator["DatasetPipeline"]:
        """Check actual replacement files before publishing a different set of rows."""
        dependencies = self._replacement_dependencies(name, data, has_target)
        if not dependencies:
            yield self
            return

        # The backend can change at runtime and short datasets skip impossible
        # widths. Requests alone cannot tell us which files will be refreshed.
        with TemporaryDirectory(dir=get_path(self.drnb_home)) as tmp:
            yield replace(self, drnb_home=tmp, data_sub_dir="data")
            outputs = {
                self._destination(p): p for p in Path(tmp).glob("*/*") if p.is_file()
            }
            missing = dependencies.difference(outputs)
            if missing:
                raise FileExistsError(
                    f"Replacing {name} would leave stale data in {min(missing)}. "
                    "Refresh all saved caches or choose a new dataset name."
                )
            for dest, path in outputs.items():
                dest.parent.mkdir(parents=True, exist_ok=True)
                path.replace(dest)

    def _replacement_dependencies(
        self, name: str, data: np.ndarray | pd.DataFrame, has_target: bool
    ) -> set[Path]:
        """Identify files that could silently refer to a different set of rows."""
        home = get_path(self.drnb_home)
        graphs = home / dataset_cache_dir(self.data_sub_dir, "nn")
        samples = home / dataset_cache_dir(self.data_sub_dir, "triplets")
        # Check spelling even in older stores without a pipeline record.
        # A failed metadata write must not leave old input identity on new rows.
        data_files = _dataset_files(
            home / self.data_sub_dir,
            name,
            r"-pipeline\.json|-(data|target)\.[^.]+(\.gz|\.bz2)?",
        )
        dependencies = {p for p in data_files if p.name.endswith("-pipeline.json")}
        # Width, metric, accuracy, method and component follow the dataset name.
        dependencies.update(
            _dataset_files(graphs, name, r"\.\d+(\.[^.]+){3}\.idx\.[^.]+")
        )
        # Several metrics share name.count.seed.idx, so check distances too.
        dependencies.update(
            _dataset_files(samples, name, r"\.\d+\.\d+\.[^.]+\.(csv|pkl|npy)")
        )
        labels = None
        if not has_target or not self.target_exporters:
            labels = find_data_file(name, TARGET_SUFFIX, home, self.data_sub_dir)
        if not dependencies and labels is None and self.data_exporters:
            return set()

        path = find_data_file(name, DATA_SUFFIX, home, self.data_sub_dir)
        if path is not None:
            previous = (
                np.load(path, mmap_mode="r")
                if path.suffix == ".npy"
                else read_data(name, DATA_SUFFIX, home, self.data_sub_dir)
            )
            if np.array_equal(previous, data):
                return set()
            if not self.data_exporters:
                raise FileExistsError(
                    f"Cannot write caches for different rows than {path}"
                )
        if labels is not None:
            raise FileExistsError(
                f"Replacing {name} would leave stale labels in {labels}. "
                "Refresh the labels or choose a new dataset name."
            )
        return dependencies

    def dropna(
        self, data: np.ndarray | pd.DataFrame
    ) -> tuple[np.ndarray | pd.DataFrame, np.ndarray, int]:
        """Remove rows with NAs from the data. Return the filtered data,
        a boolean mask of the rows that were kept, and the number of rows removed."""
        nrows_before = data.shape[0]
        log.info("Removing rows with NAs")
        if isinstance(data, pd.DataFrame):
            # Match targets by row position even when index labels repeat.
            data_nona_index = ~data.isna().any(axis=1).to_numpy()
            data = data.iloc[data_nona_index]
        else:
            data_nona_index = np.asarray(~np.isnan(data).any(axis=1))
            data = data[data_nona_index]

        nrows_after = data.shape[0]
        n_na_rows = nrows_before - nrows_after
        log.info("Data shape after filtering NAs: %s", data.shape)
        return data, data_nona_index, n_na_rows

    def filter_data_columns(
        self, data: np.ndarray | pd.DataFrame, data_cols: list[int] | list[str] | None
    ) -> np.ndarray | pd.DataFrame:
        """Filter the columns of the data to keep only the ones in `data_cols`."""
        data = filter_columns(data, data_cols)
        log.info("Data shape after filtering columns: %s", data.shape)
        return data

    def duplicate_check(self, data: np.ndarray | pd.DataFrame) -> int | None:
        """Check for duplicates in the data. Return the number of duplicates found."""
        if not self.check_for_duplicates:
            return None
        if isinstance(data, pd.DataFrame):
            n_duplicates = int(data.duplicated().sum())
        else:
            n_duplicates = data.shape[0] - np.unique(data, axis=0).shape[0]
        log.info("Checked for duplicates: found %d", n_duplicates)
        return n_duplicates

    def scale_data(self, data: np.ndarray | pd.DataFrame) -> np.ndarray | pd.DataFrame:
        """Scale the data using the given method."""
        if self.scale_action is None:
            return data
        data = scale_data(data, self.scale_action)
        return data

    def convert_data(
        self, data: np.ndarray | pd.DataFrame
    ) -> np.ndarray | pd.DataFrame:
        """Convert the data to a numpy array."""
        if self.convert_args is not None:
            log.info("Converting to numpy with %s", self.convert_args)
            data = numpyfy(data, **self.convert_args)
        return data

    def reduce_dim(
        self, data: np.ndarray | pd.DataFrame
    ) -> tuple[np.ndarray | pd.DataFrame, str | None]:
        """Reduce the dimensionality of the data using PCA."""
        if self.reduce is None:
            return data, None
        log.info("Reducing initial dimensionality to %d", self.reduce)
        pca = sklearn.decomposition.PCA(n_components=self.reduce, random_state=42)
        pca.fit(data)
        varex = float(np.sum(pca.explained_variance_ratio_) * 100.0)
        log.info(
            "PCA: %d components explain %.2f%% of variance",
            self.reduce,
            varex,
        )
        data = pca.transform(data)
        log.info("Data shape after PCA: %s", data.shape)
        reduce_result = f"PCA {self.reduce} ({varex:.2f}%)"
        return data, reduce_result

    def get_target(
        self,
        data: np.ndarray | pd.DataFrame,
        target: np.ndarray | pd.DataFrame | pd.Series | None,
        target_cols: list[str] | None = None,
    ) -> tuple[np.ndarray | pd.DataFrame, np.ndarray | pd.DataFrame | pd.Series | None]:
        """Get the target data, which can be the same as the input data."""
        # if we are given target columns but no target data assume we are using the data
        # as the target
        if target_cols and target is None:
            log.info("Using data as source for target info")
            target = data
        return data, target

    def process_target(
        self,
        target: np.ndarray | pd.DataFrame | pd.Series | None,
        name: str,
        dropna_index: np.ndarray,
        target_cols: list[str] | None = None,
        target_palette: dict | None = None,
    ) -> tuple[tuple[int, int] | None, list[str]]:
        """Process the target data, if any. Return the shape of the target data and the
        paths to the exported target files."""
        prepared, _ = _prepare_target(target, dropna_index, target_cols)
        return self._write_target(prepared, name, target_palette)

    def _write_target(
        self, target: pd.DataFrame | None, name: str, target_palette: dict | None
    ) -> tuple[tuple[int, int] | None, list[str]]:
        if target is None:
            return None, []

        target_output_paths = []
        target_shape = target.shape
        if self.target_exporters is None or not self.target_exporters:
            log.warning("Target supplied but no target exporters defined")
        else:
            target_output_paths = self.export_target(target, name)
        if target_palette:
            target_palette_path = write_json(
                target_palette,
                name,
                suffix="target-palette",
                drnb_home=self.drnb_home,
                sub_dir=self.data_sub_dir,
                create_sub_dir=True,
                verbose=True,
            )
            target_output_paths.append(stringify_paths([target_palette_path])[0])
        return target_shape, target_output_paths

    def _check_exports(
        self,
        name: str,
        suffix: str,
        exporters: list[FileExporter] | None,
        values: np.ndarray | pd.DataFrame,
    ) -> None:
        if not exporters:
            return
        formats: set[str] = set()
        for exporter in exporters:
            fmt = exporter.file_type
            formats.update([fmt] if isinstance(fmt, str) else fmt)
        if "npy" in formats:
            check_npy(values)
        if not isinstance(values, pd.DataFrame):
            formats.difference_update({"feather", "parquet"})
            if not formats:
                raise ValueError(
                    "Feather and Parquet require a DataFrame. Use convert=False "
                    "with a DataFrame or include an array format such as npy."
                )
        conflict = find_data_file(
            name, suffix, self.drnb_home, self.data_sub_dir, before=formats
        )
        if conflict is not None:
            raise FileExistsError(
                f"read_data would prefer {conflict} to the new {suffix} files. "
                "Refresh that format too or choose a new dataset name."
            )

    def export_data(
        self,
        data: np.ndarray | pd.DataFrame,
        name: str,
    ):
        """Export the data using the data exporters. Return the paths to the exported
        files."""
        return self.export(data, name, self.data_exporters, what=DATA_SUFFIX)

    def export_target(
        self,
        data: np.ndarray | pd.DataFrame,
        name: str,
    ):
        """Export the target data using the target exporters. Return the paths to the
        exported files."""
        return self.export(data, name, self.target_exporters, what=TARGET_SUFFIX)

    def export(
        self,
        data: np.ndarray | pd.DataFrame,
        name: str,
        exporters: list[FileExporter] | None,
        what: str,
    ) -> list[str]:
        """Export the data using the exporters. Return the paths to the exported
        files."""
        all_output_paths = []
        log.info("Writing %s for %s", what, name)
        for exporter in exporters or ():
            output_paths = exporter.export(
                name,
                data,
                drnb_home=self.drnb_home,
                sub_dir=self.data_sub_dir,
                suffix=what,
            )
            all_output_paths += stringify_paths(output_paths)
        return all_output_paths

    def calculate_neighbors(
        self, data: pd.DataFrame | np.ndarray, name: str
    ) -> list[str]:
        """Calculate nearest neighbors for the data. Return the paths to the neighbor
        files."""
        if self.neighbors_request is None:
            return []
        log.info("Calculating nearest neighbors")

        neighbors_output_paths = self.neighbors_request.create_neighbors(
            numpyfy(data),
            dataset_name=name,
            nbr_dir=dataset_cache_dir(self.data_sub_dir, "nn"),
            drnb_home=self.drnb_home,
            data_sub_dir=self.data_sub_dir,
        )

        return stringify_paths(neighbors_output_paths)

    def calculate_triplets(
        self, data: pd.DataFrame | np.ndarray, name: str
    ) -> list[str]:
        """Calculate triplets for the data. Return the paths to the triplet files."""
        if self.triplets_request is None:
            return []
        log.info("Calculating triplets")

        triplet_output_paths = self.triplets_request.create_triplets(
            numpyfy(data),
            dataset_name=name,
            triplet_dir=dataset_cache_dir(self.data_sub_dir, "triplets"),
            drnb_home=self.drnb_home,
        )

        return stringify_paths(triplet_output_paths)


@dataclass
class DatasetPipelineResult:
    """Data class to store the results of a data pipeline run."""

    pipeline: DatasetPipeline
    started_on: str = "unknown"
    created_on: str = "unknown"
    updated_on: str = "unknown"
    data_shape: tuple | None = None
    n_na_rows: int = 0
    n_duplicates: int | None = None
    reduce_result: str | None = None
    data_output_paths: list[str] = field(default_factory=list)
    target_shape: tuple | None = None
    target_output_paths: list[str] | None = field(default_factory=list)
    neighbors_output_paths: list[str] | None = field(default_factory=list)
    triplets_output_paths: list[str] | None = field(default_factory=list)
    url: str | None = None
    tags: list = field(default_factory=list)
    data_cols: list[int] | list[str] | None = field(default_factory=list)
    target_cols: list[str] | None = field(default_factory=list)
    input_digest: str | None = None
    csv_format: dict[str, dict] = field(default_factory=dict)
    n_target_cols: int | None = None


def create_data_pipeline(
    data_export: ActionConfig | list[ActionConfig],
    check_for_duplicates: bool = False,
    convert: bool | dict | None = True,
    scale: ActionConfig | None | Literal[False] = None,
    reduce: int | None = None,
    target_export: ActionConfig | list[ActionConfig] | None = None,
    neighbors: dict | None = None,
    triplets: dict | None = None,
    drnb_home: Path | str | None = None,
    verbose: bool = False,
) -> DatasetPipeline:
    """Choose which features, targets and distance calculations to save.

    Calling ``run(name, data, ...)`` on the returned pipeline writes the
    requested files and a preparation record under ``drnb_home`` or
    ``DRNB_HOME``. The home directory must already exist.

    Parameters
    ----------
    data_export : str, tuple or list
        A format such as "npy" for numeric features, a (format, options)
        pair or a list of these.
    target_export : str, tuple or list, optional
        Use "feather" for labels and row IDs. Omit to skip the target table.
    check_for_duplicates : bool
        Count repeated feature rows before scaling. Keep all copies.
    convert : bool or dict, optional
        Convert features to a C-contiguous float32 array by default.
        Pass False to skip conversion or supply dtype and layout options.
    scale : str or tuple, optional
        For example, use ``scale="standard"`` to standardize each feature.
    reduce : int, optional
        Keep this many principal components after any scaling.
    neighbors, triplets : dict, optional
        Omit either to skip that calculation. Request peers in
        ``neighbors["n_neighbors"]``. The pipeline adds the column for
        self. Set ``quiet_plugin_failures=False`` in the neighbor options
        to retain a failed plugin's workspace for inspection.
    drnb_home : path or str, optional
        Destination for this pipeline. Use the same home when fitting.
    verbose : bool
        Log preparation steps.

    Examples
    --------
    Start in an empty DRNB_HOME. Prepare Iris for ``standard_run`` using
    the four measurements as features and the species as a label.
    Of the standard neighborhood sizes, 50 is the largest Iris supports.
    The first column of the 51-column graph contains each row's own ID.

    >>> from sklearn.datasets import load_iris
    >>> from drnb.io.dataset import require_new_datasets
    >>> from drnb.io.pipeline import create_data_pipeline
    >>> from drnb.neighbors.store import read_neighbors
    >>> require_new_datasets("iris")
    >>> iris = load_iris(as_frame=True)
    >>> prep = create_data_pipeline(
    ...     "npy", target_export="feather",
    ...     neighbors={"method": "sklearn", "n_neighbors": 50, "file_types": ["npy"]},
    ... )
    >>> saved = prep.run(
    ...     "iris", iris.frame, data_cols=iris.feature_names, target_cols=["target"]
    ... )
    >>> saved.data_shape, saved.n_target_cols
    ((150, 4), 1)
    >>> read_neighbors("iris", n_neighbors=51, exact=True).idx.shape
    (150, 51)
    """
    if isinstance(convert, bool):
        if convert:
            convert_args = {"dtype": "float32", "layout": "c"}
        else:
            convert_args = None
    else:
        convert_args = convert

    if scale is False:
        scale = None

    with log_verbosity(verbose):
        data_exporters = create_dataset_exporters(data_export)
        target_exporters = create_dataset_exporters(target_export)

        return DatasetPipeline(
            drnb_home=drnb_home,
            check_for_duplicates=check_for_duplicates,
            convert_args=convert_args,
            scale_action=scale,
            reduce=reduce,
            data_exporters=data_exporters,
            target_exporters=target_exporters,
            neighbors_request=create_neighbors_request(
                {"quiet_plugin_failures": True} | neighbors
                if neighbors is not None
                else None
            ),
            triplets_request=create_triplets_request(triplets),
            verbose=verbose,
        )


def create_default_pipeline(
    drnb_home: Path | str | None = None,
    check_for_duplicates: bool = False,
    scale: ActionConfig | None | Literal[False] = None,
    reduce: int | None = None,
    csv: bool = False,
    metric: str | list[str] | None = None,
    verbose: bool = True,
) -> DatasetPipeline:
    """Prepare a pipeline for the standard embedding scores.

    Call ``run(name, data, target=labels)`` to write NumPy features, exact
    neighbor graphs and sampled triplets, plus a Feather target table.
    The pipeline skips graph sizes larger than the available peer count.
    Set ``csv=True`` for additional CSV copies. See ``create_data_pipeline``
    for a worked example with a single graph size.
    """
    if metric is None:
        metric = ["euclidean"]

    data_export = ["npy"]
    target_export = ["feather"]
    triplet_file_types = ["npy"]
    neighbor_file_types = ["npy"]

    if csv:
        data_export.append("csv")
        target_export.append("csv")
        triplet_file_types.append("csv")
        neighbor_file_types.append("csv")

    return create_data_pipeline(
        drnb_home=drnb_home,
        check_for_duplicates=check_for_duplicates,
        scale=scale,
        reduce=reduce,
        data_export=data_export,
        target_export=target_export,
        neighbors={
            "n_neighbors": [15, 50, 150],
            "method": "exact",
            "metric": metric,
            "file_types": neighbor_file_types,
        },
        triplets={
            "n_triplets_per_point": 5,
            "seed": 1337,
            "file_types": triplet_file_types,
        },
        verbose=verbose,
    )
