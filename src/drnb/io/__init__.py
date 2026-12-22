"""Functions for reading and writing data in the data repository."""

import bz2
import gzip
import json
import os
import pickle
from collections.abc import Collection, Iterable
from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from numpy.typing import DTypeLike

from drnb.log import log
from drnb.preprocess import numpyfy

DRNB_HOME_ENV_VAR = "DRNB_HOME"
DEBUG = False


def get_drnb_home_maybe() -> Path | None:
    """Get the root directory for the data repository. If the environment variable
    DRNB_HOME is set, return the path. Otherwise return None."""
    if DRNB_HOME_ENV_VAR in os.environ:
        return Path(os.environ[DRNB_HOME_ENV_VAR])
    return None


def get_drnb_home() -> Path:
    """Get the root directory for the data repository. If the environment variable
    DRNB_HOME is set, return the path. Otherwise, raise an error."""
    if DRNB_HOME_ENV_VAR in os.environ:
        return Path(os.environ[DRNB_HOME_ENV_VAR])
    raise ValueError(f"Environment variable {DRNB_HOME_ENV_VAR} not set")


def data_relative_path(path: Path) -> Path:
    """Return the relative path of a file or directory within the data repository."""
    drnb_home = get_drnb_home_maybe()
    if drnb_home is not None and not DEBUG and path.is_relative_to(drnb_home):
        return path.relative_to(drnb_home)
    return path


def stringify_paths(paths: Iterable[Path]) -> list[str]:
    """Convert a list of Path objects to a list of strings."""
    return [str(data_relative_path(path)) for path in paths]


def get_path(
    drnb_home: Path | str | None = None,
    sub_dir: str | None = None,
    create_sub_dir: bool = False,
    verbose: bool = False,
) -> Path:
    """Get the path to the data repository. If drnb_home is provided, return it. If not,
    get the path from the environment variable DRNB_HOME. If that is not set, raise an
    error if fail_if_not_set is True, otherwise return None. If sub_dir is provided, get
    the path to the subdirectory within the data repository. If the subdirectory does not
    exist, create it if create_sub_dir is True, otherwise raise an error."""
    if drnb_home is None:
        drnb_home = get_drnb_home()
        if drnb_home is None:
            raise ValueError(
                f"No default path provided: set envvar {DRNB_HOME_ENV_VAR}"
            )
        if not drnb_home.is_dir():
            raise ValueError(f"Data root is not a directory: {str(drnb_home)}")
    data_path = Path(drnb_home)
    if sub_dir is not None:
        data_path = data_path / sub_dir
    if not data_path.exists():
        if create_sub_dir:
            if verbose:
                log.info(
                    "Directory %s does not exist, creating...",
                    data_relative_path(data_path),
                )
            data_path.mkdir(parents=False, exist_ok=False)
        else:
            raise FileNotFoundError(f"Missing directory {data_path}")
    return data_path


def ensure_suffix(
    suffix: str | list[str] | None, default_suffix: str | list[str] | None = ""
) -> str:
    """Ensure that the suffix is a string starting with a hyphen or period. If suffix is
    None, return default_suffix. If suffix is an empty string, return it. If suffix is a
    list of strings, return the concatenation of the strings with a hyphen between them.
    If suffix is a string that does not start with a hyphen or period, add a hyphen to
    the beginning of the string."""
    if default_suffix is None:
        default_suffix = ""
    if suffix is None:
        suffix = default_suffix
    if suffix == "":
        return suffix
    if isinstance(suffix, (list, tuple)):
        return "".join(s if s[0] in (".", "-", "_") else f"-{s}" for s in suffix)
    if suffix[0] not in (".", "-", "_"):
        suffix = f"-{suffix}"
    return suffix


def ensure_file_extension(filename: Path | str, ext: str) -> str:
    """Ensure that the filename has the given extension. If the filename does not have
    the extension, add it. If the extension does not start with a period, add it."""
    # could be a Path
    if not isinstance(filename, str):
        filename = str(filename)
    if not ext.startswith("."):
        ext = f".{ext}"
    if not filename.endswith(ext):
        return f"{filename}{ext}"
    return filename


def get_data_file_path(
    name: str,
    ext: str,
    suffix: str | list[str] | None = None,
    drnb_home: Path | str | None = None,
    sub_dir: str | None = None,
    create_sub_dir: bool = True,
    verbose: bool = False,
) -> Path:
    """Get the path to a file in the data repository. The file name is constructed from
    the name, suffix, and extension. The file is located in the subdirectory of the data
    repository specified by sub_dir. If the subdirectory does not exist, it is created
    if create_sub_dir is True, otherwise an error is raised. The path to the file is
    returned."""
    drnb_home = get_path(drnb_home, sub_dir, create_sub_dir, verbose)
    suffix = ensure_suffix(suffix, sub_dir)
    name = f"{name}{suffix}"
    name = ensure_file_extension(name, ext)

    return drnb_home / name


def read_data(
    dataset: str,
    suffix: str | list[str] | None = None,
    drnb_home: Path | str | None = None,
    sub_dir: str | None = "data",
    as_numpy: bool | DTypeLike = False,
    verbose: bool = False,
) -> np.ndarray | pd.DataFrame:
    """Read data from the data repository, preferring NumPy, Feather, Parquet,
    pickle and CSV in that order. An omitted suffix uses the subdirectory name
    (by default, data). Use suffix="" for a bare filename. The data is returned as a
    numpy array or pandas DataFrame. If as_numpy is True, the data is converted to a
    numpy array before being returned. If as_numpy is a dtype, the data is converted to
    a numpy array with the given dtype before being returned. If the data is not found,
    a FileNotFoundError is raised."""
    for reader_func, _ in _DATA_READERS:
        try:
            data = reader_func(
                dataset,
                suffix=suffix,
                drnb_home=drnb_home,
                sub_dir=sub_dir,
                verbose=verbose,
            )
            if not isinstance(as_numpy, bool):
                data = numpyfy(data, dtype=as_numpy)
            elif as_numpy:
                data = numpyfy(data)
            return data
        except FileNotFoundError:
            pass
        except ModuleNotFoundError as e:
            # Seems like this could happen if we read pickled dataframe based on older
            # pandas version
            log.warning("Module not found: %s from %s", e, reader_func.__name__)
        except ValueError as e:
            # usually from reading numpy array with object dtype
            log.warning("Value error: %s from %s", e, reader_func.__name__)
    raise FileNotFoundError(f"Data for {dataset} suffix={suffix} sub_dir={sub_dir}")


def read_npy(
    name: str,
    suffix: str | list[str] | None = None,
    drnb_home: Path | str | None = None,
    sub_dir: str | None = None,
    verbose: bool = False,
) -> np.ndarray:
    """Read a numpy file from the data repository and return the data."""
    data_file_path = get_data_file_path(
        name,
        ext="npy",
        suffix=suffix,
        drnb_home=drnb_home,
        sub_dir=sub_dir,
        create_sub_dir=False,
        verbose=verbose,
    )
    if verbose:
        log.info("Looking for npy format from %s", data_relative_path(data_file_path))
    return np.load(data_file_path)


type PickleCompression = Literal["gzip", "bz2", ""]
_PICKLE_READ_ORDER: list[PickleCompression] = ["bz2", "gzip", ""]


def get_pkl_ext(compression: PickleCompression | None = None) -> str:
    """Get the file extension for a pickle file with the given compression type. If
    compression is None or an empty string, return ".pkl". If compression is "gzip",
    return ".pkl.gz". If compression is "bz2", return ".pkl.bz2". Otherwise, raise a
    ValueError."""
    ext = ".pkl"
    if compression is not None:
        if compression == "":
            ext = ".pkl"
        elif compression == "gzip":
            ext = ".pkl.gz"
        elif compression == "bz2":
            ext = ".pkl.bz2"
        else:
            raise ValueError(f"Unknown compression type: {compression}")
    return ext


def read_pickle(
    name: str,
    suffix: str | list[str] | None = None,
    drnb_home: Path | str | None = None,
    sub_dir: str | None = None,
    verbose: bool = False,
    compression: PickleCompression | Literal["any"] | list[PickleCompression] = "any",
) -> Any:
    """Read a pickle file. Legacy files can contain arbitrary Python objects.
    The compression type can be specified as "gzip", "bz2", "any", or an empty string. If "any" is
    specified, the function will try to read the file with each compression type in
    turn. If the file is not found, a FileNotFoundError is raised."""
    if compression == "any":
        compression = _PICKLE_READ_ORDER
    if not isinstance(compression, list):
        compression = [compression]
    exts = [get_pkl_ext(c) for c in compression]
    data_file_path = None
    for ext in exts:
        data_file_path = get_data_file_path(
            name,
            ext,
            suffix=suffix,
            drnb_home=drnb_home,
            sub_dir=sub_dir,
            create_sub_dir=False,
            verbose=verbose,
        )
        if not data_file_path.exists():
            continue
        if verbose:
            log.info(
                "Looking for pkl format from %s", data_relative_path(data_file_path)
            )
        if ext == ".pkl":
            with open(data_file_path, "rb") as f:
                return pickle.load(f)
        elif ext == ".pkl.gz":
            with gzip.open(data_file_path, "rb") as f:
                return pickle.load(f)
        else:
            with bz2.open(data_file_path, "rb") as f:
                return pickle.load(f)
    if data_file_path is None:
        raise ValueError("No compression specified")
    raise FileNotFoundError(
        f"Missing pickle file {data_file_path.with_suffix('')} "
        f"for compression {compression}"
    )


def dataset_csv_format(path: Path) -> dict:
    """Look up how the data pipeline wrote this particular CSV, if recorded."""
    from drnb.io.dataset import DATA_SUFFIX, TARGET_SUFFIX

    name, _, kind = path.stem.rpartition("-")
    if not name or kind not in (DATA_SUFFIX, TARGET_SUFFIX) or not path.is_file():
        return {}
    try:
        record = read_json(name, "pipeline", drnb_home=path.parent)
    except FileNotFoundError:
        return {}
    return record.get("csv_format", {}).get(kind, {})


def read_pandas_csv(
    name: str,
    suffix: str | list[str] | None = None,
    drnb_home: Path | str | None = None,
    sub_dir: str | None = None,
    verbose: bool = False,
    *,
    header: Literal["infer", 0] | None = "infer",
) -> pd.DataFrame:
    """Use the prepared CSV layout or infer a header from text above numbers.

    For ambiguous files such as all-text tables, specify header=0 for column
    names or header=None for raw rows. By default keep ambiguous first rows.
    """
    data_file_path = get_data_file_path(
        name,
        "csv",
        suffix=suffix,
        drnb_home=drnb_home,
        sub_dir=sub_dir,
        create_sub_dir=False,
        verbose=verbose,
    )
    if verbose:
        log.info(
            "Looking for pandas csv format from %s", data_relative_path(data_file_path)
        )

    if header == "infer":
        layout = dataset_csv_format(data_file_path)
        if layout:
            return pd.read_csv(
                data_file_path,
                header=0 if layout["header"] else None,
                dtype=layout.get("dtype"),
            )
        # NumPy exports raw rows, pandas exports column names. Check only a
        # preview so a header never forces the whole numeric matrix to strings.
        preview = pd.read_csv(data_file_path, header=None, nrows=2)
        header = None
        if len(preview) == 2:
            first, second = preview.iloc[0], preview.iloc[1]
            text = first.notna() & pd.to_numeric(first, errors="coerce").isna()
            numeric = pd.to_numeric(second, errors="coerce").notna()
            if (text & numeric).any():
                header = 0
    return pd.read_csv(data_file_path, header=header)


def read_json(
    name: str,
    suffix: str | list[str] | None = None,
    drnb_home: Path | str | None = None,
    sub_dir: str | None = None,
    verbose: bool = False,
) -> dict:
    """Read a JSON file from the data repository."""
    data_file_path = get_data_file_path(
        name,
        ".json",
        suffix=suffix,
        drnb_home=drnb_home,
        sub_dir=sub_dir,
        create_sub_dir=False,
        verbose=verbose,
    )

    if verbose:
        log.info("Reading %s", data_relative_path(data_file_path))
    with open(data_file_path, encoding="utf-8") as f:
        return json.load(f)


def read_parquet(
    name: str,
    suffix: str | list[str] | None = None,
    drnb_home: Path | str | None = None,
    sub_dir: str | None = None,
    verbose: bool = False,
) -> pd.DataFrame:
    """Read a parquet file from the data repository and return it as a pandas DataFrame."""
    data_file_path = get_data_file_path(
        name,
        ".parquet",
        suffix=suffix,
        drnb_home=drnb_home,
        sub_dir=sub_dir,
        create_sub_dir=False,
        verbose=verbose,
    )
    if verbose:
        log.info(
            "Looking for parquet format from %s", data_relative_path(data_file_path)
        )

    return pd.read_parquet(data_file_path, engine="pyarrow")


def read_feather(
    name: str,
    suffix: str | list[str] | None = None,
    drnb_home: Path | str | None = None,
    sub_dir: str | None = None,
    verbose: bool = False,
) -> pd.DataFrame:
    """Read a feather file from the data repository and return it as a pandas DataFrame."""
    data_file_path = get_data_file_path(
        name,
        ".feather",
        suffix=suffix,
        drnb_home=drnb_home,
        sub_dir=sub_dir,
        create_sub_dir=False,
        verbose=verbose,
    )
    if verbose:
        log.info(
            "Looking for feather format from %s", data_relative_path(data_file_path)
        )

    return pd.read_feather(data_file_path)


_DATA_READERS = (
    (read_npy, ("npy",)),
    (read_feather, ("feather",)),
    (read_parquet, ("parquet",)),
    (read_pickle, tuple(get_pkl_ext(c).removeprefix(".") for c in _PICKLE_READ_ORDER)),
    (read_pandas_csv, ("csv",)),
)


def find_data_file(
    name: str,
    suffix: str | list[str] | None,
    drnb_home: Path | str | None,
    sub_dir: str | None,
    *,
    before: Collection[str] = (),
) -> Path | None:
    """Find the first existing candidate in read_data order without loading it.

    Stop before any format that an upcoming export will refresh.
    """
    try:
        for _, extensions in _DATA_READERS:
            for ext in extensions:
                if ext in before:
                    return None
                path = get_data_file_path(
                    name, ext, suffix, drnb_home, sub_dir, create_sub_dir=False
                )
                if path.exists():
                    return path
    except FileNotFoundError:
        # The directory does not exist yet.
        return None
    return None


def write_csv(
    x: pd.DataFrame | pd.Series | np.ndarray,
    name: str,
    suffix: str | list[str] | None = None,
    drnb_home: Path | str | None = None,
    sub_dir: str | None = None,
    create_sub_dir: bool = True,
    verbose: bool = False,
) -> Path:
    """Write data to a CSV file in the data repository. The data can be a pandas
    DataFrame, a pandas Series, or a numpy array. The data is written to a file with the
    given name, suffix, and extension. The file is located in the subdirectory of the
    data repository specified by sub_dir. If the subdirectory does not exist, it is
    created if create_sub_dir is True, otherwise an error is raised. The path to the
    file is returned."""
    output_path = get_data_file_path(
        name, ".csv", suffix, drnb_home, sub_dir, create_sub_dir, verbose
    )
    if verbose:
        log.info("Writing csv format to %s", data_relative_path(output_path))
    if isinstance(x, (pd.DataFrame, pd.Series)):
        x.to_csv(output_path, header=True, index=False)
    else:
        values = np.asarray(x)
        # Formatting integers via a float loses precision above 2**53.
        if values.dtype.kind in "biu":
            np.savetxt(output_path, values, delimiter=",", fmt="%d")
        elif values.dtype.kind in "OU":
            np.savetxt(output_path, values, delimiter=",", fmt="%s")
        else:
            np.savetxt(output_path, values, delimiter=",")
    return output_path


def check_npy(x: np.ndarray | pd.DataFrame | pd.Series) -> None:
    """Reject arrays that would require pickle before opening a destination."""
    if np.asarray(x).dtype.hasobject:
        raise ValueError(
            "Cannot save object arrays as NPY without pickle. "
            "Use a non-object dtype or export a DataFrame as Feather."
        )


def write_npy(
    x: np.ndarray | pd.DataFrame | pd.Series,
    name: str,
    suffix: str | list[str] | None = None,
    drnb_home: Path | str | None = None,
    sub_dir: str | None = None,
    create_sub_dir: bool = True,
    verbose: bool = False,
) -> Path:
    """Write data to a numpy file in the data repository. The data is written to a file
    with the given name, suffix, and extension. The file is located in the subdirectory
    of the data repository specified by sub_dir. If the subdirectory does not exist, it
    is created if create_sub_dir is True, otherwise an error is raised. The path to the
    file is returned."""
    check_npy(x)
    output_path = get_data_file_path(
        name, ".npy", suffix, drnb_home, sub_dir, create_sub_dir, verbose
    )
    if verbose:
        log.info("Writing numpy format to %s", data_relative_path(output_path))
    np.save(output_path, x, allow_pickle=False)
    return output_path


def write_pickle(
    x: pd.DataFrame | pd.Series | np.ndarray | dict,
    name: str,
    suffix: str | list[str] | None = None,
    drnb_home: Path | str | None = None,
    sub_dir: str | None = None,
    create_sub_dir: bool = True,
    verbose: bool = False,
    compression: PickleCompression | None = None,
    overwrite: bool = True,
) -> Path:
    """Write data to a pickle file in the data repository. The data can be a pandas
    DataFrame, a pandas Series, a NumPy array or a dictionary. The data is written to
    a file with the given name, suffix and extension in the subdirectory specified by
    sub_dir. If the subdirectory does not exist, it is created if create_sub_dir is
    True, otherwise an error is raised. The file can be compressed with gzip or bz2.
    If overwrite is False, an error is raised if the file already exists. The path to
    the file is returned."""
    ext = get_pkl_ext(compression)
    output_path = get_data_file_path(
        name, ext, suffix, drnb_home, sub_dir, create_sub_dir, verbose
    )
    if verbose:
        log.info("Writing pkl format to %s", data_relative_path(output_path))
    if not overwrite and output_path.exists():
        raise FileExistsError(f"File {output_path} already exists")
    if compression is None:
        with open(output_path, "wb") as f:
            pickle.dump(x, f, pickle.HIGHEST_PROTOCOL)
    elif compression == "gzip":
        with gzip.open(output_path, "wb") as f:
            pickle.dump(x, f, pickle.HIGHEST_PROTOCOL)
    else:
        with bz2.open(output_path, "wb") as f:
            pickle.dump(x, f, pickle.HIGHEST_PROTOCOL)
    return output_path


def _json_default(value: object):
    if isinstance(value, Path):
        return str(value)
    if is_dataclass(value) and not isinstance(value, type):
        return asdict(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def write_json(
    x: object,
    name: str,
    suffix: str | list[str] | None = None,
    drnb_home: Path | str | None = None,
    sub_dir: str | None = None,
    create_sub_dir: bool = True,
    verbose: bool = False,
) -> Path:
    """Write data to a JSON file in the data repository. Success is not guaranteed
    unless the object is a dictionary or a dataclass instance.
    The data is written to a file with the given name, suffix, and extension. The file
    is located in the subdirectory of the data repository specified by sub_dir. If the
    subdirectory does not exist, it is created if create_sub_dir is True, otherwise an
    error is raised. The path to the file is returned."""
    output_path = get_data_file_path(
        name, ".json", suffix, drnb_home, sub_dir, create_sub_dir, verbose
    )
    if verbose:
        log.info("Writing JSON format to %s", data_relative_path(output_path))

    text = json.dumps(x, indent=2, ensure_ascii=False, default=_json_default)
    output_path.write_text(text, encoding="utf-8")
    return output_path


def write_parquet(
    x: pd.DataFrame,
    name: str,
    suffix: str | list[str] | None = None,
    drnb_home: Path | str | None = None,
    sub_dir: str | None = None,
    create_sub_dir: bool = True,
    verbose: bool = False,
) -> Path:
    """Write data to a parquet file in the data repository. The data is written to a
    file with the given name, suffix, and extension. The file is located in the
    subdirectory of the data repository specified by sub_dir. If the subdirectory does
    not exist, it is created if create_sub_dir is True, otherwise an error is raised.
    The path to the file is returned."""
    output_path = get_data_file_path(
        name, ".parquet", suffix, drnb_home, sub_dir, create_sub_dir, verbose
    )
    if verbose:
        log.info("Writing parquet format to %s", data_relative_path(output_path))
    x.to_parquet(output_path, engine="pyarrow", compression="snappy", index=True)
    return output_path


def write_feather(
    x: pd.DataFrame,
    name: str,
    suffix: str | list[str] | None = None,
    drnb_home: Path | str | None = None,
    sub_dir: str | None = None,
    create_sub_dir: bool = True,
    verbose: bool = False,
) -> Path:
    """Write data to a feather file in the data repository. The data is written to a
    file with the given name, suffix, and extension. The file is located in the
    subdirectory of the data repository specified by sub_dir. If the subdirectory does
    not exist, it is created if create_sub_dir is True, otherwise an error is raised.
    The path to the file is returned."""
    output_path = get_data_file_path(
        name, ".feather", suffix, drnb_home, sub_dir, create_sub_dir, verbose
    )
    if verbose:
        log.info("Writing feather format to %s", data_relative_path(output_path))
    x.to_feather(output_path)
    return output_path


def is_file_type(
    target_file_type: str,
    file_type: str | None = None,
    suffix: str | list[str] | None = None,
) -> bool:
    """Check if the file type matches the target file type or ends with the target file
    type. For example, if the target file type is "csv", compare to "csv" or ".csv"."""
    return (file_type is not None and file_type == target_file_type) or (
        suffix is not None and ensure_suffix(suffix).endswith(f".{target_file_type}")
    )


def check_export_name(
    name: str,
    suffix: str | list[str] | None,
    drnb_home: Path | str | None,
    sub_dir: str | None,
) -> None:
    """Check both implicit names before writing any part of an export."""
    if suffix is not None or not sub_dir:
        return
    for candidate in (None, ""):
        existing = find_data_file(name, candidate, drnb_home, sub_dir)
        if existing is not None:
            raise FileExistsError(
                f"{existing} already exists. Choose suffix={sub_dir!r} "
                'or suffix="" for the bare filename.'
            )


def write_data(
    x: pd.DataFrame | pd.Series | np.ndarray,
    name: str,
    suffix: str | list[str] | None = None,
    drnb_home: Path | str | None = None,
    sub_dir: str | None = None,
    create_sub_dir: bool = True,
    verbose: bool = False,
    file_type: str | list[str] = "csv",
) -> list[Path]:
    """Write data to one or more files in the data repository. The data can be a pandas
    DataFrame, a pandas Series, or a numpy array. The data is written to one or more
    files with the given name, suffix, and extension. The file is located in the
    subdirectory of the data repository specified by sub_dir. If the subdirectory does
    not exist, it is created if create_sub_dir is True, otherwise an error is raised.
    The file type can be "parquet", "feather", "csv", "pkl" or "npy". The paths to
    the files are returned.

    With sub_dir="data", an omitted suffix writes name-data.ext, matching read_data.
    Earlier versions wrote name.ext. If either already exists, choose suffix="data"
    or suffix="" explicitly before writing. Without a subdirectory the default is
    still a bare filename in the repository root (read with sub_dir=None).
    """
    if isinstance(file_type, str):
        file_type = [file_type]
    check_export_name(name, suffix, drnb_home, sub_dir)
    args = (name, suffix, drnb_home, sub_dir, create_sub_dir, verbose)
    output_paths = []
    for ftype in file_type:
        if is_file_type("parquet", ftype, suffix):
            if not isinstance(x, pd.DataFrame):
                continue
            output_path = write_parquet(x, *args)
        elif is_file_type("feather", ftype, suffix):
            if not isinstance(x, pd.DataFrame):
                continue
            output_path = write_feather(x, *args)
        elif is_file_type("csv", ftype, suffix):
            output_path = write_csv(x, *args)
        elif is_file_type("pkl", ftype, suffix):
            output_path = write_pickle(x, *args)
        elif is_file_type("npy", ftype, suffix):
            output_path = write_npy(x, *args)
        else:
            raise ValueError(f"Could not detect type of {ftype} to export to")

        output_paths.append(output_path)
    return output_paths


@dataclass
class FileExporter:
    """Class to export data to files in the data repository."""

    drnb_home: Path | str | None = None
    sub_dir: str | None = None
    suffix: str | list[str] | None = None
    create_sub_dir: bool = True
    verbose: bool = False
    file_type: str | list[str] = "csv"

    @classmethod
    def new(cls, **kwargs):
        """Create a new FileExporter object from the given keyword arguments.

        Arguments:
        - drnb_home: Path | str | None = None. The root directory for the data repository.
        - sub_dir: str | None = None. The subdirectory within the data repository.
        - suffix: str | list[str] | None = None. The suffix to add to the file name.
        - create_sub_dir: bool = True. Whether to create the subdirectory if it does not exist.
        - verbose: bool = False. Whether to print verbose output.
        - file_type: str | list[str] = "csv". The type of file or files to export to.
        """
        return cls(**kwargs)

    def export(
        self,
        name: str,
        data: pd.DataFrame | pd.Series | np.ndarray,
        suffix: str | list[str] | None = None,
        sub_dir: str | None = None,
        drnb_home: Path | str | None = None,
    ) -> list[Path]:
        """Export data to one or more files in the data repository. The data can be a
        pandas DataFrame, a pandas Series, or a numpy array. The data is written to one
        or more files with the given name, suffix, and extension. The file is located in
        the subdirectory of the data repository specified by sub_dir. The paths to
        the files are returned."""
        if drnb_home is None:
            drnb_home = self.drnb_home
        if suffix is None:
            suffix = self.suffix
        if sub_dir is None:
            sub_dir = self.sub_dir
        log.info("Exporting data of type %s to %s", type(data).__name__, self.file_type)
        output_paths = write_data(
            data,
            name,
            drnb_home=drnb_home,
            sub_dir=sub_dir,
            suffix=suffix,
            create_sub_dir=self.create_sub_dir,
            verbose=self.verbose,
            file_type=self.file_type,
        )
        return output_paths
