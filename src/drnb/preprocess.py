from typing import Literal, cast

import numpy as np
import pandas as pd
from numpy.typing import DTypeLike
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

from drnb.log import log
from drnb.types import ActionConfig
from drnb.util import get_method_and_args


def numpyfy(
    data: pd.DataFrame | pd.Series | np.ndarray,
    dtype: DTypeLike | None = None,
    layout: Literal["c", "f"] | None = None,
) -> np.ndarray:
    """Convert the data to a numpy array with the specified dtype and layout."""
    order = "C" if layout == "c" else "F" if layout == "f" else None
    if isinstance(data, np.ndarray):
        return np.asarray(data, dtype=dtype, order=order)
    return np.asarray(data.to_numpy(dtype=dtype), order=order)


def scale_data(
    data: np.ndarray | pd.DataFrame,
    scale_action: ActionConfig | None = None,
) -> np.ndarray | pd.DataFrame:
    """Scale data with a method name or a (name, options) pair.

    For example, ("standard", {"with_mean": False}) scales without centering.
    Standard and robust scaling accept the corresponding scikit-learn scaler
    options. Range scaling accepts minval and maxval. Scaling a DataFrame may
    return an array. An empty action leaves the input unchanged.
    """
    if scale_action is None or not scale_action:
        log.info("No scaling")
        return data

    scale_type, params = get_method_and_args(scale_action)

    if scale_type == "center":
        log.info("Centering")
        return center(data, **params)
    if scale_type in ("z", "zscale", "standard"):
        log.info("Z-Scaling")
        return zscale(data, **params)
    if scale_type in ("range", "minmax"):
        log.info("Range scaling")
        return range_scale(data, **params)
    if scale_type == "robust":
        log.info("Robust scaling")
        return robust_scale(data, **params)
    raise ValueError(f"Unknown scale type {scale_type}")


def center(data: np.ndarray | pd.DataFrame) -> np.ndarray | pd.DataFrame:
    """Center data by subtracting the mean of each column."""
    return data - np.mean(data, axis=0)


def zscale(data: np.ndarray | pd.DataFrame, **params) -> np.ndarray:
    """Scale data using the standard scaler."""
    return StandardScaler(**params).fit_transform(data)


def range_scale(
    data: np.ndarray | pd.DataFrame, minval: int = 0, maxval: int = 1
) -> np.ndarray:
    """Scale data to the range [minval, maxval]."""
    return MinMaxScaler(feature_range=(minval, maxval)).fit_transform(data)


def robust_scale(data: np.ndarray | pd.DataFrame, **params) -> np.ndarray:
    """Scale data using the robust scaler."""
    return RobustScaler(**params).fit_transform(data)


def filter_columns(
    data: np.ndarray | pd.DataFrame, cols: list[int] | list[str] | None
) -> np.ndarray | pd.DataFrame:
    """Filter the columns of the data to keep only the ones in `cols`.
    If `cols` is None, keep all columns. If `data` is a pandas DataFrame,
    it must be indexed by column name. If `data` is a numpy 2d array, it must be
    indexed by column integer index."""
    if cols is None:
        log.info("Keeping all columns")
        return data

    log.info("Keeping columns: %s", cols)
    if isinstance(data, pd.DataFrame):
        # pandas dataframe must be indexed by column name
        return data[cols]
    if len(cols) and isinstance(cols[0], str):
        raise ValueError("NumPy column selectors must be integers")
    return data[:, cast(list[int], cols)]


def normalize(data: np.ndarray, norm: Literal["l2", "l1", ""] = "") -> np.ndarray:
    """Normalize the data by dividing by the L1 or L2 norm of each row. If norm is
    empty, no normalization is done."""
    if norm == "l2":
        return normalize_l2(data)
    if norm == "l1":
        return normalize_l1(data)
    return data


def normalize_l1(data: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Normalize the data by dividing by the L1 norm of each row"""
    return data / (np.sum(np.abs(data), axis=1, keepdims=True) + eps)


def normalize_l2(data: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Normalize the data by dividing by the L2 norm of each row"""
    return data / (np.linalg.norm(data, axis=1, keepdims=True) + eps)


def pca(
    data: np.ndarray, n_components: int, *, random_state: int | None = None
) -> np.ndarray:
    """Run PCA on the data and reduce to n_components."""
    log.info("Reducing initial dimensionality to %d", n_components)
    reducer = PCA(n_components=n_components, random_state=random_state).fit(data)
    varex = float(np.sum(reducer.explained_variance_ratio_) * 100.0)
    log.info(
        "PCA: %d components explain %.2f%% of variance",
        n_components,
        varex,
    )
    return reducer.transform(data)
