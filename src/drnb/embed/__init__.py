from collections.abc import Callable, Mapping
from copy import replace
from typing import Any

import numpy as np

from drnb.log import log
from drnb.types import EmbedConfig, EmbeddingInput, EmbedResult, PipelineResult


def embedder(name: str, params: dict | None = None, **kwargs) -> EmbedConfig:
    """Configure an embedder by its registered name.

    Use ``params`` for the underlying algorithm. Pass wrapper options, such as
    ``use_precomputed_knn``, separately. For example, to fit UMAP with 10 peers
    and let UMAP calculate its own neighbors, use
    ``embedder("umap", params={"n_neighbors": 10}, use_precomputed_knn=False)``.
    """
    return EmbedConfig(
        name=name,
        params=params or {},
        wrapper_kwds=kwargs,
    )


def _normalize_to_embed_config(
    method: str | tuple | EmbedConfig, params: dict | None = None
) -> EmbedConfig:
    """Normalize old format (str, tuple) into EmbedConfig.

    This helper converts various input formats into a single EmbedConfig representation.
    If method is already an EmbedConfig, merges params with override semantics.
    """
    if isinstance(method, EmbedConfig):
        # Already an EmbedConfig, merge params if provided
        if params is not None:
            method = replace(
                method,
                params=method.params | params,  # params argument overrides
            )
        return method

    if isinstance(method, tuple):
        if len(method) != 2:
            raise ValueError("Unexpected format for method")
        name, config_dict = method
        # A tuple can be reused, e.g. when merging experiments.
        wrapper_kwds = config_dict.copy()
        config_params = wrapper_kwds.pop("params", None) or {}
        return EmbedConfig(
            name=name, params=config_params | (params or {}), wrapper_kwds=wrapper_kwds
        )

    # String input
    return embedder(method, params=params or {})


def check_embed_method(
    method: str | list | tuple | EmbedConfig | Callable, params: dict | None = None
) -> tuple | list:
    """Return a (name, options) pair or a list of pairs for a chain.

    For a single method, ``params`` overrides algorithm settings and leaves
    wrapper options alone. For a chain, set options on each step separately.

    Examples
    --------
    >>> from drnb.embed import check_embed_method, embedder
    >>> config = embedder("pca", params={"whiten": True})
    >>> check_embed_method(config, params={"whiten": False})
    ('pca', {'params': {'whiten': False}})
    """
    if callable(method):
        return method, {"params": params or {}}
    if isinstance(method, list):
        if params is not None:
            raise ValueError("params must be None when chained embedder provided")
        # Normalize each element in the list
        normalized = [_normalize_to_embed_config(m) for m in method]
        # For backward compatibility, convert back to list of tuples
        return [
            (cfg.name, {**cfg.wrapper_kwds, "params": cfg.params}) for cfg in normalized
        ]

    # Normalize to EmbedConfig
    normalized = _normalize_to_embed_config(method, params)
    # For backward compatibility, convert back to tuple format
    return (normalized.name, {**normalized.wrapper_kwds, "params": normalized.params})


def get_embedder_name(method: list | tuple | str | EmbedConfig | Callable) -> str:
    """Get the name of the embedder."""
    # chained embedder is a list of embedder names
    if isinstance(method, list):
        return "+".join(get_embedder_name(m) for m in method)
    if isinstance(method, EmbedConfig):
        return method.name
    if isinstance(method, tuple):
        # method is either just the string name or a tuple of (name, params)
        if len(method) != 2:
            raise ValueError("Unexpected format for method")
        return str(method[0])
    return str(method)


def get_coords(embedded: EmbeddingInput) -> np.ndarray:
    """Get the coordinates from the embedded data."""
    if isinstance(embedded, tuple):
        coords = embedded[0]
    elif isinstance(embedded, Mapping):
        coords = embedded["coords"]
    else:
        coords = embedded
    return coords


def set_coords(
    embedded: EmbedResult | PipelineResult, coords: np.ndarray
) -> EmbedResult | PipelineResult:
    """Return the embedding with the supplied coordinates.

    Dictionaries are updated in place. For a tuple the result is a new tuple,
    and for a bare array it is the replacement array. Use the return value.
    """
    if isinstance(embedded, tuple):
        embedded = (coords, *embedded[1:])
    elif isinstance(embedded, dict):
        embedded["coords"] = coords
    else:
        embedded = coords
    return embedded


def fit_transform_embed(
    x: np.ndarray,
    params: dict,
    ctor: Any,
    name: str,
    fit_transform_params: dict | None = None,
    **fixed_params,
) -> np.ndarray:
    """Construct a scikit-learn style estimator and return its fitted coordinates.

    Extra keywords fix constructor options required by the wrapper. Merge
    defaults into `params` before calling. Only `fit_transform_params` go to
    `fit_transform` alongside the input data.
    """
    for key, value in fixed_params.items():
        if key in params and params[key] != value:
            raise ValueError(f"{name} requires {key}={value!r}, got {params[key]!r}")
    log.info("Running %s", name)
    embedder_ = ctor(**(params | fixed_params))
    embedded = embedder_.fit_transform(X=x, **(fit_transform_params or {}))
    log.info("Embedding completed")

    return embedded
