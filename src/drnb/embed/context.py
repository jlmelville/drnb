from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

import drnb.io as nbio
import drnb.io.dataset as dataio
from drnb.neighbors.compute import get_neighbors
from drnb.neighbors.nbrinfo import NearestNeighbors
from drnb.neighbors.store import read_neighbors
from drnb.types import DataSet, TripletRandomState

if TYPE_CHECKING:
    from drnb.eval._triplets import TripletDistances


@dataclass
class Diagnostics:
    """Intermediate values for exactly one input matrix and one embedding."""

    data: np.ndarray | None
    coords: np.ndarray
    loaded_features: np.ndarray | None = None
    input_checked: bool = False
    triplets: dict[tuple[str, int, TripletRandomState, bool], TripletDistances] = field(
        default_factory=dict
    )
    overlaps: dict[tuple[str, bool, bool], dict[int, np.ndarray]] = field(
        default_factory=dict
    )
    lid: dict[
        tuple[str, int, bool, float, str | None], tuple[np.ndarray, str | None]
    ] = field(default_factory=dict)


@dataclass
class EmbedContext:
    """Context for embedding algorithms. Used to store information about where to
    find data used by the embedding algorithms and where to save the results.

    Attributes:
        dataset_name: Name of the dataset.
        embed_method_name: Name of the embedding method.
        embed_method_variant: Variant of the embedding method.
        drnb_home: Path to the root directory of the DRNB project.
        data_sub_dir: Subdirectory where the data is stored.
        nn_sub_dir: Subdirectory where the nearest neighbors are stored.
        triplet_sub_dir: Subdirectory where the triplets are stored.
        experiment_name: Name of the experiment.
        target_suffix: Suffix of the target file selected by the dataset reader.
        data_suffix: Feature file suffix. A custom file cannot reuse the default
            dataset's cached neighbor graphs or triplet distances.
        input_digest: Ordered feature identity recorded when the input was prepared.
    """

    dataset_name: str
    embed_method_name: str
    embed_method_variant: str = ""
    drnb_home: Path | None = field(default_factory=nbio.get_drnb_home_maybe)
    data_sub_dir: str = "data"
    nn_sub_dir: str = "nn"
    triplet_sub_dir: str = "triplets"
    experiment_name: str | None = None
    target_suffix: str = dataio.TARGET_SUFFIX
    data_suffix: str = dataio.DATA_SUFFIX
    input_digest: str | None = field(default=None, kw_only=True)
    _diagnostics: Diagnostics | None = field(
        default=None, repr=False, compare=False, kw_only=True
    )

    def __post_init__(self) -> None:
        self.nn_sub_dir = dataio.dataset_cache_dir(self.data_sub_dir, self.nn_sub_dir)
        self.triplet_sub_dir = dataio.dataset_cache_dir(
            self.data_sub_dir, self.triplet_sub_dir
        )

    def for_diagnostics(
        self, data: np.ndarray | None, coords: np.ndarray
    ) -> EmbedContext:
        """Give evaluators and plotters a temporary context. Save the original."""
        return replace(self, _diagnostics=Diagnostics(data, coords))

    def diagnostics_for(
        self, data: np.ndarray | None, coords: np.ndarray
    ) -> Diagnostics | None:
        """A different input or embedding always needs a fresh calculation."""
        run = self._diagnostics
        if run is not None and run.data is data and run.coords is coords:
            return run
        return None

    @property
    def input_cache_name(self) -> str | None:
        """Only the default feature file in each folder owns the named caches."""
        if not dataio.is_default_feature_file(self.data_suffix, self.data_sub_dir):
            return None
        self.check_input()
        return self.dataset_name

    def check_input(self) -> None:
        """Keep saved coordinates separate from a replacement input."""
        if self.input_digest is not None:
            dataio.prepared_input_digest(
                self.dataset_name,
                self.drnb_home,
                self.data_sub_dir,
                expected=self.input_digest,
            )

    def check_cached_input(self, data: np.ndarray | None) -> None:
        """Verify supplied rows before using saved labels, graphs or distances."""
        if data is None:
            return  # A replay can use the cache alone.
        run = self._diagnostics
        if run is not None and run.data is data and run.input_checked:
            return
        match = dataio.matches_dataset(
            data,
            self.dataset_name,
            self.drnb_home,
            self.data_sub_dir,
            data_suffix=self.data_suffix,
        )
        # Standalone caches have no feature file to check against.
        if match is False:
            raise ValueError(
                f"Cannot match the supplied rows to the input for {self.dataset_name!r}. "
                "Use the original features in row order."
            )
        if run is not None and run.data is data:
            run.input_checked = True

    @property
    def embed_method_label(self) -> str:
        """Get the label for the embedding method."""
        if self.embed_method_variant:
            return self.embed_method_variant
        return self.embed_method_name

    @property
    def embed_nn_name(self) -> str:
        """Get the name of the nearest neighbors."""
        return f"{self.dataset_name}-{self.embed_method_label}-nn"

    @property
    def embed_triplets_name(self) -> str:
        """Get the name of the triplets."""
        return f"{self.dataset_name}-{self.embed_method_label}-triplets"


def get_neighbors_with_ctx(
    data: np.ndarray,
    metric: str,
    n_neighbors: int,
    knn_params: dict | None = None,
    ctx: EmbedContext | None = None,
    return_distance: bool = True,
    quiet_failures: bool = False,
) -> NearestNeighbors:
    """Read or compute nearest neighbors using the provided context."""
    if knn_params is None:
        knn_params = {}
    knn_defaults: dict = {
        "method": "exact",
        "cache": False,
        "verbose": True,
        "name": None,
    }
    if ctx is not None:
        knn_defaults.update(
            {
                "drnb_home": ctx.drnb_home,
                "sub_dir": ctx.nn_sub_dir,
                "data_sub_dir": ctx.data_sub_dir,
                "name": ctx.input_cache_name,
            }
        )
    full_knn_params = knn_defaults | knn_params

    result = get_neighbors(
        data=data,
        n_neighbors=n_neighbors,
        metric=metric,
        return_distance=return_distance,
        **full_knn_params,
        quiet_plugin_failures=quiet_failures,
    )
    # let's just make sure we get the dist member
    if return_distance and result.dist is None:
        raise ValueError("return_distance was True but no distance data was returned")
    return result


def read_neighbors_with_ctx(
    metric: str,
    n_neighbors: int,
    ctx: EmbedContext | None = None,
    *,
    method: str | None = None,
    exact: bool | None = None,
    return_distance: bool = True,
    verbose: bool = False,
) -> NearestNeighbors | None:
    """Read precomputed neighbors using only context metadata (never computes).

    This helper mirrors :func:`get_neighbors_with_ctx` but skips any on-demand
    computation. If no matching neighbor file exists on disk it simply returns
    ``None`` so callers can fall back to their own logic.
    """
    if ctx is None:
        return None
    return read_neighbors(
        name=ctx.input_cache_name,
        n_neighbors=n_neighbors,
        metric=metric,
        method=method,
        exact=exact,
        drnb_home=ctx.drnb_home,
        sub_dir=ctx.nn_sub_dir,
        return_distance=return_distance,
        verbose=verbose,
    )


def read_features_from_ctx(ctx: EmbedContext) -> np.ndarray:
    """Load the selected features once if a replay needs more than saved distances."""
    run = ctx._diagnostics
    if run is not None and run.loaded_features is not None:
        return run.loaded_features
    ctx.check_input()
    features = np.asarray(
        nbio.read_data(
            ctx.dataset_name,
            suffix=ctx.data_suffix,
            drnb_home=ctx.drnb_home,
            sub_dir=ctx.data_sub_dir,
        )
    )
    if run is not None:
        run.loaded_features = features
    return features


def read_dataset_from_ctx(ctx: EmbedContext, verbose: bool = False) -> DataSet:
    """Read the dataset from the context."""
    ctx.check_input()
    return dataio.read_dataset(
        dataset=ctx.dataset_name,
        drnb_home=ctx.drnb_home,
        sub_dir=ctx.data_sub_dir,
        data_suffix=ctx.data_suffix,
        target_suffix=ctx.target_suffix,
        verbose=verbose,
    )
