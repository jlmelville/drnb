from dataclasses import dataclass
from typing import override

import numpy as np
import sklearn.manifold

import drnb.embed
import drnb.embed.base
from drnb.embed.context import EmbedContext
from drnb.log import log
from drnb.types import EmbedResult


@dataclass
class BaseMds(drnb.embed.base.Embedder):
    """Scikit-learn MDS. Estimator params override defaults, including max_iter."""

    precomputed_init: np.ndarray | None = None
    max_iter: int = 300

    @override
    def embed_impl(
        self, x: np.ndarray, params: dict, ctx: EmbedContext | None = None
    ) -> EmbedResult:
        fit_transform_params = {}
        if self.precomputed_init is not None:
            log.info("Using precomputed init")
            fit_transform_params["init"] = self.precomputed_init

        metric_mds = self._get_metric()
        options = {
            "init": "random",
            "n_init": 1,
            "normalized_stress": False,
            "max_iter": self.max_iter,
        } | params
        # Older calls used a boolean metric for the mode now set by metric_mds.
        if isinstance(options.get("metric"), bool):
            metric = options.pop("metric")
            if metric != metric_mds:
                raise ValueError(
                    f"metric={metric} conflicts with metric_mds={metric_mds}"
                )
        return drnb.embed.fit_transform_embed(
            x,
            options,
            sklearn.manifold.MDS,
            "sklearn-MDS" if metric_mds else "sklearn-NMDS",
            n_components=2,
            metric_mds=metric_mds,
            fit_transform_params=fit_transform_params,
        )

    def _get_metric(self) -> bool:
        """Return whether to use metric MDS. To be implemented by subclasses."""
        raise NotImplementedError


@dataclass
class Mmds(BaseMds):
    """Metric Multidimensional Scaling (MMDS) embedding using sklearn."""

    def _get_metric(self) -> bool:
        return True


@dataclass
class Nmds(BaseMds):
    """Non-metric Multidimensional Scaling (NMDS) embedding using sklearn."""

    def _get_metric(self) -> bool:
        return False
