"""Run the frozen UMAP estimator on inputs prepared by drnb."""

import warnings
from typing import Any

import numpy as np
import umap
from drnb_plugin_sdk import PluginRequest
from drnb_plugin_sdk.helpers.paths import (
    resolve_init_path,
    resolve_neighbors,
    resolve_x_path,
)
from drnb_plugin_sdk.helpers.results import save_result_npz
from drnb_plugin_sdk.helpers.runner import run_plugin
from drnb_plugin_sdk.helpers.version import build_version_payload


def run_umap(req: PluginRequest) -> dict[str, Any]:
    params: dict[str, Any] = dict(req.params)
    x = np.load(resolve_x_path(req), allow_pickle=False)
    if init := resolve_init_path(req):
        params["init"] = np.load(init, allow_pickle=False)
    if req.options.use_precomputed_knn:
        paths = resolve_neighbors(req)
        if not paths.idx_path or not paths.dist_path:
            raise ValueError("UMAP requires both neighbor indices and distances")
        params["precomputed_knn"] = (
            np.load(paths.idx_path, allow_pickle=False),
            np.load(paths.dist_path, allow_pickle=False),
        )
    if "random_state" in params:
        params["n_jobs"] = 1
    if (
        params.get("output_dens")
        or params.get("transform_mode", "embedding") != "embedding"
    ):
        raise ValueError("umap0.5.12 supports coordinate output only")

    with warnings.catch_warnings():
        # Only coordinates cross the plugin boundary. There is no transform step.
        warnings.filterwarnings(
            "ignore", message=r"precomputed_knn\[2\] .*transforming new data"
        )
        coords = umap.UMAP(**params).fit_transform(x)

    return save_result_npz(
        req.output.result_path,
        coords,
        version=build_version_payload(package="umap-learn"),
    )


if __name__ == "__main__":
    run_plugin({"umap0.5.12": run_umap})
