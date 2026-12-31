"""Fit Meridian on a feature matrix in its own environment."""

from typing import Any

import numpy as np
from drnb_plugin_sdk import PluginRequest
from drnb_plugin_sdk.helpers.paths import resolve_x_path
from drnb_plugin_sdk.helpers.results import save_result_npz
from drnb_plugin_sdk.helpers.runner import run_plugin
from drnb_plugin_sdk.helpers.version import build_version_payload
from meridian import MERIDIAN


def run_meridian(req: PluginRequest) -> dict[str, Any]:
    if req.params.get("metric") == "precomputed":
        raise ValueError(
            "The Meridian plugin requires a feature matrix. "
            "Choose euclidean, cosine or correlation instead of metric='precomputed'."
        )
    x = np.load(resolve_x_path(req), allow_pickle=False)
    params: dict[str, Any] = {"device": "cpu", **req.params}
    coords = MERIDIAN(**params).fit_transform(x)
    return save_result_npz(
        req.output.result_path,
        coords,
        version=build_version_payload(package="meridian-embed"),
    )


if __name__ == "__main__":
    run_plugin({"meridian": run_meridian})
