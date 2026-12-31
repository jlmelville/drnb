"""Fit AnchorMap on a feature matrix in its own environment."""

from typing import Any

import numpy as np
from anchormap import AnchorMap
from drnb_plugin_sdk import PluginRequest
from drnb_plugin_sdk.helpers.paths import resolve_x_path
from drnb_plugin_sdk.helpers.results import save_result_npz
from drnb_plugin_sdk.helpers.runner import run_plugin
from drnb_plugin_sdk.helpers.version import build_version_payload


def run_anchormap(req: PluginRequest) -> dict[str, Any]:
    x = np.load(resolve_x_path(req), allow_pickle=False)
    coords = AnchorMap(**req.params).fit_transform(x)
    return save_result_npz(
        req.output.result_path,
        coords,
        version=build_version_payload(package="anchormap"),
    )


if __name__ == "__main__":
    run_plugin({"anchormap": run_anchormap})
