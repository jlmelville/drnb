"""Run the host's PyNNDescent graph request in the frozen 0.7.0 environment."""

import numpy as np
from drnb_nn_plugin_sdk.helpers.paths import resolve_x_path
from drnb_nn_plugin_sdk.helpers.results import save_neighbors_npz
from drnb_nn_plugin_sdk.helpers.runner import run_nn_plugin
from drnb_nn_plugin_sdk.protocol import NNPluginRequest


def _handler(req: NNPluginRequest) -> dict:
    import pynndescent

    if req.method != f"pynndescent{pynndescent.__version__}":
        raise ValueError(f"Unexpected PyNNDescent version {pynndescent.__version__}")
    if req.output is None:
        raise ValueError("Missing output paths")
    x = np.load(resolve_x_path(req), allow_pickle=False)
    index = pynndescent.NNDescent(
        x, n_neighbors=req.n_neighbors, metric=req.metric, **req.params
    )
    return save_neighbors_npz(req.output.result_path, *index.neighbor_graph)


if __name__ == "__main__":
    run_nn_plugin({"pynndescent0.7.0": _handler}, description=__doc__)
