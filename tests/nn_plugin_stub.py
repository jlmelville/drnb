"""Exercise the real neighbor SDK with a tiny NumPy search in place of a backend."""

import sys

import numpy as np
from drnb_nn_plugin_sdk import NNPluginRequest
from drnb_nn_plugin_sdk.helpers import resolve_x_path, run_nn_plugin, save_neighbors_npz


def neighbors(request: NNPluginRequest) -> dict:
    assert request.output is not None
    x = np.load(resolve_x_path(request), allow_pickle=False)
    distances = np.linalg.norm(x[:, None] - x[None, :], axis=-1)
    idx = distances.argsort(axis=1)[:, : request.n_neighbors]
    dist = np.take_along_axis(distances, idx, axis=1)
    print("plugin stdout")
    print("plugin stderr", file=sys.stderr)
    return save_neighbors_npz(request.output.result_path, idx, dist)


if __name__ == "__main__":
    run_nn_plugin({"demo": neighbors, "hnsw": neighbors, "annoy": neighbors})
