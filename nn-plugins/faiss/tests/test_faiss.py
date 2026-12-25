import runpy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import faiss
import numpy as np
from drnb_nn_plugin_sdk.protocol import (
    NNPluginInputPaths,
    NNPluginOutputPaths,
    NNPluginRequest,
)

runner = Path(__file__).resolve().parents[1] / "drnb-nn-plugin-run.py"
handler = runpy.run_path(str(runner))["_handler"]


class TestFaiss(unittest.TestCase):
    def test_tight_clusters_keep_their_nearest_neighbors(self):
        # Exercise the BLAS crossover and a partial final batch on a tiny map.
        threshold = faiss.cvar.distance_compute_blas_threshold
        self.addCleanup(
            setattr, faiss.cvar, "distance_compute_blas_threshold", threshold
        )
        faiss.cvar.distance_compute_blas_threshold = 32
        x = np.random.default_rng(72).normal(0, 0.001, (37, 2))
        x[::2] += [16, -20]
        x[1::2] -= [16, -20]
        x = x.astype(np.float32)
        x[0] = x[2]
        direct = np.linalg.norm(x[:, None].astype(float) - x[None], axis=2)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            np.save(path / "x.npy", x)
            for gpu in (False, True):
                req = NNPluginRequest(
                    protocol_version=1,
                    method="faiss",
                    metric="euclidean",
                    n_neighbors=6,
                    params={"use_gpu": gpu},
                    input=NNPluginInputPaths(str(path / "x.npy")),
                    output=NNPluginOutputPaths(str(path / "result.npz")),
                )
                with patch.object(
                    faiss, "StandardGpuResources", create=True
                ) as resources:
                    handler(req)
                    resources.assert_not_called()
                with np.load(path / "result.npz") as result:
                    ids, distances = result["idx"], result["dist"]
                # Either ID is valid at a tie. Check the distance of each selected ID.
                self.assertTrue((np.diff(np.sort(ids), axis=1) > 0).all())
                actual = np.take_along_axis(direct, ids, axis=1)
                np.testing.assert_array_equal(actual, np.sort(direct)[:, :6])
                np.testing.assert_allclose(distances, actual, rtol=1e-6)
