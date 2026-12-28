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
    def setUp(self):
        # Exercise matrix products and the direct path's partial batch on tiny inputs.
        threshold = faiss.cvar.distance_compute_blas_threshold
        self.addCleanup(
            setattr, faiss.cvar, "distance_compute_blas_threshold", threshold
        )
        faiss.cvar.distance_compute_blas_threshold = 32

    def search(self, x, *, metric="euclidean", gpu=False):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            np.save(path / "x.npy", x)
            req = NNPluginRequest(
                protocol_version=1,
                method="faiss",
                metric=metric,
                n_neighbors=6,
                params={"use_gpu": gpu},
                input=NNPluginInputPaths(str(path / "x.npy")),
                output=NNPluginOutputPaths(str(path / "result.npz")),
            )
            handler(req)
            with np.load(path / "result.npz") as result:
                return result["idx"], result["dist"]

    def test_tight_clusters_keep_their_nearest_neighbors(self):
        x = np.random.default_rng(72).normal(0, 0.001, (37, 2))
        x[::2] += [16, -20]
        x[1::2] -= [16, -20]
        x = x.astype(np.float32)
        x[0] = x[2]
        direct = np.linalg.norm(x[:, None].astype(float) - x[None], axis=2)
        for gpu in (False, True):
            with patch.object(faiss, "StandardGpuResources", create=True) as resources:
                ids, distances = self.search(x, gpu=gpu)
                resources.assert_not_called()
            # Either ID is valid at a tie. Check the distance of each selected ID.
            self.assertTrue((np.diff(np.sort(ids), axis=1) > 0).all())
            actual = np.take_along_axis(direct, ids, axis=1)
            np.testing.assert_array_equal(actual, np.sort(direct)[:, :6])
            np.testing.assert_allclose(distances, actual, rtol=1e-6)

    def test_euclidean_preserves_neighbors_with_large_feature_offsets(self):
        x = np.random.default_rng(72).normal(size=(37, 8))
        for dtype, offset in ((np.float32, 1000), (np.float64, 1e9)):
            with self.subTest(dtype=dtype):
                shifted = (x + offset * np.arange(1, 9)).astype(dtype)
                ids, distances = self.search(shifted)
                direct = np.linalg.norm(
                    shifted[:, None].astype(float) - shifted, axis=2
                )
                np.testing.assert_array_equal(ids, np.argsort(direct)[:, :6])
                # The host explicitly zeros the self distance.
                np.testing.assert_allclose(
                    distances[:, 1:], np.sort(direct)[:, 1:6], rtol=2e-6
                )

    def test_cosine_preserves_the_original_origin(self):
        x = np.random.default_rng(72).normal(2, 1, (37, 8)).astype(np.float32)
        ids, distances = self.search(x, metric="cosine")
        unit = x.astype(float)
        unit /= np.linalg.norm(unit, axis=1, keepdims=True)
        direct = 1 - unit @ unit.T
        np.testing.assert_array_equal(ids, np.argsort(direct)[:, :6])
        np.testing.assert_allclose(distances, np.sort(direct)[:, :6], atol=5e-7)
