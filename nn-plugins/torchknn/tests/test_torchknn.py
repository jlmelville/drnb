import runpy
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

runner = Path(__file__).resolve().parents[1] / "drnb-nn-plugin-run.py"
plugin = runpy.run_path(str(runner))
knn = plugin["exact_knn_pytorch_batched"]


class TestTorchKNN(unittest.TestCase):
    def test_cuda_limits_queries_then_references(self):
        free = 6 * 1024**3
        with patch("torch.cuda.mem_get_info", return_value=(free, free)):
            sizes = plugin["_block_sizes"]
            q, r = sizes(1_000_000, 21, 151, 1024, torch.float64, "euclidean", "cuda")
            self.assertEqual(r, 1_000_000)
            self.assertTrue(0 < q < 1024)
            self.assertLess((21 + q) * r * 8, free)
            qs, rs = sizes(
                1_000_000, 21, 151, 1024, torch.float64, "euclidean", "cuda", True
            )
            self.assertEqual(rs, r)
            self.assertLess(qs, q)
            self.assertLess((21 * 12 + qs * 8) * rs, free)
            q, r = sizes(120_024, 8192, 151, 256, torch.float64, "euclidean", "cuda")
            self.assertTrue(0 < r < 120_024)
            self.assertTrue(0 < q <= 256)
            self.assertLess(((q + r) * 8192 + q * r) * 8, free)
            q, r = sizes(
                17_736,
                196_608,
                151,
                1024,
                torch.float64,
                "euclidean",
                "cuda",
                packed=True,
            )
            self.assertEqual((q, r), (1024, 17_736))
            self.assertLess(r * 196_608 + q * r * 12, free * 3 // 4)
            with self.assertRaisesRegex(ValueError, "Insufficient"):
                sizes(1, free, 1, 1, torch.float64, "euclidean", "cuda")

    def test_byte_values_require_exact_match_across_all_chunks(self):
        eligible = plugin["_byte_valued"]
        x = np.zeros((1025, 1024), dtype=np.float32, order="F")
        x[-1, -1] = 255
        self.assertTrue(eligible(x))
        self.assertTrue(eligible(x.astype(np.uint8)))
        for value in (-1, 256, 1 + np.finfo(np.float32).eps, np.nan, np.inf):
            with self.subTest(value=value):
                x[-1, -1] = value
                self.assertFalse(eligible(x))

    def test_byte_tiles_preserve_single_pixel_differences(self):
        # A full dot product here exceeds the exact integer range of float32.
        x = np.full((9, 1025), 255, dtype=np.float32)
        x[1, 256] -= 1
        x[2, -1] -= 1
        x[3, :512] -= 2
        x[4] = 0
        x[5, 255:257] -= 1
        x[6:, 1] -= [2, 3, 4]
        pixels = x.astype(np.int64)
        truth = ((pixels[:, None] - pixels[None, :]) ** 2).sum(axis=2)
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            with self.subTest(device=device):
                ref = plugin["_byte_rows"](x, device)
                norms = plugin["_byte_norms"](ref)
                squared = plugin["_byte_squared_distances"](ref[1:6], ref, norms)
                np.testing.assert_array_equal(squared.cpu(), truth[1:6])

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_cuda_byte_dispatch_and_block_merge(self):
        x = np.full((11, 1025), 255, dtype=np.float32)
        x[0] = 0
        x[1, 0] = 254
        x[7, 0] = 253
        x[8, -1] = 0
        x[9, 1] = 254
        # For query 0, distances differing by one squared unit must be
        # compared before conversion to float32, including across blocks.
        x[10] = x[8]
        x[10, -1] = 1
        args = dict(k=5, batch_size=4, device="cuda")
        _, expected = knn(x, **args, use_float64=True)
        with (
            patch.dict(knn.__globals__, _block_sizes=lambda *args: (4, 3)),
            patch(
                "torch.cdist", side_effect=AssertionError("unexpected direct search")
            ),
        ):
            for data in (x, x.astype(np.uint8)):
                idx, dist = knn(data, **args)
                np.testing.assert_array_equal(idx[:, 0], np.arange(len(data)))
                np.testing.assert_array_equal(dist, expected)
                np.testing.assert_array_equal(idx[0, 1:3], [8, 10])
        with patch.dict(knn.__globals__, _byte_rows=self.fail):
            knn(x, **args, use_float64=True)
            knn(x, **args, metric="cosine")
            with patch("torch.get_float32_matmul_precision", return_value="high"):
                knn(x, **args)
            x[-1, -1] = 0.5
            knn(x, **args)

    def test_screened_distances_and_uncertain_cutoffs(self):
        # Run the screening kernel on CPU too, so it is tested without CUDA.
        # The tight cluster is far from the mean. Even 64 extra candidates
        # need not include its closest points after float32 cancellation.
        rng = np.random.default_rng(42)
        x = rng.normal(size=(200, 259)).astype(np.float32)
        x[40:180] += 100_000
        x[180:] -= 700_000
        x[45] = x[44]
        truth = np.linalg.norm(x[38:48, None].astype(np.float64) - x[None, :], axis=2)
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            with self.subTest(device=device):
                ref = torch.as_tensor(x, dtype=torch.float64, device=device)
                center = ref.mean(dim=0)
                points, norms = plugin["_screening_inputs"](ref, center)
                dist, idx = plugin["_screened_neighbors"](
                    ref[38:48], ref, 38, 5, center, points, norms.float()
                )
                indices = idx.cpu().numpy()
                np.testing.assert_array_equal(indices[:, 0], np.arange(38, 48))
                selected = np.take_along_axis(truth, indices, axis=1)
                np.testing.assert_allclose(selected, np.sort(truth)[:, :5], rtol=1e-12)
                np.testing.assert_allclose(
                    dist[:, 1:].cpu(), selected[:, 1:], rtol=1e-12
                )

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_cuda_screened_blocks_rank_before_rounding(self):
        x = np.full((201, 2), 100_000, dtype=np.float32)
        x[0], x[1], x[101] = [0, 0], [10_000, 1], [10_000, 0]
        with patch.dict(knn.__globals__, _block_sizes=lambda *args: (17, 100)):
            idx, dist = knn(x, k=2, batch_size=17, device="cuda")
        np.testing.assert_array_equal(idx[:, 0], np.arange(len(x)))
        self.assertEqual(idx[0, 1], 101)
        self.assertEqual(dist[0, 1], 10_000)

    def test_merge_short_blocks_and_keep_self(self):
        # Query and reference boundaries deliberately straddle one another.
        x = np.array(
            [[0, 0], [10_000, 1], [0, 0], [10_000, 0], [1, 0], [0, 0], [0, 2]],
            dtype=np.float32,
        )
        for metric in ("euclidean", "cosine"):
            with self.subTest(metric=metric):
                args = dict(
                    k=5, batch_size=3, device="cpu", metric=metric, use_float64=True
                )
                _, expected = knn(x, **args)
                with patch.dict(knn.__globals__, _block_sizes=lambda *args: (3, 2)):
                    idx, dist = knn(x, **args)
                np.testing.assert_array_equal(idx[:, 0], np.arange(len(x)))
                np.testing.assert_allclose(dist, expected)
                for row in idx:
                    self.assertEqual(len(set(row)), 5)
                if metric == "euclidean":
                    self.assertEqual(idx[1, 1], 3)

    def test_nearby_points_with_large_offsets(self):
        # More than 25 points also exercises cdist's default matrix-multiply path.
        for dtype, offset in [(np.float32, 100_000), (np.float64, 1e12)]:
            x = np.arange(82, dtype=dtype).reshape(41, 2) / 4 + offset
            x[3:8] = x[2]
            ref = x.astype(np.float64)
            truth = np.linalg.norm(ref[:, None] - ref[None, :], axis=2)
            devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
            for device in devices:
                with self.subTest(device=device, dtype=dtype):
                    idx, dist = knn(x, k=4, batch_size=13, device=device)
                    self.assertEqual(idx.dtype, np.int64)
                    self.assertEqual(dist.dtype, np.float32)
                    np.testing.assert_array_equal(idx[:, 0], np.arange(len(x)))
                    for row in idx:
                        self.assertEqual(len(set(row)), 4)
                    selected = np.take_along_axis(truth, idx, axis=1)
                    np.testing.assert_allclose(selected, np.sort(truth)[:, :4])
                    np.testing.assert_allclose(dist, selected, rtol=1e-6)

    def test_wide_euclidean_input(self):
        # A float32 running sum can lose every term after the first coordinate.
        x = np.zeros((4, 8192), dtype=np.float32)
        x[1:, 0] = 10_000
        x[1, 1:] = 1
        x[2, 1:] = 0.5
        idx, dist = knn(x, k=4, batch_size=2, device="cpu")
        np.testing.assert_array_equal(idx[0], [0, 3, 2, 1])
        expected = np.linalg.norm(x[idx[0]].astype(np.float64), axis=1)
        np.testing.assert_allclose(dist[0], expected, rtol=1e-6)

    def test_cosine_self_and_duplicates(self):
        x = np.array([[0, 0], [1, 0], [1, 0], [-2, 0]], dtype=np.float32)
        idx, dist = knn(x, k=4, batch_size=3, device="cpu", metric="cosine")
        np.testing.assert_array_equal(idx[:, 0], np.arange(4))
        np.testing.assert_allclose(
            dist, [[0, 1, 1, 1], [0, 0, 1, 2], [0, 0, 1, 2], [0, 1, 2, 2]]
        )
        np.testing.assert_array_equal(idx[1:3, -1], [3, 3])

    def test_rank_before_rounding_distances(self):
        # Distinct Euclidean distances can round to the same float32 result.
        x = np.array([[0, 0], [10_000, 1], [10_000, 0]], dtype=np.float32)
        idx, dist = knn(x, k=3, batch_size=2, use_float64=True)
        np.testing.assert_array_equal(idx[0], [0, 2, 1])
        np.testing.assert_array_equal(dist[0], [0, 10_000, 10_000])
        with patch.dict(knn.__globals__, _block_sizes=lambda *args: (2, 2)):
            idx, dist = knn(x, k=2, batch_size=2, use_float64=True)
        self.assertEqual(idx[0, 1], 2)

    def test_invalid_precision(self):
        with self.assertRaisesRegex(ValueError, "boolean"):
            knn(np.ones((3, 1)), k=1, batch_size=2, use_float64="false")

    def test_invalid_width(self):
        with self.assertRaisesRegex(ValueError, "positive"):
            knn(np.ones((3, 1)), k=0, batch_size=2, device="cpu")
