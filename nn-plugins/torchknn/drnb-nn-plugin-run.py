#!/usr/bin/env python
from __future__ import annotations

import numpy as np
import numpy.typing as npt
import torch
import torch.nn.functional as F
from drnb_nn_plugin_sdk.helpers.logging import log, summarize_params
from drnb_nn_plugin_sdk.helpers.paths import resolve_x_path
from drnb_nn_plugin_sdk.helpers.results import save_neighbors_npz
from drnb_nn_plugin_sdk.helpers.runner import run_nn_plugin
from drnb_nn_plugin_sdk.protocol import NNPluginRequest

TORCHKNN_METRICS = {
    "euclidean": "euclidean",
    "cosine": "cosine",
}

ArrayF32 = npt.NDArray[np.float32]
ArrayI64 = npt.NDArray[np.int64]


def _block_sizes(
    n: int,
    features: int,
    k: int,
    batch_size: int,
    dtype: torch.dtype,
    metric: str,
    device: str,
) -> tuple[int, int]:
    """Return query and reference row limits, keeping headroom for CUDA workspaces."""
    queries = min(n, batch_size)
    if torch.device(device).type != "cuda":
        return queries, n

    free, _ = torch.cuda.mem_get_info(device)
    budget = free * 3 // 4
    row = max(1, features) * dtype.itemsize
    if metric == "cosine":
        row *= 2  # Normalization temporarily holds the original and normalized block.

    # Prefer a resident database. Otherwise share the budget between a reference
    # block and the queries, their pairwise distances and top-k candidates.
    # Each candidate has an int64 index and a distance of at most eight bytes.
    candidates = 16 * k
    references = n
    if n * row + n * dtype.itemsize + candidates > budget:
        references = min(n, budget // (2 * row))
    per_query = references * dtype.itemsize + candidates
    if references < n:
        # Allow for the previous top-k, concatenation and selection buffers.
        per_query += row + 5 * candidates
    queries = min(queries, (budget - references * row) // per_query)
    if min(queries, references) < 1:
        raise ValueError("Insufficient free CUDA memory for one query and reference")
    return queries, references


def _batch_neighbors(
    batch: torch.Tensor, reference: torch.Tensor, offset: int, k: int, metric: str
) -> tuple[torch.Tensor, torch.Tensor]:
    if metric == "cosine":
        distances = (batch @ reference.T).clamp_(-1, 1).neg_().add_(1)
    else:
        # The squared-norm identity can lose the entire distance between close
        # points. cdist also uses that identity by default for larger batches.
        distances = torch.cdist(
            batch, reference, p=2, compute_mode="donot_use_mm_for_euclid_dist"
        )

    # Keep self ahead of ties until all reference blocks have been merged.
    distances.diagonal(offset=offset).fill_(-1)
    return distances.topk(min(k, len(reference)), largest=False, sorted=True)


def exact_knn_pytorch_batched(
    data: np.ndarray,
    k: int,
    batch_size: int,
    device: str | None = None,
    metric: str = "euclidean",
    *,
    use_float64: bool = False,
) -> tuple[ArrayI64, ArrayF32]:
    """Search all rows in batches. The requested width includes self in column zero."""
    if data.ndim != 2:
        raise ValueError("Input must be a 2D array")
    n = len(data)
    if n == 0 or k < 1:
        raise ValueError("Neighbor search requires data and a positive width")
    k = min(k, n)
    if batch_size <= 0:
        raise ValueError("batch_size must be greater than 0")
    if metric not in TORCHKNN_METRICS:
        raise ValueError(f"Unsupported metric '{metric}' for torchknn")

    if not isinstance(use_float64, bool):
        raise ValueError("use_float64 must be a boolean")
    double = use_float64 or not np.can_cast(data.dtype, np.float32)
    if device is None:
        if not double and torch.backends.mps.is_available():
            device = "mps"
        elif torch.cuda.is_available():
            device = "cuda"
        else:
            device = "cpu"

    backend = torch.device(device).type
    if backend == "mps" and double:
        raise ValueError("Use CPU or CUDA for float64 neighbor searches")
    # The CPU kernel accumulates squared differences in the input dtype.
    if metric == "euclidean" and backend == "cpu":
        double = True
    dtype = torch.float64 if double else torch.float32
    batch_size, block = _block_sizes(
        n, data.shape[1], k, batch_size, dtype, metric, device
    )
    log(
        f"[torchknn] device={device}, dtype={dtype}, queries={batch_size}, references={block}"
    )

    def load_rows(start: int, end: int) -> torch.Tensor:
        rows = np.ascontiguousarray(data[start:end])
        x = torch.as_tensor(rows, dtype=dtype, device=device)
        return F.normalize(x, p=2, dim=1, eps=1e-12) if metric == "cosine" else x

    # Keep the running top-k on the host. Rounding partial distances to the
    # protocol dtype before the final merge can change the winning indices.
    indices = torch.empty((n, k), dtype=torch.int64, device="cpu")
    result_dtype = dtype if block < n else torch.float32
    distances = torch.empty((n, k), dtype=result_dtype, device="cpu")
    for base in range(0, n, block):
        reference = load_rows(base, base + block)
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            batch = reference[start:end] if block == n else load_rows(start, end)
            values, idx = _batch_neighbors(batch, reference, start - base, k, metric)
            if base:
                idx += base
                prev = min(base, k)
                old_dist = distances[start:end, :prev].to(device)
                old_idx = indices[start:end, :prev].to(device)
                candidates = torch.cat((old_dist, values), dim=1)
                values, order = candidates.topk(
                    min(k, candidates.shape[1]), largest=False
                )
                idx = torch.cat((old_idx, idx), dim=1).gather(1, order)
            indices[start:end, : idx.shape[1]] = idx
            distances[start:end, : values.shape[1]] = values
        del reference
    distances[:, 0] = 0
    return indices.numpy(), distances.float().numpy()


def _handler(req: NNPluginRequest) -> dict:
    params = req.params or {}
    log(f"[torchknn] params={summarize_params(params)}")

    x_path = resolve_x_path(req)
    # A private mapping gives torch a writable view without copying the host's
    # complete input or allowing writes to the original feature file.
    X = np.load(x_path, mmap_mode="c", allow_pickle=False)

    metric = req.metric
    n_neighbors = int(req.n_neighbors)

    indices, distances = exact_knn_pytorch_batched(
        X,
        k=n_neighbors,
        batch_size=int(params.get("batch_size", 1024)),
        device=params.get("device"),
        metric=metric,
        use_float64=params.get("use_float64", False),
    )

    result = save_neighbors_npz(req.output.result_path, indices, distances)  # type: ignore[arg-type]
    return result


if __name__ == "__main__":
    run_nn_plugin({"torchknn": _handler}, description="drnb TorchKNN NN plugin")
