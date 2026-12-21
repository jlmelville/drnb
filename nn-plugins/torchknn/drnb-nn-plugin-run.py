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


def _batch_neighbors(
    x: torch.Tensor, start: int, end: int, k: int, metric: str
) -> tuple[torch.Tensor, torch.Tensor]:
    batch = x[start:end]
    if metric == "cosine":
        distances = (batch @ x.T).clamp_(-1, 1).neg_().add_(1)
    else:
        # The squared-norm identity can lose the entire distance between close
        # points. cdist also uses that identity by default for larger batches.
        distances = torch.cdist(
            batch, x, p=2, compute_mode="donot_use_mm_for_euclid_dist"
        )

    # Reserve a slot for self even when more than k points coincide.
    distances[:, start:end].fill_diagonal_(-1)
    values, indices = distances.topk(k, largest=False, sorted=True)
    values[:, 0] = 0
    return indices, values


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
    log(f"[torchknn] Using device: {device}, dtype: {dtype}")
    x = torch.as_tensor(data, dtype=dtype, device=device)
    if metric == "cosine":
        x = F.normalize(x, p=2, dim=1, eps=1e-12)

    indices = np.empty((n, k), dtype=np.int64)
    distances = np.empty((n, k), dtype=np.float32)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        idx, dist = _batch_neighbors(x, start, end, k, metric)
        indices[start:end] = idx.cpu().numpy()
        distances[start:end] = dist.cpu().numpy()
    return indices, distances


def _handler(req: NNPluginRequest) -> dict:
    params = req.params or {}
    log(f"[torchknn] params={summarize_params(params)}")

    x_path = resolve_x_path(req)
    X = np.load(x_path, allow_pickle=False)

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
