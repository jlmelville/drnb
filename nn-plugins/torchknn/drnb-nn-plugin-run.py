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

_INITIAL_EXTRA = 8
_MAX_EXTRA = 64
_TILE = 128
_MPS_TILE = 1024
_GATHER_BYTES = 128 * 1024**2
_MAX_NORM2 = torch.finfo(torch.float32).max / 8
_BYTE_TILE = 256


def _byte_valued(data: np.ndarray) -> bool:
    """Check stored coordinates exactly, including images saved as float32."""
    if data.dtype == np.uint8:
        return True
    if data.dtype.kind not in "biuf":
        return False
    for part in np.nditer(data, flags=["external_loop", "buffered"], buffersize=2**20):
        if not (part.min() >= 0 and part.max() <= 255):
            return False
        if part.dtype.kind == "f" and not np.array_equal(part, np.rint(part)):
            return False
    return True


def _byte_rows(data: np.ndarray, device: str) -> torch.Tensor:
    """Pack one reference or query block without a full second host copy."""
    result = torch.empty(data.shape, dtype=torch.uint8, device=device)
    step = max(1, _GATHER_BYTES // data.shape[1])
    for start in range(0, len(data), step):
        rows = np.ascontiguousarray(data[start : start + step], dtype=np.uint8)
        result[start : start + step].copy_(torch.from_numpy(rows))
    return result


def _byte_norms(x: torch.Tensor) -> torch.Tensor:
    norms = torch.zeros(len(x), dtype=torch.float64, device=x.device)
    for tile in x.split(_BYTE_TILE, dim=1):
        norms.add_(tile.float().square_().sum(dim=1))
    return norms


def _byte_squared_distances(
    batch: torch.Tensor, reference: torch.Tensor, norms: torch.Tensor
) -> torch.Tensor:
    # Every partial sum is an integer at most 256 * 255**2 < 2**24.
    # Combine tiles and subtract the common terms only in double precision.
    squared = norms.expand(len(batch), -1).clone()
    for start in range(0, reference.shape[1], _BYTE_TILE):
        cols = slice(start, start + _BYTE_TILE)
        squared.add_(batch[:, cols].float() @ reference[:, cols].float().T, alpha=-2)
    return squared.add_(_byte_norms(batch)[:, None])


def _block_sizes(
    n: int,
    features: int,
    k: int,
    batch_size: int,
    dtype: torch.dtype,
    metric: str,
    device: str,
    screen: bool = False,
    packed: bool = False,
) -> tuple[int, int]:
    """Return query and reference row limits, keeping headroom for workspaces."""
    queries = min(n, batch_size)
    backend = torch.device(device).type
    if backend == "cuda":
        free, _ = torch.cuda.mem_get_info(device)
    elif backend == "mps" and metric == "euclidean":
        free = torch.mps.recommended_max_memory() - torch.mps.current_allocated_memory()
    else:
        return queries, n

    budget = free * 3 // 4
    row = max(1, features) * dtype.itemsize
    pair = dtype.itemsize
    if packed:
        # Packed coordinates, one expanded tile and a squared norm per row.
        row = features + 4 * min(features, _BYTE_TILE) + 8
        pair = 8 + 4  # Double accumulator and the current float32 product.
    if metric == "cosine":
        row *= 2  # Normalization temporarily holds the original and normalized block.
    if screen:
        # Float32 screening copy and norm alongside the float64 coordinates.
        row += 4 * (features + 1)
        if backend == "mps":
            # While the CPU retries a whole batch, Metal may be producing
            # the next score matrix and copying it to the host.
            pair += 2 * torch.float32.itemsize
        budget -= _GATHER_BYTES
        if budget <= 0:
            raise ValueError(
                f"Insufficient free {backend.upper()} memory for candidate screening"
            )

    # Prefer a resident database. Otherwise share the budget between a reference
    # block and the queries, their pairwise distances and top-k candidates.
    # Each candidate has an int64 index and a distance of at most eight bytes.
    candidates = 16 * k
    if screen:
        # Allow for the shortlist and both rankings if every query expands.
        candidates += 48 * (k + _MAX_EXTRA + 1)
    references = n
    if n * row + n * pair + candidates > budget:
        references = min(n, budget // (2 * row))
    per_query = references * pair + candidates
    if packed:
        per_query += 4 * min(features, _BYTE_TILE) + 8
    if references < n:
        # Allow for the previous top-k, concatenation and selection buffers.
        per_query += row + 5 * candidates
        if screen and backend == "mps":
            per_query += row  # The next query batch is also resident.
    queries = min(queries, (budget - references * row) // per_query)
    if min(queries, references) < 1:
        raise ValueError(
            f"Insufficient free {backend.upper()} memory for one query and reference"
        )
    return queries, references


def _direct(batch: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    # cdist defaults to the squared-norm identity for larger batches, which
    # can lose the entire distance between points with a common offset.
    return torch.cdist(
        batch, reference, p=2, compute_mode="donot_use_mm_for_euclid_dist"
    )


def _screening_inputs(
    x: torch.Tensor, center: torch.Tensor, tile_size: int = _TILE
) -> tuple[torch.Tensor, torch.Tensor]:
    # A common offset can make every cutoff ambiguous. Translate only the
    # screening copy, retaining the original coordinates for direct distances.
    d = x.shape[1]
    shifted = torch.sub(x, center, out=torch.empty_like(x, dtype=torch.float32))
    # vector_norm(dtype=float64) materializes a converted copy.
    step = _GATHER_BYTES // (d * 8)
    norms = torch.cat(
        [
            torch.linalg.vector_norm(part, dim=1, dtype=torch.float64)
            for part in shifted.split(step)
        ]
    )
    # Each dot product term passes through at most one tile reduction and
    # the sum over tiles. Allow twice the unit roundoff per operation and
    # headroom for centering, casting, norm rounding and the final addition. Since
    # 2 sum |x_i y_i| <= ||x||² + ||y||², discounting both squared norms
    # gives a lower bound on the squared distance, even near cancellation.
    depth = min(d, tile_size) + (d + tile_size - 1) // tile_size
    eps = torch.finfo(torch.float32).eps
    return shifted, norms.square_().mul_(1 - (depth + 8) * eps)


def _screening_scores(
    batch: torch.Tensor,
    center: torch.Tensor,
    screen: torch.Tensor,
    norms: torch.Tensor,
    tile_size: int = _TILE,
) -> tuple[torch.Tensor, torch.Tensor]:
    query, query_norms = _screening_inputs(batch, center, tile_size)
    query = query.to(screen.device)
    scores = torch.addmm(norms, query[:, :tile_size], screen[:, :tile_size].T, alpha=-2)
    for start in range(tile_size, query.shape[1], tile_size):
        tile = slice(start, start + tile_size)
        scores.addmm_(query[:, tile], screen[:, tile].T, alpha=-2)
    # MPS callers synchronize before reading the host copy. CUDA keeps
    # the scores on the same device for selection.
    return scores.to(batch.device, non_blocking=True), query_norms


def _screening_candidates(
    scores: torch.Tensor, offset: int, k: int
) -> tuple[torch.Tensor, torch.Tensor]:
    scores.diagonal(offset=offset).fill_(-torch.inf)
    # Keep one extra lower bound to certify the widest shortlist.
    return scores.topk(k + _MAX_EXTRA + 1, largest=False)


def _candidate_distances(
    batch: torch.Tensor,
    reference: torch.Tensor,
    ids: torch.Tensor,
) -> torch.Tensor:
    width = ids.shape[1]
    distances = batch.new_empty(ids.shape)
    # Bound the temporary gather even for tens of thousands of features.
    step = _GATHER_BYTES // (width * reference.shape[1] * reference.element_size())
    for start in range(0, len(batch), step):
        rows = slice(start, start + step)
        selected = reference.index_select(0, ids[rows].flatten()).view(
            -1, width, reference.shape[1]
        )
        distances[rows] = _direct(batch[rows, None], selected).squeeze(1)
        del selected
    return distances


def _uncertain_rows(
    kth: torch.Tensor,
    first_excluded: torch.Tensor,
    query_norms: torch.Tensor,
    features: int,
) -> torch.Tensor:
    # Add the constant query term to the first excluded lower bound and
    # allow for underflow. No later point can beat a certified kth distance.
    cutoff = first_excluded.double() + query_norms
    cutoff -= 8 * features * torch.finfo(torch.float32).tiny
    safe = (query_norms < _MAX_NORM2) & ((kth <= 0) | (kth.square() <= cutoff))
    return (~safe).nonzero().flatten()


def _refine_neighbors(
    batch: torch.Tensor,
    reference: torch.Tensor,
    offset: int,
    k: int,
    query_norms: torch.Tensor,
    bounds: torch.Tensor,
    ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    width = k + _INITIAL_EXTRA
    self_ids = torch.arange(len(batch), device=batch.device) + offset
    first = ids[:, :width]
    distances = _candidate_distances(batch, reference, first)
    distances.masked_fill_(first == self_ids[:, None], -1)
    values, order = distances.topk(k, largest=False)
    idx = first.gather(1, order)
    del order
    retry = _uncertain_rows(
        values[:, -1], bounds[:, width], query_norms, batch.shape[1]
    )

    if len(retry):
        # Reuse the measured prefix, including the self sentinel. Only the
        # newly admitted candidates need distances, and only for these rows.
        extra = _candidate_distances(batch[retry], reference, ids[retry, width:-1])
        extended = torch.cat((distances[retry], extra), dim=1)
        del distances, extra
        best, order = extended.topk(k, largest=False)
        del extended
        values[retry] = best
        idx[retry] = ids[retry[:, None], order]
        uncertain = _uncertain_rows(
            best[:, -1], bounds[retry, -1], query_norms[retry], batch.shape[1]
        )
        retry = retry[uncertain]

    # Search the whole reference block only if the wider cutoff is still uncertain.
    if len(retry):
        full = _direct(batch[retry], reference)
        own = self_ids[retry]
        valid = (own >= 0) & (own < len(reference))
        full[valid, own[valid]] = -1
        values[retry], idx[retry] = full.topk(k, largest=False)
    return values, idx


def _batch_neighbors(
    batch: torch.Tensor,
    reference: torch.Tensor,
    offset: int,
    k: int,
    metric: str,
    byte_norms: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if metric == "cosine":
        distances = (batch @ reference.T).clamp_(-1, 1).neg_().add_(1)
    elif byte_norms is not None:
        distances = _byte_squared_distances(batch, reference, byte_norms)
    else:
        distances = _direct(batch, reference)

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
    features = data.shape[1]
    can_multiply = (
        backend in ("cuda", "mps")
        and metric == "euclidean"
        and not double
        and not torch.is_autocast_enabled(backend)
        and torch.get_float32_matmul_precision() == "highest"
    )
    packed = can_multiply and backend == "cuda" and features > 0 and _byte_valued(data)
    screen = (
        can_multiply
        and not packed
        and n > k + _MAX_EXTRA
        and 0 < (k + _MAX_EXTRA) * features * 8 <= _GATHER_BYTES
    )
    # Direct cdist on MPS expands a queries x references x features temporary.
    # Use Metal for the float32 products only. Keep top-k, direct distances
    # and uncertain-cutoff retries on the CPU, which also supports float64.
    hybrid = backend == "mps" and metric == "euclidean"
    rank_device = "cpu" if hybrid else device
    tile_size = _MPS_TILE if hybrid else _TILE
    if metric == "euclidean":
        double = True
    dtype = torch.float64 if double else torch.float32
    batch_size, block = _block_sizes(
        n, features, k, batch_size, dtype, metric, device, screen, packed
    )
    log(
        f"[torchknn] device={device}, ranking={rank_device}, dtype={dtype}, "
        f"queries={batch_size}, references={block}, packed={packed}, screen={screen}"
    )

    def load_rows(start: int, end: int) -> torch.Tensor:
        if packed:
            return _byte_rows(data[start:end], device)
        rows = np.ascontiguousarray(data[start:end])
        x = torch.as_tensor(rows, dtype=dtype, device=rank_device)
        return F.normalize(x, p=2, dim=1, eps=1e-12) if metric == "cosine" else x

    def prepare_batch(
        start: int,
        reference: torch.Tensor,
        screening: tuple[torch.Tensor, torch.Tensor, torch.Tensor, int] | None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        end = start + batch_size
        batch = reference[start:end] if block == n else load_rows(start, end)
        if screening is None:
            return batch, None
        return batch, _screening_scores(batch, *screening)

    # Keep the running top-k on the host. Rounding partial distances to the
    # protocol dtype before the final merge can change the winning indices.
    indices = torch.empty((n, k), dtype=torch.int64, device="cpu")
    result_dtype = dtype if block < n else torch.float32
    distances = torch.empty((n, k), dtype=result_dtype, device="cpu")
    for base in range(0, n, block):
        reference = load_rows(base, base + block)
        byte_norms = _byte_norms(reference) if packed else None
        screening = None
        if screen and len(reference) > k + _MAX_EXTRA:
            center = reference.mean(dim=0)
            points, norms = _screening_inputs(reference, center, tile_size)
            if norms.max() < _MAX_NORM2:
                screening = (
                    center,
                    points.to(device),
                    norms.float().to(device),
                    tile_size,
                )
            del points, norms
        # Keep at most one MPS batch in flight. Finish its host copy before
        # submitting the next batch so CPU selection never waits for both.
        pending = None
        if hybrid and screening is not None:
            pending = prepare_batch(0, reference, screening)
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            if pending is None:
                batch, scored = prepare_batch(start, reference, screening)
            else:
                torch.mps.synchronize()
                batch, scored = pending
                pending = prepare_batch(end, reference, screening) if end < n else None
            if scored is None:
                values, idx = _batch_neighbors(
                    batch, reference, start - base, k, metric, byte_norms
                )
            else:
                scores, query_norms = scored
                bounds, ids = _screening_candidates(scores, start - base, k)
                del scores, scored  # Release the matrix before any full retry.
                values, idx = _refine_neighbors(
                    batch, reference, start - base, k, query_norms, bounds, ids
                )
            if base:
                idx += base
                prev = min(base, k)
                old_dist = distances[start:end, :prev].to(rank_device)
                old_idx = indices[start:end, :prev].to(rank_device)
                candidates = torch.cat((old_dist, values), dim=1)
                values, order = candidates.topk(
                    min(k, candidates.shape[1]), largest=False
                )
                idx = torch.cat((old_idx, idx), dim=1).gather(1, order)
            if packed and base + block >= n:
                # Rank exact squares across all blocks. Only the final winners
                # need square roots, and self is now guaranteed to be first.
                values[:, 0] = 0
                values.sqrt_()
            indices[start:end, : idx.shape[1]] = idx
            distances[start:end, : values.shape[1]] = values
        del reference, screening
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
