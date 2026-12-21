# TorchKNN

TorchKNN performs an exhaustive nearest-neighbor search with PyTorch. Request it explicitly
when you want this backend. The following example returns the query point followed by its
150 nearest neighbors.

```python
from drnb.neighbors.compute import calculate_neighbors

neighbors = calculate_neighbors(
    X,
    method="torchknn",
    metric="euclidean",
    n_neighbors=151,
    method_kwds={"device": "cuda", "batch_size": 256},
)
```

## Distances and ties

- `euclidean` uses direct coordinate differences. This avoids subtracting nearly equal squared
  norms, which can change the selected neighbors for points with a large common offset. The
  direct calculation can be slower than matrix multiplication.
- `cosine` returns one minus the inner product of normalized rows. A zero vector has distance
  one to every other row.
- Column zero contains the query itself at distance zero, even when multiple rows coincide.
  Other ties can be returned in any order. Use `include_self=False` in `calculate_neighbors`
  to request only other points.

Exhaustive search still uses floating-point arithmetic. CUDA keeps float32 and float64 input
precision by default. For very close ties, set `method_kwds={"device": "cuda", "use_float64": True}`
to rank points in double precision without changing the input file. This doubles the space needed
for a float32 feature matrix and the distance batches. CPU Euclidean searches use float64 to limit
accumulation error on wide matrices. The plugin stores distances as float32 after ranking.

## Device and memory

Omit `device` to select MPS for float32 inputs when available, then CUDA, then CPU. You can
also request `"cpu"`, `"cuda"` or `"mps"` explicitly. Use CPU or CUDA for float64 input.

`batch_size` is the maximum number of queries per batch. At the default of 1,024, a search
against one million reference points would need about 3.8 GiB just for the float32 distance
matrix, or 7.6 GiB in double precision.

CUDA searches use a budget of three quarters of the free device memory at startup. The runner
reduces the query batch when necessary. If the reference matrix itself is too large, it searches
successive blocks and merges their nearest neighbors before rounding distances. The runner logs
the selected query and reference counts. Other processes can still use memory after startup.
Reduce `batch_size` further if the GPU is shared.

The runner memory-maps the input and keeps the selected neighbors in host RAM. Host storage
for results scales with the number of rows times the requested width. CPU and MPS searches
use the whole reference matrix. Batching limits temporary storage, but the total search work
remains quadratic in the number of points. For large, low-dimensional datasets, also time an
exact CPU k-d tree on representative queries.

## Test the plugin

From this directory, run the following command in the plugin environment. It also checks CUDA
when available.

```sh
uv run --locked python -m unittest discover -s tests
```
