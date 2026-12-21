# TorchKNN

For new Euclidean and cosine searches, `method="exact"` tries a prepared TorchKNN runner
first, then Faiss if enabled, then the built-in backends. Existing graphs remain reusable.
Automatic search uses an existing plugin environment or a configured runner. To prepare the
standard environment, run `uv sync --locked` in `nn-plugins/torchknn`. Faiss is optional.

Use `method="torchknn"` to require this backend and `device="cuda"` to require CUDA.
This example returns the query point followed by its 150 nearest neighbors.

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

- `euclidean` ranks neighbors in float64 on CPU and CUDA. MPS uses float32.
- `cosine` returns one minus the inner product of normalized rows. A zero vector has distance
  one to every other row.
- Column zero contains the query itself at distance zero, even when multiple rows coincide.
  Other ties can be returned in any order. Use `include_self=False` in `calculate_neighbors`
  to request only other points.

For Euclidean searches on CUDA, the runner checks whether every input value is an integer
from 0 through 255. Images saved as float32 qualify because float32 preserves every byte
value exactly. The check uses the features after preprocessing. A single fractional or
out-of-range value rules out this optimization. No rounding or rescaling is needed.

For qualifying inputs, the runner stores one byte per coordinate on the GPU. It computes
dot products and squared norms in tiles of at most 256 coordinates. Each partial sum is
at most `256 × 255² = 16,646,400`, below the exact integer limit of float32. The runner adds
these sums in float64 before computing Euclidean distances. Only the working tiles need
expansion to float32. The saved features and the graph format stay the same.

For other float32 Euclidean data, CUDA can use matrix multiplication to rule out distant points.
It centers a screening copy and computes conservative lower bounds in small groups of features.
It then measures the leading candidates directly in double precision on the original coordinates.
If the first excluded bound could beat the last selected neighbor, it checks every reference in
that block for the query. Tight clusters can therefore take longer. The extra candidates affect
speed only.

Both optimizations require full float32 matrix precision with autocast disabled. Float64
Euclidean inputs and `method_kwds={"use_float64": True}` use direct differences for every
pair. This is also a useful cross-check. Cosine keeps the input precision by default and
supports the same double-precision option. Distances are stored as float32 after ranking, so
two different distances may look equal in the result.

## Device and memory

Omit `device` to select MPS for float32 inputs when available, then CUDA, then CPU. You can
also request `"cpu"`, `"cuda"` or `"mps"` explicitly. Use CPU or CUDA for float64 input.

`batch_size` is the maximum number of queries per batch. At the default of 1,024, a search
against one million reference points could need 7.6 GiB just for a double-precision distance
matrix. CUDA screening budgets for both coordinate copies, two float32 score buffers or one
float64 distance buffer, and a bounded workspace for gathering candidates.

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
