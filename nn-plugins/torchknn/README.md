# TorchKNN

By default, new Euclidean and cosine searches with `method="exact"` try a prepared TorchKNN
runner first, then Faiss if enabled, then the built-in backends. Set
`DRNB_NN_PREFER_FAISS=true` to try Faiss first. Existing graphs remain reusable.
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

- `euclidean` ranks neighbors in float64. MPS uses the CPU for this step.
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

For float32 Euclidean data, MPS and CUDA can use matrix multiplication to rule out distant
points. The runner centers a screening copy and computes conservative lower bounds in groups
of features. For a requested width of `k` including self, it keeps `k + 64` candidates and
the next lower bound from a single screening pass.

The runner first measures `k + 8` distances directly in double precision on the original
coordinates. If an excluded point could beat the current kth neighbor, it measures the
remaining 56 candidates for that query and updates the ranking. Only queries whose cutoff
is still uncertain need a full scan of the reference block. Tight clusters can therefore
take longer.

On Apple silicon, Metal scores the next batch while the CPU selects candidates and measures
distances for the current batch. The runner waits for each score transfer to finish before
reading it. For small blocks or inputs that cannot use screening, the CPU computes distances
directly. This avoids a Metal temporary with one value per query, reference point and feature.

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
matrix. Screening budgets for both coordinate copies, pairwise scores or distances, and a
bounded workspace for gathering candidates. On MPS the budget also includes the next batch's
float32 scores on Metal and their host copy, even if the current batch needs a full retry.

CUDA searches use a budget of three quarters of the free device memory at startup. MPS
Euclidean searches use the same fraction of the recommended Metal working set remaining
after subtracting live tensor allocations. The runner reduces the query batch when necessary.
If the reference matrix itself is too large, it searches successive blocks and merges their
nearest neighbors before rounding distances. The runner logs the selected query and reference
counts. Other processes can still use memory after startup. Reduce `batch_size` further if the
GPU is shared.

The runner memory-maps the input and keeps the selected neighbors in host RAM. Host storage
for results scales with the number of rows times the requested width. CPU searches and MPS
cosine searches use the whole reference matrix. Batching limits temporary storage, but the
total search work remains quadratic in the number of points. For large, low-dimensional
datasets, also time an exact CPU k-d tree on representative queries.

## Test the plugin

From this directory, run the following command in the plugin environment. It also checks
CUDA and MPS when available.

```sh
uv run --locked python -m unittest discover -s tests
```
