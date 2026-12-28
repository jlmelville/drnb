# FAISS

Faiss is optional. New exact Euclidean and cosine searches prefer a prepared
[TorchKNN](../torchknn/README.md) runner by default. Set `DRNB_NN_PREFER_FAISS=true`
to try Faiss first and keep TorchKNN as a fallback. Use `method="faiss"` to require Faiss.

For Euclidean data with one to three coordinates, the runner uses direct CPU distances
even when `use_gpu=True`. This keeps tightly clustered points distinguishable when
float32 matrix products would round their distances to zero. In higher dimensions the
runner subtracts each feature's mean before indexing and querying. This reduces rounding
errors when points share a large offset. It leaves the source data untouched.
Cosine search normalizes the original rows without centering them. Both cosine and
higher-dimensional Euclidean searches use the GPU when requested and available.

Existing neighbor files are reused as saved. If rounding affected an earlier Euclidean
search, recompute that graph and any scores that depend on it. You can reuse the saved
coordinates for an embedding-space search. If the affected graph was an input to a
fit, rerun that fit with the corrected graph.

## Installation

On macOS, run `uv sync --locked` in this directory. It installs and keeps the locked
`faiss-cpu` package. The repository installer does the same.

On other platforms, choose a Faiss build compatible with your Python version and
hardware. For a new environment, run these commands here with the path to your wheel.

```bash
uv sync --locked
uv pip install /path/to/faiss.whl
uv run --no-sync python -c "import faiss; print(faiss.__version__)"
```

To refresh a manual installation, including GPU Faiss on WSL, use
`uv sync --locked --inexact`. A plain `uv sync` can remove the manual package.
Outside macOS, `scripts/install.sh` adds `--inexact` for this plugin and keeps its
environment even when you pass `--fresh`.

For a separately managed interpreter, set `DRNB_NN_PLUGINS_ROOT` to a directory outside the
checkout. Its [local registry](../../docs/environment-variables.md#local-plugin-overrides)
only needs a `[plugins.faiss]` entry with a `runner` that launches `drnb-nn-plugin-run.py`.
Omit `folder` to use the checkout's runner script. Other neighbor plugins follow the checkout.

With Faiss installed, run `uv run --no-sync python -m unittest discover -s tests`
from this directory to check the runner.
