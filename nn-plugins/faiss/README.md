# FAISS

Faiss is optional. New exact Euclidean and cosine searches prefer a prepared
[TorchKNN](../torchknn/README.md) runner. Use `method="faiss"` to request Faiss explicitly.
For Euclidean data with one to three coordinates, the runner uses direct CPU distances
even when `use_gpu=True`. This keeps tightly clustered points distinguishable when
float32 matrix products would round their distances to zero. Cosine and higher-dimensional
searches still use the GPU when requested and available.

Existing neighbor files are reused as saved. Recompute affected embedding-space
neighbors and scores if an earlier search collapsed nearby points into ties.
You can reuse the saved embedding coordinates.

The plugin declares its Python dependencies separately from Faiss. Choose a Faiss build
compatible with your Python version and hardware. For a new environment, run the following
commands from this directory, substituting the path to your wheel.

```bash
uv sync --locked
uv pip install /path/to/faiss.whl
uv run --no-sync python -c "import faiss; print(faiss.__version__)"
```

An exact environment sync can remove manually installed packages. To refresh the plugin's
declared dependencies while keeping a manual install, use `uv sync --locked --inexact`.

For a separately managed interpreter, set `DRNB_NN_PLUGINS_ROOT` to a directory outside the
checkout. Its [local registry](../../docs/environment-variables.md#local-plugin-overrides)
only needs a `[plugins.faiss]` entry with a `runner` that launches `drnb-nn-plugin-run.py`.
Omit `folder` to use the checkout's runner script. Other neighbor plugins follow the checkout.

With Faiss installed, run `uv run --no-sync python -m unittest discover -s tests`
from this directory to check the runner.
