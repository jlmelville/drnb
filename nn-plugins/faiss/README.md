# FAISS

Faiss is optional. New exact Euclidean and cosine searches prefer a prepared
[TorchKNN](../torchknn/README.md) runner. Use `method="faiss"` to request Faiss explicitly.
The GPU implementation is fast, but float32 roundoff can change distances and neighbor order
for nearby points.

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
