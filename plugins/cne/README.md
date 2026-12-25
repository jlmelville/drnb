# Contrastive Neighbor-Embedding

By default drnb reuses exact Euclidean neighbor indices from the dataset's
`.npy` cache. Each point contributes its first `k` neighbors (default 15),
excluding itself. CNE trains on the undirected union of these links.
The `metric` parameter controls the loss, so even cosine loss uses this graph.

If the cache is missing or too short, CNE runs its own search. It uses
PyKeOps when CUDA and PyKeOps are available and Annoy otherwise. To request
that automatic choice even with a cache, use
`pl.embedder("cne", use_precomputed_knn=False)`. Setting `use_keops` in the
CNE parameters also bypasses the cache and explicitly selects PyKeOps
(`True`) or Annoy (`False`).

## Select a CUDA toolkit for CNE on Linux or WSL

CNE uses PyTorch for optimization and can use PyKeOps to compute exact neighbors.
These steps can use different CUDA libraries. On a WSL machine with a GTX 1080, PyTorch ran
successfully, but PyKeOps selected the CUDA 13.1 runtime compiler and failed with
`CUDA_ERROR_INVALID_IMAGE`. The installed CUDA 12.5 compiler supported that GPU.

Set `DRNB_PLUGINS_ROOT` to a directory outside the checkout. In that directory's
[`plugins.toml`](../../docs/environment-variables.md#local-plugin-overrides), set just the
CNE runner. Adapt the toolkit and cache paths to your installation. Use an absolute path to
`uv` if the process starting drnb cannot find it on `PATH`.

```toml
[plugins.cne]
runner = """
uv run --locked --quiet env
CUDA_HOME=/usr/local/cuda-12.5
LD_PRELOAD=/usr/local/cuda-12.5/lib64/libnvrtc.so.12
KEOPS_CACHE_FOLDER=/home/user/.cache/keops-cuda125
python drnb-plugin-run.py
"""
```

This runs in the checkout's `plugins/cne` directory. Only the CNE process gets the toolkit
settings. Give each toolkit a separate writable cache so PyKeOps compiles fresh kernels after
a switch. Restart Python or the notebook kernel before trying the new runner.

If the linker reports `cannot find -lnvrtc`, check that the toolkit includes the development
library `libnvrtc.so`. To skip PyKeOps, pass `use_keops=False` in the CNE parameters. This
uses Annoy for approximate neighbors and still allows CUDA optimization.
