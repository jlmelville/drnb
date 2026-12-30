# NN Plugin Runner Protocol

This document describes the contract between `drnb` (the host) and every nearest-neighbor (NN) plugin runner. The host writes a JSON request in a temporary workspace. The plugin writes its outputs and a final JSON response, and the host loads the result.

Read `input.x_path` with `np.load(..., allow_pickle=False)`. Both kinds of
plugin use the same [feature file rules](plugin-protocol.md#feature-files).
For NN plugins, `use_sandbox_copies` is true whenever the host stages the matrix.

## Location

The nearest neighbor plugins all live under the `nn-plugins` folder. The SDK that supports the
protocol for sharing data between a plugin and the drnb core is in `nn-plugin-sdks`. SDK package
names carry the supported Python minor version, e.g. `drnb-nn-plugin-sdk-312` is for Python 3.12
and `drnb-nn-plugin-sdk-313` is for Python 3.13. This allows the drnb core and the plugins to vary
the version of Python they support.

See the [maintenance guide](maintenance.md) for the workspace matrix, Python and lockfile
policies, and [how to pick up SDK edits](maintenance.md#editing-plugin-sdks).

## Request layout

`ExternalNeighbors` writes a JSON request file alongside the serialized inputs in a temporary workspace. The payload mirrors `drnb_nn_plugin_sdk.protocol.NNPluginRequest` and contains:

- `protocol_version`: currently `1`. Plugins must validate this integer before doing any work.
- `method`: registry key for the NN method (e.g., `annoy`). No `-plugin` suffix in steady state.
- `metric`: distance metric string. Must match the core/in-process naming (e.g., `euclidean`, `cosine`).
- `n_neighbors`: exact number of columns to return, including the self slot. The host
  already reserves that slot and removes it for callers requesting only other points.
  Return distances in the requested units. Both `euclidean` and `l2` mean Euclidean
  distance, so take the square root if the backend returns squared distances.
- `params`: method parameters (JSON primitives only) using the same names/defaults as the in-process implementation.
- `input.x_path`: required feature matrix path. Absolute paths are provided. No other inputs are required for NN plugins.
- `options`: flags such as `use_sandbox_copies` (default: false) and `keep_temps`.
- `output.result_path`: where the plugin must write its `.npz` result (containing `idx` and `dist`).
- `output.response_path`: where the plugin must write the final JSON response.

## Plugin responsibilities

1. Read the request JSON, either manually or via `drnb_nn_plugin_sdk.helpers.runner.run_nn_plugin`, which loads the request and dispatches to the handler.
2. Compute nearest neighbors using only the inputs and parameters provided. Do not import `drnb` core modules.
3. Write a compressed `.npz` to `req.output.result_path` containing:
   - `idx`: neighbor indices as int32
   - `dist`: neighbor distances as float32 (always present for now)
4. Write the final JSON response to `req.output.response_path`, e.g. `{"ok": true, "result_npz": "<path>"}` or `{"ok": false, "message": "..."}`. `helpers.results.save_neighbors_npz` returns a ready response dict; `helpers.results.write_response_json` persists it.
5. Print diagnostics freely to stdout/stderr; the host streams both pipes with prefixes so users can trace plugin output.

## Host expectations

Automatic searches (`exact` and `approximate`) use the Python interpreter in each plugin's
existing `.venv`. They skip uninstalled plugins and can try the next backend if a runner fails.
Run `uv sync --locked` in the plugin directory to prepare or update that environment.
An explicitly named plugin uses `uv run --locked` and reports a failure to the caller.
A custom runner in `plugins.toml` takes precedence in either case.

The host launches the runner in the plugin directory with `--method <name> --request <path>`.
It reads `output.response_path` and loads the result arrays from the returned `result_npz` path.
The cache records the backend that produced the result. The brute-force `pynndescentbf`
backend is exact. The graph search `pynndescent` is approximate.

## Comparing PyNNDescent versions

Use `calculate_neighbors` to build fresh graphs on the same dense feature
matrix `x`. Change only the method name to switch between the host version
and the optional Python 3.13 plugin. To prepare it ahead of time, run
`uv sync --locked --project nn-plugins/pynndescent0.7.0` from the checkout.

```python
from drnb.neighbors.compute import calculate_neighbors

options = {"random_state": 720, "n_jobs": 1}
for method in ("pynndescent", "pynndescent0.7.0"):
    graph = calculate_neighbors(x, 30, method=method, method_kwds=options)
    peers = graph.peers()
    print(method, peers.idx[0], peers.require_distances()[0])
```

Width 30 includes self, leaving 29 peers. For 30 other rows, pass
`include_self=False` and use the returned graph directly. Both methods use
the same drnb defaults and accept JSON-compatible search options. Each
plugin call starts a separate process, so its elapsed time includes startup.

With `metric="cosine"`, PyNNDescent 0.7.0 and 0.8.2 can report distance 1
for all negative similarities. Use `method="sklearn"` for exact cosine
distances if your neighborhood extends into that range.

For named datasets, `get_neighbors` reuses a saved graph even with
`cache=False`, which only disables writes. Cache keys omit search options
and unversioned `pynndescent` files can predate the current host version.
Only explicit `pynndescent0.7.0` requests use the plugin or its
`*.comparison.pynndescent0-7-0.*` files. Automatic searches ignore both.

## Annoy cosine caches

For `metric="cosine"`, Annoy searches by angular distance. The runner squares that
distance and divides by two to return cosine distance. The order of neighbors is
unchanged for a given search. The host requires `"distance_metric": "cosine"` in
the Annoy response when requesting these distances, so an older runner cannot
populate the corrected cache.

- Older `*.cosine.approximate.annoy.*` files can supply neighbor IDs alone.
  Their distances are ignored, including when passing files to embedding plugins.
- New pairs use `*.cosine.approximate.annoy-v2.idx.npy` and the matching
  `.dist.npy` file. The same distinction applies to CSV, NPZ and pickle.
  Request `method="annoy"` as before. Keep the old files intact.

Update each checkout, including WSL, and restart Python or the notebook kernel.
Check `DRNB_NN_PLUGINS_ROOT` and any custom runner in `plugins.toml`. In WSL,
use the Linux environment and [check the mounted data path](shared-data.md#set-the-path).
For an explicit search, drnb launches the bundled runner with `uv run --locked`.

To rebuild a missing pair, use the same prepared rows in the same order and the
original search settings. This example uses a private copy of the dataset in
`DRNB_HOME` and the default Annoy settings. The width includes the self column.

```python
from drnb.io import read_data
from drnb.neighbors.compute import get_neighbors

x = read_data("sample", as_numpy=True)
graph = get_neighbors("sample", 15, metric="cosine", method="annoy", data=x)
cached = get_neighbors("sample", 15, metric="cosine", method="annoy")
print(cached.info.dist_path)
```

A sufficiently wide corrected graph can already answer the request.
`cache=False` disables writes but still allows reads. For a shared graph,
let both files finish syncing before another machine reads them.

If an embedding used the old distances, refit it in a new experiment and rerun
its scores. Resuming a completed experiment can reuse the original coordinates.
If only a diagnostic used the distances, regenerate that diagnostic. An ID-only
score on unchanged coordinates and identical neighbor IDs is unaffected by the
unit change. No rebuild is needed for Euclidean graphs.

## Sample request (zero-copy)

  {
    "protocol": 1,
    "method": "annoy",
    "metric": "euclidean",
    "n_neighbors": 16,
    "params": {
      "n_trees": 50,
      "search_k": -1,
      "random_state": 42,
      "n_jobs": -1
    },
    "input": {
      "x_path": "/home/data/datasets/data/s1k-data.npy"
    },
    "options": {
      "keep_temps": false,
      "use_sandbox_copies": false
    },
    "output": {
      "result_path": "/tmp/drnb-annoy-XXXX/result.npz",
      "response_path": "/tmp/drnb-annoy-XXXX/response.json"
    }
  }

## Response examples

- Success: `{"ok": true, "result_npz": "/tmp/drnb-annoy-XXXX/result.npz"}`
- Error: `{"ok": false, "message": "annoy build failed"}`
