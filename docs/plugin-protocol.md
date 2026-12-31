# Plugin Runner Protocol

This document describes the contract between `drnb` (the host) and every external
plugin runner. All plugins must follow these rules so
`src/drnb/plugins/external.py` can launch them safely.

## Location

The embedder plugins all live under the `plugins` folder. The SDK that supports the
protocol for sharing data between a plugin and the drnb core is in `plugin-sdks`. SDK package names
carry the supported Python minor version, e.g. `drnb-plugin-sdk-312` is for Python 3.12 and
`drnb-plugin-sdk-313` is for Python 3.13. This allows the drnb core and the plugins to vary the
version of Python they support.

See the [maintenance guide](maintenance.md) for the workspace matrix, Python and lockfile
policies, and [how to pick up SDK edits](maintenance.md#editing-plugin-sdks).

## Request layout

`ExternalEmbedder` writes a JSON request file alongside the serialized inputs in a
temporary workspace. The payload mirrors `drnb_plugin_sdk.protocol.PluginRequest`
and always contains:

- `protocol_version`: currently `1`. Plugins must validate this integer before doing any work.
- `method`: the registry key (e.g. `pacmap`, `tsne`). No `-plugin` suffix.
- `params`: the embedding parameters dictionary (JSON primitives only).
- `context`: metadata for logging; typically `dataset_name`, `embed_method_name` (matches `method`), optional `embed_method_variant`, `experiment_name`, and layout hints (`drnb_home`, `data_sub_dir`, `nn_sub_dir`, `triplet_sub_dir`).
- `input`: authoritative paths plugins must read:
  - `x_path`: required feature matrix path.
  - `init_path`: optional initialization path (may be `null`).
  - `neighbors`: optional precomputed KNN (`idx_path`, `dist_path`, either may be `null`).
- `options`: flags such as `use_precomputed_knn`. Current keys:
  - `keep_temps`: keep the temporary workspace on disk after the run.
  - `use_precomputed_knn`: when `true` and neighbor paths are provided, plugins should load them; the host sets this to `false` when no neighbor inputs are present.
  - `use_sandbox_copies` (default: false) copies inputs into the workspace; `input.*` points at those copies.
- `output.result_path`: where the plugin must write its `.npz` result.
- `output.response_path`: where the plugin must write the final JSON response.

### Feature files

Read `input.x_path` with `np.load(..., allow_pickle=False)`. The host reuses a
NumPy file when its shape, dtype and values in row order match the selected
matrix. Otherwise it writes the matrix once to the temporary workspace,
preserving its dtype. This also works for CSV and in-memory inputs. Staging
the features alone leaves the graph and initialization options unchanged.

For a runner such as [AnchorMap](../plugins/anchormap/README.md) that builds
its own neighbors and starting layout, set `features_only = true` in its
`plugins.toml` entry. The host skips graph preparation and rejects requests
to supply a graph or starting coordinates. This method can start a chain.
Later steps must accept coordinates from the preceding fit.

### Neighbor files

New automatic neighbor caches use paired NumPy files. The host offers plugins
only complete `.npy` index and distance pairs. It prefers exact graphs among
these pairs, then the widest graph. Column zero holds the point itself.
Load both arrays with `allow_pickle=False`.

For a prepared table, the host checks the ordered features against the
recorded input digest before offering its graph. If the rows differ or the
host cannot verify the table, the plugin gets no graph from that dataset.

The host still reads legacy pickle caches. If only legacy pairs are available,
it warns and starts the plugin without precomputed neighbors. To share an
existing graph with plugins, export the pair with `file_types=["npy"]`.

For t-SNE, `affinity="uniform", n_neighbors=15` means 15 peers per point,
excluding the point itself. The adapter takes the first 15 peers in stored
order from a usable graph. If the graph is missing, disabled, invalid or
too short, it computes the requested affinities from the features. A new
search can select different peers. For scalar perplexity, the default graph
width is three times the perplexity, capped at the number of other points.
Both affinity types support `symmetrize="mean"` and `"none"`. Only uniform
affinities support `"max"`.

For PyMDE, `n_neighbors` also counts peers. The runner takes that many from
each row and gives reciprocal pairs weight two. Omitting the count uses
PyMDE's default of 5 to 15 peers, capped at the number of other points.
An unusable or undersized cache, an explicit `knn_method` or a
`max_distance` limit sends the search to PyMDE with the original features.
A supplied initialization still applies. The supported names for
`repulsive_penalty` are `Log`, `InvPower` and `LogRatio` (case-insensitive).
Use JSON `null` to disable repulsion.

### TopOMetry projections

The runner requests one `projection_method` (default `"MAP"`) and uses
`multiscale=True` by default. Set `multiscale=False` for the single-time
scaffold. Leave `projection_methods` unset to keep the fit from generating
additional projections. The runner passes `cache` through to TopOMetry when
supplied. Earlier versions always
used the multiscale scaffold, even when the request specified `False`.

### t-SNE initialization and optimization

Use `initialization="pca"`, `"random"` or `"spectral"`. A supplied initialization
file takes precedence and must have two columns and one row per input point.
Both ordinary and annealed fits honor `initial_momentum` and `final_momentum`.

To anneal exaggeration, set `anneal_exaggeration` to the JSON boolean `true`.
The fixed and ramp phases each use `early_exaggeration_iter // 2` iterations.
Choose an even count to use the full budget. The ramp uses `anneal_momentum`,
which defaults to the final momentum. The last phase runs for `n_iter` iterations.
With precomputed distances, an annealed PCA start operates on the rows of
the distance matrix. Request `"spectral"` to initialize from the graph.

## Plugin responsibilities

1. Read the request JSON, either manually or via `drnb_plugin_sdk.helpers.runner`
   (`run_plugin` loads the request for you and passes a `PluginRequest` object to
   your handler).
2. Produce embeddings using **only** the serialized files and parameters in the
   request. Plugins must not import `drnb` core modules.
3. Write the result `.npz` to `req.output.result_path`. Use
   `drnb_plugin_sdk.helpers.results.save_result_npz` to store `coords` and
   optional `snap_*` arrays in a consistent format.
4. Write the final JSON response (e.g., `{"ok": true, "result_npz": ...}` or
   `{"ok": false, "message": ...}`) to `req.output.response_path`. Include a
   `version` payload describing the embedder library, e.g.
   `{"package": "pacmap", "version": "0.8.2"}`. Use the SDK helper
   `helpers.version.build_version_payload` (which relies on
   `importlib.metadata.version`) to avoid parsing lock files or pyproject tables.
   The helper `save_result_npz` accepts this payload via its `version` argument.
   The helper
   `drnb_plugin_sdk.helpers.results.write_response_json` handles this; it's
   called automatically when you use `helpers.runner.run_plugin`.
5. Emit diagnostic logging to stdout and/or stderr freely. The host streams both
   pipes into its log UI, so plugin authors can rely on standard `print` calls
   for progress updates.

## Host expectations

`ExternalEmbedder` uses `uv run --locked --color never --quiet` in the plugin
directory by default. A missing or stale lockfile stops the launch. Update
the plugin lock deliberately before trying again. A custom runner in
`plugins.toml` controls its own environment and lock policy.
The host strips `VIRTUAL_ENV` so uv selects the plugin's `.venv`. Stdout and stderr
are streamed into the host log with separate prefixes so users can tell where
each line originated. After the process exits, the host reads
`output.response_path` and loads the JSON payload. If the file is missing or
invalid, the run is treated as a fatal error. The host then loads the
`result_npz` path from the response via `numpy.load` to build the final
`EmbedResult`.

For a new fit, the experiment records the runner's distribution and version.
If the runner omits the report, both fields stay `unknown`. The host environment
can contain a different version of the same package. See
[the checkpoint format](experiment-checkpointing.md#manifest-v2) for saved chains.

## Recommended helpers

- `drnb_plugin_sdk.helpers.runner.run_plugin` – CLI boilerplate, request loading,
  uniform error handling.
- `drnb_plugin_sdk.helpers.logging.log` – emits stdout logs with flushing so
  plugin progress messages appear in the host log immediately.
- `drnb_plugin_sdk.helpers.results.save_result_npz` – writes coords/snapshots as
  float32 and returns the correct response dict.

Using these helpers keeps every plugin aligned with the protocol and avoids
copy/pasted serialization code.

### Sample request (zero-copy)

  {
    "protocol_version": 1,
    "method": "tsne",
    "params": {
      "dof": 0.7,
      "initialization": "spectral"
    },
    "context": {
      "dataset_name": "s1k",
      "embed_method_name": "tsne",
      "embed_method_variant": "",
      "drnb_home": "/home/data/datasets",
      "data_sub_dir": "data",
      "nn_sub_dir": "nn",
      "triplet_sub_dir": "triplets",
      "experiment_name": "pipeline-20251116234807"
    },
    "input": {
      "x_path": "/home/data/datasets/data/s1k-data.npy",
      "init_path": null,
      "neighbors": {
        "idx_path": "/home/data/datasets/nn/s1k.151.euclidean.exact.faiss.idx.npy",
        "dist_path": "/home/data/datasets/nn/s1k.151.euclidean.exact.faiss.dist.npy"
      }
    },
    "options": {
      "keep_temps": false,
      "use_precomputed_knn": true,
      "use_sandbox_copies": false
    },
    "output": {
      "result_path": "/tmp/drnb-tsne-XXXX/result.npz",
      "response_path": "/tmp/drnb-tsne-XXXX/response.json"
    }
  }

### Sample response with version metadata

  {
    "ok": true,
    "result_npz": "/tmp/drnb-tsne-XXXX/result.npz",
    "version": {
      "package": "openTSNE",
      "version": "1.0.0"
    }
  }

## Checking a plugin

Run the integration test through the host. Check both fields of
`result["version_info"]`. The distribution name can differ from the method
name, as with `openTSNE` above. A truthiness check accepts `"unknown"`, so
reject that value along with missing or empty versions. Compare an unexpected
version with the package installed in the plugin environment and its lockfile.

Register each workspace in `plugins.toml` and commit its `uv.lock`. Several
methods can share one workspace. Check the SDK and plugin jobs in
`.github/workflows/ci.yml` and the `uv` directories in `.github/dependabot.yml`.
The plugin job name selects `integration/test_<name>.py`. The SDK job checks
all dependent locks, including those of plugins that need manual testing.
Keep the historical UMAP environment frozen. Document new exceptions in the
[maintenance guide](maintenance.md#ci-scope) and the maintenance tests.

To check coverage and checkpoint behavior without installing the plugins, run

```sh
uv run --locked pytest tests/test_plugin_maintenance.py tests/test_install.py tests/test_version_info.py
```

## Exploring plugins via notebooks

Directly using plugin packages in the main drnb core is no longer possible, so if you like playing
with them directly, you will want to:

- activate the plugin virtual environment `source .venv/bin/activate` in the plugin folder
- `uv add ipykernel`
- register the env as kernel e.g. for PyMDE: `python -m ipykernel install --user --name drnb-pymde --display-name "drnb: PyMDE"`

You should then be able to pick the kernel from however you interact with notebooks (this should
work with e.g. VSCode notebook support too).
