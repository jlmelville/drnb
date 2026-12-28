# Environment Variables

These are the `DRNB_` environment variables a user can set to change runtime behavior. Anything not listed here is internal and used only for inter-process communication between the host and plugins.

| Variable | Default | What it does / when to set it |
| --- | --- | --- |
| `DRNB_HOME` | No default | Existing directory for datasets and results, e.g. `export DRNB_HOME=~/drnb-data`. Set this when working with saved data unless you pass the home explicitly. To [share a home](shared-data.md), set the path separately on each computer. |
| `DRNB_PLUGIN_KEEP_TMP` | `false` | Keep each plugin workspace instead of deleting it after a run. Set to `1` when debugging plugin outputs or inspecting the serialized request/inputs. Useful for debugging. |
| `DRNB_PLUGIN_SANDBOX_INPUTS` | `false` | Copy inputs into the plugin workspace instead of letting plugins read from data under `DRNB_HOME`. Possibly helpful if you are debugging an embedding method or need to copy everything somewhere else for closer examination. |
| `DRNB_PLUGINS_ROOT` | `plugins` in the checkout | Directory containing a local `plugins.toml` with [embedding plugin overrides](#local-plugin-overrides). |
| `DRNB_NN_PLUGINS_ROOT` | `nn-plugins` in the checkout | Directory containing a local `plugins.toml` with [nearest-neighbor plugin overrides](#local-plugin-overrides). |
| `DRNB_NN_PLUGIN_KEEP_TMP` | `false` | Keep each NN plugin workspace instead of deleting it after a run. Useful for debugging plugin inputs/outputs. |
| `DRNB_NN_FAISS` | `true` | Set to `false` to skip FAISS in automatic searches. Explicit FAISS searches report that it is disabled. |
| `DRNB_NN_PREFER_FAISS` | `false` | Try Faiss before TorchKNN for new exact Euclidean and cosine searches. `DRNB_NN_FAISS=false` still disables Faiss. |
| `DRNB_NN_PLUGIN_SANDBOX_INPUTS` | `false` | Copy NN plugin inputs into the workspace instead of reading data in place (zero-copy). Helpful when debugging or isolating runs. |
| `DRNB_LOG_PLAIN` | `false` | Disable rich/colored logging and emit plain text. No real reason to change this. This is used by the core of drnb in all subprocesses to avoid accidentally coloring already colored output. |

Boolean flags accept the usual truthy strings (`1`, `true`, `yes`, `on`, case-insensitive); use `0`, `false`, or leave unset to disable.

## Local plugin overrides

To run FAISS with a separate Python environment, set `DRNB_NN_PLUGINS_ROOT` to a directory
outside the checkout and put just this entry in its `plugins.toml`. Substitute the path to
your interpreter.

```toml
[plugins.faiss]
runner = "/opt/faiss/bin/python drnb-nn-plugin-run.py"
```

drnb runs this command in the checkout's `nn-plugins/faiss` folder. Annoy, HNSW, TorchKNN
and any future registrations come from the checkout.

For embedding plugins, set `DRNB_PLUGINS_ROOT` to a separate directory. To change only the
CNE runner, put this entry in that directory's `plugins.toml`.

```toml
[plugins.cne]
runner = "/opt/cne/bin/python drnb-plugin-run.py"
```

The [CNE guide](../plugins/cne/README.md#select-a-cuda-toolkit-for-cne-on-linux-or-wsl)
shows how to select a CUDA toolkit just for that process.

drnb matches method names case-insensitively. A local entry overrides only the fields it sets.
Omit `folder` or `runner` to inherit the checkout value. A relative `folder` is resolved
against the directory containing the file that declares it. For a new local method, the folder
defaults to the method name.

The host appends `--method` and `--request` to the runner command and launches it directly.
Use absolute paths for executables outside `PATH`. The runner command has no shell to expand
`~` or `$HOME`.

Set the variables before starting Python. Restart the process or notebook kernel after editing
a registry. An explicitly configured directory must contain a valid `plugins.toml`.
