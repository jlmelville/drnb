# drnb

I use drnb to compare dimensionality reduction methods across datasets. I can prepare the data
once, reuse the same nearest neighbors and initialization where possible, then compare the
embeddings with plots and quality measures.

[Read the experiments](https://jlmelville.github.io/drnb/) or try a small example below.

## Installing

Some embedding methods and nearest-neighbor backends have conflicting dependencies. The core
project runs these plugins as subprocesses in their own Python environments.

### Setup

You will need [uv](https://docs.astral.sh/uv/) and Python version management through uv or
[pyenv](https://github.com/pyenv/pyenv). The root project targets Python 3.13. Some plugin
workspaces still use Python 3.12 or 3.10 while they remain isolated from the core runtime.

For the core package only, run:

```bash
uv sync --locked
```

This installs the core package and the Python 3.13 plugin SDK packages used by the host. It does
not install every external plugin environment.

For a full repository install, run:

```bash
./scripts/install.sh
```

The script installs the SDK workspaces and core package as strict steps, then installs embedder and
nearest-neighbor plugins as best effort. It uses checked-in lockfiles by default. A best-effort
plugin failure is reported in the final summary but does not abort the whole install, because some
plugins depend on native packages, old Python versions, GPU-specific PyTorch builds, or manual local
setup.

Use `./scripts/install.sh --reinstall pacmap` to reinstall a plugin and its SDK by plugin folder
name. Repeat `--reinstall <name>` to select more plugins, or use `--reinstall-all` for all of them.

On macOS, use `./scripts/install.sh -r annoy -r trimap -r cne` to repair existing Annoy builds.
The installer checks that Annoy returns enough distinct neighbors and rebuilds it once without
the cache if the check fails. Recompute any affected neighbor graphs before reusing them.

After editing an SDK without bumping its version, use `./scripts/install.sh --reinstall-sdk` to
refresh its copies in the core and plugin environments.

To deliberately refresh lockfiles during maintenance, use `./scripts/install.sh --refresh-locks`.

Useful development checks:

```bash
uv lock --check
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked ty check --error-on-warning src scripts tests integration
DRNB_HOME="$(mktemp -d)" uv run --locked pytest
```

See the [maintenance guide](docs/maintenance.md) for workspaces, dependency upgrades and CI,
and the [embedding](docs/plugin-protocol.md) and [nearest-neighbor](docs/nn-plugin-protocol.md)
protocols for the plugin runner contracts.

### Optional packages

#### Nearest neighbors

For new exact Euclidean and cosine searches, drnb tries a prepared
[TorchKNN](nn-plugins/torchknn/README.md) runner first. [Faiss](nn-plugins/faiss/README.md)
is optional. You can reuse saved neighbor graphs without installing either plugin.

#### ncvis

Currently does not work on ARM Macs. It is intentionally isolated on Python 3.10 with NumPy <2, so
it should not be treated as a required install on every machine.

## First embedding

Set [`DRNB_HOME`](docs/environment-variables.md) to an existing directory where drnb can write
datasets and results. To use the same collection on several computers, see
[Sharing datasets and experiments](docs/shared-data.md).

From the repository root, try PCA on scikit-learn's built-in Iris data with just the core
install. This example uses a temporary directory for one command.

```bash
DRNB_HOME="$(mktemp -d)" uv run --locked python - <<'PY'
from sklearn.datasets import load_iris
from drnb.embed.pipeline import embed

coords = embed(load_iris().data, method="pca")
print(coords.shape)  # (150, 2)
PY
```

## Documentation

### Generating synthetic data

Try `from drnb.synthetic import tree` and `x, target = tree()` to get a branching
dataset in memory. The [synthetic data guide](docs/synthetic.md) covers the
generators, their ground truth and how to pass both to the data pipeline.

### Editing notebooks

The root Ruff commands check Python modules and notebook cells together without
executing them. To lint and format just the Iris example, run

```bash
uv run --locked ruff check notebooks/data-pipeline/iris.ipynb
uv run --locked ruff format notebooks/data-pipeline/iris.ipynb
```

To format and lint tracked notebooks changed since `HEAD`, run
`uv run --locked python scripts/check_notebooks.py --format`. See the
[maintenance guide](docs/maintenance.md#checking-notebooks) for the pull request checks.

### Notebook dependencies

Ruff handles formatting outside the kernel. Older saved output can include cell timings
from `autotime`. You can run the examples without `autotime` or `lab_black`.

Check the imports and data sources before running an older notebook. The cells that
import these packages need them in the kernel, even when a plugin has its own copy.

| Notebook | Additional imports |
| --- | --- |
| `cytometry`, `galaxy10sdss`, `tomoradar` | `h5py` |
| `isofaces`, `shuttle` | `ncompress` |
| `cifar10act` | `torch`, `torchvision` |
| `do-hubs-hurt` | `openTSNE` |

Use a fresh `DRNB_HOME` when preparing data. The MNIST-1D, CIFAR-10 and
Galaxy10 SDSS notebooks check download hashes. Other sources can change.
The CIFAR-10 activation notebook requires trusted local weights. The Kazer
and Stuart sections of `scrna-dr2020` need local string labels in feature
row order. See the notes in those notebooks before running them.

### Rendered notebooks

The [published articles](https://jlmelville.github.io/drnb/) show saved results. Some older
notebooks use earlier APIs or extra packages. See [the site guide](docs/notebook-site.md)
for preview and publishing instructions.

### Importing data

For the walkthrough, point `DRNB_HOME` at a fresh directory before starting Jupyter.
Select the repository's `.venv` as your kernel and use the same home for all three notebooks.
Run [Iris](notebooks/data-pipeline/iris.ipynb) and [s1k](notebooks/data-pipeline/s1k.ipynb)
from the repository root or their notebook directory. Both save features, plot labels,
neighbors and triplets. If a dataset is already listed, these examples keep it as is.

`create_default_pipeline()` writes NumPy arrays for features, neighbors and triplets, and
Feather tables for labels. Use `create_default_pipeline(csv=True)` to also write CSV copies
of all four. Existing CSV files remain readable. Preparing a dataset without CSV leaves any
older CSV copies untouched.

`drnb.io.dataset.list_available_datasets(with_target=True)` lists datasets
with matching target files. It preserves dots in names, recognizes compressed
pickles (`.pkl.gz` and `.pkl.bz2`) and lists each dataset once across formats.

Supply one target row per original feature row. The pipeline checks the row count and
requested target columns before export. When it drops rows with missing features, it drops
the corresponding targets by position. Use Feather for mixed labels and row IDs. The NPY
writer rejects object arrays because reading them would require pickle.

`get_dataset_info()` and `get_available_dataset_info()` report the number of
selected target columns as `n_target_cols`. The saved `target_shape` includes
the original index columns so you can still identify each row. For older
records, the count is missing when the stored shape alone cannot distinguish
labels from index columns.

Keep a prepared CSV dataset with its `-pipeline.json` file. It records whether
the CSV includes a header and the numeric feature type. For older or standalone
files with ambiguous first rows, use `drnb.io.read_pandas_csv` with `header=0`
for column names or `header=None` for raw rows. Check the row count against
the original data before reusing a fit.

Neighbor graphs can be saved as NPY, NPZ, pickle or CSV. Include `"npy"` in
`file_types` for embedding plugins that read the graph directly.

Older Annoy cosine graphs contain angular distances. Update drnb and its Annoy runner
on each machine before rebuilding these graphs. See [Annoy cosine caches](docs/nn-plugin-protocol.md#annoy-cosine-caches)
for the file names and when to rerun an experiment.

Use the stored spelling of dataset, experiment and method names. On a case-insensitive
volume, names like `RP` and `rp` would write to the same directory. If an old experiment
has conflicting names, keep the original folder intact and rerun the comparison under
distinct names. Renaming a folder cannot recover overwritten results.

You can add graph widths or metrics to the same input. If the features or row order change,
use a new dataset name or refresh all saved graphs, triplets and labels together. The data
pipeline stages replacements of prepared datasets, so allow space for a second copy during
the write. Start a new experiment after changing the rows.

For numeric features prepared and embedded with this version, `exp.status()` shows
`input changed` when the data pipeline records different features or row order.
Resuming a completed fit warns and keeps the saved result. Restore the original
input before adding scores or plotting diagnostics from live data. To use the
changed rows, start a new experiment.

You can still read the original scores with `exp.to_df()` and plot the saved
coordinates with `plot_embedding(result["coords"])` offline. A `completed` status
describes the saved work. The check needs both input records and cannot detect
edits made outside the data pipeline.

Keep older experiments for reference. Before computing new scores or diagnostics
on saved coordinates, check that the original features and row order still match.
If you cannot establish that, prepare the data again and fit the methods you need
under a new experiment name.

To [add a score to a saved fit](docs/experiment-checkpointing.md#adding-a-score),
reopen the experiment, call `exp.add_evaluations(...)` and then `exp.run()`.
With the method and earlier evaluations unchanged, drnb keeps the coordinates
and existing scores. Editing or removing an evaluation can still trigger a refit.

When merging experiments, keep each fit's source folder available for missing scores
and diagnostics. Different inputs can produce identical projected coordinates.
`merge_experiments` therefore checks the original inputs before pooling scores for
the same method and dataset. If either fit lacks that record, pass
`assume_same_input=True` only after checking that the features and row order match.
This option cannot override different coordinates or a known input mismatch.
You can still compare separate methods side by side. `exp.to_df()` and `exp.plot()`
warn when methods shown for the same dataset have different recorded inputs.
Missing records alone are silent. Use `exp.plot(align=False)` if the rows do
not correspond across methods.

### Embedding

Use `create_pipeline(..., export="csv")` for tables or `export="npy"` for
NumPy arrays. Both formats put evaluation scores and implementation versions
in the accompanying JSON report. Use `Experiment` to save a fit you can resume.

Use `embedder("leopold", params={"metric": "cosine"})` to select cosine neighbors.
`ivhd` and `xvhd` use the neighbor IDs. `leopold` and `spacemap` also use their
distances. All four default to Euclidean neighbors.

`skmmds`, `sikmmds`, `rsikmmds`, `mrsikmmds` and `lcmmds` require Euclidean
distances (`euclidean` or `l2`) for consistency with sampled pairs and neighbors
recomputed after PCA. If you supply a graph without metric metadata, check that
its distances are Euclidean before fitting.

Use **Run All** in [Experiments](notebooks/basics/experiments.ipynb) to compare PCA and
random projection on Iris and s1k. Each run starts a new experiment, clears just its Iris
PCA result and resumes it. Keep the printed name to reopen the comparison in a new kernel.
To try the optional merge, prepare [Penguins](notebooks/data-pipeline/penguins.ipynb),
install the t-SNE plugin and set `run_penguins = True` in the final section.
See [plot options](notebooks/basics/plot-options.ipynb) and the
[embedding examples](notebooks/embed-pipeline) for more.

### Using Plotly

The core install includes Plotly and `anywidget`. I use the VS Code notebook viewer with the
project kernel. For [JupyterLab](https://plotly.com/python/getting-started/#jupyterlab-support),
launch `uv run --locked --with jupyterlab jupyter lab` from the repository root. Interactive
Python callbacks require a live kernel.
