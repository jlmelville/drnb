# drnb

I use drnb to compare dimensionality reduction methods across datasets. I can prepare
the data once, reuse the same nearest neighbors and initialization where possible,
then compare the embeddings with plots and quality measures.

How well do two methods unroll a Swiss roll?

![The same points form a spiral in PCA and a long strip in Isomap. The colors run from purple at the inner end of the roll to yellow at the outer end.](docs/images/swiss-roll.png)

PCA gives us a nice view down the end of the roll. But if you wanted to see
how far apart two points are *along* the sheet, I'd go with Isomap here.
The colors show where each point started on the spiral. Neither method saw
the colors.

[Read the experiments](https://jlmelville.github.io/drnb/) or reproduce this comparison below.

## Installing

Use [uv](https://docs.astral.sh/uv/) from a clone of this repository. The core
uses Python 3.13 and looks for the plugin directories in the checkout.
The history includes a lot of notebook output. If you only want the current
version, a shallow clone saves downloading the older versions.

```bash
git clone --depth 1 https://github.com/jlmelville/drnb.git
cd drnb
uv sync --locked
```

## First embedding

Run this from the repository root with just the core install. It generates
1,500 points in three dimensions and writes `swiss-roll.png` in the current
directory. You can also run the Python part in a notebook with the project's
`.venv` as your kernel.

```bash
uv run --locked python - <<'PY'
import matplotlib.pyplot as plt

from drnb.embed.pipeline import embed
from drnb.synthetic import swissroll

x, target = swissroll(n=1_500, seed=42)
pca = embed(x, "pca")
iso = embed(x, "isomap", params={"n_neighbors": 10})

fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), width_ratios=[1, 2.3])
for ax, coords, title in zip(axes, (pca, iso), ("PCA", "Isomap")):
    ax.scatter(*coords.T, c=target["phi"], cmap="viridis", s=11, linewidths=0)
    ax.set_title(title, fontsize=14, weight="bold", color="#26334a")
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_axis_off()
fig.tight_layout(pad=1.6)
fig.savefig("swiss-roll.png", dpi=140)
PY
```

Try changing `n_neighbors`. What happens when a point on one turn of the
spiral can reach across to the next turn? The [synthetic data guide](docs/synthetic.md)
shows how to get the coordinates of the unrolled sheet for comparison.

## Importing data

For the notebook walkthrough, set [`DRNB_HOME`](docs/environment-variables.md)
to a fresh directory before starting Jupyter. Use the same home and kernel
for all three notebooks.

1. Run [Iris](notebooks/data-pipeline/iris.ipynb) and [s1k](notebooks/data-pipeline/s1k.ipynb)
   to save features, labels, neighbors and triplets with `create_default_pipeline()`.
   These examples keep datasets that are already listed.
2. Run [Experiments](notebooks/basics/experiments.ipynb) to compare PCA and
   random projection on both datasets. The notebook starts a new experiment,
   clears its Iris PCA result and resumes it. Keep the printed experiment name.

If the features or row order change, use a new dataset name and start a new
experiment. Replacing data under an existing name requires refreshing the
graphs, triplets and labels together. See [prepared datasets](docs/prepared-data.md)
and [sharing data between computers](docs/shared-data.md).

## Embedding

Use `embed` for one method on an array, `create_pipeline` for a prepared
dataset and `Experiment` to save a comparison you can resume.
[Reopen a comparison](docs/experiment-checkpointing.md) with
`read_experiment(name)` or `read_experiment(name, drnb_home=folder)`.
You can [add a score](docs/experiment-checkpointing.md#adding-a-score) without
refitting if you keep the method and existing evaluations unchanged.

See [comparison grids and themes](docs/comparison-plots.md),
[plot options](notebooks/basics/plot-options.ipynb) and the
[embedding examples](notebooks/embed-pipeline). To try the optional merge in
the Experiments notebook, prepare [Penguins](notebooks/data-pipeline/penguins.ipynb),
install the t-SNE plugin and set `run_penguins = True` in the final section.

## Optional packages

Some methods need conflicting dependencies. Run `./scripts/install.sh` from
the checkout to install the core and set up plugins in separate environments.
Check the summary for any plugins that couldn't be installed. See the
[installer options](docs/maintenance.md#installation-policy) for reinstalling
individual plugins. The optional ncvis plugin doesn't work on ARM Macs.

For new exact Euclidean and cosine searches, drnb tries a prepared
[TorchKNN](nn-plugins/torchknn/README.md) runner first. [Faiss](nn-plugins/faiss/README.md)
is optional. You can reuse saved neighbor graphs without installing either.
On macOS, [check older Annoy builds and cosine graphs](docs/prepared-data.md#neighbor-graphs)
before reusing them.

## Documentation

- [Running notebooks and using Plotly](docs/notebook-site.md#running-notebooks)
- [Previewing and publishing the notebook site](docs/notebook-site.md#local-setup)
- [Embedding plugin protocol](docs/plugin-protocol.md) and [nearest-neighbor plugin protocol](docs/nn-plugin-protocol.md)
- [Development checks](docs/maintenance.md#linting-and-type-checking) and [notebook checks](docs/maintenance.md#checking-notebooks)
