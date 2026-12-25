# drnb

Notebooks and Python code for comparing dimensionality reduction methods. Prepare a dataset
once, reuse the same nearest neighbors and initialization where possible, and compare the
embeddings using plots and various measures of embedding quality.

To avoid frightening you too quickly, here are the reassuring sights of t-SNE and UMAP applied to
the MNIST and Fashion-MNIST datasets as an example of the sort of output you can expect:

![Mean overlap of the 15 nearest neighbors before and after embedding. On MNIST, t-SNE retained
34.9% and UMAP 11.9%. On Fashion-MNIST, t-SNE retained 32.6% and
UMAP 13.3%.](docs/images/mnist-fashion.png)

The captions below each plot show what fraction of each point's 15 nearest neighbors in the
original space are still among its 15 nearest neighbors in 2D. On average, t-SNE manages about five
out of the 15 and UMAP about two. More exotic datasets, methods and evaluations await you within
the repo.

## Installing

The core of **drnb** uses Python 3.13 and [uv](https://docs.astral.sh/uv/).

```bash
git clone --depth 1 https://github.com/jlmelville/drnb.git
cd drnb
uv sync --locked
```

A shallow clone avoids downloading older versions of the notebooks. Omit `--depth 1` if you want
the full Git history (you don't).

Before starting Jupyter, set [`DRNB_HOME`](docs/environment-variables.md) to an existing directory
where you'd like **drnb** to put the datasets and results:

```bash
export DRNB_HOME="$HOME/drnb-data"
mkdir -p "$DRNB_HOME"
```

Use the project's `.venv` as your [Jupyter kernel](docs/notebook-site.md#running-notebooks).

## Importing data

You only need to run the [data-pipeline](notebooks/data-pipeline) notebook for each dataset once.
As well as the data and labels, **drnb** saves the nearest neighbors and a sample of triplets
used to evaluate the embedding.

To start with, run [Iris](notebooks/data-pipeline/iris.ipynb) and
[s1k](notebooks/data-pipeline/s1k.ipynb). Then run
[Experiments](notebooks/basics/experiments.ipynb) to compare PCA and random projection on both
datasets. The core install is all you need for this.

## Comparing t-SNE and UMAP

To reproduce the plot at the top of the page, run the [MNIST](notebooks/data-pipeline/mnist.ipynb)
and [Fashion-MNIST](notebooks/data-pipeline/fashion.ipynb) notebooks. These download the data from
OpenML and calculate the nearest neighbors.

UMAP comes with the core install. The first time you run t-SNE, `uv` sets up
[openTSNE](plugins/tsne) in its own Python environment.

Run the following in a notebook using the same `DRNB_HOME`.

```python
from drnb.embed.pipeline import standard_pipeline
from drnb.plot import plot_grid

tsne = standard_pipeline(
    "tsne", params={"random_state": 42, "n_jobs": 4}, extra_plot=False
)
umap = standard_pipeline("umap", params={"random_state": 42}, extra_plot=False)

rows = {
    "MNIST": {"t-SNE": tsne.run("mnist"), "UMAP": umap.run("mnist")},
    "Fashion-MNIST": {"t-SNE": tsne.run("fashion"), "UMAP": umap.run("fashion")},
}
```

To plot the results:

```python
fig, axes = plot_grid(rows, theme="paper", palette="tab10", metrics="nnp-15")
```

What happens if you look at the 50 nearest neighbors instead of 15? Change `nnp-15` to
`nnp-50` and rerun just the plotting cell. You can also try `nnp-150`. For the other
plotting options, run `plot_grid?` in a notebook.

## Dimensionality Reduction Packages

Where possible, **drnb** uses the original implementations of the dimensionality reduction
methods. Unfortunately, getting all these packages to coexist in one Python environment proved
to be a bit much. A few methods run in the core environment and the rest run as plugins in
separate Python environments.

Run `./scripts/install.sh` to install all the plugins in one go or
[select individual plugins](docs/maintenance.md#installation-policy). Some plugins use an older
version of Python than the core. I recommend using [pyenv](https://github.com/pyenv/pyenv) to keep
things straight.

### Nearest Neighbors

Nearest neighbor search is often the bottleneck in these methods. The data pipeline calculates
exact nearest neighbors by default. I usually use a GPU for this, but you don't need one.

For exact Euclidean and cosine searches, **drnb** tries [TorchKNN](nn-plugins/torchknn/README.md)
first, then [Faiss](nn-plugins/faiss/README.md), skipping any plugins you haven't installed.
If neither is available, it uses one of the built-in CPU methods.

I've had varying degrees of success with Faiss, mainly due to me using an elderly unsupported
GPU. On the CPU, I suspect approximate nearest neighbor search with PyNNDescent is perfectly good
for most datasets.

## Documentation

The [basics](notebooks/basics) notebooks cover most of how to get going. See also the guides to
[comparing embeddings](docs/comparison-plots.md), [prepared datasets](docs/prepared-data.md) and
[saving and resuming experiments](docs/experiment-checkpointing.md).

The [embed-pipeline](notebooks/embed-pipeline) notebooks show how different embedding methods
are adapted to work in **drnb** to give a more uniform interface.

More elaborate comparisons and investigations are in the [articles](notebooks/articles)
notebooks. You can also [read the articles online](https://jlmelville.github.io/drnb/).

See the [docs](docs) folder for other documentation.
