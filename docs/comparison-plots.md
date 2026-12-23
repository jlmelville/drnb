# Comparing embeddings

## Keep the plot and the result

In a notebook, assign the return value of `standard_run` to a name. You
still get the plot in that cell. With [Iris and s1k prepared](../README.md#importing-data),
try these in separate cells.

```python
from drnb.embed.pipeline import standard_run
from drnb.plot import plot_grid

pca = standard_run("pca", "s1k")
```

```python
projection = standard_run("randproj", "s1k", params={"random_state": 42})
```

Now you can change the comparison as often as you like without fitting again.

```python
fig, axes = plot_grid(
    {"s1k": {"PCA": pca, "Random projection": projection}},
    theme="paper",
    title="Which neighbors stay close?",
    metrics="nnp-15",
    metric_format="{value:.2%} retained",
    adaptive_points=True,
)
```

Each row can have its own headings, as in the [NegUMAP comparison](../notebooks/embed-pipeline/negumap.ipynb).
Use the same number of panels in each row and put `None` in an empty slot.
Identical headings appear just once at the top. Pass `align=True` to align
each row to its first available panel when the points correspond in order.

The variables hold coordinates, scores and context for this kernel session.
Rerunning a fit replaces that variable. Rerun the comparison cell to see the
change. For results you can reopen after restarting, use an
[experiment](experiment-checkpointing.md).

## Compare a saved experiment

For an experiment named `projections` with PCA, random projection and
15-neighbor preservation scores, the same grid can show a diagnostic.

```python
from drnb.experiment import read_experiment

exp = read_experiment("projections")
fig, axes = exp.plot(
    datasets=["iris", "s1k"],
    methods=["pca", "randproj"],
    theme="dark",
    title="Which neighbors survive the projection?",
    subtitle="Each point shows the fraction of its 15 closest neighbors retained.",
    row_titles={"iris": "Iris\n150 points", "s1k": "s1k\n1,000 points"},
    column_titles={"pca": "PCA", "randproj": "Random projection"},
    color_by="nbrpres",
    metrics="nnp-15",
    metric_format="{value:.2%} retained",
    footer="Each percentage is the average across all points in that panel.",
    adaptive_points=True,
    alpha_scale=1,
    show=False,
)
```

Here the caption reads a stored score. Coloring the points computes a diagnostic
and requires the corresponding input neighbors. Compatible panels share a
colorbar per row. Use `{label}` in the format when displaying several scores.
An absent score gets a dash.

Experiment plots align by default. Pass `align=False` to keep the original
orientations. Both functions accept Matplotlib axes and return the figure and
a two-dimensional array of panels when `show=False`. With your own axes, set
the background, spacing and figure text on the enclosing figure.

## Customize a theme

```python
from dataclasses import replace

from drnb.plot import plot_embedding, themes

sepia = replace(themes.paper, background="#faf8f3", accent="#874520")
ax = plot_embedding(pca, theme=sepia, title="PCA on s1k", adaptive_points=True)
```

Use `"default"`, `"paper"`, `"dark"` or your own `themes.Theme` on static
plots. Class palettes and diagnostic scales stay independent of the theme.

By default, point area and opacity depend on the number of points.
`adaptive_points=True` also takes the shorter side of the initial panel into
account. It uses one marker size and opacity throughout each panel. Set
`cex` (area in square points) and `alpha_scale` (opacity from 0 to 1)
independently to override either estimate. If you resize the figure a lot,
recreate the plot at the intended size.
