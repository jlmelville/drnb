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
)
```

Each row can have its own headings, as in the
[NegUMAP comparison](../notebooks/embed-pipeline/negumap.ipynb).
Use the same number of panels in each row and put `None` in an empty slot.
Identical headings appear just once at the top. Within each row, the first
available panel sets the orientation. The other panels can rotate or flip
to match it. Use `align=False` to keep the original orientations or if the
points don't correspond in the same order.

Panels that use the same labels share a legend at the end of the row.
Use `legend=True` for a legend per panel or `legend=False` to hide them.
In a notebook, `plot_grid?` lists all the options.

The variables hold coordinates, scores and context for this kernel session.
Rerunning a fit replaces that variable. Rerun the comparison cell to see the
change. For results you can reopen after restarting, use an
[experiment](experiment-checkpointing.md).

## Look at one embedding

For a single Matplotlib plot, use `plot_embedding`. If you want to zoom in
or see which point is which, pass the same result to `plot_interactive`.

```python
from drnb.plot import plot_embedding, plot_interactive

ax = plot_embedding(pca, theme="paper")
fig = plot_interactive(pca)
fig
```

In a notebook, try `plot_interactive(pca, clickable=True)` to highlight a
point's neighbors in the original data. This uses the saved neighbor graph.
If it's missing, you still get the ordinary Plotly figure. See
`plot_interactive?` for the hover and click options.

## Select the same points in two fits

With the two s1k results above, display a linked comparison in a live
[notebook](notebook-site.md#running-notebooks).

```python
from drnb.plot import plot_linked

comparison = plot_linked(pca, projection, titles=("PCA", "Random projection"))
comparison
```

Drag a box around a group in either panel. The same observations stay bright
in both. For an irregular group, choose the lasso in the Plotly toolbar.
Click a point to isolate it. Hover to check its ID. Choose **Clear selection**
or click a highlighted point in either view to restore both panels.

By default the two fits must have the same recorded input digest. This
checks the features and their row order. A dataset name or a matching
row count alone cannot establish which points correspond. For older fits
or arrays, supply the IDs that accompanied each fit. Here the second fit
arrived in a different order.

```python
import numpy as np
import pandas as pd

first = np.array([[0, 0], [2, 1], [1, 3]])
second = np.array([[1, 4], [0, 1], [3, 2]])
info = pd.DataFrame({"item": ["Atlas", "Bell", "Cove"], "group": ["A", "A", "B"]})
comparison = plot_linked(
    first,
    second,
    row_ids=(["a", "b", "c"], ["c", "a", "b"]),
    labels=info,
    hover=["item"],
    align=False,
)
comparison
```

Each ID must occur once in each fit. Use the original IDs, since separately
numbering two shuffled arrays would give a convincing but wrong match.
Both panels use labels and hover fields in the **left** fit's order.
A missing categorical label hides that point in both panels. Give missing
labels a group such as `"Unknown"` if you want to select those points.

By default the right panel can rotate or flip after matching. Use
`align=False` to preserve both orientations. Neither coordinate array changes.

The widget does not need saved neighbors. For an article, use the
[static comparison](#follow-the-same-points-across-panels) below to
mark the rows that support your conclusion.

## Highlight a few labels

Suppose you kept the two heavy-tailed fits in the
[MNIST article](../notebooks/articles/htumap.ipynb) as `direct` and `warm`
by calling `standard_run` in place of `standard_eval`. Highlight three
digits and draw the others in gray behind them.

```python
from drnb.plot import embedding_labels, plot_embedding

digits = embedding_labels(direct)
ax = plot_embedding(direct, highlight=["3", "5", "8"], theme="paper")
```

The plot reads the target from the result's context. Use the values as
stored in the target, which are strings for MNIST. For a multi-column
target, pass `labels=embedding_labels(direct, "class")` to select a
column instead of the last one. You can also supply your own labels in
row order. Pass a dictionary to choose the highlight colors yourself.
Use `other_color=None` to hide unselected points.

## Follow the same points across panels

Which eights were closest to the center of the fives in the direct fit,
then closest to their own center after Cauchy initialization? Compute the
centers from **all** the points in each fit, then reuse one boolean mask.

```python
import pandas as pd
from scipy.spatial import cKDTree

from drnb.plot import Callout, plot_grid


def nearest_center(result):
    xy = pd.DataFrame(result["coords"], dtype=float)
    centers = xy.groupby(digits, observed=True).mean()
    _, nearest = cKDTree(centers).query(xy)
    return centers.index.to_numpy()[nearest]


moved = (
    (digits == "8") & (nearest_center(direct) == "5") & (nearest_center(warm) == "8")
)
note = Callout(f"{moved.sum()} eights", moved, offset=(-55, -40))
fig, axes = plot_grid(
    {"MNIST": {"Direct fit": direct, "Cauchy initialization": warm}},
    highlight={"3": "#00897e", "5": "#e17926", "8": "#6341b4"},
    other_color=None,
    label_centers=True,
    callouts=[note] if moved.any() else [],
    theme="paper",
    title="Where do the 8s go?",
    figsize=(11, 6),
    metrics="nnp-15",
    metric_format="{value:.2%} of original neighbors retained",
)
```

Each arrow points to the coordinate-wise median of the selected rows in
that panel. The offset is in points, positive to the right and up.
`label_centers=True` writes group names at their medians. For a close-up,
set `xlim` and `ylim` on the returned axes with `adjustable="box"`.
Choose limits after inspecting the fits, since orientations can vary.

These options work with `plot_embedding` and `plot_grid`. Masks use original
row positions, so all panels must have the same observations in the same
order. A mask must select at least one point and all selected points
must be visible.
Alignment and stored scores still use the full results. Use `highlight`
for labels and `color_by` for a separate diagnostic plot.

## Compare a saved experiment

Use `exp.select()` to get all the rows, or pick out the datasets and
methods you want in the order you want to see them. Here the experiment
has PCA, random projection and 15-neighbor preservation scores.

```python
from drnb.experiment import read_experiment
from drnb.plot import plot_grid

exp = read_experiment("projections")
rows = exp.select(datasets=["iris", "s1k"], methods=["pca", "randproj"])
fig, axes = plot_grid(
    rows,
    theme="dark",
    title="Which neighbors survive the projection?",
    subtitle="Each point shows the fraction of its 15 closest neighbors retained.",
    row_titles={"iris": "Iris\n150 points", "s1k": "s1k\n1,000 points"},
    column_titles={"pca": "PCA", "randproj": "Random projection"},
    color_by="nbrpres",
    metrics="nnp-15",
    metric_format="{value:.2%} retained",
    footer="Each percentage is the average across all points in that panel.",
    alpha_scale=1,
)
```

Here the caption reads a stored score. Coloring the points computes a diagnostic
and requires the corresponding input neighbors. Compatible panels share a
colorbar per row. Use `{label}` in the format when displaying several scores.
An absent score gets a dash.

The selection has the same layout as the dictionary in the first example.
For instance, `rows["iris"]["pca"]` gives the PCA result for Iris. A missing
run gets an empty panel. Selecting results doesn't load the coordinates.

To display the whole experiment in one go, use `plot_grid(exp.select(), show=True)`.
Leave out `show=True` to get the figure and a two-dimensional array of axes.
If you supply your own axes, set the background, spacing and figure text
on the enclosing figure.

## Compare across experiments

Suppose you saved UMAP and t-SNE together and later ran another method on the
same datasets. Use `combine` to put just the UMAP results beside the new ones.
You can pick different pages from the comparison without fitting or copying anything.

```python
from drnb.experiment import combine, read_experiment
from drnb.plot import plot_grid

baseline = read_experiment("umap-tsne")
trial = read_experiment("trial")
comparison = combine(baseline.select(methods="umap"), trial.select())

page = comparison.select(datasets=["mnist", "mammoth"])
scores = page.to_df(metrics="nnp-15")
fig, axes = plot_grid(page, metrics="nnp-15")
```

Each selection contributes its columns in order. Method names must be distinct across
selections. Rows line up by dataset name, in the order each name first appears. A missing
fit leaves a blank panel. A missing score appears as a dash in the plot and a missing
value in the table. Use `align=False` if the points differ or their order changed.

Selections share the original results. Keep the source experiments available while
using the comparison. To save a new experiment you can resume, see
[merging experiments](experiment-checkpointing.md#merge-behavior).

## Compare two scores per row

To see where the largest gaps occur, plot the same metric across datasets.
This reads the saved scores even when the coordinates and inputs are offline.

```python
ax = exp.plot_paired(
    methods=["pca", "randproj"],
    metric="nnp-15",
    sort="difference",
    value_format=".1%",
    theme="paper",
    title="Which projection keeps more of the 15 nearest neighbors?",
)
```

The circle marks PCA and the diamond marks random projection. Each row joins
the scores for one dataset. A lone marker and a dash mean only one score is
available. Use a full metric label if the short name could mean several scores.

For any two columns in a DataFrame, use `drnb.plot.plot_paired(df, left="PCA",
right="UMAP")`. The [plotting tutorial](../notebooks/basics/plot-options.ipynb)
uses neighborhood sizes as row labels. Both entry points keep the input order
by default. Sort by `"left"`, `"right"` or `"difference"` (second minus first)
to put the smallest values first. Missing sort keys come last. Use
`show_values=False` for markers and a legend without the numeric columns.

## Customize a theme

```python
from dataclasses import replace

from drnb.plot import plot_embedding, themes

sepia = replace(themes.paper, background="#faf8f3", accent="#874520")
ax = plot_embedding(pca, theme=sepia, title="PCA on s1k")
```

Use `"default"`, `"paper"`, `"dark"` or your own `themes.Theme` on static
plots. Class palettes and diagnostic scales stay independent of the theme.

Static plots estimate marker area and opacity from the number of points
and the shorter side of the initial panel. All points in a panel use
the same marker size and opacity. Set
`cex` (area in square points) and `alpha_scale` (opacity from 0 to 1)
independently to override either estimate. If you resize the figure a lot,
recreate the plot at the intended size.
