# Prepared datasets

To try the [Iris and s1k walkthrough](../README.md#importing-data), start
with an empty `DRNB_HOME`. For a short example of writing and reading your
own data in Python, see [Using the data pipeline](synthetic.md#using-the-data-pipeline).

## Features and labels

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

When you set `reduce`, the preparation pipeline uses PCA with a fixed seed of 42. This keeps
randomized PCA independent of earlier random draws in a notebook. A previous preparation or a
different numerical environment can still give a different projection. To repeat a comparison,
reuse the saved features and check their input digest before comparing scores.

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

## Neighbor graphs

Neighbor graphs can be saved as NPY, NPZ, pickle or CSV. Include `"npy"` in
`file_types` for embedding plugins that read the graph directly.

On macOS, use `./scripts/install.sh -r annoy -r trimap -r cne` to repair existing Annoy builds.
The installer checks that Annoy returns enough distinct neighbors and rebuilds it once without
the cache if the check fails. Recompute any affected neighbor graphs before reusing them.

Older Annoy cosine graphs contain angular distances. Update drnb and its Annoy runner
on each machine before rebuilding these graphs. See [Annoy cosine caches](nn-plugin-protocol.md#annoy-cosine-caches)
for the file names and when to rerun an experiment.

Use `embedder("leopold", params={"metric": "cosine"})` to select cosine neighbors.
`ivhd` and `xvhd` use the neighbor IDs. `leopold` and `spacemap` also use their
distances. All four default to Euclidean neighbors.

`skmmds`, `sikmmds`, `rsikmmds`, `mrsikmmds` and `lcmmds` require Euclidean
distances (`euclidean` or `l2`) for consistency with sampled pairs and neighbors
recomputed after PCA. If you supply a graph without metric metadata, check that
its distances are Euclidean before fitting.

## Replacing data

Use the stored spelling of dataset, experiment and method names. On a case-insensitive
volume, names like `RP` and `rp` would write to the same directory. If an old experiment
has conflicting names, keep the original folder intact and rerun the comparison under
distinct names. Renaming a folder cannot recover overwritten results.

You can add graph widths or metrics to the same input. If the features or row order change,
use a new dataset name or refresh all saved graphs, triplets and labels together. The data
pipeline stages replacements of prepared datasets, so allow space for a second copy during
the write. Start a new experiment after changing the rows.

If the prepared features or their order have changed, check
[`exp.status()`](experiment-checkpointing.md#when-the-input-changes) before
reusing a saved fit. Direct edits to files bypass these checks.

## Exporting coordinates

Use `create_pipeline(..., export="csv")` for tables or `export="npy"` for
NumPy arrays. Both formats put evaluation scores and implementation versions
in the accompanying JSON report. Use `Experiment` to save a fit you can resume.
