# Experiment Checkpointing (Format v2)

This document describes how experiments are persisted (pickle-free), what files get written, and how checkpointing behaves during runs, merges, and partial evaluation reruns.

## Find a saved comparison

To see which experiments include UMAP, list the saved names and read their headers.

```python
from drnb.experiment import experiment_info, list_experiments

for name in list_experiments():
    info = experiment_info(name)
    if "umap" in info.methods:
        print(name, info.datasets)
```

`list_experiments()` returns sorted directory names for experiments with a manifest.
`experiment_info()` reads just that manifest. The methods are the names you use with
`select()`, including any custom labels. The header also gives you `info.evaluations`
and `info.versions`. If a fit lacks version information in the manifest, the header
reports it as unknown. Both functions accept `drnb_home` to look in another collection.

The header describes the configured comparison, including tasks that haven't run yet.
Use `read_experiment(name).status()` to check progress against the saved results.
For a runnable example in a notebook, use `from drnb.experiment import Experiment`
and then `help(Experiment.select)`.

## Restarting a comparison

Use a fresh name for a new comparison. Calling `Experiment(name=...)` creates
an empty experiment even if that directory exists. Running it can replace the
saved task list and results.

Use one writer at a time. If another notebook object has published changes,
reopen the experiment before writing again. Make a fresh selection after
refitting a task. An old selection can still contain the earlier scores and
will refuse to load replacement coordinates. These checks do not lock files
against simultaneous writers.

Unnamed experiments use a timestamp, with a suffix such as `-2` if needed.
To edit a saved result, use `exp.result(method, dataset)` and then `exp.save()`
or `exp.save("copy")`. Other tasks can stay on disk. Treat selections as views
for inspection.

Use a registered method name for every step in a saved experiment, including
chains such as `exp.add_method(["pca", "rescale"], name="scaled")`. The optional
`name` labels the result. It cannot tell drnb how to recreate a Python callable
after reopening. To run a callable directly, pass it to `create_pipeline()`
or `standard_eval()` in `drnb.embed.pipeline`.

To resume after the first checkpoint, reopen the experiment by its printed
name. By default, drnb looks under `experiments/` in your current `DRNB_HOME`.

```python
from drnb.experiment import read_experiment

experiment = read_experiment("my-comparison")
experiment.run()
```

If you have two collections with an experiment of the same name, specify which
one to open with `read_experiment("my-comparison", drnb_home="/path/to/collection")`.
Use the folder containing `experiments/` and `data/`. Subsequent runs and saves
use that collection even if you change `DRNB_HOME`. On
[another computer](shared-data.md), use its local path to the same folder
and wait for sync to finish before resuming.

If a refit stops unexpectedly, reopen the experiment and check its settings
before resuming. The last published checkpoint may still have the previous
settings. Reapply any unsaved changes before calling `run()`. If the new
checkpoint was published, an unchanged `run()` skips the completed fit.

To [compare saved results](comparison-plots.md#compare-a-saved-experiment),
you can go straight from `read_experiment` to `select` without calling `run`.

```python
from drnb.plot import plot_grid

rows = experiment.select()
plot_grid(rows, show=True)
```

Pass `datasets` and `methods` to `select` to choose the rows and columns.
Reopening and selecting leave result directories untouched. The first use of a
result checks its path, so a problem with one saved fit can surface when you
request that fit. Use `rows.to_df()` for scores without loading coordinates.
Plotting reads the selected coordinates and leaves gaps for missing runs.
You can also [compare across experiments](comparison-plots.md#compare-across-experiments).

## Adding a score

For a comparison that already has a global score, append a triplet evaluation
and run the experiment again.

```python
from drnb.experiment import read_experiment

exp = read_experiment("my-comparison")
exp.add_evaluations(("rte", {"random_state": 42}))
print(exp.status())
exp.run()
scores = exp.to_df()
```

An intact fit with one of the two scores shows `evals_partial(1/2)`. The run
uses the saved coordinates and reads the original input for the new score.
It keeps existing scores and the recorded embedding versions. The embedding
plugin need only be installed for tasks that require a fit. To keep the original
one-score experiment, call `exp.save("with-triplets")` before `exp.run()`.
Choose an unused name. Saving switches `exp` to the copy, including its pending
score request. Both experiments still use the same prepared data.

Keep the method and the earlier evaluations unchanged, including their order,
seeds and label columns. A `stale` task can refit on the next run. Restore the
original settings or use a new name if you need to keep the previous result.
An older checkpoint can describe the requested settings even when an older
implementation used different defaults. New scores describe the saved fit.

### Comparing triplet scores

By default, random triplet accuracy (`rte`) and random pair correlation (`rpc`) use
the same sampled pairs across methods and plot replays when the rows,
sampling settings and available triplet files stay the same.

| `random_state` | Saved triplets eligible for reuse | If no sample is available |
| --- | --- | --- |
| Omitted or `"auto"` | Any seed, including the default data pipeline's 1337 | Draw with seed 42 |
| An integer, including 0 | Only that seed | Draw with that seed |
| `None` | Any seed | Draw a fresh sample |

To draw fresh pairs even with a cache, use
`("rte", {"random_state": None, "use_precomputed_triplets": False})`.
Matching RTE and RPC requests share one draw within a pipeline run.
Resuming a completed task keeps its saved scores.

Older uncached scores computed without a seed used fresh draws. Reopening
the experiment cannot recover those pairs. To compare saved layouts on
identical pairs, score each set of coordinates separately on the original
rows with the same explicit seed and `use_precomputed_triplets=False`.
Keep the old scores for reference.

### Choosing a pair correlation

RPC uses Pearson correlation by default. Spearman correlation compares the
ordering of distances across the whole sample, giving ties their average
rank. To calculate both on the same pairs, pass these evaluations to the
pipeline.

```python
eval_metrics = ["rpc", ("rpc", {"method": "spearman"})]
```

With five triplets per point and Euclidean distances, the scores are
`rpc-5-euclidean` and `rpc-spearman-5-euclidean`. To add Spearman to an
existing experiment with default RPC, use
`exp.add_evaluations(("rpc", {"method": "spearman"}))` and `exp.run()`.

## Storage Layout

All files live under `DRNB_HOME/experiments/<name>/`:
- `manifest.json` – top-level metadata and per-(method,dataset) run info.
- Each task's `shard` path in the manifest selects either `results/<method>/<dataset>/`
  or `results-2/<method>/<dataset>/`. Both store `result.json` and the array files.

When replacing a fit, drnb writes to the other directory and switches the
manifest with a single file replacement. Allow space for a second copy of
the tasks being replaced together. An interruption can leave both directories
on disk. Only the manifest determines which one to read. A later replacement
reuses the inactive directory.

Copy the whole experiment between computers and use a version of drnb that
recognizes both paths. Earlier readers can reject a `results-2` path. Finish
writing and syncing on one computer before opening the experiment on another.

If you copy or rename an experiment directory, open it with its new name.
For example, `archive = read_experiment("archive")` loads results from
`experiments/archive/` even if the copied manifest still names the original run.
Calling `archive.clear_storage()` deletes only the archive.

Once an experiment writes or loads a manifest, it keeps the absolute path to
its home. Changing `DRNB_HOME` or the working directory later leaves that
experiment's checkpoints and cleanup in the same location.

## Manifest (v2)

`manifest.json` contains:
- `format_version`: `2`
- `name`, `datasets`, `methods` (serialized configs), `evaluations`
- `run_info`: map of `method -> dataset -> {status, signature, updated_at, shard, evals_completed, evals_expected, version_info}`
  - `status`: `missing`, `evals_partial`, or `completed`
  - `signature`: stable hash of method config + evaluations (drives skip/rerun)
  - `shard`: relative path to the shard directory
  - `evals_completed` / `evals_expected`: counts for partial-eval tracking
  - `version_info`: package and version for one embedder, or a list in execution
    order for a chain. Use `exp.versions(as_df=True)` for one row per component.
    A plugin runs in its own environment. If it omits its version report,
    new fits record `unknown` for both fields, even if the host has a package
    with the same name. Reopening an older experiment preserves its recorded
    values. Older chains can lack version information for intermediate steps.

## Shards

Each shard directory holds:
- `result.json` describing each entry (`coords`, `evaluations`, `context`, etc.) and how to load it (`npz`, `json`, `eval_results`, `context`, etc.).
- One `.npz` per array field (e.g., `coords.npz`).
- JSON entries such as `version_info` are stored alongside evaluations/context so version metadata travels with the shard.

New array entries include the file size and modification time under `stat`.
On resume, drnb can skip a completed fit without opening unchanged arrays.
It reads changed files and older arrays without these hints to check that
they still load. An unreadable archive stops the run. This check cannot
detect damage that preserves both the size and modification time until
you load the array, for example with `exp.result(method, dataset)`.

## Runtime Behavior

- `Experiment.run()` checks each method and dataset separately. A saved signature
  must match the method and either the full evaluation list or an unchanged
  starting sequence of that list, which can be empty.
  - A matching task with all scores present is skipped.
  - A matching fit with missing scores runs only evaluators needed to fill the
    gaps. A multi-output evaluator can return an existing score again. The
    saved value and metadata take precedence.
  - A missing array or an incompatible or absent signature requires a full
    run, including the embedding.
- `status()` uses the same decision as `run()`. It checks that saved arrays
  exist without loading them. A run also verifies changed archives.
  - `input changed` takes precedence whenever the original input is known
    to have changed, even if a saved array is missing.
  - `missing` means the fit or one of its saved arrays is missing.
  - `stale` means the settings changed or the signature is unknown.
    The existing coordinates and scores remain readable. Use `save()` to
    associate a new fit supplied directly in `results` with the current
    settings before running. Saving an older record with a missing signature
    preserves that uncertainty and the next run refits it.
  - `evals_partial(x/y)` means x of the y requested scores are available.
  - `completed` means all requested scores are present or none were requested.
- Each new or repaired task updates its shard and `manifest.json` immediately.
  A resume with no work leaves an unchanged manifest alone. Changes to the
  dataset or method order are saved even when every task is complete.

### When the input changes

`status()` shows `input changed` when the ordered feature digest saved with a fit
differs from the one in the dataset's `-pipeline.json`. This takes precedence
over score progress and pending edits. On resume, `run()` warns and skips a
completed fit with unchanged settings. If the task needs a new score or refit,
the mismatch stops that work before it can replace the result. Restore the
original rows to resume or use a new experiment for the changed dataset.

The comparison uses each fit's source folder, including after a merge.
If the source is offline, a moved experiment can use a local copy with a
matching digest. Missing evidence leaves the usual progress visible. You can
read saved scores offline. For fits with a recorded digest, new calculations
still require matching input metadata. The check covers prepared features
and row order. It cannot detect changes to labels or direct edits to data files.

Use `exp.to_df()` for saved scores and `plot_embedding(result["coords"])` for
the saved coordinates alone. Before adding new scores or plotting diagnostics
on older results, check the original features and row order. If you can't
establish that they match, fit the methods under a new experiment name.

If a saved array is missing, drnb refits the task. When the remaining
`result.json` identifies the original input, drnb checks the prepared rows
before replacing the fit. Restore the original data or use a new experiment
name if they differ. Without that index the input check is unavailable.

Editing a method or an evaluation changes what the next `run()` will compute.
Saving those settings, including under a new name, preserves the signature of
the work already done. After changing an evaluation, run the experiment
before interpreting the scores as results for the new settings.

For `sklearn-mmds` and `sklearn-nmds`, estimator `params` override the
defaults for `init`, `n_init`, `normalized_stress` and `max_iter`, including
a wrapper-level `max_iter`. The method fixes the MDS mode and two output
dimensions. Earlier versions could record these options while fitting with
the defaults. To check an affected comparison, rerun it under a fresh name.
Resuming the original can reuse the old coordinates.

In a chain, the first step keeps its own `precomputed_init`. Each later
step receives the preceding step's coordinates for the current dataset.
Earlier versions discarded a supplied first-step initializer. Use a fresh
experiment name to repeat affected chains with that initializer.

## Comparing metrics

Keep both distance metrics in one experiment. For example, with input neighbors
available for both distances, add the following before running the experiment.

```python
exp.add_evaluations(
    [
        ("nnp", {"n_neighbors": [15], "metric": "euclidean"}),
        ("nnp", {"n_neighbors": [15], "metric": "cosine"}),
    ]
)
exp.run()
scores = exp.to_df()
```

Checkpoints and resume checks use the full evaluation labels. The table uses
short headings such as `nnp-15` when they identify a single score. Here the
headings are `nnp-15-noself-euclidean` and `nnp-15-noself-cosine`. To select
one, use `exp.to_df(metrics=["nnp-15-noself-cosine"])`. Duplicate full labels
within a task are an error.

To compare label columns, give each one its own evaluation.

```python
exp.add_evaluations(
    [
        ("lp", {"n_neighbors": 15, "label_id": "fine"}),
        ("lp", {"n_neighbors": 15, "label_id": "coarse"}),
    ]
)
exp.run()
scores = exp.to_df(metrics=["lpb-15-col=fine", "lpb-15-col=coarse"])
```

The default last column (`label_id=-1`) keeps the heading `lpb-15`. Position
`1` gives `lpb-15-index=1` and the column named `"1"` gives `lpb-15-col=1`.
A single neighborhood size and a one-element list give the same scores.

When you add another neighborhood size, drnb compares the ordered classes for
that column with the ones used for the saved scores. If the recorded digests
disagree, running or merging stops before writing the conflicting fit. Restore
the original labels to resume, or start a new experiment for the new labels.
Changing other columns is fine.

For older results, tables and grids warn when the scores you display use
different class assignments for the same column, even within one method.
The comparison uses recorded digests and works offline. A score without a
digest cannot establish whether the assignments agree.

Older checkpoints can use a single heading for different columns. On read,
drnb restores the column from the saved score information when available.
Scores with missing or conflicting selectors appear with `-unverified` and
stay pending for recomputation. Opening a checkpoint leaves its files intact.

## Merge Behavior

When merging experiments, keep each fit's source folder available for missing scores
and diagnostics. Different inputs can produce identical projected coordinates.
`merge_experiments` therefore checks the original inputs before pooling scores for
the same method and dataset. If either fit lacks that record, pass
`assume_same_input=True` only after checking that the features and row order match.
This option cannot override different coordinates or a known input mismatch.
You can still compare separate methods side by side. `exp.to_df()` and `plot_grid(exp.select())`
warn when methods shown for the same dataset have different recorded inputs.
Missing records alone are silent. Use `plot_grid(exp.select(), align=False)` if
the rows do not correspond across methods.

- `merge_experiments(exp1, exp2, name, overwrite=False)`:
  - Saves the merged results and manifest before returning. You can immediately
    reopen the destination with `read_experiment(name)`. With `overwrite=True`,
    the merged settings and results replace the previous experiment there.
  - For the same method and dataset, combines distinct scores only when the coordinates match exactly. Use distinct method names to compare different embeddings. The second experiment retains precedence for a repeated full label.
  - Only tasks that still match their source settings can contribute scores to
    another fit. Pending changes stay pending through a merge.
  - A label preservation score records its selected column and a digest of the
    class codes in row order. To transfer it, drnb checks the requested column
    against the labels in the retained fit's data folder. Changing an unrelated
    column has no effect. If the labels differ, the file is offline or an older
    score lacks this information, the label score stays pending. Restore the
    intended target file before running the merged experiment.
  - Recomputes status/eval counts against the merged evaluation set; partial evals stay partial until rerun.
  - Errors if the destination experiment directory already exists and `overwrite` is `False`.
  - Raises a `ValueError` when the same method name exists in both sources with different configurations; rename the method or align configs before merging.

The label check applies to transfers even with `assume_same_input=True`.
Reading historical scores and resuming a completed task with unchanged
settings do not require the live target file. If you deliberately replace
the labels and want fresh scores, start a fresh `Experiment` under a new name.
Saving a copy preserves the existing scores.

## Helpers

- `add_datasets`, `add_evaluations` (accepts single or list, deduped).
- `clear_task(method, dataset)`: delete one shard/run_info entry so it reruns.
- `clear_method(method)`: delete all shards for a method.
- `clear_storage()`: delete the experiment directory on disk, keep in-memory setup.
- `reset()`: delete storage and clear all in-memory experiment config (destructive).

## Sample Files

`manifest.json` (abridged):
```json
{
  "format_version": 2,
  "name": "demo-exp",
  "datasets": ["iris"],
  "methods": [
    {"name": "pca", "method": {"kind": "json", "value": "pca"}}
  ],
  "evaluations": ["rte", ["nnp", {"n_neighbors": [15]}]],
  "run_info": {
    "pca": {
      "iris": {
        "status": "completed",
        "signature": "8e7c1f...",
        "updated_at": "2025-11-28T12:00:00Z",
        "shard": "results/pca/iris",
        "evals_completed": 2,
        "evals_expected": 2,
        "version_info": {"package": "scikit-learn", "version": "1.2.3"}
      }
    }
  }
}
```

`results/pca/iris/result.json` (abridged):
```json
{
  "version": 1,
  "entries": {
    "coords": {"type": "npz", "file": "coords.npz"},
    "evaluations": {
      "type": "eval_results",
      "value": [
        {"eval_type": "RTE", "label": "rte-5-euclidean", "value": 0.9, "info": {}},
        {"eval_type": "NNP", "label": "nnp-15-noself-euclidean", "value": 0.8, "info": {}}
      ]
    },
    "version_info": {
      "type": "json",
      "value": {"package": "scikit-learn", "version": "1.2.3"}
    },
    "context": {
      "type": "context",
      "value": {"dataset_name": "iris", "embed_method_name": "pca", "experiment_name": "demo-exp"}
    }
  }
}
```

## Test the introductory notebooks

When changing preparation or restart behavior, run the walkthrough from the repository root.

```bash
uv run --locked pytest integration/test_walkthrough.py
```

The test runs [Iris](../notebooks/data-pipeline/iris.ipynb),
[s1k](../notebooks/data-pipeline/s1k.ipynb) and
[Experiments](../notebooks/basics/experiments.ipynb) in fresh local Jupyter kernels. It executes
the code cells and the Python examples in Markdown. The optional Penguins comparison stays off.
The test uses a temporary `DRNB_HOME` and leaves the notebooks and your saved experiments unchanged.

The test checks the four fits and their scores, then removes just the Iris PCA result in that
temporary collection. A new kernel reopens the comparison by name and fills the gap. The other
three fits must stay untouched. Running the completed comparison again must write nothing.
