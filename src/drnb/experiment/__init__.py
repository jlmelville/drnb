from __future__ import annotations

import json
import shutil
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from drnb.embed import check_embed_method, get_embedder_name
from drnb.embed.version import UNKNOWN_VERSION_INFO
from drnb.eval.factory import create_evaluators
from drnb.experiment.common import (
    EXPERIMENT_FORMAT_VERSION,
    RUN_STATUS_COMPLETED,
    RUN_STATUS_STALE,
    check_experiment_method,
    expected_eval_labels,
    expected_eval_labels_from_evaluators,
    json_safe,
    merge_evaluations,
    method_from_manifest,
    method_to_manifest,
    normalize_evaluations,
    now_iso,
    param_signature,
    recorded_signature,
    resume_signatures,
    short_col,
)
from drnb.experiment.merge import merge_experiments
from drnb.experiment.persistence import (
    Checkpoint,
    LazyResult,
    SavedState,
    experiment_dir,
    experiment_storage_state,
    lazy_method_results,
    list_experiments,
    read_manifest,
    shard_dir,
)
from drnb.experiment.report import ExperimentSelection, combine
from drnb.experiment.report import select as select_results
from drnb.experiment.report import (
    status as status_report,
)
from drnb.experiment.report import (
    to_df as to_df_report,
)
from drnb.experiment.runner import (
    result_progress,
    resume_decision,
    run_missing_evaluations,
)
from drnb.io.dataset import prepared_input_digest
from drnb.log import log
from drnb.plot.themes import ThemeSpec
from drnb.types import PipelineResult
from drnb.util import dts_to_str

if TYPE_CHECKING:
    from matplotlib.axes import Axes

__all__ = [
    "Experiment",
    "ExperimentInfo",
    "ExperimentSelection",
    "list_experiments",
    "experiment_info",
    "combine",
    "read_experiment",
    "merge_experiments",
    "short_col",
]


def ensure_experiment_name(
    experiment_name: str | None, home: Path | str | None = None
) -> str:
    """Ensure that the experiment name is not empty and return a default name if it is."""
    if experiment_name is None or not experiment_name:
        base = f"experiment-{dts_to_str()}"
        experiment_name = base
        index = 1
        while experiment_storage_state(experiment_name, home)[0] is not None:
            index += 1
            experiment_name = f"{base}-{index}"
        log.info("Using experiment name: %s", experiment_name)
    return experiment_name


def _snapshot_options(value: Any) -> Any:
    """Copy configuration containers while sharing arrays and other large inputs."""
    if type(value) is dict:
        return {key: _snapshot_options(item) for key, item in value.items()}
    if type(value) is list:
        return [_snapshot_options(item) for item in value]
    if type(value) is tuple:
        return tuple(_snapshot_options(item) for item in value)
    return value


@dataclass
class Experiment:
    """Compare methods on prepared datasets and save each completed fit.

    Set ``datasets`` to a list of dataset names and use ``add_method`` for
    each column of the comparison. Supply ``evaluations`` for scores. See
    ``Experiment.select`` for a complete example.

    A new Experiment starts empty even if its name is already in use.
    Running it can replace the saved results. Omit ``name`` for a fresh
    name or use ``read_experiment(name)`` to continue a saved experiment.
    """

    name: str = ""
    datasets: list[str] = field(default_factory=list)
    methods: list = field(default_factory=list)
    results: dict[str, dict[str, Any]] = field(default_factory=dict)
    evaluations: list = field(default_factory=list)
    verbose: bool = False
    drnb_home: Path | str | None = None
    warn_on_existing: bool = True
    run_info: dict[str, dict[str, dict[str, Any]]] = field(default_factory=dict)

    _saved: SavedState = field(
        default_factory=SavedState, init=False, repr=False, compare=False
    )

    def __post_init__(self):
        self.methods = _snapshot_options(self.methods)
        self.evaluations = _snapshot_options(self.evaluations)
        self._warn_if_existing()

    def _warn_if_existing(self) -> None:
        if not self.warn_on_existing or not self.name or self.run_info:
            return
        exp_dir, _ = experiment_storage_state(self.name, self.drnb_home)
        if exp_dir is None:
            return
        log.warning(
            "Experiment directory already exists: %s. A new run can overwrite saved "
            "results. Choose a new name or resume a checkpoint with "
            "read_experiment(%r) in the same DRNB_HOME.",
            exp_dir,
            self.name,
        )

    def add_method(self, method, *, params=None, name: str = ""):
        """Add a registered method or chain under a unique display name.

        Use different names to compare two settings of one method. Use the
        display name in ``result`` and ``select``. For a chain, pass options
        on each step. A saved experiment must be able to reopen each step
        by its registered name.
        """
        method = check_embed_method(method, params)
        check_experiment_method(method)
        if not name:
            name = get_embedder_name(method)
        if self._has_method_name(name):
            raise ValueError(f"Experiment already has an embedding method '{name}'")
        self.methods.append((_snapshot_options(method), name))

    def add_datasets(self, datasets: list[str]):
        """Add a list of datasets to the experiment."""
        for dataset in datasets:
            self.add_dataset(dataset)

    def add_dataset(self, dataset: str):
        """Add a dataset to the experiment."""
        if dataset in self.datasets:
            raise ValueError(f"Experiment already has a dataset '{dataset}'")
        self.datasets.append(dataset)

    def add_evaluations(self, evaluations: Any | list[Any]):
        """Append distinct evaluations. The next run can score saved fits in place."""
        normalized = normalize_evaluations(evaluations)
        self.evaluations = merge_evaluations(
            self.evaluations, _snapshot_options(normalized)
        )

    def _has_method_name(self, name: str) -> bool:
        return any(method_name == name for _, method_name in self.methods)

    def _validate_for_write(self):
        self._saved.check()
        # Callers can supply or edit methods without going through add_method.
        # Check every step before touching even the first checkpoint.
        for method, _ in self.methods:
            check_experiment_method(method)
        if len(self.datasets) != len(set(self.datasets)):
            raise ValueError("Duplicate datasets configured in experiment")
        method_names = [name for _, name in self.methods]
        if len(method_names) != len(set(method_names)):
            raise ValueError("Duplicate method names configured in experiment")

    def _storage_dir(self, name: str, *, create: bool = True) -> Path:
        methods = [name for _, name in self.methods]
        datasets = set(self.datasets)
        for method in methods:
            datasets.update(self.results.get(method, {}))
            datasets.update(self.run_info.get(method, {}))
        return experiment_dir(
            name, self.drnb_home, create=create, methods=methods, datasets=datasets
        )

    def run(self):
        """Run and checkpoint each dataset/method pair as it completes.

        This updates the experiment in place and returns None. Keep
        ``exp.name`` to reopen it under the same data home. Call ``status()``
        to inspect progress before resuming.

        To add scores to a compatible fit, this reads the original features
        and reuses the saved coordinates. A missing array or changed settings
        can cause a refit. A known input change warns on an otherwise complete
        task and blocks new work on it. To keep the original results, see
        ``save`` for how to make a copy.
        """
        self._validate_for_write()
        self.name = ensure_experiment_name(self.name, self.drnb_home)
        evaluators = create_evaluators(self.evaluations)
        expected_labels = expected_eval_labels_from_evaluators(evaluators)
        self._warn_if_existing()
        exp_dir = self._storage_dir(self.name)
        checkpoint = Checkpoint(exp_dir)
        log.info("Experiment %s writing to %s", self.name, exp_dir)
        checkpointed = False
        digests = {}
        for method, method_name in self.methods:
            pipeline = None
            method_results = self.results.setdefault(method_name, {})
            records = self.run_info.get(method_name, {})
            signature, compatible = resume_signatures(method, self.evaluations, records)
            for dataset in self.datasets:
                existing = method_results.get(dataset)
                if isinstance(existing, LazyResult):
                    existing = existing.for_resume()
                decision = resume_decision(
                    existing, records.get(dataset), compatible, expected_labels, digests
                )
                if decision.action in ("warn", "stop"):
                    message = (
                        f"Prepared input changed for {method_name!r} on {dataset!r}. "
                        "The saved fit is unchanged. Restore the original dataset "
                        "or start a new experiment."
                    )
                    if decision.action == "stop":
                        raise ValueError(message)
                    log.warning(message)
                    continue

                if decision.action == "skip":
                    log.info(
                        "Skipping %s on %s (already completed)", method_name, dataset
                    )
                    continue

                if decision.action == "score":
                    assert existing is not None
                    log.info(
                        "Reusing coordinates for %s on %s to compute %d missing scores",
                        method_name,
                        dataset,
                        len(decision.missing),
                    )
                    if isinstance(existing, LazyResult):
                        existing = existing.materialize()
                    embed_result = run_missing_evaluations(
                        evaluators,
                        dataset,
                        existing.copy(),
                        decision.missing,
                        expected_labels,
                        drnb_home=self.drnb_home,
                    )
                else:
                    if decision.status == RUN_STATUS_STALE:
                        log.info(
                            "Rerunning %s on %s due to changed or unknown settings",
                            method_name,
                            dataset,
                        )
                    # Only a fit needs the embedding implementation. Its home can
                    # differ from the source of saved coordinates after a merge.
                    ctx = existing.get("context") if existing else None
                    if ctx is not None and ctx.input_digest is not None:
                        prepared_input_digest(
                            dataset, self.drnb_home, expected=ctx.input_digest
                        )
                    if pipeline is None:
                        from drnb.embed.pipeline import create_pipeline

                        pipeline = create_pipeline(
                            method=method,
                            data_config={"drnb_home": Path(self.drnb_home)}
                            if self.drnb_home is not None
                            else None,
                            eval_metrics=self.evaluations,
                            plot=False,
                            verbose=self.verbose,
                        )
                    log.info("Running %s on %s", method_name, dataset)
                    embed_result = pipeline.run(dataset)

                self._saved.check()
                shard_path = checkpoint.write(method_name, dataset, embed_result)
                status_update, completed_update, expected_update, _ = result_progress(
                    embed_result, expected_labels
                )
                run_info_updates = {}
                self._update_run_info(
                    method_name,
                    dataset,
                    signature,
                    shard_path,
                    run_info_updates,
                    status=status_update,
                    evals_completed=completed_update,
                    evals_expected=expected_update,
                    version_info=embed_result.get("version_info"),
                )

                self._write_manifest(run_info_updates, checkpoint)
                method_results[dataset] = embed_result
                checkpointed = True

        if not checkpointed:
            # An empty experiment or a change of display order still needs saving.
            self._write_manifest({}, checkpoint)

    def _update_run_info(
        self,
        method_name: str,
        dataset: str,
        signature: str | None,
        shard_path: Path,
        run_info_updates: dict,
        status: str = RUN_STATUS_COMPLETED,
        evals_completed: int | None = None,
        evals_expected: int | None = None,
        version_info: Any | None = None,
    ):
        if method_name not in run_info_updates:
            run_info_updates[method_name] = {}
        entry = {
            "status": status,
            "signature": signature,
            "updated_at": now_iso(),
            "shard": str(shard_path),
        }
        if evals_completed is not None:
            entry["evals_completed"] = evals_completed
        if evals_expected is not None:
            entry["evals_expected"] = evals_expected
        if version_info is not None:
            entry["version_info"] = json_safe(version_info)
        run_info_updates[method_name][dataset] = entry

    def _write_manifest(self, run_info_updates: dict, checkpoint: Checkpoint):
        run_info = self.run_info.copy()
        for method_name, datasets in run_info_updates.items():
            run_info[method_name] = run_info.get(method_name, {}) | datasets
        exp_dir = checkpoint.directory
        manifest = {
            "format_version": EXPERIMENT_FORMAT_VERSION,
            "name": exp_dir.name,
            "datasets": self.datasets,
            "methods": [
                {"name": name, "method": method_to_manifest(method)}
                for method, name in self.methods
            ],
            "evaluations": json_safe(self.evaluations),
            "run_info": run_info,
        }
        self._saved.check()
        checkpoint.publish(manifest, updated=bool(run_info_updates))
        self._saved.remember(exp_dir, run_info)
        # Keep subsequent writes and cleanup in the same home, even after a chdir.
        self.drnb_home = exp_dir.parents[1]
        self.name = exp_dir.name
        self.run_info = run_info

    def clear_task(self, method_name: str, dataset: str):
        """Drop a single shard and run record so the pair will rerun on the next `run`."""
        self._validate_for_write()
        run_record = self.run_info.get(method_name, {}).get(dataset)
        exp_dir = experiment_dir(
            self.name,
            self.drnb_home,
            methods=[method_name],
            datasets=[dataset],
        )
        checkpoint = Checkpoint(exp_dir)
        checkpoint.discard(method_name, dataset, run_record)
        if method_name in self.run_info:
            self.run_info[method_name].pop(dataset, None)
        if method_name in self.results:
            self.results[method_name].pop(dataset, None)
            if not self.results[method_name]:
                self.results.pop(method_name, None)
        self._write_manifest({}, checkpoint)

    def clear_method(self, method_name: str):
        """Drop all shards and run records for a method so every dataset reruns."""
        datasets = list(self.run_info.get(method_name, {}).keys())
        for dataset in datasets:
            self.clear_task(method_name, dataset)

    def reset(self):
        """Delete all shards and metadata for this experiment (destructive)."""
        self.clear_storage()
        self.datasets = []
        self.methods = []
        self.evaluations = []

    def clear_storage(self):
        """Delete this experiment's directory and clear its in-memory results.

        Keep its name, datasets, methods and requested evaluations. Calling
        ``run()`` again will fit them from scratch.
        """
        self._saved.check()
        # An unnamed experiment has no directory of its own yet.
        if self.name:
            try:
                exp_dir = experiment_dir(
                    self.name, self.drnb_home, create=False, methods=()
                )
            except FileNotFoundError:
                exp_dir = None
            if exp_dir and exp_dir.exists():
                log.warning("Deleting experiment storage at %s", exp_dir)
                shutil.rmtree(exp_dir)
        self.results.clear()
        self.run_info.clear()
        self._saved = SavedState()

    def save(self, name: str | None = None):
        """Write results and pending settings without fitting or scoring.

        With no argument, update the current experiment. A different name
        must be unused. It makes an independent copy and switches this
        object to that copy. Unopened fits can be copied directly on disk.
        The prepared datasets remain shared.

        Examples
        --------
        With Iris prepared, keep the original one-score fit and add a
        triplet score to a copy. Saving records the request. Running the
        copy computes the missing score using the saved coordinates.

        >>> from drnb.experiment import Experiment, read_experiment
        >>> exp = Experiment(datasets=["iris"], evaluations=["gs"])
        >>> exp.add_method("pca")
        >>> exp.run()
        >>> original = exp.name
        >>> exp.add_evaluations(("rte", {"random_state": 42}))
        >>> exp.save(original + "-triplets")
        >>> exp = read_experiment(exp.name)
        >>> exp.status().loc["iris", "pca"]
        'evals_partial(1/2)'
        >>> exp.run()
        >>> list(exp.to_df()["pca"])
        ['Global Score Evaluation', 'rte-5']
        >>> list(read_experiment(original).to_df()["pca"])
        ['Global Score Evaluation']
        """
        self._validate_for_write()
        target = ensure_experiment_name(
            self.name if name is None else name, self.drnb_home
        )
        expected_labels = expected_eval_labels(self.evaluations)
        if target != self.name and experiment_storage_state(target, self.drnb_home)[0]:
            raise ValueError(f"Destination experiment already exists: {target}")
        checkpoint = Checkpoint(self._storage_dir(target))
        run_info_updates: dict[str, dict[str, dict[str, Any]]] = {}
        copies: list[tuple[LazyResult, Path]] = []
        edited: list[tuple[str, str, dict]] = []
        for method, method_name in self.methods:
            method_results = self.results.get(method_name, {})
            signature = param_signature(method, self.evaluations)
            for dataset, result in method_results.items():
                run_record = self.run_info.get(method_name, {}).get(dataset)
                if isinstance(result, LazyResult):
                    if run_record is not None and not result.materialized:
                        # Keep the original run signature and avoid loading large arrays.
                        dest = shard_dir(
                            target, self.drnb_home, method_name, dataset, run_record
                        )
                        if dest != result.shard_dir:
                            shutil.copytree(result.shard_dir, dest)
                            copies.append((result, dest))
                        continue
                    result = result.materialize()
                    edited.append((method_name, dataset, result))
                shard_path = checkpoint.write(method_name, dataset, result)
                status_update, completed_update, expected_update, _ = result_progress(
                    result, expected_labels
                )
                self._update_run_info(
                    method_name,
                    dataset,
                    recorded_signature(run_record, signature),
                    shard_path,
                    run_info_updates,
                    status=status_update,
                    evals_completed=completed_update,
                    evals_expected=expected_update,
                    version_info=(
                        result.get("version_info") if isinstance(result, dict) else None
                    ),
                )
        self._write_manifest(run_info_updates, checkpoint)
        for method_name, dataset, result in edited:
            self.results[method_name][dataset] = result
        for result, dest in copies:
            result.shard_dir = dest

    def status(self):
        """Show the state of each fit with datasets as rows and methods as columns.

        This checks metadata and file availability without loading saved
        arrays or writing checkpoints. On resume, ``run()`` reads changed
        archives to verify them.

        A partial score count means run() can fill in missing scores. A stale
        fit has changed or unrecorded settings and will be refitted. A known
        input change takes precedence, even if an array is missing. Check the
        source data before resuming a fit marked "input changed".
        """
        return status_report(self)

    def result(self, method: str, dataset: str) -> PipelineResult:
        """Return one complete pipeline result, loading only that run if saved.

        The returned dictionary includes coords. Check for evaluations before
        using scores on an unscored fit. Edits are included in the next save().
        For a table that leaves the coordinates on disk, use select().to_df().
        """
        try:
            result = self.results[method][dataset]
        except KeyError:
            raise KeyError(f"No result for {method!r} on {dataset!r}") from None
        return result.materialize() if isinstance(result, LazyResult) else result

    def select(
        self,
        datasets: Sequence[str] | str | None = None,
        methods: Sequence[str] | str | None = None,
    ) -> ExperimentSelection:
        """Select results by dataset and method for plotting or score tables.

        Parameters
        ----------
        datasets : str or sequence of str, optional
            Dataset names in row order. Defaults to all datasets.
        methods : str or sequence of str, optional
            Method names in column order. Defaults to all methods.

        Returns
        -------
        ExperimentSelection
            Each dataset maps method names to results. Missing runs have
            the value None. Saved coordinates stay on disk until accessed.
            Use select() again to narrow the view, to_df() for scores or
            combine() to compare methods from different experiments.
            Reselect after a refit. An earlier view can retain saved scores
            and will refuse to load coordinates from a replacement fit.

        Raises
        ------
        ValueError
            If a name is unknown or the selection has no rows or columns.

        Examples
        --------
        With Iris prepared in DRNB_HOME, run a fresh experiment. Reopen it
        and read the scores before loading the coordinates for one method.

        >>> from drnb.experiment import Experiment, read_experiment
        >>> exp = Experiment(datasets=["iris"], evaluations=["gs"])
        >>> exp.add_method("pca")
        >>> exp.add_method("randproj", params={"random_state": 42})
        >>> exp.run()
        >>> saved = read_experiment(exp.name)
        >>> saved.versions()["pca"]["package"]
        'scikit-learn'
        >>> rows = saved.select(datasets="iris", methods=["pca", "randproj"])
        >>> list(rows.to_df().columns)
        [('pca', 'Global Score Evaluation'), ('randproj', 'Global Score Evaluation')]
        >>> saved.result("pca", "iris")["coords"].shape
        (150, 2)

        Plotting both panels loads the coordinates for both methods. Use
        the score label from the table when choosing a metric to show.

        >>> from drnb.plot import plot_grid
        >>> fig, axes = plot_grid(rows, metrics="Global Score Evaluation")
        >>> axes.shape
        (1, 2)

        To select the same points in both fits, display the returned
        widget in a live notebook.

        >>> from drnb.plot import plot_linked
        >>> iris = rows["iris"]
        >>> widget = plot_linked(iris["pca"], iris["randproj"])
        >>> sum(len(t.ids) for t in widget.data if t.xaxis == "x2")
        150
        """
        return select_results(self, datasets, methods)

    def to_df(
        self,
        datasets: list[str] | str | None = None,
        methods: list[str] | str | None = None,
        metrics: list[str] | str | None = None,
    ):
        """Read saved scores into a DataFrame without loading coordinates.

        Datasets index the rows. Columns have two levels, method and metric.
        Each filter takes one name or an ordered list. Use the metric headings
        in ``exp.to_df().columns``, such as "rte-5", or full score labels.
        An ambiguous short name raises an error. A requested metric with
        no saved value gives NaN, including a misspelled name.

        A warning flags differing recorded inputs across methods or
        conflicting labels among the scores shown for a dataset.
        """
        return to_df_report(self, datasets=datasets, methods=methods, metrics=metrics)

    def plot_paired(
        self,
        methods: Sequence[str],
        metric: str,
        datasets: Sequence[str] | str | None = None,
        *,
        sort: Literal["difference", "left", "right"] | None = None,
        show_values: bool = True,
        value_format: str = ".3f",
        theme: ThemeSpec = "default",
        title: str | None = None,
        subtitle: str = "",
        footer: str = "",
        figsize: tuple[float, float] | None = None,
        ax: Axes | None = None,
        show: bool = False,
    ):
        """Compare one saved metric for two methods, with one row per dataset.

        Parameters
        ----------
        methods : pair of str
            Method names in left, right order.
        metric : str
            Stored score label or unique short name, e.g. "nnp-15".
        datasets : str or sequence of str, optional
            Dataset names in display order. Defaults to all datasets.
        sort : {"difference", "left", "right"}, optional
            Sort ascending by right minus left or either score. Missing
            values sort last. By default, keep dataset order.
        show_values : bool, default True
            Print both values alongside each pair.
        value_format : str, default ".3f"
            Format specifier for displayed scores, e.g. ".1%" for fractions.
        theme : {"default", "paper", "dark"} or Theme, optional
            Style the figure and labels.
        title, subtitle, footer : str, optional
            Text for a new figure. The title defaults to the metric name.
        figsize : pair of float, optional
            Width and height of a new figure in inches.
        ax : Axes, optional
            Existing panel. Set size and annotations on its parent figure.
        show : bool, default False
            Display the plot immediately and return None.

        Returns
        -------
        matplotlib.axes.Axes or None
            Editable comparison unless show=True.
        """
        from drnb.plot import plot_paired

        if isinstance(methods, str) or len(methods) != 2 or methods[0] == methods[1]:
            raise ValueError("Select two distinct methods")
        if not isinstance(metric, str):
            raise ValueError("Select one metric")
        scores = to_df_report(
            self,
            datasets=datasets,
            methods=list(methods),
            metrics=metric,
            require_known=True,
        )
        if title is None:
            title = metric if ax is None else ""
        return plot_paired(
            scores.droplevel("metric", axis=1),
            methods[0],
            methods[1],
            sort=sort,
            show_values=show_values,
            value_format=value_format,
            theme=theme,
            title=title,
            subtitle=subtitle,
            footer=footer,
            figsize=figsize,
            ax=ax,
            show=show,
        )

    def _version_for(self, method_name: str, dataset: str) -> Any:
        run_entry = self.run_info.get(method_name, {}).get(dataset)
        if run_entry and "version_info" in run_entry:
            return run_entry["version_info"]
        res = self.results.get(method_name, {}).get(dataset)
        try:
            if res is not None and "version_info" in res:
                return res["version_info"]
        except FileNotFoundError:
            pass
        return dict(UNKNOWN_VERSION_INFO)

    def versions(self, *, as_df: bool = False):
        """Return embedder version metadata per method/dataset.

        By default, a method maps directly to its version information if all
        its datasets agree. Otherwise it maps dataset names to version information.
        A chain reports its components in order. With ``as_df=True``, each
        method and dataset gets one row per component, even if versions agree.
        An external runner that omits its report leaves the package and
        version unknown. Installing that package in the host cannot fill
        in the missing information.
        """

        def _version_row(
            method: str, dataset: str, info: Any, *, component_idx: int | None
        ) -> dict[str, Any]:
            if not isinstance(info, dict):
                info = {
                    "package": UNKNOWN_VERSION_INFO["package"],
                    "version": str(info),
                }
            return {
                "method": method,
                "dataset": dataset,
                "package": info.get("package", UNKNOWN_VERSION_INFO["package"]),
                "version": info.get("version", UNKNOWN_VERSION_INFO["version"]),
                "component": component_idx,
            }

        version_map: dict[str, dict[str, Any]] = {}
        for _, method_name in self.methods:
            datasets = set(self.run_info.get(method_name, {}).keys()) | set(
                self.results.get(method_name, {}).keys()
            )
            if not datasets:
                continue
            ordered_datasets = [ds for ds in self.datasets if ds in datasets]
            for ds in datasets:
                if ds not in ordered_datasets:
                    ordered_datasets.append(ds)
            method_versions: dict[str, Any] = {}
            for dataset in ordered_datasets:
                method_versions[dataset] = self._version_for(method_name, dataset)
            if method_versions:
                version_map[method_name] = method_versions

        if not as_df:
            return _condense_versions(version_map)

        rows: list[dict[str, Any]] = []
        for method, ds_map in version_map.items():
            for dataset, info in ds_map.items():
                if isinstance(info, list):
                    for idx, component in enumerate(info):
                        rows.append(
                            _version_row(method, dataset, component, component_idx=idx)
                        )
                else:
                    rows.append(_version_row(method, dataset, info, component_idx=None))

        try:
            import pandas as pd
        except ModuleNotFoundError as exc:  # pragma: no cover - dependency guard
            raise RuntimeError(
                "pandas is required to return versions as a DataFrame"
            ) from exc

        columns = [
            "method",
            "dataset",
            "package",
            "version",
            "component",
        ]
        return pd.DataFrame(rows, columns=columns)


def _condense_versions(version_map: dict[str, dict[str, Any]]) -> dict[str, Any]:
    condensed: dict[str, Any] = {}
    for method, ds_versions in version_map.items():
        unique: dict[str, Any] = {}
        for info in ds_versions.values():
            serialized = json.dumps(info, sort_keys=True, default=str)
            unique.setdefault(serialized, info)
        if len(unique) == 1:
            condensed[method] = next(iter(unique.values()))
        else:
            condensed[method] = ds_versions
            log.warning(
                "Multiple versions for method %s: %s",
                method,
                list(unique.values()),
            )
    return condensed


@dataclass
class ExperimentInfo:
    """Saved settings and recorded versions, in the order used by the experiment."""

    name: str
    methods: list[str]
    datasets: list[str]
    evaluations: list
    versions: dict[str, Any]


def experiment_info(
    experiment_name: str, *, drnb_home: Path | str | None = None
) -> ExperimentInfo:
    """Read the manifest only. Methods are display names, including any custom labels.

    Versions use the same grouping as Experiment.versions(). A version absent
    from the manifest is reported as unknown without consulting the result.
    """
    directory, manifest = read_manifest(experiment_name, drnb_home)
    methods = [entry["name"] for entry in manifest.get("methods", [])]
    records = manifest.get("run_info", {})
    versions = {
        method: {
            ds: record.get("version_info", dict(UNKNOWN_VERSION_INFO))
            for ds, record in records[method].items()
        }
        for method in methods
        if records.get(method)
    }
    return ExperimentInfo(
        name=directory.name,
        methods=methods,
        datasets=manifest.get("datasets", []),
        evaluations=manifest["evaluations"],
        versions=_condense_versions(versions),
    )


def read_experiment(
    experiment_name: str, *, drnb_home: Path | str | None = None
) -> Experiment:
    """Reopen a comparison by name without loading its saved fits.

    Set ``drnb_home`` to the parent of ``experiments/`` and ``data/``, or
    leave it unset to use DRNB_HOME. The returned Experiment keeps that
    home for subsequent runs and saves.

    Only the manifest is read here. Each result path is checked on first
    use. Call ``to_df()`` to read scores, ``result(method, dataset)`` to load
    all fields of one fit or ``run()`` to resume and write checkpoints.
    Reopen before writing if another notebook has saved changes.
    """
    directory, manifest = read_manifest(experiment_name, drnb_home)
    log.info("Reading experiment %s from %s", experiment_name, directory)
    # A copied directory can still have the original name in its manifest.
    exp = Experiment(
        name=directory.name,
        drnb_home=directory.parents[1],
        warn_on_existing=False,
        datasets=manifest.get("datasets", []),
        evaluations=manifest["evaluations"],
        run_info=manifest.get("run_info", {}),
    )
    exp._saved.remember(directory, exp.run_info)
    for entry in manifest.get("methods", []):
        name = entry["name"]
        exp.methods.append((method_from_manifest(entry["method"]), name))
        if records := exp.run_info.get(name):
            exp.results[name] = lazy_method_results(
                directory, name, records, exp.datasets, exp._saved
            )
    return exp
