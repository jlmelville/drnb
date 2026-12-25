from __future__ import annotations

import json
import shutil
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from drnb.embed import check_embed_method, get_embedder_name
from drnb.eval.factory import create_evaluators
from drnb.experiment.common import (
    EXPERIMENT_FORMAT_VERSION,
    RUN_STATUS_COMPLETED,
    RUN_STATUS_MISSING,
    check_experiment_method,
    expected_eval_labels,
    expected_eval_labels_from_evaluators,
    json_safe,
    matches_prepared_input,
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
    experiment_dir,
    experiment_storage_state,
    manifest_path,
    shard_dir,
)
from drnb.experiment.report import (
    plot as plot_report,
)
from drnb.experiment.report import (
    status as status_report,
)
from drnb.experiment.report import (
    to_df as to_df_report,
)
from drnb.experiment.runner import result_progress, run_missing_evaluations
from drnb.io.dataset import prepared_input_digest
from drnb.log import log
from drnb.plot.themes import DEFAULT_OTHER_COLOR, ThemeSpec
from drnb.util import dts_to_str

if TYPE_CHECKING:
    import numpy as np
    import pandas as pd
    from matplotlib.axes import Axes
    from matplotlib.cm import ScalarMappable

    from drnb.plot.annotations import Callout
    from drnb.plot.colorby import ColorByLike
    from drnb.plot.grid import GridAxes
    from drnb.plot.palette import Highlight, Palette

__all__ = [
    "Experiment",
    "read_experiment",
    "merge_experiments",
    "short_col",
]

UNKNOWN_VERSION_INFO = {"package": "unknown", "version": "unknown"}


def ensure_experiment_name(experiment_name: str | None) -> str:
    """Ensure that the experiment name is not empty and return a default name if it is."""
    if experiment_name is None or not experiment_name:
        experiment_name = f"experiment-{dts_to_str()}"
        log.info("Using experiment name: %s", experiment_name)
    return experiment_name


@dataclass
class Experiment:
    """Run and checkpoint embedding experiments."""

    name: str = ""
    datasets: list[str] = field(default_factory=list)
    methods: list = field(default_factory=list)
    results: dict[str, dict[str, Any]] = field(default_factory=dict)
    evaluations: list = field(default_factory=list)
    verbose: bool = False
    drnb_home: Path | str | None = None
    warn_on_existing: bool = True
    run_info: dict[str, dict[str, dict[str, Any]]] = field(default_factory=dict)

    def __post_init__(self):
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
        """Add a registered method or chain. The optional name is a display label."""
        method = check_embed_method(method, params)
        check_experiment_method(method)
        if not name:
            name = get_embedder_name(method)
        if self._has_method_name(name):
            raise ValueError(f"Experiment already has a embedding method '{name}'")
        self.methods.append((method, name))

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
        self.evaluations = merge_evaluations(self.evaluations, normalized)

    def _has_method_name(self, name: str) -> bool:
        return any(method_name == name for _, method_name in self.methods)

    def _validate_for_write(self):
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

    def _lazy_result(self, method_name: str, dataset: str) -> LazyResult:
        run_record = self.run_info.get(method_name, {}).get(dataset)
        shard_path = shard_dir(
            self.name, self.drnb_home, method_name, dataset, run_record, create=False
        )
        return LazyResult(shard_path, drnb_home=self.drnb_home)

    def run(self):
        """Run and checkpoint each dataset/method pair as it completes.

        Appending evaluations reuses matching saved coordinates and scores.
        A known input change warns on a completed task and blocks new work on it.
        Changing the method or editing earlier evaluations can replace the fit.
        Use a new experiment name to keep the original results.
        """
        self._validate_for_write()
        self.name = ensure_experiment_name(self.name)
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
            signature, compatible = resume_signatures(
                method, self.evaluations, self.run_info.get(method_name, {})
            )
            for dataset in self.datasets:
                run_record = self.run_info.get(method_name, {}).get(dataset)
                existing = method_results.get(dataset)
                if isinstance(existing, LazyResult):
                    existing = existing.for_resume()
                status, _, _, missing = result_progress(existing, expected_labels)
                prior_sig = run_record.get("signature") if run_record else None
                ctx = existing.get("context") if existing else None
                if matches_prepared_input(ctx, digests) is False:
                    message = (
                        f"Prepared input changed for {method_name!r} on {dataset!r}. "
                        "The saved fit is unchanged. Restore the original dataset "
                        "or start a new experiment."
                    )
                    if status == RUN_STATUS_COMPLETED and prior_sig in compatible:
                        log.warning(message)
                        continue
                    raise ValueError(message)

                if (
                    existing is not None
                    and status != RUN_STATUS_MISSING
                    and prior_sig in compatible
                ):
                    if status == RUN_STATUS_COMPLETED:
                        log.info(
                            "Skipping %s on %s (already completed)",
                            method_name,
                            dataset,
                        )
                        continue
                    log.info(
                        "Reusing coordinates for %s on %s to compute %d missing scores",
                        method_name,
                        dataset,
                        len(missing),
                    )
                    if isinstance(existing, LazyResult):
                        existing = existing.materialize()
                    embed_result = run_missing_evaluations(
                        evaluators,
                        dataset,
                        existing.copy(),
                        missing,
                        expected_labels,
                        drnb_home=self.drnb_home,
                    )
                else:
                    if prior_sig is not None and prior_sig not in compatible:
                        log.info(
                            "Rerunning %s on %s due to changed settings",
                            method_name,
                            dataset,
                        )
                    # Only a fit needs the embedding implementation. Its home can
                    # differ from the source of saved coordinates after a merge.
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
        checkpoint.publish(manifest, updated=bool(run_info_updates))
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
        """Delete on-disk data for this experiment but keep the in-memory setup."""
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

    def save(self, name: str | None = None):
        """Save results and pending settings. A new name makes an independent copy."""
        self._validate_for_write()
        target = ensure_experiment_name(self.name if name is None else name)
        expected_labels = expected_eval_labels(self.evaluations)
        if target != self.name and experiment_storage_state(target, self.drnb_home)[0]:
            raise ValueError(f"Destination experiment already exists: {target}")
        checkpoint = Checkpoint(self._storage_dir(target))
        run_info_updates: dict[str, dict[str, dict[str, Any]]] = {}
        copies: list[tuple[LazyResult, Path]] = []
        for method, method_name in self.methods:
            method_results = self.results.get(method_name, {})
            signature = param_signature(method, self.evaluations)
            for dataset, result in method_results.items():
                run_record = self.run_info.get(method_name, {}).get(dataset)
                if isinstance(result, LazyResult):
                    if run_record is not None:
                        # Keep the original run signature and avoid loading large arrays.
                        dest = shard_dir(
                            target, self.drnb_home, method_name, dataset, run_record
                        )
                        if dest != result.shard_dir:
                            shutil.copytree(result.shard_dir, dest)
                            copies.append((result, dest))
                        continue
                    result = result.materialize()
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
        for result, dest in copies:
            result.shard_dir = dest

    def status(self):
        return status_report(self)

    def result(self, method: str, dataset: str) -> dict:
        """Return one complete pipeline result, loading only that run if saved.

        For example, plot_embedding(exp.result("umap", "iris"), backend="plotly").
        """
        try:
            result = self.results[method][dataset]
        except KeyError:
            raise KeyError(f"No result for {method!r} on {dataset!r}") from None
        return result.materialize() if isinstance(result, LazyResult) else result

    def to_df(
        self,
        datasets: list[str] | str | None = None,
        methods: list[str] | str | None = None,
        metrics: list[str] | str | None = None,
    ):
        """Compare scores. Each selection accepts one name or an ordered list.

        Warn when methods shown for a dataset have different recorded inputs.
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

        By default returns a nested dict of the form:
        {method_name: {dataset: version_info or [version_info,...]}}.
        If ``as_df`` is True, returns a DataFrame with one row per version entry
        (chained embedders create multiple rows, one per component).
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

    def plot(
        self,
        datasets: Sequence[str] | str | None = None,
        methods: Sequence[str] | str | None = None,
        figsize: tuple[float, float] | None = None,
        align: bool = True,
        grid_color: str | None = None,
        *,
        axes: GridAxes | None = None,
        theme: ThemeSpec = "default",
        title: str = "",
        subtitle: str = "",
        footer: str = "",
        row_titles: Mapping[str, str] | None = None,
        column_titles: Mapping[str, str] | None = None,
        metric_format: str | None = None,
        metrics: Sequence[str] | str | None = None,
        labels: pd.DataFrame | pd.Series | np.ndarray | range | None = None,
        palette: Palette | Literal[False] | None = None,
        legend: bool | Literal["row", "force"] = "row",
        highlight: Highlight | None = None,
        other_color: str | None = DEFAULT_OTHER_COLOR,
        label_centers: bool = False,
        callouts: Sequence[Callout] = (),
        color_by: ColorByLike | None = None,
        data: np.ndarray | None = None,
        vmin: float | None = None,
        vmax: float | None = None,
        colorbar: bool | Literal["row"] | Callable[[ScalarMappable], object] = "row",
        cex: float | None = None,
        alpha_scale: float | None = None,
        pc_axes: bool = False,
        flipx: bool = False,
        flipy: bool = False,
        show_axes: bool = False,
        equal_axes: bool = True,
        show: bool | None = None,
    ):
        """Plot saved embeddings by dataset (rows) and method (columns).

        Parameters
        ----------
        datasets, methods : str or sequence of str, optional
            Names in display order. Defaults to the complete experiment.
            For a large experiment, select a few datasets at a time.
        figsize : pair of float, optional
            Width and height of a new figure in inches.
        align : bool, default True
            Rotate, reflect and translate each display to match the first
            available fit in its row. Different recorded inputs trigger a
            warning. Use False if the points differ or their order changed.
        grid_color : color, optional
            Vertical divider color. Use an empty string to hide the lines.
        axes : Axes or array-like of Axes, optional
            Existing panels matching the selected datasets and methods.
        theme : {"default", "paper", "dark"} or Theme, optional
            Style the figure without changing the class palette.
        title, subtitle, footer : str, optional
            Figure text. With existing axes, annotate their figure directly.
        row_titles, column_titles : mapping, optional
            Display names keyed by dataset and method, respectively.
        metrics : str or sequence of str, optional
            Stored labels or unique short names such as "nnp-15". Missing
            scores get a dash. Displaying scores never recomputes them.
        metric_format : str, optional
            Template with {label} and {value}, e.g. "{value:.2%} retained".
        labels : array-like or DataFrame, optional
            Labels shared across panels, in point order. Defaults to the
            last saved target column for each dataset.
        palette : str, sequence, mapping or False, optional
            Palette name, colors or label-to-color mapping. False ignores
            saved palettes.
        legend : {"row", True, False, "force"}, default "row"
            Share a legend for matching targets, request one per panel,
            hide legends or force large legends to appear.
        highlight : sequence or mapping, optional
            Labels to draw in front, optionally mapped to colors.
        other_color : color or None, default "#b8c5cf"
            Color of unselected points. None hides them.
        label_centers : bool, default False
            Label group medians in each panel.
        callouts : sequence of Callout, optional
            Annotate the same point masks across all panels.
        color_by : str, tuple or callable, optional
            Compute a diagnostic for the point colors. Choose "nbrpres",
            "rte", "lid", "ko", "so", (name, options) or a callable
            accepting (data, labels, coords, context).
        data : ndarray, optional
            Shared input features for diagnostics. Otherwise load as needed.
        vmin, vmax : float, optional
            Bounds for the diagnostic color scale.
        colorbar : {"row", True, False} or callable, default "row"
            Share compatible scales within a row, request separate bars,
            hide bars or supply a function accepting a ScalarMappable.
        cex, alpha_scale : float, optional
            Marker area in square points and opacity from 0 to 1. Each
            defaults to an estimate based on panel size and point count.
        pc_axes : bool, default False
            Display each embedding along its first two principal components.
        flipx, flipy : bool, default False
            Reflect the displayed x or y coordinates.
        show_axes : bool, default False
            Draw axis lines, ticks and labels.
        equal_axes : bool, default True
            Use the same physical scale on both axes.
        show : bool, optional
            Display immediately. Defaults to True for a new figure and
            False for existing axes.

        Returns
        -------
        (Figure, ndarray) or None
            The figure and a two-dimensional array of panels unless the
            plot was displayed immediately.
        """
        return plot_report(
            self,
            datasets=datasets,
            methods=methods,
            figsize=figsize,
            align=align,
            grid_color=grid_color,
            theme=theme,
            title=title,
            subtitle=subtitle,
            footer=footer,
            row_titles=row_titles,
            column_titles=column_titles,
            metric_format=metric_format,
            axes=axes,
            metrics=metrics,
            show=show,
            labels=labels,
            palette=palette,
            legend=legend,
            highlight=highlight,
            other_color=other_color,
            label_centers=label_centers,
            callouts=callouts,
            color_by=color_by,
            data=data,
            vmin=vmin,
            vmax=vmax,
            colorbar=colorbar,
            cex=cex,
            alpha_scale=alpha_scale,
            pc_axes=pc_axes,
            flipx=flipx,
            flipy=flipy,
            show_axes=show_axes,
            equal_axes=equal_axes,
        )

    @classmethod
    def _from_manifest(cls, manifest_path: Path) -> Experiment:
        with open(manifest_path, encoding="utf-8") as f:
            manifest = json.load(f)

        exp = cls(warn_on_existing=False)
        version = manifest.get("format_version")
        if version != EXPERIMENT_FORMAT_VERSION:
            raise ValueError(f"Unsupported experiment format version {version}")
        # A copied or renamed directory can still have the original name in its manifest.
        exp.name = manifest_path.parent.name
        exp.drnb_home = manifest_path.absolute().parents[2]
        exp.datasets = manifest.get("datasets", [])
        exp.evaluations = manifest.get("evaluations", [])
        # convert e.g. ["nnp", dict(n_neighbors=[15, 50, 150])] to a tuple
        for i, evaluation in enumerate(exp.evaluations):
            if isinstance(evaluation, list):
                exp.evaluations[i] = (evaluation[0], evaluation[1])
        exp.run_info = manifest.get("run_info", {})
        exp.methods = []
        for method_entry in manifest.get("methods", []):
            method_name = method_entry.get("name", "")
            method_config = method_from_manifest(method_entry.get("method", {}))
            exp.methods.append((method_config, method_name))

        exp._storage_dir(exp.name, create=False)
        exp.results = {}
        for _, method_name in exp.methods:
            method_results = {}
            run_entries = exp.run_info.get(method_name, {})
            for dataset in run_entries:
                method_results[dataset] = exp._lazy_result(method_name, dataset)
            if method_results:
                exp.results[method_name] = method_results
        return exp


def read_experiment(
    experiment_name: str, *, drnb_home: Path | str | None = None
) -> Experiment:
    """Reopen a saved experiment in the specified home or the current DRNB_HOME."""
    manifest = manifest_path(experiment_name, drnb_home, create=False)
    if not manifest.exists():
        raise FileNotFoundError(f"No manifest found for experiment '{experiment_name}'")
    log.info("Reading experiment %s from %s", experiment_name, manifest.parent)
    return Experiment._from_manifest(manifest)
