from __future__ import annotations

import json
import shutil
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from drnb.embed import check_embed_method, get_embedder_name
from drnb.experiment.common import (
    EXPERIMENT_FORMAT_VERSION,
    MANIFEST_JSON,
    RUN_STATUS_COMPLETED,
    RUN_STATUS_PARTIAL_EVALS,
    expected_eval_labels,
    json_safe,
    merge_evaluations,
    method_from_manifest,
    method_to_manifest,
    normalize_evaluations,
    now_iso,
    param_signature,
    recorded_signature,
    short_col,
)
from drnb.experiment.merge import merge_experiments
from drnb.experiment.persistence import (
    LazyResult,
    experiment_dir,
    experiment_storage_state,
    manifest_path,
    shard_dir,
    write_result_shard,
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
from drnb.io import get_path
from drnb.io.dataset import prepared_input_digest
from drnb.log import log
from drnb.util import dts_to_str

if TYPE_CHECKING:
    from drnb.plot.grid import GridAxes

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
        if not self.warn_on_existing or not self.name:
            return
        exp_dir, manifest = experiment_storage_state(self.name, self.drnb_home)
        if exp_dir is None or self.run_info:
            return
        log.warning(
            "Experiment directory already exists: %s. Existing shards may be reused; "
            "use a new name or clear_storage() if you want a fresh run.",
            exp_dir,
        )

    def add_method(self, method, *, params=None, name: str = ""):
        """Add an embedding method to the experiment."""
        method = check_embed_method(method, params)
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
        """Add one or more evaluation metrics (deduped by equality)."""
        normalized = normalize_evaluations(evaluations)
        self.evaluations = merge_evaluations(self.evaluations, normalized)

    def _has_method_name(self, name: str) -> bool:
        return any(method_name == name for _, method_name in self.methods)

    def _ensure_unique(self):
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

    def _write_result_shard(
        self, method_name: str, dataset: str, embed_result: dict
    ) -> Path:
        run_record = self.run_info.get(method_name, {}).get(dataset)
        return write_result_shard(
            self.name,
            self.drnb_home,
            method_name,
            dataset,
            embed_result,
            run_record,
        )

    def run(self):
        """Run and checkpoint each dataset/method pair as it completes.

        A matching run can reuse saved coordinates for missing scores. Changing
        method settings or the evaluation list can refit and replace a result.
        Use a new experiment name to keep the original results.
        """
        import drnb.embed.pipeline as pl

        self.name = ensure_experiment_name(self.name)
        self._ensure_unique()
        expected_labels = expected_eval_labels(self.evaluations)
        exp_existing, manifest_existing = experiment_storage_state(
            self.name, self.drnb_home
        )
        exp_dir = self._storage_dir(self.name)
        if (
            self.warn_on_existing
            and (exp_existing is not None or manifest_existing is not None)
            and not self.run_info
        ):
            log.warning(
                "Experiment directory already exists: %s. Existing shards may be reused; "
                "use a new name or clear_storage() if you want a fresh run.",
                exp_dir,
            )
        log.info("Experiment %s writing to %s", self.name, exp_dir)
        run_info_updates: dict[str, dict[str, dict[str, Any]]] = {}
        for method, method_name in self.methods:
            pipeline = pl.create_pipeline(
                method=method,
                data_config={"drnb_home": Path(self.drnb_home)}
                if self.drnb_home is not None
                else None,
                eval_metrics=self.evaluations,
                plot=False,
                verbose=self.verbose,
            )
            method_results = self.results.get(method_name)
            if method_results is None:
                method_results = {}
                self.results[method_name] = method_results
            signature = param_signature(method, self.evaluations)
            for dataset in self.datasets:
                run_record = self.run_info.get(method_name, {}).get(dataset)
                existing = method_results.get(dataset)
                if isinstance(existing, LazyResult):
                    try:
                        existing = existing.materialize()
                    except FileNotFoundError:
                        existing = None
                status, completed, expected_count, missing = result_progress(
                    existing, expected_labels
                )
                prior_sig = run_record.get("signature") if run_record else None

                if status == RUN_STATUS_COMPLETED and prior_sig == signature:
                    log.info(
                        "Skipping %s on %s (already completed)",
                        method_name,
                        dataset,
                    )
                    if dataset not in method_results:
                        method_results[dataset] = self._lazy_result(
                            method_name, dataset
                        )
                    continue

                if prior_sig is not None and prior_sig != signature:
                    log.info(
                        "Rerunning %s on %s due to signature mismatch (prior=%s current=%s)",
                        method_name,
                        dataset,
                        prior_sig,
                        signature,
                    )

                if (
                    status == RUN_STATUS_PARTIAL_EVALS
                    and prior_sig == signature
                    and existing
                    and missing
                ):
                    log.info(
                        "Reusing coords for %s on %s; computing %d missing evaluations",
                        method_name,
                        dataset,
                        len(missing),
                    )
                    embed_result = run_missing_evaluations(
                        pipeline, dataset, existing, missing, expected_labels
                    )
                    method_results[dataset] = embed_result
                else:
                    # A changed signature refits in the experiment's home, which
                    # can differ from the original source after a merge.
                    ctx = existing.get("context") if existing else None
                    if ctx is not None and ctx.input_digest is not None:
                        prepared_input_digest(
                            dataset, self.drnb_home, expected=ctx.input_digest
                        )
                    log.info("Running %s on %s", method_name, dataset)
                    embed_result = pipeline.run(dataset)
                    method_results[dataset] = embed_result

                shard_path = write_result_shard(
                    self.name,
                    self.drnb_home,
                    method_name,
                    dataset,
                    method_results[dataset],
                    run_record,
                )
                status_update, completed_update, expected_update, _ = result_progress(
                    method_results[dataset], expected_labels
                )
                self._update_run_info(
                    method_name,
                    dataset,
                    signature,
                    shard_path,
                    run_info_updates,
                    status=status_update,
                    evals_completed=completed_update,
                    evals_expected=expected_update,
                    version_info=method_results[dataset].get("version_info"),
                )

                self._write_manifest(run_info_updates)
                run_info_updates = {}

        self._write_manifest(run_info_updates)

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

    def _write_manifest(self, run_info_updates: dict):
        if run_info_updates:
            for method_name, datasets in run_info_updates.items():
                if method_name not in self.run_info:
                    self.run_info[method_name] = {}
                self.run_info[method_name].update(datasets)
        # Keep subsequent writes and cleanup in the same home, even after a chdir.
        self.drnb_home = get_path(self.drnb_home).absolute()
        exp_dir = experiment_dir(self.name, self.drnb_home, create=True)
        manifest = {
            "format_version": EXPERIMENT_FORMAT_VERSION,
            "name": self.name,
            "datasets": self.datasets,
            "methods": [
                {"name": name, "method": method_to_manifest(method)}
                for method, name in self.methods
            ],
            "evaluations": json_safe(self.evaluations),
            "run_info": self.run_info,
        }
        with open(exp_dir / MANIFEST_JSON, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)

    def clear_task(self, method_name: str, dataset: str):
        """Drop a single shard and run record so the pair will rerun on the next `run`."""
        run_record = self.run_info.get(method_name, {}).get(dataset)
        shard_dir_path = shard_dir(
            self.name, self.drnb_home, method_name, dataset, run_record, create=False
        )
        experiment_dir(
            self.name,
            self.drnb_home,
            create=False,
            methods=[method_name],
            datasets=[dataset],
        )
        if shard_dir_path.exists():
            shutil.rmtree(shard_dir_path)
        if method_name in self.run_info:
            self.run_info[method_name].pop(dataset, None)
        if method_name in self.results:
            self.results[method_name].pop(dataset, None)
            if not self.results[method_name]:
                self.results.pop(method_name, None)
        self._write_manifest({})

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
        target = ensure_experiment_name(self.name if name is None else name)
        self._ensure_unique()
        expected_labels = expected_eval_labels(self.evaluations)
        if target != self.name and experiment_storage_state(target, self.drnb_home)[0]:
            raise ValueError(f"Destination experiment already exists: {target}")
        self._storage_dir(target)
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
                shard_path = write_result_shard(
                    target,
                    self.drnb_home,
                    method_name,
                    dataset,
                    result,
                    run_record,
                )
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
        self.name = target
        self._write_manifest(run_info_updates)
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
        grid_color: str = "#dddddd",
        *,
        axes: GridAxes | None = None,
        metrics: Sequence[str] | str | None = None,
        show: bool | None = None,
        **kwargs,
    ):
        """Compare methods (columns) on one or more datasets (rows).

        Select each by name or an ordered sequence. For a large experiment,
        pass one group at a time from itertools.batched(exp.datasets, 4, strict=False).

        By default a new figure is displayed. Pass show=False or supply axes
        from Matplotlib to return (figure, axes) for further editing. The
        returned axes are always two-dimensional, even for a single panel.
        Use legend="row" for one legend per dataset or True for each panel.
        Diagnostic plots share a colorbar within a row by default. Use
        colorbar=True for separate bars or False to hide them. Different input
        sources and custom diagnostics keep separate guides.

        Pass metrics="rte-5-euclidean" or a sequence to annotate panels with
        stored scores. Short names must be unambiguous as in to_df(). Captions
        show full metric labels and a dash for missing scores. Plotting never
        recomputes the annotations.

        Different recorded inputs in a row trigger a warning. Use align=False
        if the points do not correspond in the same order across methods.
        """
        return plot_report(
            self,
            datasets=datasets,
            methods=methods,
            figsize=figsize,
            align=align,
            grid_color=grid_color,
            axes=axes,
            metrics=metrics,
            show=show,
            **kwargs,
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
        for i, eval in enumerate(exp.evaluations):
            if isinstance(eval, list):
                eval = (eval[0], eval[1])
                exp.evaluations[i] = eval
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
    experiment_name: str,
) -> Experiment:
    """Read an experiment from the repository using the v2 manifest/shard format."""
    manifest = manifest_path(experiment_name, None, create=False)
    if not manifest.exists():
        raise FileNotFoundError(f"No manifest found for experiment '{experiment_name}'")
    log.info("Reading experiment %s from %s", experiment_name, manifest.parent)
    return Experiment._from_manifest(manifest)
