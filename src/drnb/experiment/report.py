from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from drnb.experiment.common import (
    RUN_STATUS_MISSING,
    RUN_STATUS_PARTIAL_EVALS,
    expected_eval_labels,
    matches_prepared_input,
    recorded_signature,
    results_by_label,
    resume_signatures,
    short_col,
)
from drnb.log import log
from drnb.types import EmbeddingInput

if TYPE_CHECKING:
    from drnb.experiment import Experiment


def status(experiment: Experiment):
    """Return a status summary DataFrame (rows=datasets, columns=methods)."""
    import pandas as pd

    from drnb.experiment.runner import result_progress

    methods = [name for _, name in experiment.methods]
    expected_labels = expected_eval_labels(experiment.evaluations)
    digests = {}
    df = pd.DataFrame(index=experiment.datasets, columns=methods)
    for config, method in experiment.methods:
        requested, compatible = resume_signatures(
            config, experiment.evaluations, experiment.run_info.get(method, {})
        )
        for dataset in experiment.datasets:
            res = experiment.results.get(method, {}).get(dataset)
            # A saved count can match even when the definition of a score changed.
            status_value, completed, expected, _ = result_progress(res, expected_labels)
            record = experiment.run_info.get(method, {}).get(dataset)
            if res is None or status_value == RUN_STATUS_MISSING:
                df.loc[dataset, method] = status_value
                continue
            if matches_prepared_input(res.get("context"), digests) is False:
                df.loc[dataset, method] = "input changed"
            elif recorded_signature(record, requested) not in compatible:
                df.loc[dataset, method] = "stale"
            elif status_value == RUN_STATUS_PARTIAL_EVALS:
                df.loc[dataset, method] = (
                    f"{RUN_STATUS_PARTIAL_EVALS}({completed}/{expected})"
                )
            else:
                df.loc[dataset, method] = status_value
    return df


def _select(
    names: Sequence[str] | str | None, choices: list[str], kind: str
) -> list[str]:
    """Keep the requested order, including configured runs without a result."""
    if names is None:
        return choices
    selected = [names] if isinstance(names, str) else list(names)
    for name in selected:
        if choices and name not in choices:
            raise ValueError(
                f"Unknown {kind} {name!r}. Available: {', '.join(choices)}"
            )
    return selected


def warn_if_inputs_differ(dataset: str, results: dict[str, Any]) -> None:
    """Compare only known inputs for methods visible in this report row."""
    if len(results) < 2:
        return
    groups: dict[str, list[str]] = {}
    for method, result in results.items():
        digest = getattr(result.get("context"), "input_digest", None)
        if digest:
            groups.setdefault(digest, []).append(method)
    if len(groups) > 1:
        log.warning(
            "Methods compared on %r used different inputs (%s). "
            "Check preprocessing and row order.",
            dataset,
            " vs ".join(", ".join(group) for group in groups.values()),
        )


def to_df(
    experiment: Experiment,
    datasets: Sequence[str] | str | None = None,
    methods: list[str] | str | None = None,
    metrics: list[str] | str | None = None,
    *,
    require_known: bool = False,
):
    """Convert the results of the experiment to a DataFrame."""
    import pandas as pd

    methods = _select(methods, [name for _, name in experiment.methods], "method")
    datasets = _select(datasets, experiment.datasets, "dataset")
    if not methods:
        return pd.DataFrame()
    rows, columns = _selected_scores(
        experiment, datasets, methods, metrics, require_known=require_known
    )
    if not columns and metrics is None:
        return pd.DataFrame()
    labels = set(columns.values())
    for i, dataset in enumerate(datasets):
        visible = {
            method: experiment.results[method][dataset]
            for method in methods
            if not labels.isdisjoint(rows[method][i])
        }
        warn_if_inputs_differ(dataset, visible)
    frames = [
        pd.DataFrame(
            rows[method], index=datasets, columns=list(columns.values())
        ).set_axis(list(columns), axis=1)
        for method in methods
    ]
    return pd.concat(frames, axis=1, keys=methods, names=["method", "metric"])


def _selected_scores(
    experiment: Experiment,
    datasets: list[str],
    methods: list[str],
    metrics: str | Sequence[str] | None,
    *,
    require_known: bool,
) -> tuple[dict[str, list[dict[str, float]]], dict[str, str]]:
    """Use the same stored labels for tables and panel captions."""
    rows = {
        method: _score_rows(experiment.results.get(method, {}), datasets)
        for method in methods
    }
    labels = list(
        dict.fromkeys(
            label for group in rows.values() for row in group for label in row
        )
    )
    if not labels and metrics is None:
        return rows, {}
    expected = expected_eval_labels(experiment.evaluations)
    return rows, _metric_columns(labels, metrics, expected, require_known=require_known)


class ExperimentSelection(dict[str, dict[str, Mapping[str, Any] | None]]):
    """Dataset rows with the evaluation settings needed to identify missing scores."""

    def __init__(
        self,
        experiment: Experiment,
        datasets: Sequence[str] | str | None,
        methods: Sequence[str] | str | None,
    ):
        datasets = _select(datasets, experiment.datasets, "dataset")
        methods = _select(methods, [name for _, name in experiment.methods], "method")
        if not datasets or not methods:
            raise ValueError("Select at least one dataset and one method")
        super().__init__(
            {
                dataset: {
                    method: experiment.results.get(method, {}).get(dataset)
                    for method in methods
                }
                for dataset in datasets
            }
        )
        self.evaluations = experiment.evaluations


def grid_scores(
    rows: Mapping[str, Mapping[str, EmbeddingInput | None]],
    metrics: str | Sequence[str] | None,
) -> list[list[dict[str, float | None]]]:
    """Resolve stored labels across the whole grid without reading coordinates."""
    if not metrics:
        return [[{} for _ in row] for row in rows.values()]

    scores = [
        [_scores(r) if isinstance(r, Mapping) else {} for r in row.values()]
        for row in rows.values()
    ]
    labels = list(
        dict.fromkeys(key for row in scores for panel in row for key in panel)
    )
    expected = (
        expected_eval_labels(rows.evaluations)
        if isinstance(rows, ExperimentSelection)
        else None
    )
    columns = _metric_columns(labels, metrics, expected, require_known=True)
    return [
        [{label: panel.get(label) for label in columns.values()} for panel in row]
        for row in scores
    ]


def _scores(result: Mapping[str, Any] | None) -> dict[str, float]:
    evaluations = result.get("evaluations", []) if result is not None else []
    return {key: ev.value for key, ev in results_by_label(evaluations).items()}


def _score_rows(results: dict[str, Any], datasets: list[str]) -> list[dict[str, float]]:
    return [_scores(results.get(dataset)) for dataset in datasets]


def _metric_columns(
    labels: list[str],
    metrics: str | Sequence[str] | None = None,
    expected: list[str] | None = None,
    *,
    require_known: bool = False,
) -> dict[str, str]:
    """Map report headings to stored labels. Shorten only unambiguous names."""
    configured = set(expected or [])
    short_counts = Counter(short_col(label) for label in configured)
    for label in set(labels) - configured:
        if short_counts[label] > 1:
            raise ValueError(
                f"Ambiguous stored metric {label!r}. Recompute its scores."
            )
    known = configured.union(labels)
    counts = Counter(short_col(label) for label in known)
    columns = {
        short_col(label)
        if counts[short_col(label)] == 1 and not label.startswith(("lp-", "lpb-"))
        else label: label
        for label in labels
    }
    if metrics is None:
        return columns

    # A configured score can be absent from an entire page of a saved experiment.
    by_short = {short_col(label): label for label in known}
    selected = {}
    for key in [metrics] if isinstance(metrics, str) else metrics:
        if key not in known and counts[key] > 1:
            choices = sorted(label for label in known if short_col(label) == key)
            raise ValueError(f"Ambiguous metric {key!r}. Choose from {choices}")
        selected[key] = key if key in known else by_short.get(key, key)
        if require_known and selected[key] not in known:
            raise ValueError(f"Unknown metric {key!r}. Available: {sorted(known)}")
    return selected


def get_metric_names(results: dict[str, Any]) -> list[str]:
    """List report headings across all datasets, including partial results."""
    rows = _score_rows(results, list(results))
    labels = list(dict.fromkeys(key for row in rows for key in row))
    return list(_metric_columns(labels))


def results_to_df(results: dict[str, Any], datasets: list[str] | None = None):
    """Convert the results of an experiment to a DataFrame."""
    import pandas as pd

    if datasets is None:
        datasets = list(results)
    rows = _score_rows(results, datasets)
    df = pd.DataFrame(rows, index=datasets)
    if df.empty:
        return pd.DataFrame()
    df.columns = list(_metric_columns(list(df.columns)))
    return df
