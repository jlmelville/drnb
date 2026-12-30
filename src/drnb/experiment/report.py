from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

from drnb.experiment.common import (
    RUN_STATUS_MISSING,
    RUN_STATUS_PARTIAL_EVALS,
    combine_evaluations,
    expected_eval_labels,
    label_digests,
    matches_prepared_input,
    recorded_signature,
    results_by_label,
    resume_signatures,
    short_col,
)
from drnb.log import log
from drnb.types import EmbeddingInput

if TYPE_CHECKING:
    from drnb.eval.base import EvalResult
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
    names: Sequence[str] | str | None,
    choices: list[str],
    kind: str,
    *,
    allow_placeholders: bool = False,
) -> list[str]:
    """Keep the requested order, including configured runs without a result."""
    if names is None:
        return choices
    selected = [names] if isinstance(names, str) else list(names)
    if not choices and allow_placeholders:
        return selected
    for name in selected:
        if name not in choices:
            raise ValueError(
                f"Unknown {kind} {name!r}. Available: {', '.join(choices)}"
            )
    return selected


def _warn_if_labels_differ(dataset: str, scores: Iterable[EvalResult]) -> None:
    for column, digests in label_digests(scores).items():
        if len(digests) > 1:
            log.warning(
                "Scores on %r used different ordered labels for column %r.",
                dataset,
                column,
            )


def warn_if_inputs_differ(
    dataset: str, results: dict[str, Any], visible_labels: set[str] | None = None
) -> None:
    """Compare only known inputs for methods visible in this report row."""
    if visible_labels:
        _warn_if_labels_differ(
            dataset,
            (
                score
                for result in results.values()
                for score in result.get("evaluations", [])
                if score.label in visible_labels
            ),
        )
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


type _Row = dict[str, Mapping[str, Any] | None]


class ExperimentSelection(dict[str, _Row]):
    """Dataset rows and method columns referencing existing results.

    Selections support further selection, plotting and score tables. They have
    no checkpoint of their own. Result objects are shared with the source.
    """

    def __init__(self, rows: dict[str, _Row], evaluations: list):
        if not rows or not next(iter(rows.values())):
            raise ValueError("Select at least one dataset and one method")
        super().__init__(rows)
        self.evaluations = evaluations

    @property
    def datasets(self) -> list[str]:
        return list(self)

    @property
    def methods(self) -> list[str]:
        return list(next(iter(self.values())))

    def select(
        self,
        datasets: Sequence[str] | str | None = None,
        methods: Sequence[str] | str | None = None,
    ) -> ExperimentSelection:
        """Keep a subset of the current rows and columns in the requested order."""
        return select(self, datasets, methods)

    def to_df(
        self,
        datasets: Sequence[str] | str | None = None,
        methods: Sequence[str] | str | None = None,
        metrics: Sequence[str] | str | None = None,
    ):
        """Compare saved scores with the same headings as Experiment.to_df()."""
        return to_df(self, datasets=datasets, methods=methods, metrics=metrics)


def _selected_rows(
    source: Experiment | ExperimentSelection,
    datasets: Sequence[str] | str | None,
    methods: Sequence[str] | str | None,
) -> tuple[list[str], list[str], dict[str, _Row]]:
    """Keep the requested axis order, including repeated rows in score tables."""
    # Manually populated result panels can include named empty slots even
    # without configured axes. A completely empty experiment has no such slots.
    manual = not isinstance(source, ExperimentSelection) and bool(source.results)
    datasets = _select(datasets, source.datasets, "dataset", allow_placeholders=manual)
    if isinstance(source, ExperimentSelection):
        methods = _select(methods, source.methods, "method")
        rows = {ds: {m: source[ds][m] for m in methods} for ds in datasets}
    else:
        methods = _select(
            methods,
            [name for _, name in source.methods],
            "method",
            allow_placeholders=manual,
        )
        rows = {
            ds: {m: source.results.get(m, {}).get(ds) for m in methods}
            for ds in datasets
        }
    return datasets, methods, rows


def select(
    source: Experiment | ExperimentSelection,
    datasets: Sequence[str] | str | None,
    methods: Sequence[str] | str | None,
) -> ExperimentSelection:
    _, _, rows = _selected_rows(source, datasets, methods)
    return ExperimentSelection(rows, source.evaluations)


def combine(*selections: ExperimentSelection) -> ExperimentSelection:
    """Place selections side by side, aligning rows by dataset name.

    Methods must have distinct names. Keep datasets in first-seen order
    and use None where a selection has no result. No result files are read
    or written.
    """
    datasets = dict.fromkeys(ds for selection in selections for ds in selection)
    columns: dict[str, ExperimentSelection] = {}
    evaluations = []
    for selection in selections:
        for method in selection.methods:
            if method in columns:
                raise ValueError(f"Multiple selections contain method {method!r}")
            columns[method] = selection
        evaluations = combine_evaluations(evaluations, selection.evaluations)
    return ExperimentSelection(
        {
            ds: {m: source.get(ds, {}).get(m) for m, source in columns.items()}
            for ds in datasets
        },
        evaluations,
    )


def to_df(
    experiment: Experiment | ExperimentSelection,
    datasets: Sequence[str] | str | None = None,
    methods: Sequence[str] | str | None = None,
    metrics: Sequence[str] | str | None = None,
    *,
    require_known: bool = False,
):
    """Convert results to a DataFrame, reading only the requested scores."""
    import pandas as pd

    datasets, methods, selected = _selected_rows(experiment, datasets, methods)
    if not methods:
        return pd.DataFrame()
    rows = {
        method: [_scores(selected[ds][method]) for ds in datasets] for method in methods
    }
    labels = list(
        dict.fromkeys(
            label for group in rows.values() for row in group for label in row
        )
    )
    if not labels and metrics is None:
        return pd.DataFrame()
    columns = _metric_columns(
        labels,
        metrics,
        expected_eval_labels(experiment.evaluations),
        require_known=require_known,
    )
    visible_labels = set(columns.values())
    for i, dataset in enumerate(datasets):
        visible = {
            method: selected[dataset][method]
            for method in methods
            if not visible_labels.isdisjoint(rows[method][i])
        }
        warn_if_inputs_differ(dataset, visible, visible_labels)
    frames = [
        pd.DataFrame(
            rows[method], index=datasets, columns=list(columns.values())
        ).set_axis(list(columns), axis=1)
        for method in methods
    ]
    return pd.concat(frames, axis=1, keys=methods, names=["method", "metric"])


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
    for dataset in datasets:
        if (result := results.get(dataset)) is not None:
            _warn_if_labels_differ(dataset, result.get("evaluations", []))
    df = pd.DataFrame(rows, index=datasets)
    if df.empty:
        return pd.DataFrame()
    df.columns = list(_metric_columns(list(df.columns)))
    return df
