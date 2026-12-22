from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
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
from drnb.experiment.persistence import has_coordinates
from drnb.log import log

if TYPE_CHECKING:
    from drnb.experiment import Experiment
    from drnb.plot.grid import GridAxes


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


def _warn_if_inputs_differ(dataset: str, results: dict[str, Any]) -> None:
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
    datasets: list[str] | str | None = None,
    methods: list[str] | str | None = None,
    metrics: list[str] | str | None = None,
):
    """Convert the results of the experiment to a DataFrame."""
    import pandas as pd

    methods = _select(methods, [name for _, name in experiment.methods], "method")
    datasets = _select(datasets, experiment.datasets, "dataset")
    if not methods:
        return pd.DataFrame()
    rows, columns = _selected_scores(experiment, datasets, methods, metrics)
    if not columns and metrics is None:
        return pd.DataFrame()
    labels = set(columns.values())
    for i, dataset in enumerate(datasets):
        visible = {
            method: experiment.results[method][dataset]
            for method in methods
            if not labels.isdisjoint(rows[method][i])
        }
        _warn_if_inputs_differ(dataset, visible)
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
    require_known: bool = False,
) -> tuple[dict[str, list[dict[str, float]]], dict[str, str]]:
    """Use the same stored labels for tables and panel captions."""
    if isinstance(metrics, str):
        metrics = [metrics]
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
    columns = _metric_columns(labels, metrics, expected)
    if require_known:
        known = set(labels).union(expected)
        for label in columns.values():
            if label not in known:
                raise ValueError(
                    f"Unknown metric {label!r}. Available: {sorted(known)}"
                )
    return rows, columns


def plot(
    experiment: Experiment,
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
    """Plot the results of the experiment, datasets on the rows and methods on the columns."""
    import matplotlib.pyplot as plt

    from drnb.plot.grid import grid_axes, plot_row

    if not experiment.results:
        raise ValueError("No results to plot")

    methods = _select(methods, [name for _, name in experiment.methods], "method")
    datasets = _select(datasets, experiment.datasets, "dataset")
    if not datasets or not methods:
        raise ValueError("Select at least one dataset and one method to plot")

    scores, columns = (
        _selected_scores(experiment, datasets, methods, metrics, require_known=True)
        if metrics
        else ({}, {})
    )
    owns_figure = axes is None
    fig, axes = grid_axes(len(datasets), len(methods), axes, figsize)
    try:
        for i, dataset in enumerate(datasets):
            visible = {}
            for method in methods:
                result = experiment.results.get(method, {}).get(dataset)
                if result is not None and has_coordinates(result):
                    visible[method] = result
            _warn_if_inputs_differ(dataset, visible)
            plot_row(
                axes[i],
                dataset,
                [visible.get(method) for method in methods],
                headings=methods if i == 0 else None,
                scores=[
                    {label: scores[m][i].get(label) for label in columns.values()}
                    for m in methods
                ],
                align=align,
                grid_color=grid_color,
                options=kwargs,
            )
    except Exception:
        if owns_figure:
            plt.close(fig)
        raise

    if show is None:
        show = owns_figure
    if show:
        plt.show()
        return None
    return fig, axes


def _score_rows(results: dict[str, Any], datasets: list[str]) -> list[dict[str, float]]:
    rows = []
    for dataset in datasets:
        result = results.get(dataset)
        evaluations = result.get("evaluations", []) if result else []
        rows.append(
            {key: ev.value for key, ev in results_by_label(evaluations).items()}
        )
    return rows


def _metric_columns(
    labels: list[str],
    metrics: Sequence[str] | None = None,
    expected: list[str] | None = None,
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
    for key in metrics:
        if key not in known and counts[key] > 1:
            choices = sorted(label for label in known if short_col(label) == key)
            raise ValueError(f"Ambiguous metric {key!r}. Choose from {choices}")
        selected[key] = key if key in known else by_short.get(key, key)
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
