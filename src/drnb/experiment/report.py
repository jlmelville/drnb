from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING, Any

from drnb.experiment.common import (
    RUN_STATUS_PARTIAL_EVALS,
    expected_eval_labels,
    param_signature,
    results_by_label,
    short_col,
)
from drnb.experiment.persistence import LazyResult

if TYPE_CHECKING:
    from drnb.experiment import Experiment


def status(experiment: Experiment):
    """Return a status summary DataFrame (rows=datasets, columns=methods)."""
    import pandas as pd

    from drnb.experiment.runner import result_progress

    methods = [name for _, name in experiment.methods]
    expected_labels = expected_eval_labels(experiment.evaluations)
    df = pd.DataFrame(index=experiment.datasets, columns=methods)
    for method in methods:
        method_config = next((m for m, n in experiment.methods if n == method), None)
        current_sig = (
            param_signature(method_config, experiment.evaluations)
            if method_config is not None
            else None
        )
        for dataset in experiment.datasets:
            run_entry = experiment.run_info.get(method, {}).get(dataset)
            res = experiment.results.get(method, {}).get(dataset)
            status_value: str
            completed = run_entry.get("evals_completed") if run_entry else None
            expected = run_entry.get("evals_expected") if run_entry else None
            sig_mismatch = (
                current_sig is not None
                and run_entry is not None
                and current_sig != run_entry.get("signature")
            )
            if (
                sig_mismatch
                or run_entry is None
                or completed is None
                or expected != len(expected_labels)
            ):
                status_value, completed, expected, _ = result_progress(
                    res, expected_labels
                )
            else:
                status_value = run_entry.get("status", "missing")
            if status_value == RUN_STATUS_PARTIAL_EVALS and expected is not None:
                df.loc[dataset, method] = (
                    f"{RUN_STATUS_PARTIAL_EVALS}({completed}/{expected})"
                )
            else:
                df.loc[dataset, method] = status_value
    return df


def to_df(
    experiment: Experiment,
    datasets: list[str] | None = None,
    methods: list[str] | str | None = None,
    metrics: list[str] | None = None,
):
    """Convert the results of the experiment to a DataFrame."""
    import pandas as pd

    if methods is None:
        methods = [name for _, name in experiment.methods]
    if not isinstance(methods, list):
        methods = [methods]
    if not methods:
        return pd.DataFrame()
    if datasets is None:
        datasets = experiment.datasets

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
        return pd.DataFrame()
    # Use one mapping across methods and datasets, even for partial results.
    columns = _metric_columns(
        labels, metrics, expected_eval_labels(experiment.evaluations)
    )
    frames = [
        pd.DataFrame(
            rows[method], index=datasets, columns=list(columns.values())
        ).set_axis(list(columns), axis=1)
        for method in methods
    ]
    return pd.concat(frames, axis=1, keys=methods, names=["method", "metric"])


def plot(
    experiment: Experiment,
    datasets: list[str] | None = None,
    methods: list[str] | None = None,
    figsize: tuple[float, float] | None = None,
    align: bool = True,
    grid_color: str = "#dddddd",
    *,
    show: bool = True,
    **kwargs,
):
    """Plot the results of the experiment, datasets on the rows and methods on the columns."""
    import matplotlib.pyplot as plt

    from drnb.embed import get_coords
    from drnb.plot import plot_embedding

    if not experiment.results:
        raise ValueError("No results to plot")

    if methods is None:
        methods = [name for _, name in experiment.methods]
    if datasets is None:
        datasets = experiment.datasets

    if figsize is None:
        figsize = (len(methods) * 6, len(datasets) * 4)

    fig, axes = plt.subplots(
        len(datasets),
        len(methods),
        figsize=figsize,
        squeeze=False,
        layout="constrained",
        subplot_kw={"anchor": "N"},
    )

    kwargs.setdefault("legend", False)
    for dataset, row in zip(datasets, axes, strict=True):
        fixed = None
        for method, ax in zip(methods, row, strict=True):
            if grid_color and ax is not row[0]:
                # Anchor separators to the panel so they follow layout and resizing.
                ax.add_artist(
                    plt.Line2D(
                        [0, 0],
                        [0, 1],
                        color=grid_color,
                        linewidth=1,
                        transform=ax.transAxes,
                        clip_on=False,
                    )
                )
            result = experiment.results.get(method, {}).get(dataset)
            if isinstance(result, LazyResult):
                result = result.materialize()
            if (
                not isinstance(result, dict)
                or "coords" not in result
                or result.get("context") is None
            ):
                ax.set_axis_off()
                ax.set_title(f"{method} on {dataset}")
                ax.text(
                    0.5,
                    0.5,
                    "No result",
                    ha="center",
                    va="center",
                    transform=ax.transAxes,
                )
                continue
            plot_embedding(
                result,
                ax=ax,
                title=f"{method} on {dataset}",
                fixed=fixed,
                **kwargs,
            )
            if align and fixed is None:
                fixed = get_coords(result)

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
    metrics: list[str] | None = None,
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
        short_col(label) if counts[short_col(label)] == 1 else label: label
        for label in labels
    }
    if metrics is None:
        return columns

    selected = {}
    for key in metrics:
        if key not in known and counts[key] > 1:
            choices = sorted(label for label in known if short_col(label) == key)
            raise ValueError(f"Ambiguous metric {key!r}. Choose from {choices}")
        selected[key] = columns.get(key, key)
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
