from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from drnb.experiment.common import (
    RUN_STATUS_PARTIAL_EVALS,
    expected_eval_labels,
    results_by_label,
    short_col,
)
from drnb.experiment.persistence import has_coordinates

if TYPE_CHECKING:
    from drnb.experiment import Experiment
    from drnb.plot.grid import GridAxes


def status(experiment: Experiment):
    """Return a status summary DataFrame (rows=datasets, columns=methods)."""
    import pandas as pd

    from drnb.experiment.runner import result_progress

    methods = [name for _, name in experiment.methods]
    expected_labels = expected_eval_labels(experiment.evaluations)
    df = pd.DataFrame(index=experiment.datasets, columns=methods)
    for method in methods:
        for dataset in experiment.datasets:
            res = experiment.results.get(method, {}).get(dataset)
            # A saved count can match even when the definition of a score changed.
            status_value, completed, expected, _ = result_progress(res, expected_labels)
            if status_value == RUN_STATUS_PARTIAL_EVALS:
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
    datasets: Sequence[str] | str | None = None,
    methods: Sequence[str] | str | None = None,
    figsize: tuple[float, float] | None = None,
    align: bool = True,
    grid_color: str = "#dddddd",
    *,
    axes: GridAxes | None = None,
    show: bool | None = None,
    **kwargs,
):
    """Plot the results of the experiment, datasets on the rows and methods on the columns."""
    import matplotlib.pyplot as plt

    from drnb.embed import get_coords
    from drnb.plot import plot_embedding
    from drnb.plot.color_helpers import row_plot_options
    from drnb.plot.grid import grid_axes

    if not experiment.results:
        raise ValueError("No results to plot")

    methods = _select(methods, [name for _, name in experiment.methods], "method")
    datasets = _select(datasets, experiment.datasets, "dataset")
    if not datasets or not methods:
        raise ValueError("Select at least one dataset and one method to plot")

    owns_figure = axes is None
    fig, axes = grid_axes(len(datasets), len(methods), axes, figsize)
    try:
        kwargs.setdefault("legend", False)
        for dataset, row in zip(datasets, axes, strict=True):
            fixed = None
            prepared = {}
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
                if result is None or not has_coordinates(result):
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
                    **row_plot_options(result, kwargs, prepared),
                )
                if align and fixed is None:
                    fixed = get_coords(result)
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
