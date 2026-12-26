"""Notebook tables for embedding evaluations."""

from __future__ import annotations

from html import escape
from itertools import groupby
from math import isnan
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from drnb.eval.base import EvalResult


_NAMES = {
    "RTE": "Random triplet accuracy",
    "RPC": "Random pair correlation",
    "NNP": "Neighbor preservation",
    "UNNP": "Undirected neighbor preservation",
    "SOccur": "S-occurrence correlation",
    "LP": "Label preservation",
    "GS": "Global score",
    "Stress": "Exact stress",
    "ApproxStress": "Sampled stress",
}


def _per_point(count: int, unit: str) -> str:
    return f"{count} {unit}{'' if count == 1 else 's'} per point"


def _settings(score: EvalResult) -> dict[str, str]:
    """Keep identifying details visible, even for older or custom scores."""
    kind, info, label = score.eval_type, score.info, score.label
    if kind == "GS":
        return {"reference": "PCA baseline"}
    if kind not in _NAMES or "metric" not in info:
        return {"label": label}

    settings = {}
    metric = info["metric"]
    embedding = info.get("embedding_metric", metric)
    if kind in ("RTE", "RPC"):
        if "ntpp" not in info:
            return {"label": label}
        if kind == "RPC":
            settings["method"] = info.get("method", "pearson").capitalize()
        settings["triplets"] = _per_point(info["ntpp"], "triplet")
    elif kind in ("Stress", "ApproxStress"):
        embedding = "euclidean"
        if kind == "Stress":
            settings["pairs"] = "All pairs"
        elif "n_samples" in info:
            settings["samples"] = _per_point(info["n_samples"], "draw")
        else:
            return {"label": label}
    else:
        if "n_neighbors" not in info:
            return {"label": label}
        settings["k"] = str(info["n_neighbors"])
        # Weighting and self inclusion are recorded in the canonical labels.
        if kind == "LP":
            if "label_id" not in info or label.endswith("-unverified"):
                return {"label": label}
            column = info["label_id"]
            settings["weight"] = (
                "balanced" if label.startswith("lpb-") else "unweighted"
            )
            if isinstance(column, str):
                settings["target"] = f"column {column!r}"
            else:
                settings["target"] = (
                    "last column" if column == -1 else f"index {column}"
                )
            include_self = False
        else:
            embedding = "euclidean"
            parts = label.split("-", 3)
            if len(parts) < 3 or parts[2] not in {"self", "noself"}:
                return {"label": label}
            include_self = parts[2] == "self"
        settings["self"] = "self included" if include_self else "self excluded"
    settings["distance"] = (
        f"{metric.capitalize()} distance"
        if embedding == metric
        else f"{metric.capitalize()} → {embedding.capitalize()} distance"
    )
    return settings


def evaluation_table(scores: list[EvalResult], *, compact: bool = False) -> str:
    """Render consecutive groups in input order, sharing only common settings."""
    if not scores:
        return "No evaluation results."

    settings = [_settings(score) for score in scores]
    notes = []
    shared = ("distance", "triplets", "self") if compact else ("distance", "self")
    for key in shared:
        choices = {s[key] for s in settings if key in s}
        if len(choices) == 1:
            note = choices.pop()
            if key == "self":
                note = (
                    "Neighborhoods include the point itself"
                    if note == "self included"
                    else "Neighborhoods exclude the point itself"
                )
            notes.append(note)
            for s in settings:
                s.pop(key, None)

    values = ["—" if isnan(s.value) else f"{s.value:.3f}" for s in scores]
    if "—" in values:
        notes.append("— unavailable")
    if compact:
        headings = []
        for score, details in zip(scores, settings, strict=True):
            code = score.eval_type
            if "k" in details:
                code += f"@{details.pop('k')}"
            headings.append(" · ".join(filter(None, [code, *details.values()])))
        body = (
            "<tbody><tr>" + "".join(f"<td>{v}</td>" for v in values) + "</tr></tbody>"
        )
    else:
        headings = ["Metric", "Setting", "Score"]
        rows = []
        entries = zip(scores, settings, values, strict=True)
        for kind, group in groupby(entries, key=lambda entry: entry[0].eval_type):
            items = list(group)
            name = escape(_NAMES.get(kind, kind or "Metric"))
            if kind in _NAMES and kind not in ("Stress", "ApproxStress"):
                name += f" <small>{kind}</small>"
            heading = f'<th scope="rowgroup" rowspan="{len(items)}">{name}</th>'
            rows.append("<tbody>")
            for _, details, value in items:
                setting = " · ".join(
                    f"<i>k</i> = {escape(v)}" if key == "k" else escape(v)
                    for key, v in details.items()
                )
                rows.append(f"<tr>{heading}<td>{setting}</td><td>{value}</td></tr>")
                heading = ""
            rows.append("</tbody>")
        body = "".join(rows)

    caption = f"<caption>{escape(' · '.join(notes))}</caption>" if notes else ""
    head = "".join(f'<th scope="col">{escape(h)}</th>' for h in headings)
    layout = " compact" if compact else ""
    return (
        f'{_STYLE}<div style="overflow-x:auto"><table class="drnb-eval{layout}">'
        f"{caption}<thead><tr>{head}</tr></thead>{body}</table></div>"
    )


_STYLE = """
<style>
table.drnb-eval {border-collapse:collapse; width:100%; max-width:42rem;
    font-size:0.93rem; font-variant-numeric:tabular-nums; color:inherit}
table.drnb-eval tr:nth-child(n) {background:transparent}
table.drnb-eval :is(th,td) {padding:0.45em 0.65em; border:none;
    font-weight:400; text-align:left; vertical-align:top}
table.drnb-eval thead th {border-bottom:1px solid currentColor;
    font-size:0.9em; opacity:0.8; font-weight:600}
table.drnb-eval tbody + tbody tr:first-child > * {border-top:1px solid #8885}
table.drnb-eval small {opacity:0.72; padding-left:0.35em}
table.drnb-eval tr > :last-child, table.drnb-eval.compact :is(td,th)
    {text-align:right; font-weight:600}
table.drnb-eval.compact th {white-space:nowrap}
table.drnb-eval caption {caption-side:bottom; text-align:left; color:inherit;
    font-size:0.84em; opacity:0.8; border-top:1px solid #8885; padding:0.6em}
</style>
"""
