from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping
from dataclasses import asdict, is_dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from drnb.eval.base import EvalResult, EvalResults
from drnb.eval.factory import create_evaluators
from drnb.io.dataset import DATA_SUFFIX, TARGET_SUFFIX, prepared_input_digest
from drnb.types import EmbedConfig
from drnb.util import as_action_list, get_method_and_args

if TYPE_CHECKING:
    from drnb.embed.context import EmbedContext

EXPERIMENT_FORMAT_VERSION = 2
RESULT_FORMAT_VERSION = 1
RESULT_JSON = "result.json"
MANIFEST_JSON = "manifest.json"
RUN_STATUS_COMPLETED = "completed"
RUN_STATUS_MISSING = "missing"
RUN_STATUS_PARTIAL_EVALS = "evals_partial"
RUN_STATUS_STALE = "stale"


def matches_prepared_input(
    ctx: EmbedContext | None,
    digests: dict[tuple[str, Path, str], str | None] | None = None,
    *,
    home: Path | None = None,
) -> bool | None:
    """Compare known row identities, sharing metadata reads within one operation.

    Reporting can proceed without live metadata. Computing a new score or fit
    still requires the stricter input check.
    """
    if ctx is None or not ctx.input_digest:
        return None
    home = ctx.drnb_home if home is None else home
    if home is None:
        return None
    if digests is None:
        digests = {}
    source = (ctx.dataset_name, home, ctx.data_sub_dir)
    if source not in digests:
        try:
            digests[source] = prepared_input_digest(*source)
        except (OSError, ValueError):
            digests[source] = None
    current = digests[source]
    return current == ctx.input_digest if current else None


def now_iso() -> str:
    return datetime.now(UTC).isoformat()


def short_col(colname: str, sep: str = "-") -> str:
    """Return everything up to (but not including) the second `sep` in the string."""
    index = colname.find(sep)
    if index == -1:
        return colname
    index2 = colname.find(sep, index + 1)
    if index2 == -1:
        return colname
    return colname[:index2]


def safe_component(name: str) -> str:
    """Require a single directory name so two tasks cannot share a storage path."""
    if not name or name in (".", "..") or Path(name).name != name:
        raise ValueError(f"Expected a single directory name, got {name!r}")
    return name


def json_safe(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if is_dataclass(value):
        return json_safe(asdict(value))
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    return str(value)


def eval_to_dict(ev) -> dict:
    return {
        "eval_type": ev.eval_type,
        "label": ev.label,
        "value": ev.value,
        "info": json_safe(ev.info),
    }


def eval_from_dict(data: dict) -> EvalResult:
    result = EvalResult(
        eval_type=data.get("eval_type", ""),
        label=data.get("label", ""),
        value=data.get("value", 0.0),
        info=data.get("info", {}),
    )
    if result.eval_type == "LP":
        from drnb.eval.labelpres import stored_label_name

        result.label = stored_label_name(result.label, result.info)
    return result


def context_to_dict(ctx: Any) -> dict | None:
    if ctx is None:
        return None
    data = {
        "dataset_name": getattr(ctx, "dataset_name", None),
        "embed_method_name": getattr(ctx, "embed_method_name", None),
        "embed_method_variant": getattr(ctx, "embed_method_variant", ""),
        "drnb_home": str(getattr(ctx, "drnb_home", ""))
        if getattr(ctx, "drnb_home", None) is not None
        else None,
        "data_sub_dir": getattr(ctx, "data_sub_dir", "data"),
        "nn_sub_dir": getattr(ctx, "nn_sub_dir", "nn"),
        "triplet_sub_dir": getattr(ctx, "triplet_sub_dir", "triplets"),
        "experiment_name": getattr(ctx, "experiment_name", None),
    }
    # Omit defaults so older readers can still reopen standard results.
    if getattr(ctx, "target_suffix", TARGET_SUFFIX) != TARGET_SUFFIX:
        data["target_suffix"] = ctx.target_suffix
    if getattr(ctx, "data_suffix", DATA_SUFFIX) != DATA_SUFFIX:
        data["data_suffix"] = ctx.data_suffix
    return data


def context_from_dict(data: dict | None):
    if not data:
        return None
    from drnb.embed.context import EmbedContext

    home = data.get("drnb_home")
    if home is not None:
        data = {**data, "drnb_home": Path(home)}
    return EmbedContext(**data)


def check_experiment_method(method: Any) -> None:
    """Check the implementation of each step, independent of its display name."""
    if isinstance(method, list):
        for step in method:
            check_experiment_method(step)
    elif isinstance(method, tuple):
        check_experiment_method(method[0])
    elif isinstance(method, EmbedConfig):
        check_experiment_method(method.name)
    elif callable(method):
        raise ValueError(
            "Experiments cannot reopen a callable embedding step. "
            "Use a registered method name for each step or run the callable "
            "directly with create_pipeline()."
        )


def method_to_manifest(method: Any) -> Any:
    if isinstance(method, list):
        return {"kind": "list", "value": [method_to_manifest(m) for m in method]}
    check_experiment_method(method)
    if isinstance(method, tuple):
        return {
            "kind": "tuple",
            "value": [json_safe(method[0]), json_safe(method[1])],
        }
    return {"kind": "json", "value": json_safe(method)}


def method_from_manifest(entry: Any) -> Any:
    kind = entry.get("kind")
    value = entry.get("value")
    if kind == "list":
        return [method_from_manifest(v) for v in value]
    if kind == "tuple":
        name, options = value
        # JSON stores the wrapper's initial coordinates as nested lists.
        init = options.get("precomputed_init")
        if isinstance(init, list):
            options = options | {"precomputed_init": np.asarray(init)}
        return name, options
    return value


def param_signature(method: Any, evaluations: list[Any]) -> str:
    payload = {
        "method": method_to_manifest(method),
        "evaluations": json_safe(evaluations),
    }
    serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha1(serialized.encode("utf-8")).hexdigest()


def resume_signatures(
    method: Any, evaluations: list[Any], records: dict[str, dict]
) -> tuple[str, set[str]]:
    """Return the requested signature and the saved signatures it can extend.

    Each dataset can be at a different checkpoint. Verify the method and every
    earlier evaluation together, since the manifest can contain pending edits.
    Check shorter lists only when needed, once per method across datasets.
    """
    requested = param_signature(method, evaluations)
    compatible = {requested}
    pending = {entry.get("signature") for entry in records.values()} - {requested, None}
    for length in reversed(range(len(evaluations))):
        if not pending:
            break
        prior = param_signature(method, evaluations[:length])
        if prior in pending:
            compatible.add(prior)
            pending.remove(prior)
    return requested, compatible


def recorded_signature(record: dict | None, requested: str) -> str | None:
    """Only a newly supplied result takes its signature from current settings.

    An existing checkpoint can predate an edit. Even a missing signature in
    that record must stay unknown until the task actually runs.
    """
    return requested if record is None else record.get("signature")


def method_signature(method: Any) -> str:
    """Stable signature for an embedding method independent of evaluations."""
    payload = method_to_manifest(method)
    serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha1(serialized.encode("utf-8")).hexdigest()


def labels_for_evaluator(evaluator: Any) -> list[str]:
    to_str = getattr(evaluator, "to_str", None)
    neighbors = getattr(evaluator, "n_neighbors", None)
    if callable(to_str) and neighbors is not None:
        if not isinstance(neighbors, (list, tuple)):
            neighbors = [neighbors]
        try:
            return [to_str(n) for n in neighbors]
        except TypeError:
            pass
    return [str(evaluator)]


def expected_eval_labels(evaluations: list[Any]) -> list[str]:
    evaluators = create_evaluators(evaluations)
    return expected_eval_labels_from_evaluators(evaluators)


def expected_eval_labels_from_evaluators(evaluators: list[Any]) -> list[str]:
    labels: list[str] = []
    for evaluator in evaluators:
        labels.extend(labels_for_evaluator(evaluator))
    _check_unique_labels(labels)
    return labels


def _check_unique_labels(labels: list[str]) -> None:
    seen = set()
    for label in labels:
        if label in seen:
            raise ValueError(f"Duplicate evaluation label {label!r}")
        seen.add(label)


def results_by_label(evaluations: list) -> dict[str, Any]:
    """Index scores by the full labels stored in the result shard."""
    labels = [ev.label for ev in evaluations]
    _check_unique_labels(labels)
    return dict(zip(labels, evaluations, strict=True))


def label_digests(scores: Iterable[EvalResult]) -> dict[int | str, set[str]]:
    """Group known class assignments by target column across neighborhood sizes."""
    digests: dict[int | str, set[str]] = {}
    for score in scores:
        if score.eval_type == "LP" and (digest := score.info.get("label_digest")):
            # Without a selector we can only compare identical metric headings.
            column = score.info.get("label_id", score.label)
            digests.setdefault(column, set()).add(digest)
    return digests


def merge_eval_results_by_label(
    existing: list, new: list, expected_labels: list[str]
) -> EvalResults:
    """Prefer the second list on overlap and check columns being extended."""
    additions = results_by_label(existing or [])
    saved = results_by_label(new or [])
    added_digests = label_digests(
        score for label, score in additions.items() if label not in saved
    )
    saved_digests = label_digests(saved.values())
    for column, digests in added_digests.items():
        if len(digests | saved_digests.get(column, set())) > 1:
            raise ValueError(
                f"Cannot combine label preservation scores for column {column!r} "
                "with different ordered labels. Restore the original labels or "
                "start a new experiment."
            )
    label_map = additions | saved
    merged = EvalResults()
    for lbl in expected_labels:
        if lbl in label_map:
            merged.append(label_map.pop(lbl))
    merged.extend(label_map.values())
    return merged


def merge_evaluations(eval1: list[Any], eval2: list[Any]) -> list[Any]:
    """Combine evaluation lists, preserving order and handling unhashable entries."""
    merged: list[Any] = []
    for ev in list(eval1) + list(eval2):
        if not any(existing == ev for existing in merged):
            merged.append(ev)
    return merged


def combine_evaluations(first: list[Any], second: list[Any]) -> list[Any]:
    """Keep shared neighborhood sizes once when joining independent experiments.

    Check each input separately. Two settings with the same output label but
    different options must still raise, as must duplicates within one input.
    """
    for specs in (first, second):
        expected_eval_labels(specs)
    if not first or not second:
        return [*first, *second]
    specs = merge_evaluations(first, second)
    combined = []
    seen = {}
    for spec, evaluator in zip(specs, create_evaluators(specs), strict=True):
        sizes = getattr(evaluator, "n_neighbors", None)
        if sizes is None or isinstance(evaluator, type) or not is_dataclass(evaluator):
            combined.append(spec)
            continue
        labels = labels_for_evaluator(evaluator)
        options = replace(evaluator, n_neighbors=[])
        sizes = sizes if isinstance(sizes, (list, tuple)) else [sizes]
        remaining = []
        for label, size in zip(labels, sizes, strict=True):
            if label not in seen:
                seen[label] = options
                remaining.append(size)
            elif seen[label] != options:
                raise ValueError(f"Duplicate evaluation label {label!r}")
        if len(remaining) == len(sizes):
            combined.append(spec)
        elif remaining:
            name, kwds = get_method_and_args(spec)
            combined.append((name, kwds | {"n_neighbors": remaining}))
    expected_eval_labels(combined)
    return combined


def normalize_evaluations(evaluations: Any | list[Any]) -> list[Any]:
    """Normalize evaluation input to a list without breaking tuple-based eval specs."""
    return as_action_list(evaluations)


def eval_label_set(res: Mapping[str, Any] | None) -> set[str]:
    if not res or "evaluations" not in res:
        return set()
    return set(results_by_label(res["evaluations"]))
