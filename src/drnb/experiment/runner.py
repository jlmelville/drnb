from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal, NamedTuple

import numpy as np

from drnb.embed.context import read_features_from_ctx
from drnb.eval.base import EmbeddingEval, evaluate_embedding
from drnb.experiment.common import (
    RUN_STATUS_COMPLETED,
    RUN_STATUS_MISSING,
    RUN_STATUS_PARTIAL_EVALS,
    RUN_STATUS_STALE,
    eval_label_set,
    labels_for_evaluator,
    matches_prepared_input,
    merge_eval_results_by_label,
)
from drnb.experiment.persistence import LazyResult, has_coordinates
from drnb.io import read_data


def result_progress(
    res: Mapping[str, Any] | None, expected_labels: list[str]
) -> tuple[str, int, int, set[str]]:
    expected_set = set(expected_labels)
    expected_count = len(expected_set)
    if res is None or not has_coordinates(res):
        return RUN_STATUS_MISSING, 0, expected_count, expected_set
    if expected_count == 0:
        return RUN_STATUS_COMPLETED, 0, 0, set()
    actual_labels = eval_label_set(res)
    completed = len(expected_set & actual_labels)
    if completed == expected_count:
        return RUN_STATUS_COMPLETED, completed, expected_count, set()
    missing = expected_set - actual_labels
    return RUN_STATUS_PARTIAL_EVALS, completed, expected_count, missing


class ResumeDecision(NamedTuple):
    status: str
    action: Literal["fit", "score", "skip", "warn", "stop"]
    missing: set[str]


def resume_decision(
    result: dict | LazyResult | None,
    record: dict | None,
    compatible: set[str],
    expected_labels: list[str],
    digests: dict[tuple[str, Path, str], str | None],
) -> ResumeDecision:
    """Describe the next run without fitting, scoring or writing a checkpoint."""
    progress, completed, expected, missing = result_progress(result, expected_labels)
    # Only save() can associate a supplied result with the current settings.
    matches = record is not None and record.get("signature") in compatible
    ctx = result.get("context") if result is not None else None
    if matches_prepared_input(ctx, digests) is False:
        # A surviving index can identify the input even when the array is missing.
        skip = matches and progress == RUN_STATUS_COMPLETED
        return ResumeDecision("input changed", "warn" if skip else "stop", missing)
    if progress == RUN_STATUS_MISSING:
        return ResumeDecision(progress, "fit", missing)
    if not matches:
        return ResumeDecision(RUN_STATUS_STALE, "fit", missing)
    if progress == RUN_STATUS_PARTIAL_EVALS:
        return ResumeDecision(f"{progress}({completed}/{expected})", "score", missing)
    return ResumeDecision(progress, "skip", missing)


def run_missing_evaluations(
    evaluators: list[EmbeddingEval],
    dataset: str,
    embed_result: dict,
    missing_labels: set[str],
    expected_labels: list[str],
    *,
    drnb_home: Path | str | None,
) -> dict:
    filtered_evaluators = [
        ev
        for ev in evaluators
        if any(label in missing_labels for label in labels_for_evaluator(ev))
    ]
    if not filtered_evaluators:
        return embed_result
    ctx = embed_result.get("context")
    if ctx is not None and ctx.drnb_home is not None:
        # Use the recorded source for features and samples, even for older fits.
        x = read_features_from_ctx(ctx)
    else:
        x = np.asarray(read_data(dataset, drnb_home=drnb_home))
    new_evals = evaluate_embedding(filtered_evaluators, x, embed_result, ctx=ctx)
    existing_evals = embed_result.get("evaluations", [])
    # A multi-output evaluator can return a score that was already saved.
    merged = merge_eval_results_by_label(new_evals, existing_evals, expected_labels)
    embed_result["evaluations"] = merged
    return embed_result
