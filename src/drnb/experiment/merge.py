from __future__ import annotations

from collections.abc import Mapping
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from drnb.eval.factory import create_evaluators
from drnb.eval.labelpres import LabelPreservationEval, read_labels
from drnb.experiment.common import (
    combine_evaluations,
    eval_label_set,
    expected_eval_labels_from_evaluators,
    labels_for_evaluator,
    merge_eval_results_by_label,
    method_signature,
    now_iso,
    param_signature,
    recorded_signature,
    resume_signatures,
)
from drnb.experiment.persistence import (
    Checkpoint,
    LazyResult,
    experiment_storage_state,
    load_result_shard,
    shard_dir,
)
from drnb.experiment.runner import result_progress
from drnb.util import array_digest

if TYPE_CHECKING:
    from drnb.eval.base import EvalResult
    from drnb.experiment import Experiment


def _check_score_transfer(
    first: Mapping[str, Any],
    second: Mapping[str, Any],
    method: str,
    dataset: str,
    *,
    assume_same_input: bool,
) -> None:
    """Check both sides of a score before attaching it to another fit."""
    error = f"Cannot combine evaluations for {method} on {dataset}"
    if (
        "coords" not in first
        or "coords" not in second
        or not np.array_equal(first["coords"], second["coords"])
    ):
        raise ValueError(
            f"{error} with different coordinates. Use distinct method names."
        )

    # A projection can drop a feature that affects the scores.
    first_input = getattr(first.get("context"), "input_digest", None)
    second_input = getattr(second.get("context"), "input_digest", None)
    if first_input and second_input:
        if first_input != second_input:
            raise ValueError(
                f"{error} from different inputs. Use distinct dataset names."
            )
    elif not assume_same_input:
        raise ValueError(
            f"{error} because the original inputs cannot be verified. "
            "Pass assume_same_input=True only after checking that the features "
            "and row order match."
        )


def _transferable_scores(
    first: Mapping[str, Any],
    retained: Mapping[str, Any],
    method: str,
    dataset: str,
    *,
    label_columns: dict[str, int | str],
    assume_same_input: bool,
) -> list[EvalResult]:
    """Keep the second fit's scores and verify any incoming label scores."""
    missing = eval_label_set(first) - eval_label_set(retained)
    if not missing:
        return []
    _check_score_transfer(
        first, retained, method, dataset, assume_same_input=assume_same_input
    )
    ctx = retained.get("context")
    digests: dict[int | str, str | None] = {}
    additional = []
    for score in first["evaluations"]:
        if score.label not in missing:
            continue
        if score.label in label_columns or score.eval_type == "LP":
            column = label_columns.get(score.label)
            if column is None or column != score.info.get("label_id"):
                continue
            digest = score.info.get("label_digest")
            if ctx is None or ctx.drnb_home is None or not digest:
                continue
            if column not in digests:
                labels = read_labels(ctx, column)
                digests[column] = array_digest(labels) if labels is not None else None
            if digests[column] != digest:
                continue
        additional.append(score)
    return additional


def merge_experiments(
    exp1: Experiment,
    exp2: Experiment,
    name: str | None = None,
    *,
    overwrite: bool = False,
    assume_same_input: bool = False,
) -> Experiment:
    """Merge and save experiments, keeping separate methods and datasets side by side.

    Combining scores for the same method and dataset requires identical coordinates
    and matching recorded inputs. If either input is unverified, pass
    assume_same_input=True only after checking the features and row order for
    every affected fit. This cannot override a known mismatch. Label scores
    without matching ordered labels stay pending for the retained fit.
    """
    exp1._saved.check()
    exp2._saved.check()
    merged_name = name or f"merged-{exp1.name}-{exp2.name}"
    merged_home = exp1.drnb_home or exp2.drnb_home
    dest_existing, _ = experiment_storage_state(merged_name, merged_home)
    if dest_existing is not None and not overwrite:
        raise ValueError(
            f"Destination experiment directory already exists: {dest_existing}. "
            "Choose a new name or pass overwrite=True."
        )
    if dest_existing is not None:
        # Check both sources before copying either one, even with overwrite=True.
        for source in (exp1, exp2):
            src_dir, _ = experiment_storage_state(source.name, source.drnb_home)
            if src_dir is not None and dest_existing.samefile(src_dir):
                raise ValueError("Cannot overwrite a source experiment during merge")
    from drnb.experiment import Experiment

    merged = Experiment(
        name=merged_name,
        drnb_home=merged_home,
        warn_on_existing=False,
        evaluations=combine_evaluations(exp1.evaluations, exp2.evaluations),
    )

    merged_datasets: list[str] = []
    seen = set()
    for dataset in exp1.datasets + exp2.datasets:
        if dataset not in seen:
            merged_datasets.append(dataset)
            seen.add(dataset)
    for dataset in merged_datasets:
        merged.add_dataset(dataset)

    evaluators = create_evaluators(merged.evaluations)
    merged_expected_labels = expected_eval_labels_from_evaluators(evaluators)
    label_columns = {
        label: evaluator.label_id
        for evaluator in evaluators
        if isinstance(evaluator, LabelPreservationEval)
        for label in labels_for_evaluator(evaluator)
    }

    # A config conflict must fail before overwriting any destination shards.
    for exp_src in (exp1, exp2):
        for method, method_name in exp_src.methods:
            if not merged._has_method_name(method_name):
                merged.add_method(method, name=method_name)
            else:
                merged_method = next(m for m, n in merged.methods if n == method_name)
                if method_signature(method) != method_signature(merged_method):
                    raise ValueError(
                        f"Method '{method_name}' has conflicting configurations "
                        "across experiments; rename the method or align configs before merging."
                    )

    # A conflict in the last dataset must not replace the first one. Keep only
    # paths for unchanged shards, so validation doesn't retain every array.
    copies: list[tuple[str, str, Path]] = []
    writes: list[tuple[str, str]] = []

    def collect_from(exp_src: Experiment, *, first_pass: bool):
        for method, method_name in exp_src.methods:
            merged.results.setdefault(method_name, {})
            requested, compatible = resume_signatures(
                method, exp_src.evaluations, exp_src.run_info.get(method_name, {})
            )
            combined = param_signature(method, merged.evaluations)
            donor_request, donor_compatible = resume_signatures(
                method, exp1.evaluations, exp1.run_info.get(method_name, {})
            )
            for dataset, res in exp_src.results.get(method_name, {}).items():
                # Handle a shared task once, before replacing any destination files.
                if first_pass and dataset in exp2.results.get(method_name, {}):
                    continue
                run_entry = exp_src.run_info.get(method_name, {}).get(dataset)
                signature = recorded_signature(run_entry, requested)
                shard_rel = run_entry.get("shard") if run_entry else None
                src_shard_dir = None
                if shard_rel:
                    src_shard_dir = shard_dir(
                        exp_src.name,
                        exp_src.drnb_home,
                        method_name,
                        dataset,
                        run_entry,
                        create=False,
                    )
                    materialized = load_result_shard(src_shard_dir)
                else:
                    materialized = res
                # Only extend an unchanged task to the union of evaluations.
                # A pending edit on either side cannot certify an old score.
                additional = []
                if not first_pass and signature in compatible:
                    donor = exp1.run_info.get(method_name, {}).get(dataset)
                    first = exp1.results.get(method_name, {}).get(dataset)
                    if (
                        first is not None
                        and recorded_signature(donor, donor_request) in donor_compatible
                    ):
                        additional = _transferable_scores(
                            first,
                            materialized,
                            method_name,
                            dataset,
                            label_columns=label_columns,
                            assume_same_input=assume_same_input,
                        )
                if additional:
                    materialized = dict(materialized)
                    materialized["evaluations"] = merge_eval_results_by_label(
                        additional,
                        materialized.get("evaluations", []),
                        merged_expected_labels,
                    )
                if src_shard_dir is not None and not additional:
                    copies.append((method_name, dataset, src_shard_dir))
                else:
                    writes.append((method_name, dataset))
                    merged.results[method_name][dataset] = materialized
                status, completed, expected_count, _ = result_progress(
                    materialized, merged_expected_labels
                )
                version_info = None
                if run_entry:
                    version_info = run_entry.get("version_info")
                if version_info is None and isinstance(materialized, dict):
                    version_info = materialized.get("version_info")
                merged.run_info.setdefault(method_name, {})[dataset] = {
                    "status": status,
                    "signature": combined if signature in compatible else signature,
                    "updated_at": now_iso(),
                    "shard": str(shard_rel) if shard_rel else "",
                    "evals_completed": completed,
                    "evals_expected": expected_count,
                    **({"version_info": version_info} if version_info else {}),
                }

    collect_from(exp1, first_pass=True)
    collect_from(exp2, first_pass=False)

    checkpoint = Checkpoint(merged._storage_dir(merged_name))
    for method_name, dataset in writes:
        path = checkpoint.write(
            method_name, dataset, merged.results[method_name][dataset]
        )
        merged.run_info[method_name][dataset]["shard"] = str(path)
    for method_name, dataset, source in copies:
        path = checkpoint.copy(method_name, dataset, source)
        merged.run_info[method_name][dataset]["shard"] = str(path)
        merged.results[method_name][dataset] = LazyResult(
            checkpoint.directory / path,
            drnb_home=merged_home,
            check=partial(
                merged._saved.check_task,
                method_name,
                dataset,
                merged.run_info[method_name][dataset],
            ),
        )

    merged._write_manifest({}, checkpoint)
    return merged
