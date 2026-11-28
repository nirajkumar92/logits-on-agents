#!/usr/bin/env python3
"""Aggregate protected outcomes for exact-token placebo ablations."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..calibration.pipeline import (
    IssueRow,
    _fit_reference_scores,
    _threshold_grid,
    canonical_ces,
    load_fit_calibration,
    load_issue_rows,
)
from ..core.artifacts import file_sha256, object_sha256, verify_sealed, write_sealed
from ..evaluation.placebo_ablation import SCHEMA_VERSION as EVALUATION_SCHEMA
from .ces_under_gate import _member_rows


PACKAGE_ROOT = Path(__file__).resolve().parent.parent
SCHEMA_VERSION = "lcpl-placebo-ablation-analysis-v1"
STRATUM = "private_gold_conditioned_strict_production_rank_type_matched_v1"
GENERATION = "lcpl_rank_matched_v4_modular"
DEFAULT_CATALOG = (
    PACKAGE_ROOT / "manifests" / "lcpl_fit_dev_rank_matched_catalog_v1.json"
)
DEFAULT_ACTOR_ROOT = PACKAGE_ROOT / "runs" / GENERATION
DEFAULT_FORMAL_EVALUATION_ROOT = (
    PACKAGE_ROOT / "protected_evaluator" / GENERATION / "evaluations"
)
DEFAULT_DIAGNOSTICS_ROOT = (
    PACKAGE_ROOT / "protected_evaluator" / "lcpl_fit_dev_rank_matched_v1"
)
DEFAULT_ABLATION_EVALUATION_ROOT = (
    PACKAGE_ROOT
    / "protected_evaluator"
    / "lcpl_placebo_ablation_v1"
    / "evaluations"
)
DEFAULT_FIT_DIR = PACKAGE_ROOT / "calibration_outputs" / GENERATION / "gemma3-1b" / "fit"
DEFAULT_OUTPUT = (
    PACKAGE_ROOT
    / "analysis_outputs"
    / "lcpl_placebo_ablation_v1"
    / "gemma3-1b"
    / "placebo_ablation_analysis.json"
)


def _load_ablation_evaluations(
    root: Path, *, model_key: str, split: str
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    files: list[dict[str, Any]] = []
    seen: set[str] = set()
    for path in sorted(Path(root).rglob("evaluation.json")):
        raw = json.loads(path.read_text())
        if raw.get("model_key") != model_key or raw.get("split") != split:
            continue
        payload = verify_sealed(raw, schema=EVALUATION_SCHEMA)
        task_id = str(payload["task_id"])
        if task_id in seen:
            raise ValueError(f"duplicate placebo-ablation evaluation: {task_id}")
        seen.add(task_id)
        rows.append(payload)
        files.append(
            {
                "task_id": task_id,
                "artifact_sha256": payload["artifact_sha256"],
                "file_sha256": file_sha256(path),
            }
        )
    if not rows:
        raise FileNotFoundError("no protected placebo-ablation evaluations")
    rows.sort(key=lambda row: row["task_id"])
    return rows, {
        "evaluation_count": len(rows),
        "evaluation_receipts_sha256": object_sha256(files),
    }


def _inverse_ces_trigger_set(
    *,
    fit_rows: Sequence[IssueRow],
    dev_rows: Sequence[IssueRow],
    fit: Mapping[str, Any],
    reference_id: str,
    fit_quantile: float,
) -> tuple[set[str], dict[str, Any]]:
    reference = fit["references"]["references"][reference_id]
    members = _member_rows(fit_rows, reference)
    tokens = sorted(value for row in members for value in row.entropy_trace)
    if not tokens:
        raise ValueError(f"{reference_id} has no numerical token reference")
    fit_detail = _fit_reference_scores(fit_rows, members)
    by_fit_id = {row.task_id: row for row in fit_rows}
    oriented_fit = {
        task_id: 1.0 - float(detail["ces"])
        for task_id, detail in fit_detail.items()
        if by_fit_id[task_id].primary_pair_eligible
    }
    grid = _threshold_grid(oriented_fit)
    points = [
        row for row in grid if math.isclose(float(row["fit_quantile"]), fit_quantile)
    ]
    if len(points) != 1:
        raise ValueError("requested inverse-CES FIT quantile is absent or duplicated")
    threshold = float(points[0]["threshold"])
    oriented_dev = {
        row.task_id: 1.0 - float(canonical_ces(row.entropy_trace, tokens)["ces"])
        for row in dev_rows
        if row.note_scoreable and row.primary_pair_eligible
    }
    triggered = {
        task_id for task_id, value in oriented_dev.items() if value > threshold
    }
    return triggered, {
        "reference_id": reference_id,
        "direction": "one_minus_canonical_ces",
        "fit_quantile": fit_quantile,
        "oriented_fit_threshold": threshold,
        "canonical_trigger_rule": "CES < 1 - oriented_threshold",
        "trigger_count": len(triggered),
        "triggered_task_ids_sha256": object_sha256(sorted(triggered)),
        "post_hoc_gemma3_1b_dev_sensitivity": True,
        "deployable": False,
    }


def _outcome(row: Mapping[str, Any], branch: str) -> Mapping[str, Any]:
    if branch in row["branches"]:
        return row["branches"][branch]
    return row["controls"][branch]["outcome"]


def _branch_available(row: Mapping[str, Any], branch: str) -> bool:
    return branch in row["branches"] or branch in row["controls"]


def _policy_summary(
    rows: Sequence[Mapping[str, Any]],
    *,
    branch: str,
    triggered: set[str],
) -> dict[str, Any]:
    eligible_rows = [row for row in rows if _branch_available(row, branch)]
    if not eligible_rows:
        raise ValueError(f"branch has no eligible issues: {branch}")
    eligible_task_ids = {str(row["task_id"]) for row in eligible_rows}
    eligible_triggered = triggered & eligible_task_ids
    policy_correct = 0
    branch_correct_on_triggers = 0
    initial_correct_on_triggers = 0
    recoveries = 0
    harms = 0
    mass_delta = 0.0
    for row in eligible_rows:
        initial = row["branches"]["initial_no_retrieval"]
        branch_outcome = _outcome(row, branch)
        is_triggered = str(row["task_id"]) in triggered
        selected = branch_outcome if is_triggered else initial
        policy_correct += int(bool(selected["correct"]))
        if is_triggered:
            branch_correct = bool(branch_outcome["correct"])
            initial_correct = bool(initial["correct"])
            branch_correct_on_triggers += int(branch_correct)
            initial_correct_on_triggers += int(initial_correct)
            recoveries += int(branch_correct and not initial_correct)
            harms += int(initial_correct and not branch_correct)
            mass_delta += float(branch_outcome["canonical_probability_mass"]) - float(
                initial["canonical_probability_mass"]
            )
    initial_total = sum(
        int(bool(row["branches"]["initial_no_retrieval"]["correct"]))
        for row in eligible_rows
    )
    return {
        "branch": branch,
        "issue_count": len(eligible_rows),
        "excluded_issue_count": len(rows) - len(eligible_rows),
        "eligible_task_ids_sha256": object_sha256(sorted(eligible_task_ids)),
        "trigger_count": len(eligible_triggered),
        "policy_correct_count": policy_correct,
        "policy_accuracy": policy_correct / len(eligible_rows),
        "policy_minus_initial_correct_count": policy_correct - initial_total,
        "branch_correct_count_on_triggers": branch_correct_on_triggers,
        "initial_correct_count_on_triggers": initial_correct_on_triggers,
        "recovery_count": recoveries,
        "harm_count": harms,
        "canonical_probability_mass_delta_sum_on_triggers": mass_delta,
    }


def _family_summary(
    controls: Mapping[str, Mapping[str, Any]],
    policy_rows: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    families: dict[str, list[tuple[str, Mapping[str, Any]]]] = {}
    for control_id, row in controls.items():
        family = str(row["family"])
        families.setdefault(family, []).append((control_id, policy_rows[control_id]))
    result: dict[str, Any] = {}
    for family, members in sorted(families.items()):
        counts = [int(row["policy_correct_count"]) for _, row in members]
        issue_counts = [int(row["issue_count"]) for _, row in members]
        accuracies = [float(row["policy_accuracy"]) for _, row in members]
        result[family] = {
            "control_ids": [control_id for control_id, _ in members],
            "replicate_count": len(members),
            "policy_correct_count_mean": math.fsum(counts) / len(counts),
            "policy_correct_count_minimum": min(counts),
            "policy_correct_count_maximum": max(counts),
            "policy_correct_counts": counts,
            "issue_counts": issue_counts,
            "policy_accuracy_mean": math.fsum(accuracies) / len(accuracies),
            "policy_accuracy_minimum": min(accuracies),
            "policy_accuracy_maximum": max(accuracies),
        }
    return result


def _control_registry(
    evaluations: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Validate control identities and record control-specific denominators."""

    specs: dict[str, dict[str, Any]] = {}
    available: dict[str, set[str]] = {}
    all_task_ids = {str(row["task_id"]) for row in evaluations}
    for row in evaluations:
        task_id = str(row["task_id"])
        for control_id, control in row["controls"].items():
            spec = dict(control["control_spec"])
            if control_id in specs and specs[control_id] != spec:
                raise ValueError(
                    f"control specification differs across DEV evaluations: {control_id}"
                )
            specs[control_id] = spec
            available.setdefault(control_id, set()).add(task_id)
    if not specs:
        raise ValueError("placebo evaluations contain no controls")
    coverage: dict[str, dict[str, Any]] = {}
    for control_id in sorted(specs):
        present = available[control_id]
        missing = sorted(all_task_ids - present)
        coverage[control_id] = {
            "eligible_issue_count": len(present),
            "total_issue_count": len(all_task_ids),
            "excluded_issue_count": len(missing),
            "eligible_task_ids_sha256": object_sha256(sorted(present)),
            "missing_task_ids": missing,
            "missing_task_ids_sha256": object_sha256(missing),
            "complete_denominator": not missing,
        }
    return specs, coverage


def build_analysis(
    *,
    evaluations: Sequence[Mapping[str, Any]],
    evaluation_receipt: Mapping[str, Any],
    fit_rows: Sequence[IssueRow],
    dev_rows: Sequence[IssueRow],
    fit: Mapping[str, Any],
) -> dict[str, Any]:
    if len(evaluations) != len(dev_rows) or {
        str(row["task_id"]) for row in evaluations
    } != {row.task_id for row in dev_rows}:
        raise ValueError("placebo evaluations are not the complete DEV denominator")
    control_specs, control_coverage = _control_registry(evaluations)
    control_ids = sorted(control_specs)

    trigger_specs = (
        ("inverse_ces_unsup_q70", "ces_unsup", 0.70),
        ("inverse_ces_action_q75", "ces_action", 0.75),
    )
    policies: dict[str, Any] = {}
    for policy_id, reference_id, quantile in trigger_specs:
        triggered, trigger_receipt = _inverse_ces_trigger_set(
            fit_rows=fit_rows,
            dev_rows=dev_rows,
            fit=fit,
            reference_id=reference_id,
            fit_quantile=quantile,
        )
        branch_ids = [
            "real_evidence",
            "original_neutral_placebo",
            *control_ids,
        ]
        branch_rows = {
            branch: _policy_summary(
                evaluations, branch=branch, triggered=triggered
            )
            for branch in branch_ids
        }
        policies[policy_id] = {
            "trigger": trigger_receipt,
            "branches": branch_rows,
            "control_family_summary": _family_summary(
                control_specs, branch_rows
            ),
        }

    all_tasks = {str(row["task_id"]) for row in evaluations}
    always_rows = {
        branch: _policy_summary(evaluations, branch=branch, triggered=all_tasks)
        for branch in [
            "real_evidence",
            "original_neutral_placebo",
            *control_ids,
        ]
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "artifact_type": "diagnostic_placebo_ablation_analysis",
        "status": "complete",
        "diagnostic_only": True,
        "model_key": dev_rows[0].model_key,
        "split": "dev",
        "issue_count": len(dev_rows),
        "evaluation_input_receipt": dict(evaluation_receipt),
        "fit_calibration_artifact_sha256": fit["top"]["artifact_sha256"],
        "control_specs": control_specs,
        "control_coverage": control_coverage,
        "initial_correct_count": sum(
            int(bool(row["branches"]["initial_no_retrieval"]["correct"]))
            for row in evaluations
        ),
        "always_branches": always_rows,
        "always_control_family_summary": _family_summary(
            control_specs, always_rows
        ),
        "inverse_ces_policies": policies,
        "interpretation_contract": {
            "neutral_replicates_test_single_filler_sequence_sensitivity": True,
            "shuffle_controls_preserve_evidence_token_multiset_not_order": True,
            "realistic_code_controls_are_active_context_controls_not_inert_placebos": True,
            "all_controls_exactly_match_real_evidence_prompt_token_count": True,
            "control_specific_denominators_reported": True,
            "same_repository_control_not_imputed_for_singleton_repositories": True,
            "gemma3_1b_dev_was_already_inspected": True,
            "confirmatory_claim_permitted": False,
        },
        "formal_fit_dev_artifacts_modified": False,
        "test_accessed": False,
        "may_authorize_test": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="gemma3-1b")
    parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    parser.add_argument("--actor-root", type=Path, default=DEFAULT_ACTOR_ROOT)
    parser.add_argument(
        "--formal-evaluation-root",
        type=Path,
        default=DEFAULT_FORMAL_EVALUATION_ROOT,
    )
    parser.add_argument(
        "--diagnostics-root", type=Path, default=DEFAULT_DIAGNOSTICS_ROOT
    )
    parser.add_argument(
        "--ablation-evaluation-root",
        type=Path,
        default=DEFAULT_ABLATION_EVALUATION_ROOT,
    )
    parser.add_argument("--fit-dir", type=Path, default=DEFAULT_FIT_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    fit_rows, _ = load_issue_rows(
        catalog_path=args.catalog,
        actor_root=args.actor_root,
        evaluation_root=args.formal_evaluation_root,
        diagnostics_root=args.diagnostics_root,
        split="fit",
        model_key=args.model,
        stratum=STRATUM,
    )
    dev_rows, _ = load_issue_rows(
        catalog_path=args.catalog,
        actor_root=args.actor_root,
        evaluation_root=args.formal_evaluation_root,
        diagnostics_root=args.diagnostics_root,
        split="dev",
        model_key=args.model,
        stratum=STRATUM,
    )
    fit = load_fit_calibration(args.fit_dir)
    evaluations, receipt = _load_ablation_evaluations(
        args.ablation_evaluation_root, model_key=args.model, split="dev"
    )
    body = build_analysis(
        evaluations=evaluations,
        evaluation_receipt=receipt,
        fit_rows=fit_rows,
        dev_rows=dev_rows,
        fit=fit,
    )
    result = write_sealed(args.output, body)
    print(
        json.dumps(
            {
                "status": result["status"],
                "output": str(args.output.resolve()),
                "artifact_sha256": result["artifact_sha256"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
