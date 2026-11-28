#!/usr/bin/env python3
"""Audit whether saved action-aware FIT records support each paper claim.

The audit is deliberately outcome-blind.  It checks saved actor-side features,
matched candidate branches, and public context receipts.  It separately reports
features that would require additional inference, so a completed one-step FIT
run is never mistaken for turn-specific sequential calibration data.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Mapping

from ..action_aware.runner import SCHEMA as ACTION_SCHEMA
from ..core.artifacts import file_sha256, object_sha256, verify_sealed, write_sealed
from ..runtime.formal_runner import PAIR_SCHEMA


PACKAGE_ROOT = Path(__file__).resolve().parent.parent
AUDIT_SCHEMA = "lcpl-fit-sufficiency-audit-v1"
CONTEXT_SCHEMA = "public-menu-construction-diagnostics-v1"

TOKEN_KEYS = {
    "full_vocab_entropy_nats",
    "full_vocab_renyi2_entropy_nats",
    "full_vocab_varentropy_nats2",
    "selected_token_logprob",
    "selected_token_nll",
    "selected_token_rank_pessimistic",
    "top1_probability",
    "top2_probability",
    "top1_top2_logit_margin",
    "top1_top2_probability_margin",
    "top5_probability_mass",
    "top20_probability_mass",
    "index",
    "token_id",
    "vocabulary_size",
}

DECISION_KEYS = {
    "choice_path",
    "path_probabilities",
    "candidate_entropy_nats",
    "candidate_entropy_normalized",
    "max_candidate_probability",
    "top1_top2_probability_margin",
    "rotation_receipts",
}

CONTEXT_FEATURES = {
    "public_retrieval_rank",
    "public_retrieval_score",
    "matched_public_term_count",
    "path_role",
    "suffix",
    "depth_bucket",
    "size_bucket",
}


def _load_sealed(path: Path, schema: str) -> dict[str, Any]:
    return verify_sealed(json.loads(path.read_text()), schema=schema)


def _valid_decision(decision: Mapping[str, Any], paths: set[str]) -> list[str]:
    errors: list[str] = []
    missing = sorted(DECISION_KEYS - set(decision))
    if missing:
        errors.append(f"decision missing {missing}")
        return errors
    probabilities = decision["path_probabilities"]
    if set(probabilities) != paths:
        errors.append("decision probabilities do not cover the menu")
    else:
        values = [float(probabilities[path]) for path in paths]
        if any(not math.isfinite(value) or value < 0.0 for value in values):
            errors.append("decision has invalid probabilities")
        if abs(math.fsum(values) - 1.0) > 1e-8:
            errors.append("decision probabilities do not sum to one")
    if decision.get("choice_path") not in paths:
        errors.append("decision choice is outside the menu")
    rotations = decision.get("rotation_receipts", [])
    if len(rotations) != len(paths):
        errors.append("decision does not retain all five label rotations")
    return errors


def _audit_actor(
    actor_path: Path,
    *,
    model: str,
    split: str,
    context_root: Path,
) -> dict[str, Any]:
    errors: list[str] = []
    actor = _load_sealed(actor_path, ACTION_SCHEMA)
    if actor.get("model_key") != model or actor.get("split") != split:
        errors.append("model or split does not match the requested audit")
    source_path = Path(str(actor.get("source_actor_path", "")))
    if not source_path.is_file():
        errors.append("source actor is unavailable")
        source: dict[str, Any] = {}
    else:
        source = _load_sealed(source_path, PAIR_SCHEMA)
        if source.get("artifact_sha256") != actor.get("source_actor_artifact_sha256"):
            errors.append("source actor seal does not match the action-aware record")
        if file_sha256(source_path) != actor.get("source_actor_file_sha256"):
            errors.append("source actor file hash does not match")

    menu = actor.get("public_menu", {})
    candidates = menu.get("candidates", [])
    paths = {str(row.get("path", "")) for row in candidates}
    if len(candidates) != 5 or len(paths) != 5 or "" in paths:
        errors.append("public menu does not contain five distinct paths")

    note = actor.get("initial_note", {})
    trace = note.get("token_trace", [])
    if not trace:
        errors.append("initial decision-note token trace is empty")
    else:
        for index, token in enumerate(trace):
            missing = TOKEN_KEYS - set(token)
            if missing:
                errors.append(f"token {index} missing {sorted(missing)}")
                break
    if note.get("expanded_logit_metrics_complete") is not True:
        errors.append("expanded initial-note logit metrics are incomplete")

    errors.extend(
        f"initial note-conditioned {message}"
        for message in _valid_decision(actor.get("initial_decision", {}), paths)
    )
    if source:
        errors.extend(
            f"initial note-free {message}"
            for message in _valid_decision(source.get("menu_only_no_note", {}), paths)
        )
        if object_sha256(source.get("initial_note")) != object_sha256(note):
            errors.append("copied initial note differs from the source actor")
        if object_sha256(source.get("initial_decision")) != object_sha256(
            actor.get("initial_decision")
        ):
            errors.append("copied initial decision differs from the source actor")

    branches = actor.get("candidate_branches", [])
    inspected = {str(row.get("inspected_path", "")) for row in branches}
    if len(branches) != 5 or inspected != paths:
        errors.append("candidate branches do not cover exactly the five paths")
    for index, branch in enumerate(branches):
        if branch.get("all_prompt_token_counts_exactly_matched") is not True:
            errors.append(f"branch {index} does not certify exact token matching")
        if len(branch.get("rotation_receipts", [])) != 5:
            errors.append(f"branch {index} does not retain five rotation receipts")
        errors.extend(
            f"branch {index} real {message}"
            for message in _valid_decision(
                branch.get("real_evidence_decision", {}), paths
            )
        )
        errors.extend(
            f"branch {index} neutral {message}"
            for message in _valid_decision(
                branch.get("neutral_control_decision", {}), paths
            )
        )
        evidence = branch.get("evidence", {})
        if evidence.get("returncode") != 0 or evidence.get("path") not in paths:
            errors.append(f"branch {index} has an invalid evidence receipt")

    task_id = str(actor.get("task_id", ""))
    context_path = context_root / task_id / "rank_matched_public_retrieval_diagnostics.json"
    context_available = False
    if not context_path.is_file():
        errors.append("public context-feature receipt is unavailable")
    else:
        context = _load_sealed(context_path, CONTEXT_SCHEMA)
        if context.get("artifact_sha256") != menu.get(
            "construction_diagnostics_artifact_sha256"
        ):
            errors.append("public context-feature receipt does not match the menu")
        contract = set(context.get("artifact_baseline_feature_contract", []))
        rows = context.get("candidate_diagnostics", [])
        if contract != CONTEXT_FEATURES or len(rows) != 5:
            errors.append("public context-feature contract is incomplete")
        else:
            context_available = True

    typed_keys = {"need_decision", "source_decision", "combined_stop_read_decision"}
    typed_available = typed_keys.issubset(actor) or bool(
        source and typed_keys.issubset(source)
    )
    post_read_note_count = sum(
        int(
            isinstance(branch.get("real_evidence_note"), Mapping)
            and bool(branch["real_evidence_note"].get("token_trace"))
        )
        for branch in branches
    )
    second_read_branch_count = sum(
        len(branch.get("second_read_branches", [])) for branch in branches
    )
    return {
        "task_id": task_id,
        "actor_path": str(actor_path.resolve()),
        "actor_artifact_sha256": actor.get("artifact_sha256"),
        "structural_errors": errors,
        "initial_note_token_count": len(trace),
        "one_step_candidate_branch_count": len(branches),
        "post_first_read_action_state_count": sum(
            int(bool(branch.get("real_evidence_decision"))) for branch in branches
        ),
        "post_first_read_note_trace_count": post_read_note_count,
        "second_read_counterfactual_branch_count": second_read_branch_count,
        "typed_need_source_combined_logits_available": typed_available,
        "public_context_features_available": context_available,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actor-root", type=Path, required=True)
    parser.add_argument("--context-root", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--split", default="fit", choices=("fit", "dev"))
    parser.add_argument("--expected-count", type=int, default=90)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.expected_count <= 0:
        raise ValueError("expected count must be positive")

    matching_paths: list[Path] = []
    for path in sorted(args.actor_root.rglob("actor_action_branches.json")):
        try:
            identity = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"cannot read action-aware artifact identity: {path}") from exc
        if (
            identity.get("model_key") == args.model
            and identity.get("split") == args.split
        ):
            matching_paths.append(path)
    records = [
        _audit_actor(
            path,
            model=args.model,
            split=args.split,
            context_root=args.context_root,
        )
        for path in matching_paths
    ]
    duplicate_count = len(records) - len({row["task_id"] for row in records})
    structural_error_count = sum(bool(row["structural_errors"]) for row in records)
    one_step_ready = bool(records) and structural_error_count == 0
    typed_ready = one_step_ready and all(
        row["typed_need_source_combined_logits_available"] for row in records
    )
    turn_specific_ready = one_step_ready and all(
        row["post_first_read_note_trace_count"] > 0
        and row["second_read_counterfactual_branch_count"] > 0
        for row in records
    )
    full_count = len(records) == args.expected_count and duplicate_count == 0
    body = {
        "schema_version": AUDIT_SCHEMA,
        "artifact_type": "action_aware_fit_sufficiency_audit",
        "status": "audit_complete",
        "model_key": args.model,
        "split": args.split,
        "expected_issue_count": args.expected_count,
        "observed_issue_count": len(records),
        "complete_expected_denominator": full_count,
        "duplicate_task_count": duplicate_count,
        "records_with_structural_errors": structural_error_count,
        "profiles": {
            "decision_reliability": {
                "saved_features_sufficient": one_step_ready,
                "complete_denominator": full_count,
                "covers": [
                    "canonical CES and token-logit summaries",
                    "note-free and note-conditioned action distributions",
                    "TARG-, UALA-, FLARE-, EGB-, and KnowNo-style saved-trace adaptations",
                ],
            },
            "one_step_information_value_and_candidate_selection": {
                "saved_features_sufficient": one_step_ready,
                "complete_denominator": full_count,
                "covers": [
                    "all five real candidate branches",
                    "all five exact-token neutral branches",
                    "post-read path distributions",
                    "public context-only candidate features",
                    "protected branch outcomes after actor completion",
                ],
            },
            "live_sequential_frozen_policy_transfer": {
                "fit_data_sufficient": one_step_ready,
                "complete_denominator": full_count,
                "required_frozen_assumption": (
                    "fit the controller on initial one-step FIT states and reuse it "
                    "unchanged after each live read; do not claim turn-specific calibration"
                ),
                "requires_new_fit_inference": False,
                "requires_new_live_dev_and_test_episodes": True,
            },
            "turn_specific_sequential_calibration_or_second_read_value_training": {
                "saved_features_sufficient": turn_specific_ready,
                "missing": [
                    "generated post-first-read decision-note token traces",
                    "counterfactual outcomes for a second read from each post-read state",
                ],
                "requires_supplemental_fit_inference": not turn_specific_ready,
            },
            "jev_style_typed_need_source_combined_probabilities": {
                "saved_features_sufficient": typed_ready,
                "missing": []
                if typed_ready
                else [
                    "balanced need yes/no logits",
                    "balanced source-choice logits",
                    "balanced combined stop/read logits",
                ],
                "requires_companion_fit_inference": not typed_ready,
            },
        },
        "records": records,
        "input_actor_root": str(args.actor_root.resolve()),
        "input_context_root": str(args.context_root.resolve()),
        "test_accessed": False,
    }
    result = write_sealed(args.output, body)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
