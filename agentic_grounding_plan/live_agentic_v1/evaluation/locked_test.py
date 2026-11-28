#!/usr/bin/env python3
"""Protected evaluation for frozen online LCPL TEST runs.

Private canonical labels are opened only here, after the actor's initial state,
all frozen trigger decisions, and the deployed action plan have been sealed.
The evaluator reconstructs every frozen policy from the same universal I/P/E
potential outcomes; it never refits a reference, feature, threshold, or model.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping


HERE = Path(__file__).resolve().parent
TEST_EVALUATION_SCHEMA = "lcpl-locked-test-protected-evaluation-v1"
TEST_BATCH_SCHEMA = "lcpl-locked-test-protected-batch-v1"


try:
    from .decision_menu import PRIVATE_LABEL_SCHEMA
    from ..core.artifacts import file_sha256, object_sha256, verify_sealed, write_sealed
    from ..calibration.pipeline import FROZEN_SCORE_SCHEMA, RANDOM_POLICY_NAMESPACE
    from ..runtime.formal_runner import PAIR_SCHEMA
    from ..test_protocol.catalog import verify_locked_test_catalog
    from ..test_protocol.freeze import verify_study_freeze
    from ..runtime.locked_test_runner import (
        POLICY_DECISION_FILENAME,
        POLICY_DECISION_SCHEMA,
        TEST_RUN_FILENAME,
        TEST_RUN_SCHEMA,
    )
except ImportError:  # pragma: no cover
    from agentic_grounding_plan.live_agentic_v1.decision_menu_evaluation import (
        PRIVATE_LABEL_SCHEMA,
    )
    from agentic_grounding_plan.live_agentic_v1.core.artifacts import (
        file_sha256,
        object_sha256,
        verify_sealed,
        write_sealed,
    )
    from agentic_grounding_plan.live_agentic_v1.calibration.pipeline import (
        FROZEN_SCORE_SCHEMA,
        RANDOM_POLICY_NAMESPACE,
    )
    from agentic_grounding_plan.live_agentic_v1.runtime.formal_runner import PAIR_SCHEMA
    from agentic_grounding_plan.live_agentic_v1.test_protocol.catalog import (
        verify_locked_test_catalog,
    )
    from agentic_grounding_plan.live_agentic_v1.test_protocol.freeze import (
        verify_study_freeze,
    )
    from agentic_grounding_plan.live_agentic_v1.runtime.locked_test_runner import (
        POLICY_DECISION_FILENAME,
        POLICY_DECISION_SCHEMA,
        TEST_RUN_FILENAME,
        TEST_RUN_SCHEMA,
    )


PRIVATE_KEYS = {
    "patch", "test_patch", "FAIL_TO_PASS", "PASS_TO_PASS",
    "canonical_gold_path", "canonical_gold_label", "all_gold_modified_paths",
    "eligible_gold_source_paths", "gold_modified_paths", "gold_paths",
    "correct_path", "correct_label", "private_label_artifact_sha256",
    "canonical_probability_mass",
}


def _contains_key(value: Any, forbidden: set[str]) -> bool:
    if isinstance(value, Mapping):
        return bool(set(value).intersection(forbidden)) or any(
            _contains_key(child, forbidden) for child in value.values()
        )
    if isinstance(value, list):
        return any(_contains_key(child, forbidden) for child in value)
    return False


def _score_decision(
    decision: Mapping[str, Any], canonical_path: str, candidate_paths: set[str]
) -> dict[str, Any]:
    probabilities = decision.get("path_probabilities")
    if not isinstance(probabilities, Mapping):
        raise ValueError("TEST decision lacks a path distribution")
    numeric = {str(path): float(value) for path, value in probabilities.items()}
    if (
        set(numeric) != candidate_paths
        or canonical_path not in numeric
        or any(not math.isfinite(value) or not 0.0 <= value <= 1.0 for value in numeric.values())
        or abs(math.fsum(numeric.values()) - 1.0) > 1e-9
        or str(decision.get("choice_path")) not in numeric
    ):
        raise ValueError("TEST decision path distribution is invalid")
    return {
        "correct": str(decision["choice_path"]) == canonical_path,
        "canonical_probability_mass": numeric[canonical_path],
        "eligible_for_primary_choice_analysis": bool(
            decision.get("valid_primary_use", False)
        ),
    }


def _verify_score(score: Mapping[str, Any], actor_artifact: str) -> None:
    body = dict(score)
    claimed = body.pop("receipt_sha256", None)
    if (
        claimed != object_sha256(body)
        or body.get("schema_version") != FROZEN_SCORE_SCHEMA
        or body.get("feature_receipts", {}).get("actor_artifact_sha256")
        != actor_artifact
        or body.get("evaluation_or_private_label_opened") is not False
        or body.get("outcome_used") is not False
    ):
        raise ValueError("TEST run contains an invalid outcome-free controller score")


def _projection_trigger(
    score: Mapping[str, Any], projection: Mapping[str, Any]
) -> bool:
    rows = [
        row
        for row in score.get("frozen_grid_decisions", [])
        if row.get("threshold") == projection.get("threshold")
        and row.get("fit_quantile") == projection.get("fit_quantile")
    ]
    if (
        score.get("controller_id") != projection.get("controller_id")
        or score.get("controller_family") != projection.get("controller_family")
        or projection.get("threshold_rule") != "score > threshold"
        or projection.get("ineligible_action")
        != "no_retrieval_and_retain_initial_decision"
        or len(rows) != 1
        or not isinstance(rows[0].get("would_trigger"), bool)
    ):
        raise ValueError("TEST trigger is not an exact frozen grid decision")
    return bool(rows[0]["would_trigger"])


def _policy_outcome(
    trigger: bool,
    initial: Mapping[str, Any],
    evidence: Mapping[str, Any],
    placebo: Mapping[str, Any],
) -> dict[str, Any]:
    policy = evidence if trigger else initial
    placebo_policy = placebo if trigger else initial
    return {
        "available": True,
        "triggered": trigger,
        "policy_correct": bool(policy["correct"]),
        "policy_canonical_probability_mass": policy["canonical_probability_mass"],
        "placebo_policy_correct": bool(placebo_policy["correct"]),
        "placebo_policy_canonical_probability_mass": placebo_policy[
            "canonical_probability_mass"
        ],
        "uplift_vs_no_guidance": int(policy["correct"]) - int(initial["correct"]),
        "information_specific_uplift_vs_placebo": (
            int(policy["correct"]) - int(placebo_policy["correct"])
        ),
        "gold_mass_uplift_vs_no_guidance": (
            policy["canonical_probability_mass"]
            - initial["canonical_probability_mass"]
        ),
        "gold_mass_information_specific_uplift": (
            policy["canonical_probability_mass"]
            - placebo_policy["canonical_probability_mass"]
        ),
        "recovery": bool(trigger and not initial["correct"] and evidence["correct"]),
        "harm": bool(trigger and initial["correct"] and not evidence["correct"]),
    }


def evaluate_test_run(
    *,
    test_run_path: Path,
    private_label_path: Path,
    study_freeze_path: Path,
    catalog_path: Path,
    output_path: Path,
    locked_test_plan_path: Path | None = None,
    resume: bool = False,
) -> dict[str, Any]:
    freeze = verify_study_freeze(
        study_freeze_path,
        locked_test_plan_path=locked_test_plan_path,
        require_current_code=True,
    )
    catalog = verify_locked_test_catalog(
        catalog_path,
        study_freeze_path=study_freeze_path,
        locked_test_plan_path=locked_test_plan_path,
    )
    run_path = Path(test_run_path).resolve()
    run = verify_sealed(json.loads(run_path.read_text()), schema=TEST_RUN_SCHEMA)
    initial_path = run_path.parent / "initial_state.json"
    policy_path = run_path.parent / POLICY_DECISION_FILENAME
    initial = verify_sealed(json.loads(initial_path.read_text()), schema=PAIR_SCHEMA)
    policy = verify_sealed(
        json.loads(policy_path.read_text()), schema=POLICY_DECISION_SCHEMA
    )
    private_path = Path(private_label_path).resolve()
    private = verify_sealed(
        json.loads(private_path.read_text()), schema=PRIVATE_LABEL_SCHEMA
    )
    if _contains_key(initial, PRIVATE_KEYS) or _contains_key(policy, PRIVATE_KEYS) or _contains_key(
        run, PRIVATE_KEYS
    ):
        raise ValueError("private outcome material leaked into TEST actor/policy artifacts")
    if (
        run.get("status") != "completed"
        or run.get("split") != "test"
        or run.get("study_freeze_artifact_sha256") != freeze["artifact_sha256"]
        or run.get("public_catalog_artifact_sha256") != catalog["artifact_sha256"]
        or run.get("menu_construction_stratum")
        != freeze["menu_construction_stratum"]
        or run.get("strata_combined") is not False
        or run.get("reference_or_threshold_refit_permitted") is not False
        or run.get("private_material_available_to_actor") is not False
        or run.get("protected_evaluation", {}).get("invoked") is not False
        or run.get("universal_potential_outcomes_complete") is not True
        or run.get("universal_placebo_and_real_branches_never_change_online_trigger")
        is not True
    ):
        raise PermissionError("TEST actor run violates the locked execution contract")
    catalog_items = {
        str(item["task_id"]): item for item in catalog["items"]
    }
    item = catalog_items.get(str(run.get("task_id", "")))
    if item is None:
        raise PermissionError("TEST actor task is absent from the frozen catalog")
    for key in ("task_id", "repo", "base_commit"):
        if run.get(key) != item.get(key) or run.get(key) != private.get(key):
            raise ValueError(f"TEST actor/catalog/private {key} mismatch")
    if (
        file_sha256(initial_path) != run.get("initial_state_file_sha256")
        or initial.get("artifact_sha256") != run.get("initial_state_artifact_sha256")
        or file_sha256(policy_path) != run.get("policy_decision_file_sha256")
        or policy.get("artifact_sha256") != run.get("policy_decision_artifact_sha256")
        or policy.get("initial_state_artifact_sha256") != initial["artifact_sha256"]
        or policy.get("run_id") != run.get("run_id")
        or policy.get("task_id") != run.get("task_id")
        or policy.get("model_key") != run.get("model_key")
        or policy.get("study_freeze_artifact_sha256") != freeze["artifact_sha256"]
        or policy.get("test_outcome_or_private_label_opened") is not False
        or policy.get("selected_file_evidence_opened") is not False
        or policy.get("universal_shadow_outcomes_opened") is not False
        or run.get("initial_state_sealed_before_controller_score") is not True
        or run.get("policy_decision_sealed_before_universal_shadow_outcomes")
        is not True
    ):
        raise ValueError("TEST initial/action receipts do not predate and bind shadows")
    controller_receipt = freeze["controllers"].get(run["model_key"])
    if not isinstance(controller_receipt, Mapping):
        raise PermissionError("TEST model is absent from the all-model study freeze")
    if (
        run.get("frozen_deployed_policy_projection")
        != controller_receipt.get("deployed_policy_projection")
        or run.get("frozen_per_controller_comparison_projections")
        != controller_receipt.get("per_controller_comparison_projections")
        or policy.get("deployed_policy_projection")
        != controller_receipt.get("deployed_policy_projection")
        or policy.get("per_controller_trigger_schedules")
        != run.get("per_controller_trigger_schedules")
        or policy.get("all_controller_scores")
        != run.get("all_controller_score_receipts")
    ):
        raise ValueError("TEST action/comparator projections differ from study freeze")
    scores = run.get("all_controller_score_receipts")
    schedules = run.get("per_controller_trigger_schedules")
    projections = controller_receipt["per_controller_comparison_projections"]
    if not isinstance(scores, Mapping) or not isinstance(schedules, Mapping):
        raise ValueError("TEST run lacks frozen comparator score/schedule maps")
    for score in scores.values():
        _verify_score(score, initial["artifact_sha256"])
    for role in ("admissible", "diagnostic"):
        role_schedule = schedules.get(role)
        if not isinstance(role_schedule, Mapping) or set(role_schedule) != set(projections):
            raise ValueError("TEST comparator trigger schedule is incomplete")
        for controller_id, receipt in projections.items():
            projection = receipt.get(role)
            observed = role_schedule[controller_id]
            if projection is None:
                if observed is not None:
                    raise ValueError("unavailable TEST comparator unexpectedly triggers")
            else:
                if controller_id not in scores or observed != _projection_trigger(
                    scores[controller_id], projection
                ):
                    raise ValueError("TEST comparator trigger differs from frozen score")
    selected_projection = controller_receipt.get("selected_controller_projection")
    deployed_trigger = run.get("controller_policy", {}).get("triggered")
    if selected_projection is None:
        if deployed_trigger is not False or policy.get("deployed_policy_triggered") is not False:
            raise ValueError("fail-closed TEST deployment must not retrieve")
    else:
        controller_id = selected_projection["controller_id"]
        expected_trigger = _projection_trigger(scores[controller_id], selected_projection)
        if deployed_trigger != expected_trigger or policy.get(
            "deployed_policy_triggered"
        ) != expected_trigger:
            raise ValueError("deployed TEST trigger differs from frozen controller")
    access = run.get("source_access", {})
    if (
        access.get("online_selected_policy", {}).get("selected_file_evidence_read")
        is not deployed_trigger
        or access.get("online_selected_policy", {}).get("action_sealed_before_read")
        is not True
        or access.get("online_selected_policy", {}).get(
            "policy_decision_artifact_sha256"
        )
        != policy["artifact_sha256"]
        or access.get("universal_evaluator_shadow", {}).get(
            "selected_file_evidence_read"
        )
        is not True
        or access.get("universal_evaluator_shadow", {}).get(
            "never_fed_back_to_online_action"
        )
        is not True
        or access.get("universal_evaluator_shadow", {}).get(
            "evaluation_only_when_online_policy_did_not_trigger"
        )
        is not (not deployed_trigger)
        or access.get("physical_read", {}).get("workspace_unchanged") is not True
        or access.get("physical_read", {}).get("exact_tree_sha256_before")
        != access.get("physical_read", {}).get("exact_tree_sha256_after")
    ):
        raise ValueError("TEST online/shadow source-access separation is invalid")

    menu = run.get("public_menu", {})
    if menu.get("artifact_sha256") != private.get("public_menu_artifact_sha256"):
        raise ValueError("TEST public/private menu commitment mismatch")
    candidates = menu.get("candidates")
    if not isinstance(candidates, list) or len(candidates) != 5:
        raise ValueError("TEST public menu must contain five candidates")
    candidate_paths = {str(row.get("path")) for row in candidates}
    canonical_path = str(private.get("canonical_gold_path"))
    if canonical_path not in candidate_paths or len(candidate_paths) != 5:
        raise ValueError("private TEST canonical path is absent from the public menu")
    expected_label = next(
        str(row["label"]) for row in candidates if row["path"] == canonical_path
    )
    if expected_label != str(private.get("canonical_gold_label")):
        raise ValueError("private TEST canonical label does not match public menu")
    if (set(private.get("all_gold_modified_paths", [])) - {canonical_path}) & candidate_paths:
        raise ValueError("another private gold path appears as a TEST distractor")
    if (
        run.get("universal_all_prompt_token_counts_exactly_matched") is not True
        or not isinstance(run.get("universal_primary_token_matched_receipts"), list)
        or len(run["universal_primary_token_matched_receipts"]) != 5
    ):
        raise ValueError("universal TEST P/E branches lack the exact token match")
    initial_score = _score_decision(
        run["initial_decision"], canonical_path, candidate_paths
    )
    menu_only_score = _score_decision(
        run["menu_only_no_note"], canonical_path, candidate_paths
    )
    evidence_score = _score_decision(
        run["universal_real_evidence_decision"], canonical_path, candidate_paths
    )
    placebo_score = _score_decision(
        run["universal_token_matched_placebo_decision"],
        canonical_path,
        candidate_paths,
    )
    final_score = _score_decision(
        run["policy_final_decision"], canonical_path, candidate_paths
    )
    expected_final = evidence_score if deployed_trigger else initial_score
    if final_score != expected_final:
        raise ValueError("online TEST final decision differs from its sealed action")

    comparator_outcomes: dict[str, dict[str, Any]] = {"admissible": {}, "diagnostic": {}}
    for role in comparator_outcomes:
        for controller_id, trigger in schedules[role].items():
            comparator_outcomes[role][controller_id] = (
                {"available": False, "reason": "no_frozen_dev_threshold"}
                if trigger is None
                else _policy_outcome(
                    bool(trigger), initial_score, evidence_score, placebo_score
                )
            )
    deployed_outcome = _policy_outcome(
        bool(deployed_trigger), initial_score, evidence_score, placebo_score
    )
    baselines = {
        "no_guidance": _policy_outcome(
            False, initial_score, evidence_score, placebo_score
        ),
        "always_evidence": _policy_outcome(
            True, initial_score, evidence_score, placebo_score
        ),
        "always_placebo": {
            "available": True,
            "correct": placebo_score["correct"],
            "canonical_probability_mass": placebo_score[
                "canonical_probability_mass"
            ],
        },
        "hindsight_oracle_evaluator_only": {
            "available": True,
            "correct": bool(initial_score["correct"] or evidence_score["correct"]),
            "canonical_probability_mass": max(
                initial_score["canonical_probability_mass"],
                evidence_score["canonical_probability_mass"],
            ),
            "deployable": False,
        },
    }
    output_path = Path(output_path).resolve()
    if output_path.exists():
        if not resume:
            raise FileExistsError(output_path)
        existing = verify_sealed(
            json.loads(output_path.read_text()), schema=TEST_EVALUATION_SCHEMA
        )
        if (
            existing.get("test_run_artifact_sha256") != run["artifact_sha256"]
            or existing.get("test_run_file_sha256") != file_sha256(run_path)
            or existing.get("private_label_artifact_sha256")
            != private["artifact_sha256"]
            or existing.get("evaluator_sha256") != file_sha256(Path(__file__))
        ):
            raise RuntimeError("existing TEST evaluation differs from sealed inputs")
        return existing
    body = {
        "schema_version": TEST_EVALUATION_SCHEMA,
        "artifact_type": "protected_locked_test_universal_policy_evaluation",
        "task_id": run["task_id"],
        "split": "test",
        "repo": run["repo"],
        "model_key": run["model_key"],
        "menu_construction_stratum": run["menu_construction_stratum"],
        "strata_combined": False,
        "study_freeze_artifact_sha256": freeze["artifact_sha256"],
        "public_catalog_artifact_sha256": catalog["artifact_sha256"],
        "test_run_file_sha256": file_sha256(run_path),
        "test_run_artifact_sha256": run["artifact_sha256"],
        "policy_decision_artifact_sha256": policy["artifact_sha256"],
        "private_label_artifact_sha256": private["artifact_sha256"],
        "evaluator_sha256": file_sha256(Path(__file__)),
        "private_label_path_disclosed_to_actor": False,
        "branches": {
            "menu_only_no_note": menu_only_score,
            "initial_no_guidance_I": initial_score,
            "token_matched_placebo_P": placebo_score,
            "real_evidence_E": evidence_score,
            "deployed_policy_final": final_score,
        },
        "deployed_policy": deployed_outcome,
        "per_controller_comparators": comparator_outcomes,
        "baselines": baselines,
        "universal_potential_outcomes_complete": True,
        "same_I_P_E_used_for_every_frozen_policy": True,
        "online_action_sealed_before_private_or_shadow_outcomes": True,
        "reference_or_threshold_refit_permitted": False,
        "canonical_path_or_label_disclosed_in_evaluation": False,
    }
    return write_sealed(output_path, body)


def _aggregate_policy(rows: list[Mapping[str, Any]]) -> dict[str, Any]:
    available = [row for row in rows if row.get("available") is True]
    if len(available) != len(rows):
        return {
            "available": False,
            "issue_count": len(rows),
            "unavailable_issue_count": len(rows) - len(available),
        }
    n = len(rows)
    return {
        "available": True,
        "issue_count": n,
        "trigger_count": sum(bool(row.get("triggered")) for row in rows),
        "policy_correct_count": sum(bool(row["policy_correct"]) for row in rows),
        "policy_accuracy": sum(bool(row["policy_correct"]) for row in rows) / n,
        "placebo_policy_correct_count": sum(
            bool(row["placebo_policy_correct"]) for row in rows
        ),
        "uplift_vs_no_guidance_correct_count": sum(
            int(row["uplift_vs_no_guidance"]) for row in rows
        ),
        "information_specific_uplift_correct_count": sum(
            int(row["information_specific_uplift_vs_placebo"]) for row in rows
        ),
        "recovery_count": sum(bool(row["recovery"]) for row in rows),
        "harm_count": sum(bool(row["harm"]) for row in rows),
    }


def evaluate_test_batch(
    *,
    run_root: Path,
    private_root: Path,
    study_freeze_path: Path,
    catalog_path: Path,
    output_root: Path,
    model_key: str,
    locked_test_plan_path: Path | None = None,
    resume: bool = False,
) -> dict[str, Any]:
    catalog = verify_locked_test_catalog(
        catalog_path,
        study_freeze_path=study_freeze_path,
        locked_test_plan_path=locked_test_plan_path,
    )
    paths = sorted(Path(run_root).resolve().rglob(TEST_RUN_FILENAME))
    indexed: dict[str, Path] = {}
    for path in paths:
        run = verify_sealed(json.loads(path.read_text()), schema=TEST_RUN_SCHEMA)
        if run.get("model_key") != model_key:
            continue
        task_id = str(run.get("task_id", ""))
        if not task_id or task_id in indexed:
            raise ValueError("duplicate/blank TEST run in batch")
        indexed[task_id] = path
    expected = {str(item["task_id"]) for item in catalog["items"]}
    if set(indexed) != expected:
        raise ValueError(
            f"TEST batch must be complete; missing={sorted(expected-set(indexed))}, "
            f"extra={sorted(set(indexed)-expected)}"
        )
    output_root = Path(output_root).resolve()
    evaluations: list[dict[str, Any]] = []
    for task_id in sorted(expected):
        result = evaluate_test_run(
            test_run_path=indexed[task_id],
            private_label_path=(
                Path(private_root).resolve() / task_id / "private_localization.json"
            ),
            study_freeze_path=study_freeze_path,
            catalog_path=catalog_path,
            locked_test_plan_path=locked_test_plan_path,
            output_path=output_root / model_key / task_id / "evaluation.json",
            resume=resume,
        )
        evaluations.append(result)
    controller_ids = sorted(
        evaluations[0]["per_controller_comparators"]["admissible"]
    )
    policies = {
        "deployed": _aggregate_policy([row["deployed_policy"] for row in evaluations]),
        "admissible": {
            controller_id: _aggregate_policy(
                [
                    row["per_controller_comparators"]["admissible"][controller_id]
                    for row in evaluations
                ]
            )
            for controller_id in controller_ids
        },
        "diagnostic": {
            controller_id: _aggregate_policy(
                [
                    row["per_controller_comparators"]["diagnostic"][controller_id]
                    for row in evaluations
                ]
            )
            for controller_id in controller_ids
        },
    }
    no_guidance_correct = sum(
        bool(row["branches"]["initial_no_guidance_I"]["correct"])
        for row in evaluations
    )
    always_evidence_correct = sum(
        bool(row["branches"]["real_evidence_E"]["correct"])
        for row in evaluations
    )
    always_placebo_correct = sum(
        bool(row["branches"]["token_matched_placebo_P"]["correct"])
        for row in evaluations
    )
    deployed_budget = int(policies["deployed"]["trigger_count"])
    random_tasks = {
        task_id
        for task_id in sorted(
            expected,
            key=lambda value: hashlib.sha256(
                f"{RANDOM_POLICY_NAMESPACE}|{model_key}|"
                f"{catalog['menu_construction_stratum']}|{deployed_budget}|{value}".encode()
            ).hexdigest(),
        )[:deployed_budget]
    }
    by_task = {row["task_id"]: row for row in evaluations}
    random_correct = sum(
        bool(
            by_task[task_id]["branches"][
                "real_evidence_E" if task_id in random_tasks else "initial_no_guidance_I"
            ]["correct"]
        )
        for task_id in expected
    )
    body = {
        "schema_version": TEST_BATCH_SCHEMA,
        "artifact_type": "protected_locked_test_complete_model_summary",
        "model_key": model_key,
        "menu_construction_stratum": catalog["menu_construction_stratum"],
        "strata_combined": False,
        "issue_count": len(evaluations),
        "repository_count": len({row["repo"] for row in evaluations}),
        "no_guidance_correct_count": no_guidance_correct,
        "always_evidence_correct_count": always_evidence_correct,
        "always_placebo_correct_count": always_placebo_correct,
        "budget_matched_random": {
            "namespace": RANDOM_POLICY_NAMESPACE,
            "budget": deployed_budget,
            "triggered_task_ids_sha256": object_sha256(sorted(random_tasks)),
            "correct_count": random_correct,
        },
        "policies": policies,
        "evaluation_artifact_sha256s": sorted(
            row["artifact_sha256"] for row in evaluations
        ),
        "complete_frozen_catalog_denominator": True,
        "reference_or_threshold_refit_permitted": False,
        "canonical_path_or_label_disclosed_in_summary": False,
    }
    summary_path = output_root / model_key / "batch_summary.json"
    if summary_path.exists():
        if not resume:
            raise FileExistsError(summary_path)
        existing = verify_sealed(
            json.loads(summary_path.read_text()), schema=TEST_BATCH_SCHEMA
        )
        existing_body = {
            key: value for key, value in existing.items() if key != "artifact_sha256"
        }
        if object_sha256(existing_body) != object_sha256(body):
            raise RuntimeError("existing TEST batch summary differs from sealed inputs")
        return existing
    return write_sealed(summary_path, body)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--test-run", type=Path)
    mode.add_argument("--batch-run-root", type=Path)
    parser.add_argument("--private-root", type=Path, required=True)
    parser.add_argument("--study-freeze", type=Path, required=True)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--locked-test-plan", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--model")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.batch_run_root:
        if not args.model or not args.output_root or args.output:
            parser.error("batch mode requires --model/--output-root and forbids --output")
        result = evaluate_test_batch(
            run_root=args.batch_run_root,
            private_root=args.private_root,
            study_freeze_path=args.study_freeze,
            catalog_path=args.catalog,
            locked_test_plan_path=args.locked_test_plan,
            output_root=args.output_root,
            model_key=args.model,
            resume=args.resume,
        )
    else:
        if not args.output or args.output_root:
            parser.error("single mode requires --output and forbids --output-root")
        run = verify_sealed(json.loads(args.test_run.read_text()), schema=TEST_RUN_SCHEMA)
        result = evaluate_test_run(
            test_run_path=args.test_run,
            private_label_path=(
                args.private_root / str(run["task_id"]) / "private_localization.json"
            ),
            study_freeze_path=args.study_freeze,
            catalog_path=args.catalog,
            locked_test_plan_path=args.locked_test_plan,
            output_path=args.output,
            resume=args.resume,
        )
    print(json.dumps({"artifact_sha256": result["artifact_sha256"]}, sort_keys=True))


if __name__ == "__main__":
    main()
