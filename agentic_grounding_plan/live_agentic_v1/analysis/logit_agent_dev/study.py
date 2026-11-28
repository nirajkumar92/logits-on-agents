"""Prospective analysis of completed all-candidate DEV model blocks.

This module performs no model inference.  It applies the models, references,
feature formulas, threshold grids, and comparison rules frozen from FIT before
protected DEV outcomes were opened.  TEST is not an accepted input.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from ...calibration.pipeline import empirical_quantile
from ...core.artifacts import file_sha256, verify_sealed, write_sealed
from ..evidence_value.datasets import _expanded_actor_index, load_expanded_records
from ..logit_agent_fit.datasets import load_initial_state_records
from ..logit_agent_fit.initial_state import THRESHOLD_QUANTILES
from ..logit_agent_fit.study import MODEL_SCHEMA
from .metrics import (
    acquisition_summary,
    constraint_receipt,
    deterministic_random_ids,
    policy_summary,
    ranking_diagnostics,
    top_k_ids,
)
from .scoring import (
    branch_predictions,
    enrich_ces,
    initial_score_maps,
    know_no_policy,
    select_by_scores,
    select_fixed,
)


SCHEMA = "logit-agent-expanded-dev-model-v1"
CONTRACT_SCHEMA = "logit-agent-dev-test-comparison-contract-v3"
FREEZE_SCHEMA = "logit-agent-dev-method-freeze-v1"
COMMON_BUDGET = 15
DEFAULT_OUTPUT = Path(__file__).resolve().parents[2] / "analysis_outputs/logit_agent_dev_v1"


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text())


def _verify_inputs(
    package_root: Path, model_key: str
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    root = Path(package_root)
    contract_path = root / "analysis_outputs/logit_agent_fit_v1/dev_test_comparison_contract_v3.json"
    contract = verify_sealed(_load_json(contract_path), schema=CONTRACT_SCHEMA)
    if contract.get("test_discipline", {}).get("test_refit_or_reselection") is not False:
        raise ValueError("comparison contract does not preserve TEST discipline")
    freeze_receipt = contract["fit_method_freeze"]
    freeze_path = root / str(freeze_receipt["path"])
    if file_sha256(freeze_path) != freeze_receipt["file_sha256"]:
        raise ValueError("FIT method-freeze file hash differs from the contract")
    freeze = verify_sealed(_load_json(freeze_path), schema=FREEZE_SCHEMA)
    if freeze["artifact_sha256"] != freeze_receipt["artifact_sha256"]:
        raise ValueError("FIT method-freeze artifact differs from the contract")
    receipts = {
        str(receipt["model_key"]): receipt for receipt in freeze["model_artifact_receipts"]
    }
    if model_key not in receipts:
        raise ValueError(f"model {model_key} is outside the frozen five-model set")
    fit_path = root / "analysis_outputs/logit_agent_fit_v1" / model_key / "fit_analysis.json"
    receipt = receipts[model_key]
    if file_sha256(fit_path) != receipt["file_sha256"]:
        raise ValueError("model FIT artifact file hash differs from the freeze")
    fit = verify_sealed(_load_json(fit_path), schema=MODEL_SCHEMA)
    if fit["artifact_sha256"] != receipt["artifact_sha256"]:
        raise ValueError("model FIT artifact seal differs from the freeze")
    if fit.get("dev_accessed") is not False or fit.get("test_accessed") is not False:
        raise ValueError("model FIT artifact is not a pre-DEV freeze")
    return contract, freeze, fit


def _path_probabilities(
    package_root: Path, *, model_key: str, split: str
) -> dict[str, dict[str, float]]:
    actors = _expanded_actor_index(
        Path(package_root) / "runs/lcpl_action_aware_v2_multiwindow",
        model_key=model_key,
        split=split,
    )
    return {
        task_id: {
            str(path): float(value)
            for path, value in actor["initial_decision"]["path_probabilities"].items()
        }
        for task_id, (_path, actor) in actors.items()
    }


def _top1(branch_records: Sequence[Mapping[str, Any]]) -> dict[str, Mapping[str, Any]]:
    return select_fixed(branch_records, "initial_top1")


def _policy_with_exposures(
    selected: Mapping[str, Mapping[str, Any]],
    *,
    inspected_ids: set[str],
    accepted_ids: set[str],
    with_ci: bool = True,
) -> dict[str, Any]:
    result = policy_summary(
        selected,
        inspected_ids=inspected_ids,
        accepted_ids=accepted_ids,
        with_ci=with_ci,
    )
    result["initially_correct_exposures"] = sum(
        task_id in accepted_ids and int(row["initial_correct"]) == 1
        for task_id, row in selected.items()
    )
    return result


def _candidate_key(candidate: Mapping[str, Any]) -> tuple[Any, ...]:
    summary = candidate["policy"]
    return (
        -int(summary["real_policy_correct_count"]),
        -int(summary["information_specific_correct_count"]),
        -int(summary["uplift_correct_count"]),
        int(summary["inspection_count"]),
        str(candidate["method_id"]),
        float(candidate["threshold"]),
    )


def _fit_grid_for_jev(fit_records: Sequence[Mapping[str, Any]]) -> list[dict[str, float]]:
    values = [1.0 - float(row["choice_max_probability"]) for row in fit_records]
    return [
        {"fit_quantile": quantile, "threshold": empirical_quantile(values, quantile)}
        for quantile in THRESHOLD_QUANTILES
    ]


def _trigger_analysis(
    *,
    model_key: str,
    fit_records: Sequence[Mapping[str, Any]],
    dev_records: Sequence[Mapping[str, Any]],
    branch_records: Sequence[Mapping[str, Any]],
    fit_artifact: Mapping[str, Any],
    fit_paths: Mapping[str, Mapping[str, float]],
    dev_paths: Mapping[str, Mapping[str, float]],
) -> dict[str, Any]:
    selected = _top1(branch_records)
    score_maps = initial_score_maps(dev_records, fit_artifact)
    q1 = fit_artifact["q1_preinspection_reliability"]
    method_meta: dict[str, dict[str, Any]] = {}
    for method_id, method in q1["standalone_methods"].items():
        method_meta[method_id] = {
            "label": str(method["label"]),
            "role": str(method["role"]),
            "fit_eligible": bool(method["deployment_eligible_before_dev"]),
            "grid": list(method["frozen_fit_threshold_grid"]),
        }
    for method_id, method in q1["learned_methods"].items():
        method_meta[method_id] = {
            "label": str(method["label"]),
            "role": str(method["role"]),
            "fit_eligible": bool(method["deployment_eligible_before_dev"]),
            "grid": list(method["frozen_fit_threshold_grid"]),
        }
    method_meta["jev_inverse_pmax"] = {
        "label": "Jev-style inverse maximum action probability",
        "role": "pre_dev_literature_comparator",
        "fit_eligible": True,
        "grid": _fit_grid_for_jev(fit_records),
    }

    task_ids = sorted(selected)
    random_ids = deterministic_random_ids(
        task_ids, model_key=model_key, count=COMMON_BUDGET
    )
    random_policy = _policy_with_exposures(
        selected, inspected_ids=random_ids, accepted_ids=random_ids
    )

    methods: dict[str, Any] = {}
    for method_id, meta in sorted(method_meta.items()):
        scores = score_maps[method_id]
        common_ids = top_k_ids(scores, COMMON_BUDGET)
        common = _policy_with_exposures(
            selected, inspected_ids=common_ids, accepted_ids=common_ids
        )
        candidates: list[dict[str, Any]] = []
        for point in meta["grid"]:
            threshold = float(point["threshold"])
            triggered = {
                task_id for task_id, score in scores.items() if float(score) > threshold
            }
            policy = _policy_with_exposures(
                selected,
                inspected_ids=triggered,
                accepted_ids=triggered,
                with_ci=False,
            )
            candidate_random_ids = deterministic_random_ids(
                task_ids, model_key=model_key, count=len(triggered)
            )
            candidate_random = _policy_with_exposures(
                selected,
                inspected_ids=candidate_random_ids,
                accepted_ids=candidate_random_ids,
                with_ci=False,
            )
            constraints = constraint_receipt(
                policy,
                random_correct_count=int(
                    candidate_random["real_policy_correct_count"]
                ),
                fit_eligible=bool(meta["fit_eligible"]),
            )
            candidates.append(
                {
                    "method_id": method_id,
                    "fit_quantile": float(point["fit_quantile"]),
                    "threshold": threshold,
                    "policy": policy,
                    "constraints": constraints,
                    "budget_matched_random_correct_count": candidate_random[
                        "real_policy_correct_count"
                    ],
                    "admissible": all(constraints.values()),
                }
            )
        admissible = sorted(
            (candidate for candidate in candidates if candidate["admissible"]),
            key=_candidate_key,
        )
        budget_feasible = sorted(
            (
                candidate
                for candidate in candidates
                if candidate["constraints"]["minimum_trigger_count"]
                and candidate["constraints"]["maximum_trigger_count"]
            ),
            key=_candidate_key,
        )
        methods[method_id] = {
            **{key: value for key, value in meta.items() if key != "grid"},
            "ranking": ranking_diagnostics(dev_records, scores),
            "common_budget": common,
            "calibrated_candidates": candidates,
            "selected_admissible": admissible[0] if admissible else None,
            "selected_budget_feasible_diagnostic": (
                budget_feasible[0] if budget_feasible else None
            ),
        }

    knowno = know_no_policy(fit_records, dev_paths)
    knowno_policy_summary = _policy_with_exposures(
        selected,
        inspected_ids=set(knowno["triggered_ids"]),
        accepted_ids=set(knowno["triggered_ids"]),
    )
    methods["knowno_conformal_set"] = {
        "label": "KnowNo-style conformal action set",
        "role": "pre_dev_literature_comparator",
        "fit_eligible": True,
        "ranking": None,
        "source_native": knowno_policy_summary,
        "calibration": knowno["calibration"],
        "prediction_set_diagnostics": {
            "mean_set_size": knowno["mean_set_size"],
            "empty_set_count": knowno["empty_set_count"],
            "singleton_set_count": knowno["singleton_set_count"],
        },
        "common_budget": None,
        "selected_admissible": None,
    }

    # Source-native UALA rules are required in addition to the harmonized grid.
    for method_id in ("uala_entropy", "uala_logsum"):
        fit_values = [
            float(row[method_id]) for row in fit_records if int(row["initial_correct"]) == 1
        ]
        threshold = empirical_quantile(fit_values, 0.90)
        triggered = {
            task_id
            for task_id, score in score_maps[method_id].items()
            if float(score) > threshold
        }
        methods[method_id]["source_native"] = {
            "rule": "0.90 correct-FIT quantile",
            "threshold": threshold,
            "policy": _policy_with_exposures(
                selected, inspected_ids=triggered, accepted_ids=triggered
            ),
        }

    no_guidance = _policy_with_exposures(
        selected, inspected_ids=set(), accepted_ids=set()
    )
    all_ids = set(selected)
    always = _policy_with_exposures(
        selected, inspected_ids=all_ids, accepted_ids=all_ids
    )
    return {
        "component_contract": (
            "initial top-ranked file; triggered revisions are always accepted"
        ),
        "common_budget": COMMON_BUDGET,
        "no_guidance": no_guidance,
        "always_inspect_top1": always,
        "budget_matched_random": random_policy,
        "methods": methods,
        "fit_path_probability_task_count": len(fit_paths),
    }


def _acquisition_analysis(
    branch_records: Sequence[Mapping[str, Any]], fit_artifact: Mapping[str, Any]
) -> dict[str, Any]:
    fixed = {
        rule: acquisition_summary(select_fixed(branch_records, rule))
        for rule in ("initial_top1", "hash_random", "runner_up", "least_likely")
    }
    fit_acquisition = fit_artifact["q2_q3_one_read_counterfactuals"][
        "q2_within_issue_acquisition"
    ]["methods"]
    learned: dict[str, Any] = {}
    for method_id, method in fit_acquisition.items():
        learned[method_id] = {}
        for target_id, target in method["targets"].items():
            scores = branch_predictions(branch_records, target["full_fit_model"])
            selected = select_by_scores(branch_records, scores)
            learned[method_id][target_id] = acquisition_summary(selected)
    return {
        "component_contract": "inspect every issue and always use the chosen branch",
        "fixed_selectors": fixed,
        "learned_selectors": learned,
        "primary_target_interpretation": {
            "canonical_path": "localization diagnostic: predict the benchmark patch file",
            "relative_agent_mass": "utility diagnostic: predict the largest relative gain in gold-file probability",
            "relative_information_mass": "information diagnostic: predict the largest real-minus-neutral probability gain",
        },
    }


def _acceptance_analysis(
    branch_records: Sequence[Mapping[str, Any]], fit_artifact: Mapping[str, Any]
) -> dict[str, Any]:
    selected = _top1(branch_records)
    selected_rows = list(selected.values())
    q23 = fit_artifact["q2_q3_one_read_counterfactuals"]
    methods: dict[str, Any] = {}
    for method_id in (
        "post_real_logits",
        "paired_evidence_contrast",
        "paired_switch_lve",
        "combined_logits",
        "context_only",
        "context_plus_combined_logits",
    ):
        model = q23["methods"][method_id]["target_models"]["secondary_effect"][
            "full_fit_model"
        ]
        scores = branch_predictions(selected_rows, model)
        accepted = {
            str(row["task_id"])
            for row in selected_rows
            if float(scores[str(row["record_id"])]) > 0.0
        }
        methods[method_id] = _policy_with_exposures(
            selected, inspected_ids=set(selected), accepted_ids=accepted
        )
    for method_id, frozen in q23["cross_gates"].items():
        agent_scores = branch_predictions(selected_rows, frozen["agent_full_fit_model"])
        information_scores = branch_predictions(
            selected_rows, frozen["information_full_fit_model"]
        )
        accepted = {
            str(row["task_id"])
            for row in selected_rows
            if float(agent_scores[str(row["record_id"])]) > 0.0
            and float(information_scores[str(row["record_id"])]) > 0.0
        }
        methods[f"{method_id}_cross_gate"] = _policy_with_exposures(
            selected, inspected_ids=set(selected), accepted_ids=accepted
        )
    all_ids = set(selected)
    return {
        "component_contract": "inspect the initial top-ranked file on every issue",
        "always_accept_direct_revision": _policy_with_exposures(
            selected, inspected_ids=all_ids, accepted_ids=all_ids
        ),
        "always_retain_initial": _policy_with_exposures(
            selected, inspected_ids=all_ids, accepted_ids=set()
        ),
        "methods": methods,
    }


def run_model(*, package_root: Path, model_key: str) -> dict[str, Any]:
    root = Path(package_root).resolve()
    contract, freeze, fit = _verify_inputs(root, model_key)
    fit_initial_raw, fit_initial_receipt = load_initial_state_records(
        package_root=root,
        model_key=model_key,
        split="fit",
        expected_task_count=90,
    )
    dev_initial_raw, dev_initial_receipt = load_initial_state_records(
        package_root=root,
        model_key=model_key,
        split="dev",
        expected_task_count=58,
    )
    dev_branches, dev_branch_receipt = load_expanded_records(
        package_root=root,
        model_key=model_key,
        split="dev",
        expected_task_count=58,
    )
    fit_initial = enrich_ces(fit_initial_raw, fit)
    dev_initial = enrich_ces(dev_initial_raw, fit)
    fit_paths = _path_probabilities(root, model_key=model_key, split="fit")
    dev_paths = _path_probabilities(root, model_key=model_key, split="dev")
    if set(dev_paths) != {str(row["task_id"]) for row in dev_initial}:
        raise ValueError("DEV path-probability and initial-record task sets differ")

    result = {
        "schema_version": SCHEMA,
        "artifact_type": "prospective_all_candidate_fit_to_dev_analysis",
        "status": "complete_dev_model_block_test_untouched",
        "model_key": model_key,
        "split": "dev",
        "fit_task_count": 90,
        "dev_task_count": 58,
        "dev_branch_count": 290,
        "new_model_inference_performed": False,
        "test_accessed": False,
        "scientific_status": (
            "FIT references, coefficients, method directions, and threshold grids "
            "were applied to held-out DEV; DEV may select only choices authorized "
            "by the pre-outcome comparison contract"
        ),
        "input_receipts": {
            "comparison_contract_artifact_sha256": contract["artifact_sha256"],
            "fit_method_freeze_artifact_sha256": freeze["artifact_sha256"],
            "model_fit_artifact_sha256": fit["artifact_sha256"],
            "fit_initial": fit_initial_receipt,
            "dev_initial": dev_initial_receipt,
            "dev_branches": dev_branch_receipt,
        },
        "q1_trigger": _trigger_analysis(
            model_key=model_key,
            fit_records=fit_initial,
            dev_records=dev_initial,
            branch_records=dev_branches,
            fit_artifact=fit,
            fit_paths=fit_paths,
            dev_paths=dev_paths,
        ),
        "q2_acquisition": _acquisition_analysis(dev_branches, fit),
        "q3_acceptance": _acceptance_analysis(dev_branches, fit),
        "claim_boundary": (
            "one of five DEV model blocks; global method-family selection and all "
            "TEST claims remain unavailable until the remaining model blocks finish"
        ),
    }
    if any(
        not math.isfinite(float(value))
        for value in (
            result["q1_trigger"]["no_guidance"]["baseline_accuracy"],
            result["q1_trigger"]["always_inspect_top1"]["real_policy_accuracy"],
        )
    ):
        raise ValueError("non-finite DEV headline result")
    return result


def main() -> None:
    package_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package-root", type=Path, default=package_root)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    result = run_model(package_root=args.package_root, model_key=args.model)
    path = args.output_root / args.model / "dev_analysis.json"
    sealed = write_sealed(path, result)
    print(
        json.dumps(
            {
                "status": sealed["status"],
                "model_key": sealed["model_key"],
                "output": str(path.resolve()),
                "artifact_sha256": sealed["artifact_sha256"],
                "test_accessed": False,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
