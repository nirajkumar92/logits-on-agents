"""Run and freeze the complete five-model expanded FIT analysis.

This module performs no model inference. It reads only the sealed 90-issue FIT
artifacts already collected for each model. DEV and TEST are explicitly absent
from the interface so the method family can be frozen before DEV is opened.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from ...core.artifacts import file_sha256, object_sha256, write_sealed
from ...statistical_design import MODEL_KEYS
from ..evidence_value.datasets import (
    BRANCH_COMBINED_LOGIT_FEATURES,
    BRANCH_CONTEXT_FEATURES,
    BRANCH_PAIRED_FEATURES,
    BRANCH_POST_REAL_FEATURES,
    BRANCH_PRE_CONTEXT_FEATURES,
    BRANCH_PRE_LOGIT_FEATURES,
    load_expanded_records,
)
from ..evidence_value.features import SWITCH_LVE_FEATURES
from ..evidence_value.modeling import (
    expanded_baselines,
    expanded_oof_cross_gate,
    expanded_oof_suite,
    expanded_policy_summary,
    scalar_diagnostics,
)
from .datasets import load_initial_state_records
from .initial_state import run_initial_state_analysis
from .stability import ces_calibration_size_analysis
from .acquisition import run_acquisition_analysis


MODEL_SCHEMA = "logit-agent-expanded-fit-model-v1"
SUMMARY_SCHEMA = "logit-agent-expanded-fit-summary-v1"
FREEZE_SCHEMA = "logit-agent-dev-method-freeze-v1"
DEFAULT_OUTPUT = Path(__file__).resolve().parents[2] / "analysis_outputs/logit_agent_fit_v1"

EXPANDED_FEATURE_SETS = {
    "pre_action_logits": BRANCH_PRE_LOGIT_FEATURES,
    "pre_context": BRANCH_PRE_CONTEXT_FEATURES,
    "pre_context_plus_action_logits": (
        BRANCH_PRE_CONTEXT_FEATURES + BRANCH_PRE_LOGIT_FEATURES
    ),
    "post_real_logits": BRANCH_POST_REAL_FEATURES,
    "paired_evidence_contrast": BRANCH_PAIRED_FEATURES,
    "paired_switch_lve": SWITCH_LVE_FEATURES,
    "combined_logits": BRANCH_COMBINED_LOGIT_FEATURES,
    "context_only": BRANCH_CONTEXT_FEATURES,
    "context_plus_combined_logits": (
        BRANCH_CONTEXT_FEATURES + BRANCH_COMBINED_LOGIT_FEATURES
    ),
}

ACQUISITION_METHODS = (
    "pre_action_logits",
    "pre_context",
    "pre_context_plus_action_logits",
)

ACQUISITION_FEATURE_SETS = {
    "pre_action_logits": BRANCH_PRE_LOGIT_FEATURES,
    "pre_context": BRANCH_PRE_CONTEXT_FEATURES,
    "pre_context_plus_action_logits": (
        BRANCH_PRE_CONTEXT_FEATURES + BRANCH_PRE_LOGIT_FEATURES
    ),
}


def _cross_two_stage(
    records: Sequence[Mapping[str, Any]],
    suite: Mapping[str, Any],
    cross_gate: Mapping[str, Any],
    *,
    model_key: str,
) -> dict[str, Any]:
    acceptance = cross_gate["grouped_oof_predictions"]
    result: dict[str, Any] = {}
    for acquisition in ACQUISITION_METHODS:
        order = suite["methods"][acquisition]["grouped_oof_predictions"][
            "agent_value"
        ]
        result[acquisition] = {
            f"budget_{budget}": expanded_policy_summary(
                records,
                acceptance,
                budget=budget,
                order_predictions=order,
                namespace=(
                    f"expanded-fit:{model_key}:{acquisition}:cross-gate:{budget}"
                ),
            )
            for budget in range(1, 6)
        }
    return result


def _cross_two_stage_by_acquisition_target(
    records: Sequence[Mapping[str, Any]],
    acquisition: Mapping[str, Any],
    cross_gate: Mapping[str, Any],
    *,
    model_key: str,
) -> dict[str, Any]:
    acceptance = cross_gate["grouped_oof_predictions"]
    result: dict[str, Any] = {}
    for method_name, method in acquisition["methods"].items():
        result[method_name] = {}
        for target_name, target in method["targets"].items():
            result[method_name][target_name] = expanded_policy_summary(
                records,
                acceptance,
                budget=1,
                order_predictions=target["grouped_oof_predictions"],
                namespace=(
                    f"expanded-fit:{model_key}:{method_name}:{target_name}:"
                    "cross-gate:1"
                ),
            )
    return result


def run_model(*, package_root: Path, model_key: str) -> dict[str, Any]:
    initial_records, initial_receipt = load_initial_state_records(
        package_root=package_root,
        model_key=model_key,
        split="fit",
        expected_task_count=90,
    )
    branch_records, branch_receipt = load_expanded_records(
        package_root=package_root,
        model_key=model_key,
        split="fit",
        expected_task_count=90,
    )
    initial_ids = sorted(str(record["task_id"]) for record in initial_records)
    branch_ids = sorted({str(record["task_id"]) for record in branch_records})
    if initial_ids != branch_ids:
        raise ValueError("initial-state and branch FIT issue sets differ")

    initial = run_initial_state_analysis(initial_records, model_key=model_key)
    acquisition = run_acquisition_analysis(
        branch_records,
        feature_sets=ACQUISITION_FEATURE_SETS,
        model_key=model_key,
    )
    suite = expanded_oof_suite(
        branch_records,
        feature_sets=EXPANDED_FEATURE_SETS,
        model_key=model_key,
    )
    cross_gates = {
        "post_real_agent__paired_information": expanded_oof_cross_gate(
            branch_records,
            agent_feature_names=BRANCH_POST_REAL_FEATURES,
            information_feature_names=BRANCH_PAIRED_FEATURES,
            model_key=model_key,
            method_name="post-real-agent--paired-information",
        ),
        "combined_agent__paired_information": expanded_oof_cross_gate(
            branch_records,
            agent_feature_names=BRANCH_COMBINED_LOGIT_FEATURES,
            information_feature_names=BRANCH_PAIRED_FEATURES,
            model_key=model_key,
            method_name="combined-agent--paired-information",
        ),
    }
    cross_two_stage = {
        name: _cross_two_stage(
            branch_records,
            suite,
            body,
            model_key=model_key,
        )
        for name, body in cross_gates.items()
    }
    target_specific_cross_two_stage = {
        name: _cross_two_stage_by_acquisition_target(
            branch_records,
            acquisition,
            body,
            model_key=model_key,
        )
        for name, body in cross_gates.items()
    }
    result = {
        "schema_version": MODEL_SCHEMA,
        "artifact_type": "five_model_expanded_fit_analysis_and_dev_method_freeze_input",
        "status": "complete_fit_only",
        "model_key": model_key,
        "split": "fit",
        "dev_accessed": False,
        "test_accessed": False,
        "new_model_inference_performed": False,
        "scientific_status": (
            "all outcome-linked results are leave-one-repository-out FIT diagnostics; "
            "they motivate and freeze hypotheses but are not held-out performance claims"
        ),
        "input_receipts": {
            "initial_state": initial_receipt,
            "all_candidate_branches": branch_receipt,
            "common_task_ids_sha256": object_sha256(initial_ids),
        },
        "research_questions": {
            "q1_reliability": (
                "Before opening a file, do the saved logits identify an initial "
                "repository decision that is likely to be wrong?"
            ),
            "q2_acquisition": (
                "Before opening a file, do action logits help choose which candidate "
                "file is worth inspecting beyond public retrieval context alone?"
            ),
            "q3_acceptance": (
                "After one file is inspected, do post-read and real-versus-neutral "
                "logit changes identify when using that evidence improves the decision?"
            ),
        },
        "q1_preinspection_reliability": initial,
        "q1_ces_calibration_size": ces_calibration_size_analysis(
            initial_records, model_key=model_key
        ),
        "q2_q3_one_read_counterfactuals": {
            "input_unit": "five independently saved one-read branches per FIT issue",
            "task_count": 90,
            "branch_count": len(branch_records),
            "baselines": expanded_baselines(branch_records, model_key=model_key),
            "q2_within_issue_acquisition": acquisition,
            "feature_sets": {
                name: list(features)
                for name, features in EXPANDED_FEATURE_SETS.items()
            },
            **suite,
            "cross_gates": cross_gates,
            "acquisition_then_cross_gate": cross_two_stage,
            "target_specific_acquisition_then_cross_gate": (
                target_specific_cross_two_stage
            ),
            "fixed_scalar_diagnostics": scalar_diagnostics(
                branch_records,
                BRANCH_POST_REAL_FEATURES
                + BRANCH_PAIRED_FEATURES
                + SWITCH_LVE_FEATURES,
            ),
            "causal_timing": {
                "acquisition": (
                    "only pre_action_logits, pre_context, and their combination are "
                    "available before a file is opened"
                ),
                "acceptance": (
                    "post_real and paired real-versus-neutral features are available "
                    "only after the chosen inspection and cannot rank unread files"
                ),
                "budget_1": "exact replay of one saved inspection",
                "budgets_2_to_5": (
                    "offline headroom from independent one-read branches, not a live "
                    "multi-turn trajectory"
                ),
            },
        },
    }
    return result


def _policy(result: Mapping[str, Any], path: Sequence[str]) -> Mapping[str, Any]:
    value: Any = result
    for key in path:
        value = value[key]
    return value


def _headline(result: Mapping[str, Any]) -> dict[str, Any]:
    q1 = result["q1_preinspection_reliability"]
    standalone = q1["standalone_methods"]
    learned = q1["learned_methods"]
    branch = result["q2_q3_one_read_counterfactuals"]
    cross = branch["cross_gates"]["post_real_agent__paired_information"][
        "initial_rank_order_policies"
    ]["budget_1"]
    two_stage = branch["acquisition_then_cross_gate"][
        "post_real_agent__paired_information"
    ]["pre_context_plus_action_logits"]["budget_1"]
    acquisition = branch["methods"]["pre_context_plus_action_logits"][
        "model_ranked_one_read"
    ]
    canonical_acquisition = branch["q2_within_issue_acquisition"]["methods"][
        "pre_context_plus_action_logits"
    ]["targets"]["canonical_path"]["one_read_ranking"]
    canonical_then_cross = branch[
        "target_specific_acquisition_then_cross_gate"
    ]["post_real_agent__paired_information"]["pre_context_plus_action_logits"][
        "canonical_path"
    ]
    return {
        "model_key": result["model_key"],
        "initial_accuracy": q1["initial_accuracy"],
        "ces_unsup_deployment_eligible": q1["references"]["ces_unsup"][
            "available_for_dev"
        ],
        "ces_reference_tokens": q1["references"]["ces_unsup"][
            "full_reference_token_count"
        ],
        "initial_error_auc": {
            "ces_unsup": standalone["ces_unsup"]["fit_diagnostics"][
                "initial_error_roc_auc"
            ],
            "entropy_mean": standalone["entropy_mean"]["fit_diagnostics"][
                "initial_error_roc_auc"
            ],
            "choice_h": standalone["choice_h"]["fit_diagnostics"][
                "initial_error_roc_auc"
            ],
            "logit_ridge": learned["logit_ridge"]["fit_diagnostics"][
                "initial_error_roc_auc"
            ],
            "context_ridge": learned["context_ridge"]["fit_diagnostics"][
                "initial_error_roc_auc"
            ],
            "context_plus_logit_ridge": learned["context_plus_logit_ridge"][
                "fit_diagnostics"
            ]["initial_error_roc_auc"],
        },
        "no_guidance_accuracy": branch["baselines"]["initial_accuracy"],
        "always_read_top1_uplift_count": branch["baselines"][
            "always_read_top1_real_correct_count"
        ]
        - branch["baselines"]["initial_correct_count"],
        "hash_random_read_uplift_count": branch["baselines"][
            "hash_random_real_correct_count"
        ]
        - branch["baselines"]["initial_correct_count"],
        "pre_context_plus_action_canonical_file_rate": acquisition[
            "canonical_file_inspected_fraction"
        ],
        "supervised_canonical_acquisition_file_rate": canonical_acquisition[
            "canonical_file_selected_fraction"
        ],
        "supervised_canonical_acquisition_uplift_count": canonical_acquisition[
            "always_use_selected_uplift_correct_count"
        ],
        "initial_rank_cross_gate_uplift_count": cross["uplift_correct_count"],
        "initial_rank_cross_gate_information_specific_count": cross[
            "information_specific_correct_count"
        ],
        "two_stage_cross_gate_uplift_count": two_stage["uplift_correct_count"],
        "two_stage_cross_gate_information_specific_count": two_stage[
            "information_specific_correct_count"
        ],
        "canonical_acquisition_then_cross_uplift_count": canonical_then_cross[
            "uplift_correct_count"
        ],
        "canonical_acquisition_then_cross_information_specific_count": (
            canonical_then_cross["information_specific_correct_count"]
        ),
    }


def _markdown(summary: Mapping[str, Any]) -> str:
    lines = [
        "# Five-model expanded FIT analysis",
        "",
        "These are FIT-only, leave-one-repository-out diagnostics. They are not "
        "held-out DEV or TEST results.",
        "",
        "## Reliability before inspection",
        "",
        "| Model | Initial acc. | CES eligible? | CES AUC | Mean-H AUC | Choice-H AUC | Logit ridge | Context | Context+logit |",
        "|---|---:|:---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary["models"]:
        auc = row["initial_error_auc"]
        lines.append(
            "| {model_key} | {acc:.1%} | {eligible} | {ces:.3f} | {entropy:.3f} | "
            "{choice:.3f} | {logit:.3f} | {context:.3f} | {both:.3f} |".format(
                model_key=row["model_key"],
                acc=row["initial_accuracy"],
                eligible="yes" if row["ces_unsup_deployment_eligible"] else "no",
                ces=row["initial_error_auc"]["ces_unsup"],
                entropy=auc["entropy_mean"],
                choice=auc["choice_h"],
                logit=auc["logit_ridge"],
                context=auc["context_ridge"],
                both=auc["context_plus_logit_ridge"],
            )
        )
    lines.extend(
        [
            "",
            "## One-read decision policies",
            "",
            "| Model | No guidance | Always top-1 | Hash-random | Cross gate on top-1 | Utility acquisition, then cross gate | Canonical-file acquisition, then cross gate |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in summary["models"]:
        lines.append(
            "| {model_key} | {base:.1%} | {top:+d} | {random:+d} | {cross:+d} "
            "({cross_info:+d} factual) | {two:+d} ({two_info:+d} factual) | "
            "{canonical:+d} ({canonical_info:+d} factual) |".format(
                model_key=row["model_key"],
                base=row["no_guidance_accuracy"],
                top=row["always_read_top1_uplift_count"],
                random=row["hash_random_read_uplift_count"],
                cross=row["initial_rank_cross_gate_uplift_count"],
                cross_info=row["initial_rank_cross_gate_information_specific_count"],
                two=row["two_stage_cross_gate_uplift_count"],
                two_info=row["two_stage_cross_gate_information_specific_count"],
                canonical=row["canonical_acquisition_then_cross_uplift_count"],
                canonical_info=row[
                    "canonical_acquisition_then_cross_information_specific_count"
                ],
            )
        )
    lines.extend(
        [
            "",
            "AUC 0.5 is chance discrimination and higher is better. Policy counts are "
            "additional correct decisions out of 90 relative to no guidance. The value "
            "in parentheses subtracts the exact-token neutral control and therefore "
            "isolates factual content from generic reconsideration.",
            "",
        ]
    )
    return "\n".join(lines)


def run_all(
    *,
    package_root: Path,
    output_root: Path,
    model_keys: Sequence[str] = MODEL_KEYS,
) -> dict[str, Any]:
    output_root = Path(output_root)
    results: list[dict[str, Any]] = []
    receipts: list[dict[str, str]] = []
    for model_key in model_keys:
        result = run_model(package_root=package_root, model_key=model_key)
        sealed = write_sealed(output_root / model_key / "fit_analysis.json", result)
        results.append(sealed)
        receipts.append(
            {
                "model_key": model_key,
                "artifact_sha256": str(sealed["artifact_sha256"]),
                "file_sha256": file_sha256(
                    output_root / model_key / "fit_analysis.json"
                ),
            }
        )
    common_task_hashes = {
        result["input_receipts"]["common_task_ids_sha256"] for result in results
    }
    if len(common_task_hashes) != 1:
        raise ValueError("the five models do not share one FIT task set")
    summary_body = {
        "schema_version": SUMMARY_SCHEMA,
        "artifact_type": "five_model_expanded_fit_summary",
        "status": "complete_fit_only",
        "dev_accessed": False,
        "test_accessed": False,
        "model_count": len(results),
        "fit_tasks_per_model": 90,
        "branches_per_model": 450,
        "common_task_ids_sha256": next(iter(common_task_hashes)),
        "models": [_headline(result) for result in results],
        "model_artifact_receipts": receipts,
        "model_artifact_receipts_sha256": object_sha256(receipts),
    }
    summary = write_sealed(output_root / "summary.json", summary_body)
    (output_root / "summary.md").write_text(_markdown(summary) + "\n")

    package = Path(package_root)
    source_files = (
        Path(__file__),
        Path(__file__).with_name("datasets.py"),
        Path(__file__).with_name("initial_state.py"),
        Path(__file__).with_name("acquisition.py"),
        Path(__file__).with_name("stability.py"),
        package / "analysis/evidence_value/features.py",
        package / "analysis/evidence_value/datasets.py",
        package / "analysis/evidence_value/modeling.py",
        package / "calibration/pipeline.py",
    )
    protocol_files = (
        package / "protocols/LOGIT_METRIC_REGISTRY.md",
        package / "protocols/CALIBRATION_PROTOCOL.md",
        package / "protocols/LCPL_PROTOCOL.md",
        package / "protocols/CES_SOURCE_IMPLEMENTATION_AUDIT.md",
    )
    freeze_body = {
        "schema_version": FREEZE_SCHEMA,
        "artifact_type": "five_model_expanded_dev_method_freeze",
        "status": "frozen_before_expanded_dev",
        "fit_summary_artifact_sha256": summary["artifact_sha256"],
        "fit_summary_file_sha256": file_sha256(output_root / "summary.json"),
        "model_artifact_receipts": receipts,
        "common_fit_task_ids_sha256": next(iter(common_task_hashes)),
        "models": list(model_keys),
        "methods": {
            "q1_reliability": (
                "all standalone and learned methods persisted in each model FIT artifact; "
                "CES gate failures remain ineligible rather than being silently relaxed"
            ),
            "q2_acquisition": list(ACQUISITION_METHODS),
            "q3_acceptance": [
                "post_real_logits",
                "paired_evidence_contrast",
                "paired_switch_lve",
                "combined_logits",
                "post_real_agent__paired_information_cross_gate",
                "combined_agent__paired_information_cross_gate",
            ],
            "comparators": [
                "no_guidance",
                "always_read_top1",
                "hash_random_read",
                "pre_context",
                "context_only",
                "context_plus_logits",
                "exact_token_neutral_control",
            ],
        },
        "dev_use": (
            "DEV may compare only the frozen candidates and select at most one primary "
            "controller per model; no DEV outcome may alter a feature formula"
        ),
        "test_use": "not authorized by this artifact",
        "dev_accessed": False,
        "test_accessed": False,
        "source_receipts": {
            str(path.relative_to(package)): file_sha256(path) for path in source_files
        },
        "protocol_receipts": {
            str(path.relative_to(package)): file_sha256(path) for path in protocol_files
        },
    }
    freeze = write_sealed(output_root / "dev_method_freeze.json", freeze_body)
    return {
        "summary": summary,
        "freeze": freeze,
    }


def main() -> None:
    package_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package-root", type=Path, default=package_root)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--models", nargs="+", default=list(MODEL_KEYS))
    args = parser.parse_args()
    output = run_all(
        package_root=args.package_root,
        output_root=args.output_root,
        model_keys=tuple(args.models),
    )
    print(
        json.dumps(
            {
                "status": output["freeze"]["status"],
                "models": output["freeze"]["models"],
                "summary": str((args.output_root / "summary.json").resolve()),
                "freeze": str((args.output_root / "dev_method_freeze.json").resolve()),
                "freeze_artifact_sha256": output["freeze"]["artifact_sha256"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
