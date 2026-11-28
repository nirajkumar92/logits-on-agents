"""Run the saved-logit Logit Value of Evidence (LVE) study.

No model is loaded and no prompt is executed.  The original regime is a true
FIT-to-DEV evaluation.  The all-candidate regime currently has FIT only, so it
uses leave-one-repository-out predictions and is reported as hypothesis-
generating evidence rather than a held-out DEV result.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from ...core.artifacts import object_sha256, write_sealed
from .datasets import (
    BRANCH_COMBINED_LOGIT_FEATURES,
    BRANCH_CONTEXT_FEATURES,
    BRANCH_PAIRED_FEATURES,
    BRANCH_POST_REAL_FEATURES,
    BRANCH_PRE_CONTEXT_FEATURES,
    BRANCH_PRE_LOGIT_FEATURES,
    LEGACY_CONTEXT_FEATURES,
    load_expanded_records,
    load_legacy_records,
)
from .features import (
    COMBINED_LOGIT_FEATURES,
    PAIRED_CONTRAST_FEATURES,
    POST_REAL_FEATURES,
    PRE_ACTION_FEATURES,
    SWITCH_LVE_FEATURES,
)
from .modeling import (
    expanded_baselines,
    expanded_oof_cross_gate,
    expanded_oof_suite,
    expanded_policy_summary,
    fit_to_dev_cross_gate,
    fit_to_dev_suite,
    one_branch_policy_summary,
    scalar_diagnostics,
)


SCHEMA = "logit-evidence-value-study-v1"
SUMMARY_SCHEMA = "logit-evidence-value-multi-model-summary-v1"
DEFAULT_MODELS = ("gemma3-1b", "gemma2-2b", "gemma3-4b", "ministral3-3b")

LEGACY_FEATURE_SETS = {
    "pre_action_logits": PRE_ACTION_FEATURES,
    "post_real_logits": POST_REAL_FEATURES,
    "paired_evidence_contrast": PAIRED_CONTRAST_FEATURES,
    "paired_switch_lve": SWITCH_LVE_FEATURES,
    "combined_logits": COMBINED_LOGIT_FEATURES,
    "context_only": LEGACY_CONTEXT_FEATURES,
    "context_plus_combined_logits": LEGACY_CONTEXT_FEATURES
    + COMBINED_LOGIT_FEATURES,
}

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
    "context_plus_combined_logits": BRANCH_CONTEXT_FEATURES
    + BRANCH_COMBINED_LOGIT_FEATURES,
}


def run_model(
    *, package_root: Path, model_key: str
) -> dict[str, Any]:
    fit_records, legacy_fit_receipt = load_legacy_records(
        package_root=package_root, model_key=model_key, split="fit"
    )
    dev_records, legacy_dev_receipt = load_legacy_records(
        package_root=package_root, model_key=model_key, split="dev"
    )
    expanded_records, expanded_receipt = load_expanded_records(
        package_root=package_root,
        model_key=model_key,
        split="fit",
        expected_task_count=90,
    )
    legacy_methods = fit_to_dev_suite(
        fit_records,
        dev_records,
        feature_sets=LEGACY_FEATURE_SETS,
        model_key=model_key,
    )
    expanded = expanded_oof_suite(
        expanded_records,
        feature_sets=EXPANDED_FEATURE_SETS,
        model_key=model_key,
    )
    legacy_cross_gates = {
        "post_real_agent__paired_information": fit_to_dev_cross_gate(
            fit_records,
            dev_records,
            agent_feature_names=POST_REAL_FEATURES,
            information_feature_names=PAIRED_CONTRAST_FEATURES,
            model_key=model_key,
            method_name="post-real-agent--paired-information",
        ),
        "combined_agent__paired_information": fit_to_dev_cross_gate(
            fit_records,
            dev_records,
            agent_feature_names=COMBINED_LOGIT_FEATURES,
            information_feature_names=PAIRED_CONTRAST_FEATURES,
            model_key=model_key,
            method_name="combined-agent--paired-information",
        ),
    }
    expanded_cross_gates = {
        "post_real_agent__paired_information": expanded_oof_cross_gate(
            expanded_records,
            agent_feature_names=BRANCH_POST_REAL_FEATURES,
            information_feature_names=BRANCH_PAIRED_FEATURES,
            model_key=model_key,
            method_name="post-real-agent--paired-information",
        ),
        "combined_agent__paired_information": expanded_oof_cross_gate(
            expanded_records,
            agent_feature_names=BRANCH_COMBINED_LOGIT_FEATURES,
            information_feature_names=BRANCH_PAIRED_FEATURES,
            model_key=model_key,
            method_name="combined-agent--paired-information",
        ),
    }
    legacy_switch_scores = {
        str(record["record_id"]): float(record["paired_switch_log_odds_gain"])
        for record in dev_records
    }
    expanded_switch_scores = {
        str(record["record_id"]): float(record["paired_switch_log_odds_gain"])
        for record in expanded_records
    }
    return {
        "schema_version": SCHEMA,
        "artifact_type": "saved_logit_value_of_evidence_analysis",
        "status": "complete",
        "model_key": model_key,
        "test_accessed": False,
        "new_model_inference_performed": False,
        "scientific_status": {
            "legacy_selected_file": (
                "held-out FIT-to-DEV test; all model parameters were fitted on "
                "FIT and the fixed positive-expected-value rule was applied to DEV"
            ),
            "expanded_all_candidate": (
                "leave-one-repository-out FIT analysis; hypothesis-generating until "
                "the already-planned action-aware DEV run is available"
            ),
            "post_hoc_scope": (
                "the LVE hypothesis was proposed after earlier results were observed; "
                "TEST remains untouched"
            ),
        },
        "questions": {
            "pre_action": (
                "Can logits available before reading rank useful file inspections?"
            ),
            "post_real": (
                "After reading one file, can the new action logits tell us whether "
                "to use that result or retain the original decision?"
            ),
            "paired_contrast": (
                "Does the change relative to an exact-token neutral prompt isolate "
                "useful evidence content?"
            ),
        },
        "legacy_selected_file": {
            "fit_input_receipt": legacy_fit_receipt,
            "dev_input_receipt": legacy_dev_receipt,
            "feature_sets": {
                key: list(value) for key, value in LEGACY_FEATURE_SETS.items()
            },
            "methods": legacy_methods,
            "cross_gates": legacy_cross_gates,
            "fixed_zero_threshold_switch_lve": one_branch_policy_summary(
                dev_records,
                legacy_switch_scores,
                namespace=f"legacy:{model_key}:fixed-switch-lve",
            ),
            "dev_fixed_score_diagnostics": scalar_diagnostics(
                dev_records,
                POST_REAL_FEATURES
                + PAIRED_CONTRAST_FEATURES
                + SWITCH_LVE_FEATURES,
            ),
        },
        "expanded_all_candidate": {
            "input_receipt": expanded_receipt,
            "feature_sets": {
                key: list(value) for key, value in EXPANDED_FEATURE_SETS.items()
            },
            "baselines": expanded_baselines(
                expanded_records, model_key=model_key
            ),
            **expanded,
            "cross_gates": expanded_cross_gates,
            "fixed_score_diagnostics": scalar_diagnostics(
                expanded_records,
                BRANCH_POST_REAL_FEATURES
                + BRANCH_PAIRED_FEATURES
                + SWITCH_LVE_FEATURES,
                # The switch score is kept outside the multi-feature ridge so
                # its natural zero point remains directly interpretable.
                # It is nevertheless also fitted as a one-feature controller.
            ),
            "fixed_zero_threshold_switch_lve": {
                f"budget_{budget}": expanded_policy_summary(
                    expanded_records,
                    expanded_switch_scores,
                    budget=budget,
                    namespace=f"expanded:{model_key}:fixed-switch-lve:{budget}",
                )
                for budget in range(1, 6)
            },
            "interpretation_limits": {
                "budget_1": (
                    "an exact offline replay of one saved inspection; acquisition "
                    "scores must be pre-read to define a deployable file choice"
                ),
                "budget_2_to_5": (
                    "independent one-read counterfactual branches used as a headroom "
                    "diagnostic, not a live sequential trajectory"
                ),
                "model_ranked_post_read_methods": (
                    "ranking candidates by a post-read score assumes those candidate "
                    "logits were already observed and is therefore diagnostic only"
                ),
                "two_stage_policies": (
                    "pre-read acquisition ranking followed by post-read acceptance; "
                    "budget 1 is the closest saved-data approximation to the proposed "
                    "live controller"
                ),
            },
        },
    }


def _agent_policy(result: Mapping[str, Any], method: str) -> Mapping[str, Any]:
    return result["legacy_selected_file"]["methods"][method]["targets"][
        "agent_value"
    ]["dev_policy"]


def _headline(result: Mapping[str, Any]) -> dict[str, Any]:
    legacy_methods = result["legacy_selected_file"]["methods"]
    candidates = {
        name: body["targets"]["agent_value"]["dev_policy"]
        for name, body in legacy_methods.items()
    }
    best_name, best_policy = max(
        candidates.items(),
        key=lambda item: (
            int(item[1]["uplift_correct_count"]),
            int(item[1]["information_specific_correct_count"]),
            -int(item[1]["trigger_count"]),
            item[0],
        ),
    )
    expanded_methods = result["expanded_all_candidate"]["methods"]
    expanded_budget_one = {
        name: body["initial_rank_order_policies"]["budget_1"]
        for name, body in expanded_methods.items()
    }
    expanded_best_name, expanded_best = max(
        expanded_budget_one.items(),
        key=lambda item: (
            int(item[1]["uplift_correct_count"]),
            int(item[1]["information_specific_correct_count"]),
            -int(item[1]["trigger_count"]),
            item[0],
        ),
    )
    two_stage = result["expanded_all_candidate"]["two_stage_policies"]
    two_stage_budget_one = {
        name: body["budget_1"] for name, body in two_stage.items()
    }
    two_stage_name, two_stage_best = max(
        two_stage_budget_one.items(),
        key=lambda item: (
            int(item[1]["uplift_correct_count"]),
            int(item[1]["information_specific_correct_count"]),
            -int(item[1]["trigger_count"]),
            item[0],
        ),
    )
    paired = _agent_policy(result, "paired_evidence_contrast")
    switch_calibrated = _agent_policy(result, "paired_switch_lve")
    switch_fixed = result["legacy_selected_file"][
        "fixed_zero_threshold_switch_lve"
    ]
    combined = _agent_policy(result, "combined_logits")
    context = _agent_policy(result, "context_only")
    legacy_cross = result["legacy_selected_file"]["cross_gates"][
        "post_real_agent__paired_information"
    ]["dev_policy"]
    expanded_cross = result["expanded_all_candidate"]["cross_gates"][
        "post_real_agent__paired_information"
    ]["initial_rank_order_policies"]["budget_1"]
    expanded_post_real = result["expanded_all_candidate"]["methods"][
        "post_real_logits"
    ]["initial_rank_order_policies"]["budget_1"]
    return {
        "model_key": result["model_key"],
        "legacy_baseline_accuracy": paired["baseline_accuracy"],
        "legacy_fixed_switch_uplift_count": switch_fixed["uplift_correct_count"],
        "legacy_fixed_switch_uplift_pp": switch_fixed["uplift_percentage_points"],
        "legacy_calibrated_switch_uplift_count": switch_calibrated[
            "uplift_correct_count"
        ],
        "legacy_calibrated_switch_uplift_pp": switch_calibrated[
            "uplift_percentage_points"
        ],
        "legacy_paired_lve_uplift_count": paired["uplift_correct_count"],
        "legacy_paired_lve_uplift_pp": paired["uplift_percentage_points"],
        "legacy_paired_lve_information_specific_count": paired[
            "information_specific_correct_count"
        ],
        "legacy_combined_logit_uplift_count": combined["uplift_correct_count"],
        "legacy_combined_logit_uplift_pp": combined["uplift_percentage_points"],
        "legacy_combined_logit_information_specific_count": combined[
            "information_specific_correct_count"
        ],
        "legacy_context_uplift_count": context["uplift_correct_count"],
        "legacy_context_uplift_pp": context["uplift_percentage_points"],
        "legacy_context_information_specific_count": context[
            "information_specific_correct_count"
        ],
        "legacy_cross_gate_uplift_count": legacy_cross["uplift_correct_count"],
        "legacy_cross_gate_uplift_pp": legacy_cross["uplift_percentage_points"],
        "legacy_cross_gate_information_specific_count": legacy_cross[
            "information_specific_correct_count"
        ],
        "legacy_exploratory_best_method": best_name,
        "legacy_exploratory_best_uplift_count": best_policy[
            "uplift_correct_count"
        ],
        "legacy_exploratory_best_uplift_pp": best_policy[
            "uplift_percentage_points"
        ],
        "expanded_baseline_accuracy": result["expanded_all_candidate"][
            "baselines"
        ]["initial_accuracy"],
        "expanded_paired_contrast_uplift_count": result[
            "expanded_all_candidate"
        ]["methods"]["paired_evidence_contrast"]["initial_rank_order_policies"][
            "budget_1"
        ]["uplift_correct_count"],
        "expanded_calibrated_switch_uplift_count": result[
            "expanded_all_candidate"
        ]["methods"]["paired_switch_lve"]["initial_rank_order_policies"][
            "budget_1"
        ]["uplift_correct_count"],
        "expanded_cross_gate_uplift_count": expanded_cross[
            "uplift_correct_count"
        ],
        "expanded_cross_gate_information_specific_count": expanded_cross[
            "information_specific_correct_count"
        ],
        "expanded_post_real_uplift_count": expanded_post_real[
            "uplift_correct_count"
        ],
        "expanded_post_real_information_specific_count": expanded_post_real[
            "information_specific_correct_count"
        ],
        "expanded_best_top1_accept_method": expanded_best_name,
        "expanded_best_top1_accept_uplift_count": expanded_best[
            "uplift_correct_count"
        ],
        "expanded_best_top1_accept_uplift_pp": expanded_best[
            "uplift_percentage_points"
        ],
        "expanded_best_two_stage_method": two_stage_name,
        "expanded_best_two_stage_uplift_count": two_stage_best[
            "uplift_correct_count"
        ],
        "expanded_best_two_stage_uplift_pp": two_stage_best[
            "uplift_percentage_points"
        ],
    }


def _markdown(summary: Mapping[str, Any]) -> str:
    lines = [
        "# Saved-logit evidence-value analysis",
        "",
        "No model was rerun. The original selected-file result is a FIT-to-DEV test. "
        "The richer all-candidate result is repository-held-out within FIT and remains "
        "hypothesis-generating.",
        "",
        "## Headline results",
        "",
        "| Model | DEV baseline | Evidence-aware cross gate | Combined logits | Context only | Expanded cross gate | Expanded post-real only |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary["models"]:
        lines.append(
            "| {model_key} | {base:.1f}% | {cross:+d} ({cross_info:+d} evidence-specific) | "
            "{combined:+d} ({combined_info:+d} evidence-specific) | "
            "{context:+d} ({context_info:+d} evidence-specific) | "
            "{expanded_cross:+d} ({expanded_cross_info:+d} evidence-specific) | "
            "{expanded_post:+d} ({expanded_post_info:+d} evidence-specific) |".format(
                model_key=row["model_key"],
                base=100.0 * row["legacy_baseline_accuracy"],
                cross=row["legacy_cross_gate_uplift_count"],
                cross_info=row["legacy_cross_gate_information_specific_count"],
                combined=row["legacy_combined_logit_uplift_count"],
                combined_info=row[
                    "legacy_combined_logit_information_specific_count"
                ],
                context=row["legacy_context_uplift_count"],
                context_info=row["legacy_context_information_specific_count"],
                expanded_cross=row["expanded_cross_gate_uplift_count"],
                expanded_cross_info=row[
                    "expanded_cross_gate_information_specific_count"
                ],
                expanded_post=row["expanded_post_real_uplift_count"],
                expanded_post_info=row[
                    "expanded_post_real_information_specific_count"
                ],
            )
        )
    lines.extend(
        [
            "",
            "The evidence-aware cross gate accepts a post-read decision only when one "
            "FIT-calibrated logit model predicts improvement over the original decision "
            "and a second, paired real-versus-neutral model predicts that the factual "
            "content itself is useful. The post-real-only controller omits the second "
            "test; its zero evidence-specific counts show when apparent uplift is only "
            "generic reconsideration. "
            "A positive count means additional correct decisions relative to retaining the "
            "original answer; zero or a negative count means no demonstrated improvement.",
            "",
            "All methods were proposed after some earlier results were visible. The DEV "
            "columns are honest FIT-to-DEV calculations, but they remain post-hoc method "
            "development and must be frozen before any confirmatory TEST claim.",
            "",
        ]
    )
    return "\n".join(lines)


def run_all(
    *,
    package_root: Path,
    output_root: Path,
    model_keys: Sequence[str] = DEFAULT_MODELS,
) -> dict[str, Any]:
    output_root = Path(output_root)
    results: list[dict[str, Any]] = []
    output_receipts: list[dict[str, str]] = []
    for model_key in model_keys:
        result = run_model(package_root=package_root, model_key=model_key)
        path = output_root / model_key / "analysis.json"
        sealed = write_sealed(path, result)
        results.append(sealed)
        output_receipts.append(
            {
                "model_key": model_key,
                "artifact_sha256": str(sealed["artifact_sha256"]),
            }
        )
    summary_body = {
        "schema_version": SUMMARY_SCHEMA,
        "artifact_type": "saved_logit_value_of_evidence_multi_model_summary",
        "status": "complete",
        "test_accessed": False,
        "new_model_inference_performed": False,
        "model_count": len(results),
        "models": [_headline(result) for result in results],
        "model_artifact_receipts": output_receipts,
        "model_artifact_receipts_sha256": object_sha256(output_receipts),
    }
    summary = write_sealed(output_root / "summary.json", summary_body)
    (output_root / "summary.md").write_text(_markdown(summary) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    package_root = Path(__file__).resolve().parents[2]
    parser.add_argument("--package-root", type=Path, default=package_root)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=package_root / "analysis_outputs/logit_evidence_value_v1",
    )
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    args = parser.parse_args()
    summary = run_all(
        package_root=args.package_root,
        output_root=args.output_root,
        model_keys=tuple(args.models),
    )
    print(
        json.dumps(
            {
                "status": summary["status"],
                "model_count": summary["model_count"],
                "output": str((args.output_root / "summary.json").resolve()),
                "artifact_sha256": summary["artifact_sha256"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
