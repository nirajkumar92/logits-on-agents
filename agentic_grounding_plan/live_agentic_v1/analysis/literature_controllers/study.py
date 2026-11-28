#!/usr/bin/env python3
"""Run the post-hoc published-controller amendment on sealed FIT and DEV.

This module has no TEST mode.  It exists to determine which revised
hypotheses can be evaluated from the already-persisted Gemma trajectories and
to freeze an amended controller set before any later TEST execution.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from ...calibration.pipeline import (
    PAIR_SCHEMA,
    RANK_MATCHED_MENU_CONSTRUCTION,
    canonical_ces,
    empirical_quantile,
    file_sha256,
    fit_ridge,
    grouped_oof_predictions,
    load_issue_rows,
    object_sha256,
    predict_ridge,
    verify_sealed,
    write_sealed,
)
from .metrics import (
    KNOWNO_ALPHA,
    TARG_MARGIN_BETA,
    TARG_PREFIX_TOKENS,
    action_space_metrics,
    conformal_quantile,
    flare_min_token_probability_uncertainty,
    know_no_prediction_set,
    roc_auc,
    spearman_correlation,
    targ_prefix_metrics,
    uala_single_inference_metrics,
)


SCHEMA = "lcpl-literature-controller-amendment-v1"
FIT_BUDGET_QUANTILE = 0.75
UALA_CORRECT_QUANTILE = 0.90
RIDGE_FEATURES = (
    "ces_unsup",
    "targ_margin_beta3_k20",
    "egb_action_entropy",
    "uala_entropy",
)

METHOD_LABELS = {
    "entropy_mean": "Mean token entropy",
    "entropy_max": "Maximum token entropy",
    "selected_nll_mean": "Mean selected-token NLL",
    "choice_h": "Five-way action entropy",
    "choice_h_no_note": "Action entropy without the decision note",
    "choice_one_minus_margin": "One minus the top-two action margin",
    "rotation_js": "Label-rotation instability",
    "note_influence_js": "Decision-note influence",
    "note_length_control": "Non-logit note-length control",
    "ces_unsup": "CES (all scoreable FIT notes)",
    "ces_inverse": "Inverse CES sensitivity",
    "ces_action": "CES with correct-action FIT reference",
    "targ_entropy_k20": "TARG-style prefix entropy",
    "targ_margin_beta3_k20": "TARG-style prefix logit margin",
    "uala_minimum": "UALA single-inference minimum",
    "uala_average": "UALA single-inference average",
    "uala_entropy": "UALA single-inference entropy",
    "uala_logsum": "UALA single-inference log-sum",
    "uala_minimum_length_residual": "UALA minimum after FIT-only length adjustment",
    "uala_entropy_length_residual": "UALA entropy after FIT-only length adjustment",
    "uala_logsum_length_residual": "UALA log-sum after FIT-only length adjustment",
    "flare_min_token_probability": "FLARE-style least-token confidence",
    "egb_action_entropy": "EGB-style action entropy",
    "action_margin_beta3": "Action-space logit-margin uncertainty",
    "logit_value_primary_ridge": "Logit ridge: evidence over neutral",
    "logit_value_secondary_ridge": "Logit ridge: evidence over no guidance",
    "knowno_conformal_set": "KnowNo-style conformal action set",
}


def _mean(values: Sequence[float]) -> float:
    if not values:
        raise ValueError("cannot average an empty sequence")
    return math.fsum(values) / len(values)


def _note_mean_entropy(note: Mapping[str, Any]) -> float:
    trace = note.get("token_trace")
    if not isinstance(trace, list) or not trace:
        raise ValueError("note has no entropy trace")
    values = [float(token["full_vocab_entropy_nats"]) for token in trace]
    if any(not math.isfinite(value) or value < 0.0 for value in values):
        raise ValueError("note entropy trace is invalid")
    return _mean(values)


def _load_actor_map(
    actor_root: Path,
    *,
    split: str,
    model_key: str,
    expected_hashes: Mapping[str, str],
) -> tuple[dict[str, dict[str, Any]], list[dict[str, str]]]:
    actors: dict[str, dict[str, Any]] = {}
    receipts: list[dict[str, str]] = []
    for path in sorted(Path(actor_root).rglob("actor_pair.json")):
        raw = json.loads(path.read_text())
        if raw.get("split") != split or raw.get("model_key") != model_key:
            continue
        if raw.get("menu_construction_stratum") != RANK_MATCHED_MENU_CONSTRUCTION:
            continue
        actor = verify_sealed(raw, schema=PAIR_SCHEMA)
        task_id = str(actor.get("task_id", ""))
        if task_id not in expected_hashes:
            continue
        if task_id in actors:
            raise ValueError(f"duplicate actor for {task_id}")
        if actor["artifact_sha256"] != expected_hashes[task_id]:
            raise ValueError(f"actor receipt mismatch for {task_id}")
        actors[task_id] = actor
        receipts.append(
            {
                "task_id": task_id,
                "artifact_sha256": str(actor["artifact_sha256"]),
                "file_sha256": file_sha256(path),
            }
        )
    missing = sorted(set(expected_hashes) - set(actors))
    if missing:
        raise ValueError(f"missing actors for {split}: {missing}")
    return actors, receipts


def _ces_reference(rows: Sequence[Any], member_ids: set[str]) -> list[float]:
    return sorted(
        value
        for row in rows
        if row.task_id in member_ids and row.note_scoreable
        for value in row.entropy_trace
    )


def _ces_scores(
    rows: Sequence[Any], member_ids: set[str], *, leave_members_out: bool
) -> tuple[dict[str, float], dict[str, Any]]:
    full = _ces_reference(rows, member_ids)
    if not full:
        return {}, {
            "available": False,
            "reason": "empty_reference",
            "member_issue_count": 0,
            "token_count": 0,
        }
    scores: dict[str, float] = {}
    for row in rows:
        if not row.note_scoreable:
            continue
        reference = full
        if leave_members_out and row.task_id in member_ids:
            reference = sorted(
                value
                for other in rows
                if other.task_id in member_ids and other.task_id != row.task_id
                for value in other.entropy_trace
            )
        if reference:
            scores[row.task_id] = canonical_ces(row.entropy_trace, reference)["ces"]
    return scores, {
        "available": True,
        "member_issue_count": len(member_ids),
        "repository_count": len({row.repo for row in rows if row.task_id in member_ids}),
        "token_count": len(full),
        "unique_token_count": len(set(full)),
        "reference_sha256": object_sha256(full),
        "construction": (
            "whole-issue leave-one-out on FIT members"
            if leave_members_out
            else "frozen full-FIT reference"
        ),
    }


def _base_record(row: Any, actor: Mapping[str, Any]) -> dict[str, Any]:
    targ = targ_prefix_metrics(actor["initial_note"])
    uala = uala_single_inference_metrics(actor["initial_note"])
    action = action_space_metrics(actor["initial_decision"])
    initial_h = _note_mean_entropy(actor["initial_note"])
    evidence_h = _note_mean_entropy(actor["evidence_note"])
    placebo_h = _note_mean_entropy(actor["placebo_note"])
    return {
        "task_id": row.task_id,
        "repo": row.repo,
        "initial_correct": row.initial_correct,
        "placebo_correct": row.placebo_correct,
        "evidence_correct": row.evidence_correct,
        "initial_gold_mass": row.initial_gold_mass,
        "placebo_gold_mass": row.placebo_gold_mass,
        "evidence_gold_mass": row.evidence_gold_mass,
        "primary_effect": row.primary_effect,
        "secondary_effect": row.secondary_effect,
        "primary_mass_effect": row.primary_mass_effect,
        "secondary_mass_effect": row.secondary_mass_effect,
        "path_probabilities": {
            str(key): float(value)
            for key, value in actor["initial_decision"]["path_probabilities"].items()
        },
        "targ_entropy_k20": float(targ["entropy"]),
        "targ_margin_beta3_k20": float(targ["margin_uncertainty"]),
        "targ_observed_prefix_tokens": int(targ["observed_prefix_tokens"]),
        "targ_fixed_prefix_complete": bool(targ["fixed_prefix_complete"]),
        "uala_entropy": float(uala["entropy"]),
        "uala_logsum": float(uala["log_sum"]),
        "uala_minimum": float(uala["minimum"]),
        "uala_average": float(uala["average"]),
        "flare_min_token_probability": flare_min_token_probability_uncertainty(
            actor["initial_note"]
        ),
        "egb_action_entropy": float(action["entropy_nats"]),
        "action_margin_beta3": float(action["margin_uncertainty_beta3"]),
        "action_max_probability": float(action["max_probability"]),
        "tepo_delta_entropy": evidence_h - initial_h,
        "tepo_delta_entropy_ratio": (evidence_h - initial_h) / (initial_h + 1e-8),
        "information_specific_delta_entropy": evidence_h - placebo_h,
        "initial_note_mean_entropy": initial_h,
        "evidence_note_mean_entropy": evidence_h,
        "placebo_note_mean_entropy": placebo_h,
    }


def _assemble_records(
    rows: Sequence[Any],
    actors: Mapping[str, Mapping[str, Any]],
    *,
    ces_unsup: Mapping[str, float],
    ces_action: Mapping[str, float],
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for row in rows:
        record = _base_record(row, actors[row.task_id])
        if row.task_id in ces_unsup:
            record["ces_unsup"] = float(ces_unsup[row.task_id])
            record["ces_inverse"] = 1.0 - float(ces_unsup[row.task_id])
        if row.task_id in ces_action:
            record["ces_action"] = float(ces_action[row.task_id])
        records.append(record)
    return records


def _ridge_scores(
    fit_records: Sequence[Mapping[str, Any]],
    dev_records: Sequence[Mapping[str, Any]],
    *,
    target: str,
) -> tuple[dict[str, float], dict[str, float], dict[str, Any]]:
    eligible_fit = [
        dict(record)
        for record in fit_records
        if all(name in record for name in RIDGE_FEATURES)
    ]
    eligible_dev = [
        record for record in dev_records if all(name in record for name in RIDGE_FEATURES)
    ]
    oof, folds = grouped_oof_predictions(
        eligible_fit, RIDGE_FEATURES, target, alpha=1.0
    )
    model = fit_ridge(eligible_fit, RIDGE_FEATURES, target, alpha=1.0)
    dev = {
        str(record["task_id"]): predict_ridge(model, record)
        for record in eligible_dev
    }
    return oof, dev, {
        "target": target,
        "feature_names": list(RIDGE_FEATURES),
        "alpha": 1.0,
        "fit_issue_count": len(eligible_fit),
        "dev_issue_count": len(eligible_dev),
        "grouped_oof_folds": folds,
        "full_fit_model": model,
        "post_hoc_feature_set": True,
    }


def _policy_summary(
    records: Sequence[Mapping[str, Any]], triggered_ids: set[str]
) -> dict[str, Any]:
    n = len(records)
    if not n:
        raise ValueError("cannot evaluate an empty policy")
    baseline_correct = sum(int(record["initial_correct"]) for record in records)
    always_correct = sum(int(record["evidence_correct"]) for record in records)
    policy_correct = sum(
        int(record["evidence_correct"])
        if str(record["task_id"]) in triggered_ids
        else int(record["initial_correct"])
        for record in records
    )
    placebo_policy_correct = sum(
        int(record["placebo_correct"])
        if str(record["task_id"]) in triggered_ids
        else int(record["initial_correct"])
        for record in records
    )
    triggered = [record for record in records if str(record["task_id"]) in triggered_ids]
    recoveries = sum(
        int(record["initial_correct"]) == 0 and int(record["evidence_correct"]) == 1
        for record in triggered
    )
    harms = sum(
        int(record["initial_correct"]) == 1 and int(record["evidence_correct"]) == 0
        for record in triggered
    )
    trigger_fraction = len(triggered) / n
    always_delta = always_correct - baseline_correct
    return {
        "issue_count": n,
        "trigger_count": len(triggered),
        "trigger_fraction": trigger_fraction,
        "baseline_correct_count": baseline_correct,
        "baseline_accuracy": baseline_correct / n,
        "always_evidence_correct_count": always_correct,
        "always_evidence_accuracy": always_correct / n,
        "policy_correct_count": policy_correct,
        "policy_accuracy": policy_correct / n,
        "uplift_correct_count": policy_correct - baseline_correct,
        "uplift_percentage_points": 100.0 * (policy_correct - baseline_correct) / n,
        "information_specific_correct_count": policy_correct - placebo_policy_correct,
        "recovery_count": recoveries,
        "harm_count": harms,
        "secondary_gold_mass_increment": math.fsum(
            float(record["secondary_mass_effect"]) for record in triggered
        ),
        "primary_gold_mass_increment": math.fsum(
            float(record["primary_mass_effect"]) for record in triggered
        ),
        "budget_matched_random_expected_correct_count": (
            baseline_correct + trigger_fraction * always_delta
        ),
        "budget_matched_random_expected_accuracy": (
            baseline_correct + trigger_fraction * always_delta
        ) / n,
        "triggered_task_ids_sha256": object_sha256(sorted(triggered_ids)),
    }


def _diagnostics(
    records: Sequence[Mapping[str, Any]], scores: Mapping[str, float]
) -> dict[str, Any]:
    aligned = [record for record in records if str(record["task_id"]) in scores]
    values = [scores[str(record["task_id"])] for record in aligned]
    return {
        "scoreable_issue_count": len(aligned),
        "initial_error_count": sum(not bool(record["initial_correct"]) for record in aligned),
        "evidence_benefit_count": sum(float(record["secondary_effect"]) > 0 for record in aligned),
        "information_specific_benefit_count": sum(float(record["primary_effect"]) > 0 for record in aligned),
        "initial_error_roc_auc": roc_auc(
            [not bool(record["initial_correct"]) for record in aligned], values
        ),
        "evidence_benefit_roc_auc": roc_auc(
            [float(record["secondary_effect"]) > 0 for record in aligned], values
        ),
        "information_specific_benefit_roc_auc": roc_auc(
            [float(record["primary_effect"]) > 0 for record in aligned], values
        ),
        "secondary_gold_mass_spearman": spearman_correlation(
            values, [float(record["secondary_mass_effect"]) for record in aligned]
        ),
        "primary_gold_mass_spearman": spearman_correlation(
            values, [float(record["primary_mass_effect"]) for record in aligned]
        ),
        "score_min": min(values),
        "score_max": max(values),
        "score_unique_count": len(set(values)),
    }


def _scalar_method_result(
    method_id: str,
    fit_records: Sequence[Mapping[str, Any]],
    dev_records: Sequence[Mapping[str, Any]],
    fit_scores: Mapping[str, float],
    dev_scores: Mapping[str, float],
    *,
    quantile: float,
    calibration_subset: str,
) -> dict[str, Any]:
    if calibration_subset == "correct_fit_only":
        threshold_values = [
            fit_scores[str(record["task_id"])]
            for record in fit_records
            if bool(record["initial_correct"])
            and str(record["task_id"]) in fit_scores
        ]
    elif calibration_subset == "all_scoreable_fit":
        threshold_values = list(fit_scores.values())
    else:
        raise ValueError(f"unknown calibration subset {calibration_subset}")
    threshold = empirical_quantile(threshold_values, quantile)
    triggered = {
        task_id for task_id, score in dev_scores.items() if score > threshold
    }
    return {
        "method_id": method_id,
        "label": METHOD_LABELS[method_id],
        "score_direction": "larger means more likely to request evidence",
        "fit_threshold": threshold,
        "fit_quantile": quantile,
        "calibration_subset": calibration_subset,
        "fit_threshold_issue_count": len(threshold_values),
        "policy": _policy_summary(dev_records, triggered),
        "dev_diagnostics": _diagnostics(dev_records, dev_scores),
    }


def _tepo_summary(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    deltas = [float(record["tepo_delta_entropy"]) for record in records]
    information = [
        float(record["information_specific_delta_entropy"]) for record in records
    ]
    groups: dict[str, list[float]] = defaultdict(list)
    for record in records:
        effect = int(record["primary_effect"])
        label = "beneficial" if effect > 0 else "harmful" if effect < 0 else "neutral"
        groups[label].append(float(record["information_specific_delta_entropy"]))
    return {
        "role": "post-intervention mechanism diagnostic; not a deployable pre-tool gate",
        "definition": "post-evidence note mean entropy minus pre-evidence note mean entropy",
        "information_specific_definition": (
            "post-evidence note mean entropy minus token-matched placebo-note mean entropy"
        ),
        "issue_count": len(records),
        "entropy_reduction_count": sum(value < 0.0 for value in deltas),
        "entropy_reduction_fraction": sum(value < 0.0 for value in deltas) / len(deltas),
        "mean_delta_entropy": _mean(deltas),
        "information_specific_entropy_reduction_count": sum(
            value < 0.0 for value in information
        ),
        "mean_information_specific_delta_entropy": _mean(information),
        "mean_information_specific_delta_by_outcome": {
            key: {"count": len(values), "mean": _mean(values)}
            for key, values in sorted(groups.items())
            if values
        },
        "negative_delta_predicts_evidence_benefit_roc_auc": roc_auc(
            [float(record["secondary_effect"]) > 0 for record in records],
            [-value for value in deltas],
        ),
        "negative_information_delta_predicts_information_benefit_roc_auc": roc_auc(
            [float(record["primary_effect"]) > 0 for record in records],
            [-value for value in information],
        ),
        "negative_information_delta_primary_mass_spearman": spearman_correlation(
            [-value for value in information],
            [float(record["primary_mass_effect"]) for record in records],
        ),
    }


def run_study(
    *,
    catalog_path: Path,
    actor_root: Path,
    evaluation_root: Path,
    diagnostics_root: Path,
    model_key: str,
) -> dict[str, Any]:
    fit_rows, fit_receipt = load_issue_rows(
        catalog_path=catalog_path,
        actor_root=actor_root,
        evaluation_root=evaluation_root,
        diagnostics_root=diagnostics_root,
        split="fit",
        model_key=model_key,
        stratum=RANK_MATCHED_MENU_CONSTRUCTION,
    )
    dev_rows, dev_receipt = load_issue_rows(
        catalog_path=catalog_path,
        actor_root=actor_root,
        evaluation_root=evaluation_root,
        diagnostics_root=diagnostics_root,
        split="dev",
        model_key=model_key,
        stratum=RANK_MATCHED_MENU_CONSTRUCTION,
    )
    fit_actors, fit_actor_receipts = _load_actor_map(
        actor_root,
        split="fit",
        model_key=model_key,
        expected_hashes={row.task_id: row.actor_artifact_sha256 for row in fit_rows},
    )
    dev_actors, dev_actor_receipts = _load_actor_map(
        actor_root,
        split="dev",
        model_key=model_key,
        expected_hashes={row.task_id: row.actor_artifact_sha256 for row in dev_rows},
    )

    fit_unsup_members = {row.task_id for row in fit_rows if row.note_scoreable}
    fit_action_members = {
        row.task_id for row in fit_rows if row.note_scoreable and row.initial_correct
    }
    fit_ces_unsup, fit_unsup_receipt = _ces_scores(
        fit_rows, fit_unsup_members, leave_members_out=True
    )
    fit_ces_action, fit_action_receipt = _ces_scores(
        fit_rows, fit_action_members, leave_members_out=True
    )
    # DEV rows do not carry FIT IDs, so score them explicitly against FIT pools.
    unsup_reference = _ces_reference(fit_rows, fit_unsup_members)
    action_reference = _ces_reference(fit_rows, fit_action_members)
    dev_ces_unsup = {
        row.task_id: canonical_ces(row.entropy_trace, unsup_reference)["ces"]
        for row in dev_rows
        if row.note_scoreable
    }
    dev_ces_action = {
        row.task_id: canonical_ces(row.entropy_trace, action_reference)["ces"]
        for row in dev_rows
        if row.note_scoreable and action_reference
    }
    dev_unsup_receipt = {
        "available": bool(unsup_reference),
        "construction": "DEV scored against frozen full-FIT reference",
        "member_issue_count": len(fit_unsup_members),
        "repository_count": len({row.repo for row in fit_rows if row.task_id in fit_unsup_members}),
        "token_count": len(unsup_reference),
        "unique_token_count": len(set(unsup_reference)),
        "reference_sha256": object_sha256(unsup_reference),
    }

    fit_records = _assemble_records(
        fit_rows,
        fit_actors,
        ces_unsup=fit_ces_unsup,
        ces_action=fit_ces_action,
    )
    dev_records = _assemble_records(
        dev_rows,
        dev_actors,
        ces_unsup=dev_ces_unsup,
        ces_action=dev_ces_action,
    )

    scalar_ids = (
        "ces_unsup",
        "ces_inverse",
        "ces_action",
        "targ_entropy_k20",
        "targ_margin_beta3_k20",
        "uala_entropy",
        "uala_logsum",
        "flare_min_token_probability",
        "egb_action_entropy",
        "action_margin_beta3",
    )
    fit_score_maps = {
        method_id: {
            str(record["task_id"]): float(record[method_id])
            for record in fit_records
            if method_id in record
        }
        for method_id in scalar_ids
    }
    dev_score_maps = {
        method_id: {
            str(record["task_id"]): float(record[method_id])
            for record in dev_records
            if method_id in record
        }
        for method_id in scalar_ids
    }

    ridge_receipts: dict[str, Any] = {}
    for method_id, target in (
        ("logit_value_primary_ridge", "primary_effect"),
        ("logit_value_secondary_ridge", "secondary_effect"),
    ):
        fit_scores, dev_scores, receipt = _ridge_scores(
            fit_records, dev_records, target=target
        )
        fit_score_maps[method_id] = fit_scores
        dev_score_maps[method_id] = dev_scores
        ridge_receipts[method_id] = receipt

    methods: dict[str, Any] = {}
    for method_id in scalar_ids + tuple(ridge_receipts):
        is_uala = method_id in {"uala_entropy", "uala_logsum"}
        methods[method_id] = _scalar_method_result(
            method_id,
            fit_records,
            dev_records,
            fit_score_maps[method_id],
            dev_score_maps[method_id],
            quantile=UALA_CORRECT_QUANTILE if is_uala else FIT_BUDGET_QUANTILE,
            calibration_subset=(
                "correct_fit_only" if is_uala else "all_scoreable_fit"
            ),
        )

    know_no_fit = conformal_quantile(
        [1.0 - float(record["initial_gold_mass"]) for record in fit_records],
        alpha=KNOWNO_ALPHA,
    )
    know_no_sets = {
        str(record["task_id"]): know_no_prediction_set(
            record["path_probabilities"], qhat=float(know_no_fit["qhat"])
        )
        for record in dev_records
    }
    know_no_triggers = {
        task_id for task_id, prediction_set in know_no_sets.items() if len(prediction_set) != 1
    }
    know_no_scores = {
        task_id: float(len(prediction_set)) for task_id, prediction_set in know_no_sets.items()
    }
    methods["knowno_conformal_set"] = {
        "method_id": "knowno_conformal_set",
        "label": METHOD_LABELS["knowno_conformal_set"],
        "fit_calibration": know_no_fit,
        "help_rule": "request evidence when the conformal action set is not a singleton",
        "policy": _policy_summary(dev_records, know_no_triggers),
        "dev_diagnostics": _diagnostics(dev_records, know_no_scores)
        | {
            "empirical_gold_action_coverage": _mean(
                [
                    float(record["initial_gold_mass"])
                    >= float(know_no_fit["threshold_probability"])
                    for record in dev_records
                ]
            ),
            "mean_prediction_set_size": _mean(
                [float(len(value)) for value in know_no_sets.values()]
            ),
            "empty_prediction_set_count": sum(not value for value in know_no_sets.values()),
            "singleton_prediction_set_count": sum(len(value) == 1 for value in know_no_sets.values()),
        },
        "guarantee_scope": (
            "the conformal set has a marginal action-coverage interpretation; the "
            "original KnowNo completion guarantee assumes accurate help, whereas "
            "our evidence branch is not an oracle"
        ),
    }

    baselines = _policy_summary(dev_records, set()) | {
        "always_evidence": _policy_summary(
            dev_records, {str(record["task_id"]) for record in dev_records}
        )
    }
    complete_prefix_count = sum(
        bool(record["targ_fixed_prefix_complete"]) for record in dev_records
    )
    unavailable = {
        "ces_faithful": "independent blinded factual-faithfulness judgments are not yet complete",
        "targ_small_n_variance": "the existing runs contain one greedy note, not five stochastic prefixes",
        "uala_multi_inference": "the existing runs contain one greedy note, not nine temperature-0.7 samples",
        "dragin": "token influence, self-attention, and semantic-importance traces were not persisted",
        "probecal": "hidden-state embeddings were not persisted; a new inference pass is required",
        "saup": "the LCPL artifact is a single decision point rather than a multi-turn trajectory",
        "self_rag": "requires a separately trained reflection-token controller",
        "tepo_policy_optimization": "requires training; only its post-tool entropy diagnostic is recoverable",
        "flare_targeted_query": "the branch used a frozen selected-file evidence check, so FLARE's uncertain-span query cannot be reconstructed",
    }
    body = {
        "schema_version": SCHEMA,
        "artifact_type": "post_hoc_fit_to_dev_published_uncertainty_controller_comparison",
        "status": "complete_dev_amendment_test_untouched",
        "model_key": model_key,
        "menu_construction_stratum": RANK_MATCHED_MENU_CONSTRUCTION,
        "scientific_status": (
            "post-hoc hypothesis-generating amendment: methods were chosen after "
            "earlier DEV inspection; every threshold is nevertheless fitted from FIT only"
        ),
        "test_accessed": False,
        "test_claim_authorized": False,
        "primary_question": (
            "do decision-time logit signals identify initial errors or cases where "
            "the frozen evidence check causally improves the decision?"
        ),
        "fit_issue_count": len(fit_records),
        "dev_issue_count": len(dev_records),
        "fit_input_receipt": fit_receipt,
        "dev_input_receipt": dev_receipt,
        "actor_input_receipts": {
            "fit_sha256": object_sha256(fit_actor_receipts),
            "dev_sha256": object_sha256(dev_actor_receipts),
            "fit_count": len(fit_actor_receipts),
            "dev_count": len(dev_actor_receipts),
        },
        "method_parameters": {
            "targ_requested_prefix_tokens": TARG_PREFIX_TOKENS,
            "targ_margin_beta": TARG_MARGIN_BETA,
            "targ_complete_prefix_dev_count": complete_prefix_count,
            "targ_short_prefix_dev_count": len(dev_records) - complete_prefix_count,
            "generic_fit_budget_quantile": FIT_BUDGET_QUANTILE,
            "uala_correct_fit_quantile": UALA_CORRECT_QUANTILE,
            "knowno_alpha": KNOWNO_ALPHA,
        },
        "ces_references": {
            "unsupervised_fit": fit_unsup_receipt,
            "correct_action_fit": fit_action_receipt,
            "dev_scoring": dev_unsup_receipt,
            "ces_faithful_available": False,
        },
        "ridge_models": ridge_receipts,
        "baselines": baselines,
        "methods": methods,
        "tepo_post_intervention_diagnostic": _tepo_summary(dev_records),
        "unavailable_published_methods": unavailable,
        "interpretation_contract": {
            "controller_scores_use_only_pre_intervention_information": True,
            "tepo_metrics_are_post_intervention_and_never_used_to_trigger": True,
            "policy_branch_when_triggered": "frozen real evidence branch",
            "policy_branch_when_not_triggered": "initial structured-note decision",
            "no_guidance_baseline": "initial structured-note decision without evidence",
            "always_evidence_is_mechanism_ceiling_not_a_selective_policy": True,
            "knowno_help_is_not_an_oracle": True,
            "published_names_with_nonidentical_harness_are_marked_style_or_adapted": True,
        },
    }
    return body


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--actor-root", type=Path, required=True)
    parser.add_argument("--evaluation-root", type=Path, required=True)
    parser.add_argument("--diagnostics-root", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    body = run_study(
        catalog_path=args.catalog,
        actor_root=args.actor_root,
        evaluation_root=args.evaluation_root,
        diagnostics_root=args.diagnostics_root,
        model_key=args.model,
    )
    if args.output.exists():
        existing = verify_sealed(json.loads(args.output.read_text()), schema=SCHEMA)
        existing_body = dict(existing)
        existing_body.pop("artifact_sha256")
        if existing_body != body:
            raise FileExistsError(
                f"amended analysis already exists with different contents: {args.output}"
            )
        print(json.dumps(existing, sort_keys=True))
        return
    result = write_sealed(args.output, body)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
