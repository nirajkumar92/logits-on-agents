"""FIT-only calibration and reliability analysis for pre-inspection logits."""

from __future__ import annotations

from collections import defaultdict
import hashlib
import math
import random
from typing import Any, Mapping, Sequence

from ...calibration.pipeline import (
    LOGIT_MODEL_FEATURES,
    VALUE_LOGIT_FEATURES,
    canonical_ces,
    empirical_quantile,
    fit_ridge,
    grouped_oof_predictions,
)
from ..literature_controllers.metrics import spearman_correlation
from .datasets import INITIAL_CONTEXT_FEATURES


RIDGE_ALPHA = 1.0
THRESHOLD_QUANTILES = (0.70, 0.75, 0.80, 0.85, 0.90, 0.95)
BOOTSTRAP_REPLICATES = 1000
CES_UNSUP_GATE = {"issues": 90, "repositories": 8, "tokens": 3000}
CES_ACTION_GATE = {"issues": 60, "repositories": 8, "tokens": 2000}

DIRECT_METHODS: dict[str, tuple[str, str]] = {
    "entropy_mean": ("entropy_mean_nats", "Mean token entropy"),
    "entropy_max": ("entropy_max_nats", "Maximum token entropy"),
    "selected_nll_mean": ("selected_nll_mean", "Mean selected-token NLL"),
    "choice_h": ("choice_h_normalized", "Five-way action entropy"),
    "choice_h_no_note": (
        "choice_no_note_h_normalized",
        "Action entropy without the decision note",
    ),
    "choice_one_minus_margin": (
        "choice_one_minus_margin",
        "One minus the action margin",
    ),
    "rotation_js": ("rotation_js_divergence", "Label-rotation instability"),
    "note_influence_js": (
        "note_influence_js_divergence",
        "Decision-note influence",
    ),
    "targ_entropy_k20": ("targ_entropy_k20", "TARG-style prefix entropy"),
    "targ_margin_beta3_k20": (
        "targ_margin_beta3_k20",
        "TARG-style prefix margin uncertainty",
    ),
    "uala_minimum": ("uala_minimum", "UALA single-pass minimum"),
    "uala_entropy": ("uala_entropy", "UALA positional entropy"),
    "uala_logsum": ("uala_logsum", "UALA positional log-sum"),
    "flare_min_token_probability": (
        "flare_min_token_probability",
        "FLARE-style least-token confidence",
    ),
    "egb_action_entropy": ("egb_action_entropy", "EGB-style action entropy"),
    "action_margin_beta3": (
        "action_margin_beta3",
        "Action-space margin uncertainty",
    ),
    "note_length_control": ("note_length_control", "Decision-note length control"),
}

LEARNED_FEATURE_SETS = {
    "logit_ridge": tuple(LOGIT_MODEL_FEATURES),
    "logit_ridge_without_ces": tuple(VALUE_LOGIT_FEATURES),
    "context_ridge": tuple(INITIAL_CONTEXT_FEATURES),
    "context_plus_logit_ridge": tuple(INITIAL_CONTEXT_FEATURES)
    + tuple(LOGIT_MODEL_FEATURES),
}


def _auc(labels: Sequence[int], scores: Sequence[float]) -> float | None:
    if len(labels) != len(scores) or not labels:
        raise ValueError("AUC inputs must be nonempty and aligned")
    positives = sum(bool(value) for value in labels)
    negatives = len(labels) - positives
    if positives == 0 or negatives == 0:
        return None
    ordered = sorted(enumerate(scores), key=lambda item: float(item[1]))
    ranks = [0.0] * len(ordered)
    start = 0
    while start < len(ordered):
        end = start + 1
        while end < len(ordered) and float(ordered[end][1]) == float(ordered[start][1]):
            end += 1
        average_rank = 0.5 * ((start + 1) + end)
        for offset in range(start, end):
            ranks[ordered[offset][0]] = average_rank
        start = end
    positive_rank_sum = math.fsum(
        rank for rank, label in zip(ranks, labels) if bool(label)
    )
    return (
        positive_rank_sum - positives * (positives + 1) / 2.0
    ) / (positives * negatives)


def _percentile(values: Sequence[float], probability: float) -> float:
    return empirical_quantile(list(values), probability)


def _cluster_auc_ci(
    records: Sequence[Mapping[str, Any]],
    scores: Mapping[str, float],
    *,
    namespace: str,
) -> dict[str, Any]:
    by_repo: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for record in records:
        by_repo[str(record["repo"])].append(record)
    repos = sorted(by_repo)
    seed = int.from_bytes(hashlib.sha256(namespace.encode()).digest()[:8], "big")
    rng = random.Random(seed)
    values: list[float] = []
    for _ in range(BOOTSTRAP_REPLICATES):
        sample = [row for _repo in repos for row in by_repo[rng.choice(repos)]]
        auc = _auc(
            [int(row["initial_error"]) for row in sample],
            [float(scores[str(row["task_id"])]) for row in sample],
        )
        if auc is not None:
            values.append(auc)
    return {
        "cluster": "repository",
        "replicates_requested": BOOTSTRAP_REPLICATES,
        "replicates_available": len(values),
        "seed": seed,
        "ci95": [
            _percentile(values, 0.025),
            _percentile(values, 0.975),
        ]
        if values
        else None,
    }


def _reference(
    records: Sequence[Mapping[str, Any]],
    member_ids: set[str],
    *,
    minimums: Mapping[str, int],
    name: str,
) -> tuple[dict[str, float], dict[str, Any]]:
    members = [record for record in records if str(record["task_id"]) in member_ids]
    full = sorted(
        float(value)
        for record in members
        for value in record["entropy_trace"]
    )
    observed = {
        "issues": len(members),
        "repositories": len({str(record["repo"]) for record in members}),
        "tokens": len(full),
    }
    failures = [
        f"{key}:{observed[key]}<{minimum}"
        for key, minimum in minimums.items()
        if observed[key] < minimum
    ]
    scores: dict[str, float] = {}
    details: dict[str, dict[str, float]] = {}
    for record in records:
        task_id = str(record["task_id"])
        reference = full
        mode = "full_fit_nonmember"
        if task_id in member_ids:
            reference = sorted(
                float(value)
                for other in members
                if str(other["task_id"]) != task_id
                for value in other["entropy_trace"]
            )
            mode = "leave_one_issue_out"
        if not reference:
            raise ValueError(f"{name} produced an empty leave-one-issue-out reference")
        detail = canonical_ces(record["entropy_trace"], reference)
        scores[task_id] = float(detail["ces"])
        details[task_id] = {
            "ces": float(detail["ces"]),
            "mean_ecdf": float(detail["mean_ecdf"]),
            "max_ecdf": float(detail["max_ecdf"]),
            "reference_token_count": float(len(reference)),
            "fit_transform_mode": mode,
        }
    return scores, {
        "name": name,
        "available_for_dev": not failures,
        "minimums": dict(minimums),
        "observed": observed,
        "failure_reasons": failures,
        "length_weighted_token_pool": True,
        "whole_issue_leave_one_out_fit_scores": details,
        "sorted_full_fit_reference_token_entropies_nats": full,
        "full_reference_token_count": len(full),
    }


def _diagnostics(
    records: Sequence[Mapping[str, Any]],
    scores: Mapping[str, float],
    *,
    namespace: str,
) -> dict[str, Any]:
    aligned = [record for record in records if str(record["task_id"]) in scores]
    values = [float(scores[str(record["task_id"])]) for record in aligned]
    labels = [int(record["initial_error"]) for record in aligned]
    auc = _auc(labels, values)
    return {
        "issue_count": len(aligned),
        "initial_error_count": sum(labels),
        "initial_error_roc_auc": auc,
        "repository_cluster_bootstrap_auc": _cluster_auc_ci(
            aligned, scores, namespace=namespace
        )
        if auc is not None
        else None,
        "initial_gold_mass_spearman": spearman_correlation(
            values,
            [-float(record["initial_gold_mass"]) for record in aligned],
        ),
        "score_min": min(values),
        "score_max": max(values),
        "score_mean": math.fsum(values) / len(values),
        "score_unique_count": len(set(values)),
    }


def _threshold_grid(scores: Mapping[str, float]) -> list[dict[str, float]]:
    values = list(float(value) for value in scores.values())
    return [
        {
            "fit_quantile": quantile,
            "threshold": empirical_quantile(values, quantile),
        }
        for quantile in THRESHOLD_QUANTILES
    ]


def run_initial_state_analysis(
    records: Sequence[Mapping[str, Any]], *, model_key: str
) -> dict[str, Any]:
    """Calibrate all pre-inspection scores and freeze full-FIT models."""

    if len(records) != 90 or len({str(row["task_id"]) for row in records}) != 90:
        raise ValueError("initial-state FIT analysis requires 90 unique issues")
    unsup_ids = {str(record["task_id"]) for record in records}
    correct_ids = {
        str(record["task_id"])
        for record in records
        if int(record["initial_correct"]) == 1
    }
    ces_unsup, unsup_receipt = _reference(
        records,
        unsup_ids,
        minimums=CES_UNSUP_GATE,
        name="CES-UNSUP",
    )
    ces_action, action_receipt = _reference(
        records,
        correct_ids,
        minimums=CES_ACTION_GATE,
        name="CES-ACTION",
    )
    enriched = [dict(record) for record in records]
    for record in enriched:
        task_id = str(record["task_id"])
        record["ces_unsup"] = ces_unsup[task_id]
        record["ces_action"] = ces_action[task_id]

    methods: dict[str, Any] = {}
    score_maps: dict[str, dict[str, float]] = {
        "ces_unsup": ces_unsup,
        "ces_inverse": {key: 1.0 - value for key, value in ces_unsup.items()},
        "ces_action": ces_action,
    }
    labels = {
        "ces_unsup": "CES with all valid FIT traces",
        "ces_inverse": "Inverse-CES sensitivity analysis",
        "ces_action": "CES with correct-decision FIT reference",
    }
    for method_id, (feature, label) in DIRECT_METHODS.items():
        labels[method_id] = label
        score_maps[method_id] = {
            str(record["task_id"]): float(record[feature]) for record in enriched
        }

    for method_id, scores in score_maps.items():
        deployment_eligible = True
        role = "standalone_zero_extra_pass_comparator"
        if method_id == "ces_unsup":
            deployment_eligible = bool(unsup_receipt["available_for_dev"])
        elif method_id == "ces_action":
            deployment_eligible = bool(action_receipt["available_for_dev"])
            role = "outcome_conditioned_fit_ablation"
        elif method_id == "ces_inverse":
            deployment_eligible = False
            role = "directional_sensitivity_analysis"
        elif method_id == "note_length_control":
            deployment_eligible = False
            role = "non_logit_negative_control"
        methods[method_id] = {
            "label": labels[method_id],
            "role": role,
            "deployment_eligible_before_dev": deployment_eligible,
            "fit_score_construction": (
                "whole-issue leave-one-out reference"
                if method_id.startswith("ces_")
                else "fixed scalar from the saved initial state"
            ),
            "fit_diagnostics": _diagnostics(
                enriched,
                scores,
                namespace=f"initial-fit:{model_key}:{method_id}",
            ),
            "frozen_fit_threshold_grid": _threshold_grid(scores),
            "fit_scores": scores,
        }

    learned: dict[str, Any] = {}
    for method_id, features in LEARNED_FEATURE_SETS.items():
        missing = [
            str(record["task_id"])
            for record in enriched
            if any(name not in record for name in features)
        ]
        if missing:
            raise ValueError(f"{method_id} missing features for {missing[:3]}")
        oof, folds = grouped_oof_predictions(
            enriched,
            features,
            "initial_error",
            group_name="repo",
            id_name="task_id",
            alpha=RIDGE_ALPHA,
        )
        full_model = fit_ridge(
            enriched, features, "initial_error", alpha=RIDGE_ALPHA
        )
        learned[method_id] = {
            "label": {
                "logit_ridge": "Learned logit-only reliability model",
                "logit_ridge_without_ces": "Learned logit-only model without CES",
                "context_ridge": "Context-only reliability model",
                "context_plus_logit_ridge": "Context-plus-logit reliability model",
            }[method_id],
            "role": (
                "required_context_comparator"
                if method_id == "context_ridge"
                else "required_incremental_value_comparator"
                if method_id == "context_plus_logit_ridge"
                else "learned_logit_controller"
            ),
            "feature_names": list(features),
            "target": "initial_error",
            "ridge_alpha": RIDGE_ALPHA,
            "grouping": "leave_one_repository_out",
            "grouped_oof_folds": folds,
            "grouped_oof_predictions": oof,
            "fit_diagnostics": _diagnostics(
                enriched,
                oof,
                namespace=f"initial-fit:{model_key}:{method_id}",
            ),
            "frozen_fit_threshold_grid": _threshold_grid(oof),
            "full_fit_model": full_model,
            "deployment_eligible_before_dev": not (
                method_id in {"logit_ridge", "context_plus_logit_ridge"}
                and not unsup_receipt["available_for_dev"]
            ),
        }

    typed: dict[str, Any]
    if all("typed_probability_need_evidence" in record for record in enriched):
        typed_scores = {
            str(record["task_id"]): float(record["typed_probability_need_evidence"])
            for record in enriched
        }
        typed = {
            "available": True,
            "scope": "Mistral-only diagnostic; excluded from five-model core comparisons",
            "method": "typed_probability_need_evidence",
            "fit_diagnostics": _diagnostics(
                enriched,
                typed_scores,
                namespace=f"initial-fit:{model_key}:typed-need",
            ),
            "fit_scores": typed_scores,
        }
    else:
        typed = {
            "available": False,
            "reason": "typed stop/read logits were not collected for this model",
            "scope": "not imputed and not included in five-model core comparisons",
        }

    return {
        "question": (
            "Before any repository file is opened, do saved logits identify decisions "
            "that are likely to be wrong?"
        ),
        "scientific_status": "FIT-only grouped out-of-repository diagnostic",
        "outcome_used_for_model_fitting": True,
        "dev_accessed": False,
        "test_accessed": False,
        "task_count": len(enriched),
        "initial_correct_count": sum(int(row["initial_correct"]) for row in enriched),
        "initial_accuracy": sum(int(row["initial_correct"]) for row in enriched)
        / len(enriched),
        "references": {
            "ces_unsup": unsup_receipt,
            "ces_faithful": {
                "name": "CES-FAITHFUL",
                "available_for_dev": False,
                "reason": "no independently adjudicated FIT faithfulness labels",
            },
            "ces_action": action_receipt,
        },
        "standalone_methods": methods,
        "learned_methods": learned,
        "typed_need_diagnostic": typed,
    }
