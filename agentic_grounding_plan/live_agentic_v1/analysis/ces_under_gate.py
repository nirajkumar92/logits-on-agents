#!/usr/bin/env python3
"""Exploratory CES sensitivity analysis for references below formal FIT gates.

This module never changes the formal calibration bundle or authorizes TEST.
It exists so a numerically computable CES reference is not silently discarded
when a conservative adequacy gate fails.  Thresholds are still constructed
from FIT only with whole-issue leave-one-out scores; completed DEV outcomes are
used only for a prominently labelled, post-DEV diagnostic.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

try:
    from ..calibration.pipeline import (
        DEV_SELECTION_SCHEMA,
        FIT_REFERENCE_SCHEMA,
        CalibrationError,
        IssueRow,
        _candidate_order_key,
        _fit_reference_scores,
        _policy_candidate,
        _threshold_grid,
        canonical_ces,
        empirical_quantile,
        load_fit_calibration,
        load_issue_rows,
    )
    from ..calibration.stability import SCHEMA_VERSION as STABILITY_SCHEMA
    from ..core.artifacts import (
        file_sha256,
        object_sha256,
        verify_sealed,
        write_sealed,
    )
except ImportError:  # pragma: no cover
    from agentic_grounding_plan.live_agentic_v1.calibration.pipeline import (
        DEV_SELECTION_SCHEMA,
        FIT_REFERENCE_SCHEMA,
        CalibrationError,
        IssueRow,
        _candidate_order_key,
        _fit_reference_scores,
        _policy_candidate,
        _threshold_grid,
        canonical_ces,
        empirical_quantile,
        load_fit_calibration,
        load_issue_rows,
    )
    from agentic_grounding_plan.live_agentic_v1.calibration.stability import (
        SCHEMA_VERSION as STABILITY_SCHEMA,
    )
    from agentic_grounding_plan.live_agentic_v1.core.artifacts import (
        file_sha256,
        object_sha256,
        verify_sealed,
        write_sealed,
    )


SCHEMA_VERSION = "lcpl-ces-under-gate-diagnostic-v2"
REFERENCE_IDS = ("ces_unsup", "ces_action", "ces_faithful")


def _finite(value: Any, *, name: str) -> float:
    if isinstance(value, bool):
        raise CalibrationError(f"{name} must be numeric, not boolean")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise CalibrationError(f"{name} must be numeric") from exc
    if not math.isfinite(result):
        raise CalibrationError(f"{name} must be finite")
    return result


def _roc_auc(scores: Sequence[float], labels: Sequence[int]) -> dict[str, Any]:
    positives = [score for score, label in zip(scores, labels) if label == 1]
    negatives = [score for score, label in zip(scores, labels) if label == 0]
    if not positives or not negatives:
        return {
            "available": False,
            "reason": "requires_at_least_one_positive_and_one_negative",
            "positive_count": len(positives),
            "negative_count": len(negatives),
        }
    concordance = math.fsum(
        1.0 if positive > negative else 0.5 if positive == negative else 0.0
        for positive in positives
        for negative in negatives
    )
    return {
        "available": True,
        "value": concordance / (len(positives) * len(negatives)),
        "positive_count": len(positives),
        "negative_count": len(negatives),
        "tie_rule": "half_credit",
    }


def _average_precision(
    scores: Sequence[float], labels: Sequence[int]
) -> dict[str, Any]:
    positive_count = sum(labels)
    if positive_count == 0:
        return {
            "available": False,
            "reason": "requires_at_least_one_positive",
            "positive_count": 0,
            "issue_count": len(labels),
        }
    grouped: dict[float, list[int]] = {}
    for score, label in zip(scores, labels):
        bucket = grouped.setdefault(score, [0, 0])
        bucket[0] += int(label == 1)
        bucket[1] += int(label == 0)
    true_positive = 0
    false_positive = 0
    prior_recall = 0.0
    area = 0.0
    for score in sorted(grouped, reverse=True):
        positives, negatives = grouped[score]
        true_positive += positives
        false_positive += negatives
        recall = true_positive / positive_count
        precision = true_positive / (true_positive + false_positive)
        area += (recall - prior_recall) * precision
        prior_recall = recall
    return {
        "available": True,
        "value": area,
        "positive_count": positive_count,
        "issue_count": len(labels),
        "prevalence": positive_count / len(labels),
        "tie_rule": "threshold_groups",
    }


def _classification_diagnostic(
    rows: Sequence[IssueRow],
    scores: Mapping[str, float],
    *,
    target: str,
    score_orientation: str,
) -> dict[str, Any]:
    label_getters = {
        "initial_error": lambda row: int(row.initial_correct == 0),
        "positive_information_benefit": lambda row: int(row.primary_effect > 0),
        "positive_total_benefit": lambda row: int(row.secondary_effect > 0),
    }
    if target not in label_getters:
        raise CalibrationError(f"unknown CES diagnostic target: {target}")
    aligned = [row for row in rows if row.task_id in scores]
    values = [_finite(scores[row.task_id], name="CES DEV score") for row in aligned]
    labels = [label_getters[target](row) for row in aligned]
    return {
        "target": target,
        "score_orientation": score_orientation,
        "higher_score_predicts_positive": True,
        "issue_count": len(aligned),
        "roc_auc": _roc_auc(values, labels),
        "average_precision": _average_precision(values, labels),
        "policy_outcomes_not_used_to_fit_score_or_threshold": True,
    }


def _score_summary(values: Sequence[float]) -> dict[str, Any]:
    clean = [_finite(value, name="CES score") for value in values]
    if not clean:
        return {"available": False, "reason": "no_scores"}
    return {
        "available": True,
        "count": len(clean),
        "minimum": min(clean),
        "q25": empirical_quantile(clean, 0.25),
        "median": empirical_quantile(clean, 0.50),
        "q75": empirical_quantile(clean, 0.75),
        "maximum": max(clean),
        "mean": math.fsum(clean) / len(clean),
    }


def _member_rows(
    fit_rows: Sequence[IssueRow], reference: Mapping[str, Any]
) -> list[IssueRow]:
    by_id = {row.task_id: row for row in fit_rows}
    receipts = reference.get("member_issue_receipts", [])
    if not isinstance(receipts, list):
        raise CalibrationError("CES reference member receipt is malformed")
    members: list[IssueRow] = []
    seen: set[str] = set()
    for receipt in receipts:
        if not isinstance(receipt, Mapping):
            raise CalibrationError("CES reference member is not a mapping")
        task_id = str(receipt.get("task_id", ""))
        if not task_id or task_id in seen or task_id not in by_id:
            raise CalibrationError("CES reference member is blank, duplicate, or unknown")
        row = by_id[task_id]
        if receipt.get("actor_artifact_sha256") != row.actor_artifact_sha256:
            raise CalibrationError("CES member receipt differs from FIT actor")
        seen.add(task_id)
        members.append(row)
    return members


def _analyze_reference(
    *,
    reference_id: str,
    reference: Mapping[str, Any],
    fit_rows: Sequence[IssueRow],
    dev_rows: Sequence[IssueRow],
) -> dict[str, Any]:
    members = _member_rows(fit_rows, reference)
    tokens = sorted(value for row in members for value in row.entropy_trace)
    frozen_tokens = reference.get("sorted_reference_token_entropies_nats", [])
    if tokens != frozen_tokens or object_sha256(tokens) != reference.get(
        "reference_tokens_sha256"
    ):
        raise CalibrationError(f"{reference_id}: reconstructed FIT reference differs")
    common = {
        "reference_id": reference_id,
        "formal_status": reference.get("status"),
        "formal_available_for_dev": bool(reference.get("available_for_dev")),
        "formal_gate": reference.get("gate"),
        "formal_unavailability_reasons": list(
            reference.get("unavailability_reasons", [])
        ),
        "reference_issue_count": len(members),
        "reference_repository_count": len({row.repo for row in members}),
        "reference_token_count": len(tokens),
        "reference_tokens_sha256": reference.get("reference_tokens_sha256"),
        "formal_gate_overridden": False,
        "may_authorize_deployment_or_test": False,
    }
    if len(members) < 2 or not tokens:
        return common | {
            "status": "unavailable_no_numerical_reference",
            "directions": {},
        }

    fit_scores_detail = _fit_reference_scores(fit_rows, members)
    fit_scores = {
        task_id: _finite(detail["ces"], name=f"{reference_id} FIT CES")
        for task_id, detail in fit_scores_detail.items()
        if next(row for row in fit_rows if row.task_id == task_id).primary_pair_eligible
    }
    dev_scores_raw = {
        row.task_id: canonical_ces(row.entropy_trace, tokens)["ces"]
        for row in dev_rows
        if row.note_scoreable and row.primary_pair_eligible
    }

    directions: dict[str, Any] = {}
    direction_specs = {
        "canonical_high_ces": {
            "description": (
                "original CES direction: larger CES rejects the faithful/null "
                "reference and triggers the intervention"
            ),
            "transform": lambda value: value,
            "post_hoc_direction_sensitivity": False,
        },
        "low_ces_agent_control_sensitivity": {
            "description": (
                "exploratory inverse-rank intervention hypothesis: larger 1-CES "
                "means lower canonical CES"
            ),
            "transform": lambda value: 1.0 - value,
            "post_hoc_direction_sensitivity": True,
        },
    }
    for direction_id, specification in direction_specs.items():
        transform = specification["transform"]
        oriented_fit = {
            task_id: transform(score) for task_id, score in fit_scores.items()
        }
        oriented_dev = {
            task_id: transform(score) for task_id, score in dev_scores_raw.items()
        }
        grid = _threshold_grid(oriented_fit)
        candidates: list[dict[str, Any]] = []
        for point in grid:
            threshold = _finite(point["threshold"], name="CES FIT threshold")
            triggered = {
                task_id
                for task_id, score in oriented_dev.items()
                if score > threshold
            }
            candidate = _policy_candidate(
                dev_rows,
                triggered,
                controller_id=f"{reference_id}__{direction_id}",
                threshold=threshold,
                fit_quantile=_finite(point["fit_quantile"], name="FIT quantile"),
            )
            candidate["controller_family"] = "ces_under_formal_reference_gate"
            candidate["scoreable_dev_issue_count"] = len(oriented_dev)
            candidate["unscoreable_dev_issue_count"] = len(dev_rows) - len(
                oriented_dev
            )
            candidate["deployable"] = False
            candidate["canonical_ces_trigger_rule"] = (
                "CES > threshold"
                if direction_id == "canonical_high_ces"
                else "CES < 1 - oriented_threshold"
            )
            candidates.append(candidate)
        budget_feasible = [
            candidate
            for candidate in candidates
            if candidate["constraints"]["minimum_trigger_count"]
            and candidate["constraints"]["maximum_trigger_fraction"]
        ]
        budget_feasible.sort(key=_candidate_order_key)
        directions[direction_id] = {
            "description": specification["description"],
            "post_hoc_direction_sensitivity": specification[
                "post_hoc_direction_sensitivity"
            ],
            "oriented_score": (
                "CES" if direction_id == "canonical_high_ces" else "1-CES"
            ),
            "fit_score_summary": _score_summary(list(oriented_fit.values())),
            "dev_score_summary": _score_summary(list(oriented_dev.values())),
            "fit_thresholds": grid,
            "dev_candidates": candidates,
            "best_budget_feasible_descriptive": (
                budget_feasible[0] if budget_feasible else None
            ),
            "discrimination": {
                target: _classification_diagnostic(
                    dev_rows,
                    oriented_dev,
                    target=target,
                    score_orientation=(
                        "higher_canonical_ces"
                        if direction_id == "canonical_high_ces"
                        else "lower_canonical_ces"
                    ),
                )
                for target in (
                    "initial_error",
                    "positive_information_benefit",
                    "positive_total_benefit",
                )
            },
        }
    return common | {
        "status": "exploratory_under_gate_scores_computed",
        "fit_score_construction": "whole_issue_leave_one_out",
        "dev_score_construction": "frozen_full_fit_token_ecdf",
        "raw_canonical_fit_score_summary": _score_summary(list(fit_scores.values())),
        "raw_canonical_dev_score_summary": _score_summary(
            list(dev_scores_raw.values())
        ),
        "directions": directions,
    }


def build_under_gate_diagnostic(
    *,
    fit_rows: Sequence[IssueRow],
    dev_rows: Sequence[IssueRow],
    fit_input_receipt: Mapping[str, Any],
    dev_input_receipt: Mapping[str, Any],
    fit: Mapping[str, Any],
    stability: Mapping[str, Any] | None = None,
    formal_dev_selection: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if not fit_rows or {row.split for row in fit_rows} != {"fit"}:
        raise CalibrationError("under-gate CES requires complete FIT rows")
    if not dev_rows or {row.split for row in dev_rows} != {"dev"}:
        raise CalibrationError("under-gate CES requires complete DEV rows")
    identity = (fit_rows[0].model_key, fit_rows[0].regime_sha256, fit_rows[0].stratum)
    if any(
        (row.model_key, row.regime_sha256, row.stratum) != identity
        for row in list(fit_rows) + list(dev_rows)
    ):
        raise CalibrationError("FIT and DEV identities differ")
    expected = (
        fit["top"].get("model_key"),
        fit["top"].get("regime_sha256"),
        fit["top"].get("menu_construction_stratum"),
    )
    if identity != expected:
        raise CalibrationError("under-gate rows differ from calibration bundle")
    references = fit["references"]
    if references.get("schema_version") != FIT_REFERENCE_SCHEMA:
        raise CalibrationError("unexpected CES reference schema")
    controllers = {
        reference_id: _analyze_reference(
            reference_id=reference_id,
            reference=references["references"][reference_id],
            fit_rows=fit_rows,
            dev_rows=dev_rows,
        )
        for reference_id in REFERENCE_IDS
    }
    stability_projection: dict[str, Any] | None = None
    if stability is not None:
        if (
            stability.get("schema_version") != STABILITY_SCHEMA
            or stability.get("model_key") != identity[0]
            or stability.get("regime_sha256") != identity[1]
            or stability.get("menu_construction_stratum") != identity[2]
        ):
            raise CalibrationError("FIT stability artifact identity differs")
        stability_projection = {
            "artifact_sha256": stability.get("artifact_sha256"),
            "reference_stability": stability.get("reference_stability"),
            "diagnostic_only": stability.get("diagnostic_only"),
            "dev_accessed": stability.get("dev_accessed"),
            "test_accessed": stability.get("test_accessed"),
        }
    return {
        "schema_version": SCHEMA_VERSION,
        "artifact_type": "post_dev_exploratory_ces_under_gate_sensitivity",
        "status": "complete_exploratory_not_confirmatory",
        "model_key": identity[0],
        "regime_sha256": identity[1],
        "menu_construction_stratum": identity[2],
        "fit_issue_count": len(fit_rows),
        "dev_issue_count": len(dev_rows),
        "fit_input_receipt_sha256": object_sha256(dict(fit_input_receipt)),
        "dev_input_receipt_sha256": object_sha256(dict(dev_input_receipt)),
        "formal_fit_calibration_artifact_sha256": fit["top"]["artifact_sha256"],
        "formal_dev_selection_artifact_sha256": (
            None
            if formal_dev_selection is None
            else formal_dev_selection.get("artifact_sha256")
        ),
        "controllers": controllers,
        "fit_stability": stability_projection,
        "interpretation": {
            "why_computed": (
                "the entropy references are numerically defined although their "
                "prespecified adequacy gates failed"
            ),
            "thresholds_fit_without_dev_outcomes": True,
            "dev_was_observed_before_this_sensitivity_analysis": True,
            "confirmatory_claim_permitted": False,
            "formal_gate_lowered_or_overridden": False,
            "test_authorization_permitted": False,
            "required_confirmatory_remedy": (
                "precommit an adequate or stability-qualified FIT reference and "
                "evaluate it on a fresh DEV split before locked TEST"
            ),
        },
        "formal_artifacts_modified": False,
        "test_accessed": False,
        "test_execution_authorized": False,
    }


def write_under_gate_diagnostic(
    path: Path, body: Mapping[str, Any]
) -> dict[str, Any]:
    path = Path(path).resolve()
    if path.exists():
        existing = verify_sealed(json.loads(path.read_text()), schema=SCHEMA_VERSION)
        projection = {
            key: value for key, value in existing.items() if key != "artifact_sha256"
        }
        if object_sha256(projection) != object_sha256(dict(body)):
            raise FileExistsError(f"under-gate CES diagnostic differs: {path}")
        return existing
    return write_sealed(path, body)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--actor-root", type=Path, required=True)
    parser.add_argument("--evaluation-root", type=Path, required=True)
    parser.add_argument("--diagnostics-root", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--stratum", required=True)
    parser.add_argument("--fit-dir", type=Path, required=True)
    parser.add_argument("--fit-stability", type=Path)
    parser.add_argument("--formal-dev-selection", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    fit_rows, fit_input = load_issue_rows(
        catalog_path=args.catalog,
        actor_root=args.actor_root,
        evaluation_root=args.evaluation_root,
        diagnostics_root=args.diagnostics_root,
        split="fit",
        model_key=args.model,
        stratum=args.stratum,
    )
    dev_rows, dev_input = load_issue_rows(
        catalog_path=args.catalog,
        actor_root=args.actor_root,
        evaluation_root=args.evaluation_root,
        diagnostics_root=args.diagnostics_root,
        split="dev",
        model_key=args.model,
        stratum=args.stratum,
    )
    fit = load_fit_calibration(args.fit_dir)
    stability = (
        None
        if args.fit_stability is None
        else verify_sealed(
            json.loads(args.fit_stability.read_text()), schema=STABILITY_SCHEMA
        )
    )
    formal_dev = (
        None
        if args.formal_dev_selection is None
        else verify_sealed(
            json.loads(args.formal_dev_selection.read_text()),
            schema=DEV_SELECTION_SCHEMA,
        )
    )
    body = build_under_gate_diagnostic(
        fit_rows=fit_rows,
        dev_rows=dev_rows,
        fit_input_receipt=fit_input,
        dev_input_receipt=dev_input,
        fit=fit,
        stability=stability,
        formal_dev_selection=formal_dev,
    )
    result = write_under_gate_diagnostic(args.output, body)
    print(
        json.dumps(
            {
                "artifact_sha256": result["artifact_sha256"],
                "model_key": result["model_key"],
                "output": str(Path(args.output).resolve()),
                "status": result["status"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
