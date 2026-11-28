#!/usr/bin/env python3
"""Fair-budget and multiplicity-aware comparison of recoverable controllers.

The literature-faithful thresholds in :mod:`study` intentionally differ by
method.  This companion analysis keeps those results, adds every recoverable
UALA single-inference statistic, and also ranks all continuous scores at one
common DEV intervention budget.  It never opens TEST.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from ...calibration.pipeline import (
    RANK_MATCHED_MENU_CONSTRUCTION,
    canonical_ces,
    load_issue_rows,
    object_sha256,
    verify_sealed,
    write_sealed,
)
from .study import (
    METHOD_LABELS,
    SCHEMA as BASE_SCHEMA,
    UALA_CORRECT_QUANTILE,
    _assemble_records,
    _ces_reference,
    _ces_scores,
    _diagnostics,
    _load_actor_map,
    _policy_summary,
    _ridge_scores,
    _scalar_method_result,
    run_study,
)
from .metrics import spearman_correlation


SCHEMA = "lcpl-literature-controller-comparison-v3"
COMMON_BUDGET_FRACTION = 0.25
CONTINUOUS_METHOD_IDS = (
    "entropy_mean",
    "entropy_max",
    "selected_nll_mean",
    "choice_h",
    "choice_h_no_note",
    "choice_one_minus_margin",
    "rotation_js",
    "note_influence_js",
    "note_length_control",
    "ces_unsup",
    "ces_inverse",
    "ces_action",
    "targ_entropy_k20",
    "targ_margin_beta3_k20",
    "uala_minimum",
    "uala_average",
    "uala_entropy",
    "uala_logsum",
    "uala_minimum_length_residual",
    "uala_entropy_length_residual",
    "uala_logsum_length_residual",
    "flare_min_token_probability",
    "egb_action_entropy",
    "action_margin_beta3",
    "logit_value_primary_ridge",
    "logit_value_secondary_ridge",
)

SIMPLE_FEATURE_METHODS = {
    "entropy_mean": ("entropy_mean_nats", "identity"),
    "entropy_max": ("entropy_max_nats", "identity"),
    "selected_nll_mean": ("selected_nll_mean", "identity"),
    "choice_h": ("choice_h_normalized", "identity"),
    "choice_h_no_note": ("choice_no_note_h_normalized", "identity"),
    "choice_one_minus_margin": ("choice_margin", "one_minus"),
    "rotation_js": ("rotation_js_divergence", "identity"),
    "note_influence_js": ("note_influence_js_divergence", "identity"),
}


def paired_exact_p(recoveries: int, harms: int) -> float:
    """Two-sided exact sign test for a paired binary policy comparison."""

    if min(recoveries, harms) < 0:
        raise ValueError("paired counts must be non-negative")
    discordant = recoveries + harms
    if discordant == 0:
        return 1.0
    tail = math.fsum(
        math.comb(discordant, index) for index in range(min(recoveries, harms) + 1)
    ) / (2**discordant)
    return min(1.0, 2.0 * tail)


def holm_adjust(p_values: Mapping[str, float]) -> dict[str, float]:
    """Return Holm family-wise adjusted p-values with monotonicity enforced."""

    if not p_values:
        return {}
    ordered = sorted(
        ((str(key), float(value)) for key, value in p_values.items()),
        key=lambda item: (item[1], item[0]),
    )
    if any(not 0.0 <= value <= 1.0 for _, value in ordered):
        raise ValueError("p-values must lie in [0,1]")
    adjusted: dict[str, float] = {}
    running = 0.0
    total = len(ordered)
    for rank, (key, value) in enumerate(ordered):
        running = max(running, min(1.0, (total - rank) * value))
        adjusted[key] = running
    return adjusted


def random_subset_two_sided_p(
    *, total: int, beneficial: int, harmful: int, budget: int, observed_gain: int
) -> float:
    """Exact random-budget tail for recovery-minus-harm gain."""

    neutral = total - beneficial - harmful
    if min(total, beneficial, harmful, neutral, budget) < 0 or budget > total:
        raise ValueError("invalid random-subset counts")
    denominator = math.comb(total, budget)
    if denominator == 0:
        raise ValueError("empty random-subset sample space")
    threshold = abs(observed_gain)
    numerator = 0
    for recovered in range(min(beneficial, budget) + 1):
        for harmed in range(min(harmful, budget - recovered) + 1):
            unchanged = budget - recovered - harmed
            if unchanged < 0 or unchanged > neutral:
                continue
            if abs(recovered - harmed) >= threshold:
                numerator += (
                    math.comb(beneficial, recovered)
                    * math.comb(harmful, harmed)
                    * math.comb(neutral, unchanged)
                )
    return numerator / denominator


def top_k_ids(scores: Mapping[str, float], count: int) -> set[str]:
    """Select the largest scores; task ID is a deterministic tie breaker."""

    if count < 0 or count > len(scores):
        raise ValueError("invalid top-k request")
    ordered = sorted(scores.items(), key=lambda item: (-float(item[1]), item[0]))
    return {task_id for task_id, _ in ordered[:count]}


def fit_length_residual(
    records: Sequence[Mapping[str, Any]], target: str
) -> dict[str, float]:
    """Fit target = intercept + slope * log(note length) on FIT only."""

    xs = [float(record["uala_average"]) for record in records]
    ys = [float(record[target]) for record in records]
    if not xs or len(xs) != len(ys):
        raise ValueError("length-residual fit requires aligned records")
    x_mean = math.fsum(xs) / len(xs)
    y_mean = math.fsum(ys) / len(ys)
    denominator = math.fsum((value - x_mean) ** 2 for value in xs)
    if denominator == 0.0:
        raise ValueError("note length has no FIT variation")
    slope = math.fsum(
        (x - x_mean) * (y - y_mean) for x, y in zip(xs, ys)
    ) / denominator
    return {"intercept": y_mean - slope * x_mean, "slope": slope}


def apply_length_residual(
    record: Mapping[str, Any], *, target: str, model: Mapping[str, float]
) -> float:
    predicted = float(model["intercept"]) + float(model["slope"]) * float(
        record["uala_average"]
    )
    return float(record[target]) - predicted


def _records_and_scores(
    *,
    catalog_path: Path,
    actor_root: Path,
    evaluation_root: Path,
    diagnostics_root: Path,
    model_key: str,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, dict[str, float]],
    dict[str, dict[str, float]],
]:
    fit_rows, _ = load_issue_rows(
        catalog_path=catalog_path,
        actor_root=actor_root,
        evaluation_root=evaluation_root,
        diagnostics_root=diagnostics_root,
        split="fit",
        model_key=model_key,
        stratum=RANK_MATCHED_MENU_CONSTRUCTION,
    )
    dev_rows, _ = load_issue_rows(
        catalog_path=catalog_path,
        actor_root=actor_root,
        evaluation_root=evaluation_root,
        diagnostics_root=diagnostics_root,
        split="dev",
        model_key=model_key,
        stratum=RANK_MATCHED_MENU_CONSTRUCTION,
    )
    fit_actors, _ = _load_actor_map(
        actor_root,
        split="fit",
        model_key=model_key,
        expected_hashes={row.task_id: row.actor_artifact_sha256 for row in fit_rows},
    )
    dev_actors, _ = _load_actor_map(
        actor_root,
        split="dev",
        model_key=model_key,
        expected_hashes={row.task_id: row.actor_artifact_sha256 for row in dev_rows},
    )

    unsup_members = {row.task_id for row in fit_rows if row.note_scoreable}
    action_members = {
        row.task_id for row in fit_rows if row.note_scoreable and row.initial_correct
    }
    fit_unsup, _ = _ces_scores(fit_rows, unsup_members, leave_members_out=True)
    fit_action, _ = _ces_scores(fit_rows, action_members, leave_members_out=True)
    unsup_reference = _ces_reference(fit_rows, unsup_members)
    action_reference = _ces_reference(fit_rows, action_members)
    dev_unsup = {
        row.task_id: canonical_ces(row.entropy_trace, unsup_reference)["ces"]
        for row in dev_rows
        if row.note_scoreable
    }
    dev_action = {
        row.task_id: canonical_ces(row.entropy_trace, action_reference)["ces"]
        for row in dev_rows
        if row.note_scoreable and action_reference
    }
    fit_records = _assemble_records(
        fit_rows, fit_actors, ces_unsup=fit_unsup, ces_action=fit_action
    )
    dev_records = _assemble_records(
        dev_rows, dev_actors, ces_unsup=dev_unsup, ces_action=dev_action
    )
    for records, rows in ((fit_records, fit_rows), (dev_records, dev_rows)):
        for record, row in zip(records, rows):
            if record["task_id"] != row.task_id:
                raise AssertionError("record/row order changed")
            for method_id, (feature, transform) in SIMPLE_FEATURE_METHODS.items():
                value = float(row.base_logit_features[feature])
                record[method_id] = 1.0 - value if transform == "one_minus" else value
            record["note_length_control"] = float(len(row.entropy_trace))
    residual_models: dict[str, dict[str, float]] = {}
    for target in ("uala_minimum", "uala_entropy", "uala_logsum"):
        residual_id = f"{target}_length_residual"
        residual_models[residual_id] = fit_length_residual(fit_records, target)
        for record in fit_records + dev_records:
            record[residual_id] = apply_length_residual(
                record, target=target, model=residual_models[residual_id]
            )

    score_maps: dict[str, dict[str, float]] = {
        method_id: {
            str(record["task_id"]): float(record[method_id])
            for record in dev_records
            if method_id in record
        }
        for method_id in CONTINUOUS_METHOD_IDS
        if not method_id.startswith("logit_value_")
    }
    for method_id, target in (
        ("logit_value_primary_ridge", "primary_effect"),
        ("logit_value_secondary_ridge", "secondary_effect"),
    ):
        _, dev_scores, _ = _ridge_scores(fit_records, dev_records, target=target)
        score_maps[method_id] = dev_scores
    return fit_records, dev_records, score_maps, residual_models


def _add_significance(methods: dict[str, Any]) -> None:
    raw = {
        method_id: paired_exact_p(
            int(result["policy"]["recovery_count"]),
            int(result["policy"]["harm_count"]),
        )
        for method_id, result in methods.items()
    }
    adjusted = holm_adjust(raw)
    for method_id, result in methods.items():
        result["paired_exact_p_vs_no_guidance"] = raw[method_id]
        result["holm_adjusted_p_across_reported_methods"] = adjusted[method_id]


def run_comparison(
    *,
    catalog_path: Path,
    actor_root: Path,
    evaluation_root: Path,
    diagnostics_root: Path,
    model_key: str,
) -> dict[str, Any]:
    base = run_study(
        catalog_path=catalog_path,
        actor_root=actor_root,
        evaluation_root=evaluation_root,
        diagnostics_root=diagnostics_root,
        model_key=model_key,
    )
    fit_records, dev_records, score_maps, residual_models = _records_and_scores(
        catalog_path=catalog_path,
        actor_root=actor_root,
        evaluation_root=evaluation_root,
        diagnostics_root=diagnostics_root,
        model_key=model_key,
    )

    native_methods = json.loads(json.dumps(base["methods"]))
    for method_id in CONTINUOUS_METHOD_IDS:
        if method_id in native_methods:
            continue
        fit_scores = {
            str(record["task_id"]): float(record[method_id])
            for record in fit_records
        }
        is_uala = method_id.startswith("uala_")
        native_methods[method_id] = _scalar_method_result(
            method_id,
            fit_records,
            dev_records,
            fit_scores,
            score_maps[method_id],
            quantile=UALA_CORRECT_QUANTILE if is_uala else 0.75,
            calibration_subset=(
                "correct_fit_only" if is_uala else "all_scoreable_fit"
            ),
        )
    note_lengths = {
        str(record["task_id"]): float(record["note_length_control"])
        for record in dev_records
    }
    for method_id in CONTINUOUS_METHOD_IDS:
        aligned = sorted(set(score_maps[method_id]).intersection(note_lengths))
        native_methods[method_id]["dev_diagnostics"][
            "note_length_spearman"
        ] = spearman_correlation(
            [score_maps[method_id][task_id] for task_id in aligned],
            [note_lengths[task_id] for task_id in aligned],
        )
    _add_significance(native_methods)

    dev_count = len(dev_records)
    common_count = math.ceil(COMMON_BUDGET_FRACTION * dev_count)
    beneficial = sum(float(record["secondary_effect"]) > 0 for record in dev_records)
    harmful = sum(float(record["secondary_effect"]) < 0 for record in dev_records)
    common_methods: dict[str, Any] = {}
    common_raw_p: dict[str, float] = {}
    for method_id in CONTINUOUS_METHOD_IDS:
        scores = score_maps[method_id]
        triggered = top_k_ids(scores, common_count)
        policy = _policy_summary(dev_records, triggered)
        observed_gain = int(policy["uplift_correct_count"])
        common_methods[method_id] = {
            "method_id": method_id,
            "label": METHOD_LABELS[method_id],
            "selection_rule": f"top {common_count} DEV scores; labels unused",
            "policy": policy,
            "dev_diagnostics": _diagnostics(dev_records, scores),
            "note_length_spearman": spearman_correlation(
                [scores[task_id] for task_id in sorted(scores)],
                [note_lengths[task_id] for task_id in sorted(scores)],
            ),
            "random_subset_two_sided_p": random_subset_two_sided_p(
                total=dev_count,
                beneficial=beneficial,
                harmful=harmful,
                budget=common_count,
                observed_gain=observed_gain,
            ),
        }
        common_raw_p[method_id] = paired_exact_p(
            int(policy["recovery_count"]), int(policy["harm_count"])
        )
    common_adjusted = holm_adjust(common_raw_p)
    for method_id, result in common_methods.items():
        result["paired_exact_p_vs_no_guidance"] = common_raw_p[method_id]
        result["holm_adjusted_p_across_common_budget_methods"] = common_adjusted[
            method_id
        ]

    return {
        "schema_version": SCHEMA,
        "artifact_type": "post_hoc_literature_controller_fair_comparison",
        "status": "complete_dev_comparison_test_untouched",
        "model_key": model_key,
        "scientific_status": base["scientific_status"],
        "test_accessed": False,
        "test_claim_authorized": False,
        "fit_issue_count": len(fit_records),
        "dev_issue_count": dev_count,
        "base_study_schema": BASE_SCHEMA,
        "base_study_body_sha256": object_sha256(base),
        "baselines": base["baselines"],
        "native_threshold_methods": native_methods,
        "common_budget": {
            "fraction": COMMON_BUDGET_FRACTION,
            "count": common_count,
            "selection": "largest score, with task ID used only to break exact ties",
            "mechanism_recovery_count": beneficial,
            "mechanism_harm_count": harmful,
            "methods": common_methods,
        },
        "fit_only_length_residual_models": residual_models,
        "post_intervention_tepo_diagnostic": base[
            "tepo_post_intervention_diagnostic"
        ],
        "unavailable_published_methods": base["unavailable_published_methods"],
        "method_scope": {
            "ces": "exact canonical score; intervention threshold adapted to this harness",
            "targ": "published prefix statistics adapted to one saved decision note; short prefixes are flagged in the base artifact",
            "uala": "published single-inference statistics and correct-FIT 0.9 quantile; help action adapted to repository evidence",
            "flare": "least-token confidence only; FLARE targeted-query generation is unavailable",
            "egb": "action-entropy statistic adapted to the five-way file decision",
            "knowno": "published conformal set rule; repository evidence is not the oracle help assumed by KnowNo",
            "tepo": "post-intervention diagnostic only and never a trigger",
            "ridge": "our post-hoc four-feature comparison, not a published controller",
            "simple_logits": "pre-existing scalar controls recomputed under the same FIT-only threshold rule",
            "note_length": "non-logit control; UALA average is exactly log note length after position normalization",
            "length_residuals": "UALA score minus a FIT-only linear prediction from log note length; DEV outcomes are not used",
        },
        "duplicate_metric_note": (
            "UALA normalized product equals UALA log-sum in log space and is not "
            "counted as a separate hypothesis"
        ),
        "inference_note": (
            "paired exact tests are descriptive on DEV; Holm adjustment addresses "
            "the displayed method family, but method choice itself was post-hoc"
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--actor-root", type=Path, required=True)
    parser.add_argument("--evaluation-root", type=Path, required=True)
    parser.add_argument("--diagnostics-root", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    body = run_comparison(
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
                f"comparison already exists with different contents: {args.output}"
            )
        print(json.dumps(existing, sort_keys=True))
        return
    print(json.dumps(write_sealed(args.output, body), sort_keys=True))


if __name__ == "__main__":
    main()
