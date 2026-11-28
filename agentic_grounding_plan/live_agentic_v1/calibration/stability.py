#!/usr/bin/env python3
"""Deterministic, FIT-only calibration-stability diagnostics for LCPL.

The module is deliberately downstream of the sealed calibration bundle.  It
opens no DEV or TEST artifact and cannot alter a deployment controller.  It
quantifies CES-reference, frozen-score threshold, and fixed-ridge coefficient
stability under repository-stratified issue subsampling.
"""

from __future__ import annotations

import argparse
from bisect import bisect_right
import hashlib
import json
import math
from pathlib import Path
import random
from typing import Any, Mapping, Sequence

from .pipeline import (
    LOGIT_MODEL_FEATURES,
    CONTEXT_FEATURES,
    THRESHOLD_QUANTILES,
    CalibrationError,
    IssueRow,
    _fit_controller_scores,
    _model_records,
    empirical_quantile,
    fit_ridge,
    load_fit_calibration,
    load_issue_rows,
    predict_ridge,
)
from ..core.artifacts import file_sha256, object_sha256, verify_sealed, write_sealed


SCHEMA_VERSION = "lcpl-fit-calibration-stability-v1"
SEED = 20261122
REPLICATES = 200
REQUESTED_SIZES = (30, 45, 60, 75, 90)
PLAN_PATH = (
    Path(__file__).resolve().parent.parent
    / "protocols"
    / "CALIBRATION_STABILITY_PLAN.md"
)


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


def _sizes(denominator: int) -> list[int]:
    if denominator < 2:
        raise CalibrationError("stability analysis requires at least two issues")
    return sorted({size for size in REQUESTED_SIZES if size <= denominator} | {denominator})


def _summary(values: Sequence[float]) -> dict[str, Any]:
    clean = [_finite(value, name="stability value") for value in values]
    if not clean:
        return {"available": False, "reason": "no_finite_values"}
    return {
        "available": True,
        "replicate_count": len(clean),
        "mean": math.fsum(clean) / len(clean),
        "minimum": min(clean),
        "p05": empirical_quantile(clean, 0.05),
        "median": empirical_quantile(clean, 0.50),
        "p95": empirical_quantile(clean, 0.95),
        "maximum": max(clean),
    }


def _allocation(capacities: Mapping[str, int], size: int) -> dict[str, int]:
    if not capacities or any(value <= 0 for value in capacities.values()):
        raise CalibrationError("repository capacities must be positive")
    total = sum(capacities.values())
    if not 0 < size <= total:
        raise CalibrationError("invalid stratified subset size")
    repositories = sorted(capacities)
    minimum = 1 if size >= len(repositories) else 0
    allocation = {repo: minimum for repo in repositories}
    if sum(allocation.values()) > size:
        allocation = {repo: 0 for repo in repositories}
    ideals = {repo: size * capacities[repo] / total for repo in repositories}
    while sum(allocation.values()) < size:
        candidates = [
            repo for repo in repositories if allocation[repo] < capacities[repo]
        ]
        if not candidates:
            raise AssertionError("stratified allocation exhausted capacity")
        selected = max(
            candidates,
            key=lambda repo: (
                ideals[repo] - allocation[repo],
                capacities[repo] - allocation[repo],
                repo,
            ),
        )
        allocation[selected] += 1
    return allocation


def stratified_subsample_ids(
    rows: Sequence[IssueRow], *, size: int, namespace: str
) -> list[str]:
    """Return one deterministic repository-stratified sample without replacement."""

    by_repo: dict[str, list[str]] = {}
    for row in rows:
        by_repo.setdefault(str(row.repo), []).append(str(row.task_id))
    if sum(len(values) for values in by_repo.values()) != len(rows):
        raise AssertionError("stability rows were not partitioned exactly once")
    capacities = {repo: len(values) for repo, values in by_repo.items()}
    allocation = _allocation(capacities, size)
    selected: list[str] = []
    for repo in sorted(by_repo):
        seed_material = f"{SEED}|{namespace}|{repo}".encode()
        seed = int(hashlib.sha256(seed_material).hexdigest()[:16], 16)
        ordered = sorted(by_repo[repo])
        random.Random(seed).shuffle(ordered)
        selected.extend(ordered[: allocation[repo]])
    if len(selected) != size or len(set(selected)) != size:
        raise AssertionError("stratified sample has the wrong cardinality")
    return sorted(selected)


def _ks_distance(left: Sequence[float], right: Sequence[float]) -> float:
    a = sorted(_finite(value, name="KS left") for value in left)
    b = sorted(_finite(value, name="KS right") for value in right)
    if not a or not b:
        raise CalibrationError("KS distance requires two nonempty samples")
    points = sorted(set(a) | set(b))
    return max(
        abs(bisect_right(a, point) / len(a) - bisect_right(b, point) / len(b))
        for point in points
    )


def _pearson(left: Sequence[float], right: Sequence[float]) -> float | None:
    if len(left) != len(right) or len(left) < 2:
        return None
    a = [_finite(value, name="correlation left") for value in left]
    b = [_finite(value, name="correlation right") for value in right]
    mean_a = math.fsum(a) / len(a)
    mean_b = math.fsum(b) / len(b)
    centered_a = [value - mean_a for value in a]
    centered_b = [value - mean_b for value in b]
    denominator = math.sqrt(
        math.fsum(value * value for value in centered_a)
        * math.fsum(value * value for value in centered_b)
    )
    if denominator <= 1e-15:
        return None
    value = math.fsum(x * y for x, y in zip(centered_a, centered_b)) / denominator
    return max(-1.0, min(1.0, value))


def _cosine(left: Sequence[float], right: Sequence[float]) -> float | None:
    if len(left) != len(right) or not left:
        return None
    a = [_finite(value, name="cosine left") for value in left]
    b = [_finite(value, name="cosine right") for value in right]
    denominator = math.sqrt(
        math.fsum(value * value for value in a)
        * math.fsum(value * value for value in b)
    )
    if denominator <= 1e-15:
        return None
    value = math.fsum(x * y for x, y in zip(a, b)) / denominator
    return max(-1.0, min(1.0, value))


def _jaccard(left: set[str], right: set[str]) -> float:
    union = left | right
    return 1.0 if not union else len(left & right) / len(union)


def _loo_ces_scores(rows: Sequence[IssueRow]) -> dict[str, dict[str, float]]:
    """Compute whole-issue LOO CES without rebuilding one token pool per issue."""

    if len(rows) < 2:
        raise CalibrationError("LOO CES stability requires at least two issues")
    traces: dict[str, tuple[float, ...]] = {}
    for row in rows:
        task_id = str(row.task_id)
        if task_id in traces:
            raise CalibrationError("duplicate issue in LOO CES stability input")
        trace = tuple(
            _finite(value, name="LOO token entropy") for value in row.entropy_trace
        )
        if not trace:
            raise CalibrationError("LOO CES stability received an empty trace")
        traces[task_id] = trace
    pooled = sorted(value for trace in traces.values() for value in trace)
    result: dict[str, dict[str, float]] = {}
    for task_id in sorted(traces):
        trace = traces[task_id]
        own = sorted(trace)
        denominator = len(pooled) - len(own)
        if denominator <= 0:
            raise CalibrationError("LOO CES stability reference is empty")
        mean_entropy = math.fsum(trace) / len(trace)
        max_entropy = max(trace)

        def ecdf(value: float) -> float:
            return (
                bisect_right(pooled, value) - bisect_right(own, value)
            ) / denominator

        mean_ecdf = ecdf(mean_entropy)
        max_ecdf = ecdf(max_entropy)
        result[task_id] = {
            "entropy_mean_nats": mean_entropy,
            "entropy_max_nats": max_entropy,
            "mean_ecdf": mean_ecdf,
            "max_ecdf": max_ecdf,
            "ces": math.sqrt(mean_ecdf * max_ecdf),
            "reference_token_count": float(denominator),
        }
    return result


def _metric_summary(values: Sequence[float | None]) -> dict[str, Any]:
    available = [float(value) for value in values if value is not None]
    result = _summary(available)
    result["unavailable_replicate_count"] = len(values) - len(available)
    return result


def _reference_stability(
    rows: Sequence[IssueRow], fit: Mapping[str, Any]
) -> dict[str, Any]:
    members = [row for row in rows if row.note_scoreable]
    by_id = {row.task_id: row for row in members}
    frozen = fit["references"]["references"]["ces_unsup"]
    deployment_available = bool(frozen.get("available_for_dev"))
    deployment = {
        "available_for_dev": deployment_available,
        "gate": frozen.get("gate"),
        "unavailability_reasons": list(
            frozen.get("unavailability_reasons", [])
        ),
    }
    if len(members) < 2:
        return {
            "status": "unavailable",
            "reason": "fewer_than_two_scoreable_fit_issues",
            "scoreable_issue_count": len(members),
            "repository_count": len({row.repo for row in members}),
            "deployment_reference": deployment,
            "points": {},
        }
    full_tokens = sorted(value for row in members for value in row.entropy_trace)
    if full_tokens != frozen.get("sorted_reference_token_entropies_nats"):
        raise CalibrationError("recomputed CES-UNSUP token pool differs from FIT bundle")
    full_scores = _loo_ces_scores(members)
    frozen_scores = fit["references"].get("fit_issue_scores", {}).get(
        "ces_unsup", {}
    )
    if frozen_scores:
        if set(frozen_scores) != set(full_scores) or any(
            abs(float(frozen_scores[task_id]["ces"]) - full_scores[task_id]["ces"])
            > 1e-12
            for task_id in full_scores
        ):
            raise CalibrationError("recomputed full LOO CES differs from FIT bundle")
    points: dict[str, Any] = {}
    for size in _sizes(len(members)):
        repeats = 1 if size == len(members) else REPLICATES
        ks_values: list[float] = []
        correlations: list[float | None] = []
        score_mae: list[float] = []
        threshold_abs: dict[float, list[float]] = {
            quantile: [] for quantile in THRESHOLD_QUANTILES
        }
        trigger_jaccard: dict[float, list[float]] = {
            quantile: [] for quantile in THRESHOLD_QUANTILES
        }
        token_counts: list[float] = []
        for replicate in range(repeats):
            ids = stratified_subsample_ids(
                members,
                size=size,
                namespace=f"ces-reference|size={size}|replicate={replicate}",
            )
            subset_rows = [by_id[task_id] for task_id in ids]
            tokens = sorted(
                value for row in subset_rows for value in row.entropy_trace
            )
            subset_scores = _loo_ces_scores(subset_rows)
            subset_values = [subset_scores[task_id]["ces"] for task_id in ids]
            corresponding_full = [full_scores[task_id]["ces"] for task_id in ids]
            ks_values.append(_ks_distance(tokens, full_tokens))
            correlations.append(_pearson(subset_values, corresponding_full))
            score_mae.append(
                math.fsum(
                    abs(left - right)
                    for left, right in zip(subset_values, corresponding_full)
                )
                / len(ids)
            )
            token_counts.append(float(len(tokens)))
            all_full_score_map = {
                task_id: full_scores[task_id]["ces"] for task_id in full_scores
            }
            for quantile in THRESHOLD_QUANTILES:
                subset_threshold = empirical_quantile(subset_values, quantile)
                full_threshold = empirical_quantile(
                    list(all_full_score_map.values()), quantile
                )
                threshold_abs[quantile].append(abs(subset_threshold - full_threshold))
                subset_trigger = {
                    task_id
                    for task_id, score in all_full_score_map.items()
                    if score > subset_threshold
                }
                full_trigger = {
                    task_id
                    for task_id, score in all_full_score_map.items()
                    if score > full_threshold
                }
                trigger_jaccard[quantile].append(
                    _jaccard(subset_trigger, full_trigger)
                )
        points[str(size)] = {
            "issue_count": size,
            "replicate_count": repeats,
            "token_count": _summary(token_counts),
            "token_ecdf_ks_distance_to_full": _summary(ks_values),
            "loo_ces_pearson_with_full_fit": _metric_summary(correlations),
            "loo_ces_mean_absolute_difference_from_full_fit": _summary(score_mae),
            "threshold_absolute_difference": {
                str(quantile): _summary(values)
                for quantile, values in threshold_abs.items()
            },
            "full_denominator_trigger_jaccard": {
                str(quantile): _summary(values)
                for quantile, values in trigger_jaccard.items()
            },
        }
    return {
        "status": "available",
        "deployment_reference": deployment,
        "full_scores_verified_against_frozen_fit_scores": bool(frozen_scores),
        "scoreable_issue_count": len(members),
        "repository_count": len({row.repo for row in members}),
        "full_reference_token_count": len(full_tokens),
        "full_reference_artifact_sha256": frozen.get("reference_tokens_sha256"),
        "points": points,
    }


def _threshold_stability(
    rows: Sequence[IssueRow], fit: Mapping[str, Any]
) -> dict[str, Any]:
    score_details = _fit_controller_scores(rows, fit["references"], fit["models"])
    row_by_id = {row.task_id: row for row in rows}
    controllers: dict[str, Any] = {}
    for controller_id, controller in sorted(fit["grids"]["controllers"].items()):
        detail = score_details.get(controller_id)
        if not isinstance(detail, Mapping):
            raise CalibrationError(f"{controller_id}: missing FIT score construction")
        scores = detail.get("scores", {})
        if not isinstance(scores, Mapping):
            raise CalibrationError(f"{controller_id}: malformed FIT score map")
        eligible_rows = [row_by_id[task_id] for task_id in sorted(scores)]
        if not scores or len(eligible_rows) != len(scores):
            raise CalibrationError(f"{controller_id}: incomplete FIT score map")
        points: dict[str, Any] = {}
        for size in _sizes(len(eligible_rows)):
            repeats = 1 if size == len(eligible_rows) else REPLICATES
            by_grid: dict[str, dict[str, list[float]]] = {
                str(point["fit_quantile"]): {
                    "signed": [],
                    "absolute": [],
                    "trigger_fraction_change": [],
                    "jaccard": [],
                }
                for point in controller["grid"]
            }
            for replicate in range(repeats):
                ids = stratified_subsample_ids(
                    eligible_rows,
                    size=size,
                    namespace=(
                        f"frozen-score-threshold|controller={controller_id}|"
                        f"size={size}|replicate={replicate}"
                    ),
                )
                values = [scores[task_id] for task_id in ids]
                for point in controller["grid"]:
                    quantile = float(point["fit_quantile"])
                    frozen_threshold = float(point["threshold"])
                    recomputed_full = empirical_quantile(list(scores.values()), quantile)
                    if recomputed_full != frozen_threshold:
                        raise CalibrationError(
                            f"{controller_id}: frozen threshold cannot be reproduced"
                        )
                    subset_threshold = empirical_quantile(values, quantile)
                    full_trigger = {
                        task_id
                        for task_id, score in scores.items()
                        if score > frozen_threshold
                    }
                    subset_trigger = {
                        task_id
                        for task_id, score in scores.items()
                        if score > subset_threshold
                    }
                    bucket = by_grid[str(point["fit_quantile"])]
                    difference = subset_threshold - frozen_threshold
                    bucket["signed"].append(difference)
                    bucket["absolute"].append(abs(difference))
                    bucket["trigger_fraction_change"].append(
                        len(subset_trigger) / len(scores)
                        - len(full_trigger) / len(scores)
                    )
                    bucket["jaccard"].append(
                        _jaccard(subset_trigger, full_trigger)
                    )
            points[str(size)] = {
                "issue_count": size,
                "replicate_count": repeats,
                "grid": {
                    quantile: {
                        "signed_threshold_change": _summary(values["signed"]),
                        "absolute_threshold_change": _summary(values["absolute"]),
                        "full_score_map_trigger_fraction_change": _summary(
                            values["trigger_fraction_change"]
                        ),
                        "full_score_map_trigger_jaccard": _summary(
                            values["jaccard"]
                        ),
                    }
                    for quantile, values in by_grid.items()
                },
            }
        controllers[controller_id] = {
            "family": controller["family"],
            "eligible_issue_count": len(scores),
            "repository_count": len({row.repo for row in eligible_rows}),
            "points": points,
        }
    return {
        "status": "available" if controllers else "unavailable",
        "score_construction_refit_performed": False,
        "scope": "finite_sample_variability_of_thresholds_holding_frozen_fit_scores_fixed",
        "controllers": controllers,
    }


def _raw_coefficients(model: Mapping[str, Any]) -> list[float]:
    scales = model.get("feature_scales")
    coefficients = model.get("standardized_coefficients")
    if not isinstance(scales, list) or not isinstance(coefficients, list):
        raise CalibrationError("ridge model lacks coefficient vectors")
    if len(scales) != len(coefficients):
        raise CalibrationError("ridge coefficient dimensions differ")
    result: list[float] = []
    for scale, coefficient in zip(scales, coefficients):
        numeric_scale = _finite(scale, name="ridge feature scale")
        if numeric_scale <= 0.0:
            raise CalibrationError("ridge feature scale is nonpositive")
        result.append(_finite(coefficient, name="ridge coefficient") / numeric_scale)
    return result


def _coefficient_stability(
    rows: Sequence[IssueRow], fit: Mapping[str, Any]
) -> dict[str, Any]:
    if fit["models"].get("status") != "available":
        return {
            "status": "unavailable",
            "reason": "full_fit_value_model_gate_failed",
            "models": {},
        }
    records = _model_records(rows, fit["references"])
    row_by_id = {row.task_id: row for row in rows}
    record_by_id = {str(record["task_id"]): record for record in records}
    if set(record_by_id) - set(row_by_id):
        raise CalibrationError("ridge records contain an unknown task")
    sampling_rows = [row_by_id[task_id] for task_id in sorted(record_by_id)]
    feature_sets = {
        "logit_only": list(LOGIT_MODEL_FEATURES),
        "context_only": list(CONTEXT_FEATURES),
        "context_plus_logit": list(CONTEXT_FEATURES + LOGIT_MODEL_FEATURES),
    }
    models: dict[str, Any] = {}
    for model_name, feature_names in feature_sets.items():
        full_model = fit["models"]["models"]["primary_effect"][model_name]
        if int(full_model.get("training_issue_count", -1)) != len(records):
            raise CalibrationError("ridge training count differs from reconstructed records")
        full_coefficients = _raw_coefficients(full_model)
        full_predictions = [predict_ridge(full_model, record) for record in records]
        points: dict[str, Any] = {}
        for size in _sizes(len(records)):
            repeats = 1 if size == len(records) else REPLICATES
            cosine: list[float | None] = []
            sign_agreement: list[float] = []
            prediction_correlation: list[float | None] = []
            prediction_rmse: list[float] = []
            prediction_mae: list[float] = []
            for replicate in range(repeats):
                ids = stratified_subsample_ids(
                    sampling_rows,
                    size=size,
                    namespace=(
                        f"ridge|model={model_name}|size={size}|"
                        f"replicate={replicate}"
                    ),
                )
                subset = [record_by_id[task_id] for task_id in ids]
                fitted = fit_ridge(
                    subset,
                    feature_names,
                    "primary_effect",
                    alpha=1.0,
                )
                coefficients = _raw_coefficients(fitted)
                predictions = [predict_ridge(fitted, record) for record in records]
                differences = [
                    observed - expected
                    for observed, expected in zip(predictions, full_predictions)
                ]
                cosine.append(_cosine(coefficients, full_coefficients))
                comparable_signs = [
                    (left, right)
                    for left, right in zip(coefficients, full_coefficients)
                    if abs(left) > 1e-15 or abs(right) > 1e-15
                ]
                sign_agreement.append(
                    1.0
                    if not comparable_signs
                    else sum((left >= 0.0) == (right >= 0.0) for left, right in comparable_signs)
                    / len(comparable_signs)
                )
                prediction_correlation.append(
                    _pearson(predictions, full_predictions)
                )
                prediction_rmse.append(
                    math.sqrt(math.fsum(value * value for value in differences) / len(differences))
                )
                prediction_mae.append(
                    math.fsum(abs(value) for value in differences) / len(differences)
                )
            points[str(size)] = {
                "issue_count": size,
                "replicate_count": repeats,
                "raw_coefficient_cosine_with_full_fit": _metric_summary(cosine),
                "raw_coefficient_sign_agreement_with_full_fit": _summary(
                    sign_agreement
                ),
                "full_record_prediction_pearson_with_full_fit": _metric_summary(
                    prediction_correlation
                ),
                "full_record_prediction_rmse_from_full_fit": _summary(
                    prediction_rmse
                ),
                "full_record_prediction_mean_absolute_difference": _summary(
                    prediction_mae
                ),
            }
        models[model_name] = {
            "feature_names": feature_names,
            "eligible_issue_count": len(records),
            "repository_count": len({row.repo for row in sampling_rows}),
            "points": points,
        }
    return {
        "status": "available",
        "scope": "coefficient_refits_conditioned_on_the_frozen_full_fit_feature_construction",
        "target": "primary_effect_real_evidence_minus_token_matched_placebo",
        "models": models,
    }


def build_stability_receipt(
    rows: Sequence[IssueRow],
    fit: Mapping[str, Any],
    input_receipt: Mapping[str, Any],
) -> dict[str, Any]:
    if not rows or {row.split for row in rows} != {"fit"}:
        raise CalibrationError("calibration stability accepts FIT rows only")
    identity = (rows[0].model_key, rows[0].regime_sha256, rows[0].stratum)
    if any((row.model_key, row.regime_sha256, row.stratum) != identity for row in rows):
        raise CalibrationError("stability input mixes models, regimes, or strata")
    expected = (
        fit["top"].get("model_key"),
        fit["top"].get("regime_sha256"),
        fit["top"].get("menu_construction_stratum"),
    )
    if identity != expected:
        raise CalibrationError("stability rows differ from the FIT calibration identity")
    return {
        "schema_version": SCHEMA_VERSION,
        "artifact_type": "fit_only_calibration_stability_diagnostics",
        "status": "complete",
        "model_key": identity[0],
        "regime_sha256": identity[1],
        "menu_construction_stratum": identity[2],
        "fit_issue_count": len(rows),
        "fit_input_receipt_sha256": object_sha256(dict(input_receipt)),
        "fit_calibration_artifact_sha256": fit["top"]["artifact_sha256"],
        "fit_calibration_directory": fit["directory"],
        "design": {
            "seed": SEED,
            "replicates_per_nonfull_size": REPLICATES,
            "requested_issue_counts": list(REQUESTED_SIZES),
            "sampling_unit": "whole_issue",
            "sampling": "without_replacement_within_repository_strata",
            "deployment_selection_or_tuning_performed": False,
        },
        "reference_stability": _reference_stability(rows, fit),
        "frozen_score_threshold_stability": _threshold_stability(rows, fit),
        "ridge_coefficient_stability": _coefficient_stability(rows, fit),
        "protocol_path": str(PLAN_PATH),
        "protocol_file_sha256": file_sha256(PLAN_PATH),
        "implementation_file_sha256": file_sha256(Path(__file__)),
        "dev_accessed": False,
        "test_accessed": False,
        "diagnostic_only": True,
        "deployment_artifacts_modified": False,
    }


def write_stability_receipt(path: Path, body: Mapping[str, Any]) -> dict[str, Any]:
    path = Path(path).resolve()
    if path.exists():
        existing = verify_sealed(json.loads(path.read_text()), schema=SCHEMA_VERSION)
        projection = {
            key: value for key, value in existing.items() if key != "artifact_sha256"
        }
        if object_sha256(projection) != object_sha256(dict(body)):
            raise FileExistsError(f"stability artifact differs: {path}")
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
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows, input_receipt = load_issue_rows(
        catalog_path=args.catalog,
        actor_root=args.actor_root,
        evaluation_root=args.evaluation_root,
        diagnostics_root=args.diagnostics_root,
        split="fit",
        model_key=args.model,
        stratum=args.stratum,
    )
    fit = load_fit_calibration(args.fit_dir)
    body = build_stability_receipt(rows, fit, input_receipt)
    result = write_stability_receipt(args.output, body)
    print(
        json.dumps(
            {
                "model_key": result["model_key"],
                "status": result["status"],
                "artifact_sha256": result["artifact_sha256"],
                "output": str(Path(args.output).resolve()),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
