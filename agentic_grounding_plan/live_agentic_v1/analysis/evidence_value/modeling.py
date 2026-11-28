"""Leakage-resistant model fitting and policy evaluation."""

from __future__ import annotations

from collections import defaultdict
import hashlib
import math
import random
from typing import Any, Mapping, Sequence

from ...calibration.pipeline import (
    fit_ridge,
    grouped_oof_predictions,
    predict_ridge,
)
from ..literature_controllers.metrics import roc_auc, spearman_correlation
from .datasets import require_features


RIDGE_ALPHA = 1.0
BOOTSTRAP_REPLICATES = 5000


def paired_exact_p(recoveries: int, harms: int) -> float:
    """Two-sided exact sign/McNemar probability for discordant outcomes."""

    discordant = int(recoveries) + int(harms)
    if discordant == 0:
        return 1.0
    smaller = min(int(recoveries), int(harms))
    lower = math.fsum(
        math.comb(discordant, index) * (0.5**discordant)
        for index in range(smaller + 1)
    )
    return min(1.0, 2.0 * lower)


def _percentile(values: Sequence[float], probability: float) -> float:
    ordered = sorted(float(value) for value in values)
    if not ordered:
        raise ValueError("cannot take a percentile of no values")
    position = probability * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def cluster_bootstrap_mean_ci(
    units: Sequence[Mapping[str, Any]],
    *,
    value_name: str,
    cluster_name: str = "repo",
    namespace: str,
    replicates: int = BOOTSTRAP_REPLICATES,
) -> dict[str, Any]:
    """Deterministic repository-cluster bootstrap for a mean effect."""

    by_cluster: dict[str, list[float]] = defaultdict(list)
    for unit in units:
        by_cluster[str(unit[cluster_name])].append(float(unit[value_name]))
    clusters = sorted(by_cluster)
    if len(clusters) < 2:
        return {
            "available": False,
            "reason": "fewer_than_two_repository_clusters",
            "cluster_count": len(clusters),
        }
    seed = int.from_bytes(hashlib.sha256(namespace.encode()).digest()[:8], "big")
    rng = random.Random(seed)
    samples: list[float] = []
    for _ in range(replicates):
        drawn = [rng.choice(clusters) for _ in clusters]
        values = [value for cluster in drawn for value in by_cluster[cluster]]
        samples.append(math.fsum(values) / len(values))
    return {
        "available": True,
        "cluster_count": len(clusters),
        "replicates": replicates,
        "seed": seed,
        "mean": math.fsum(float(unit[value_name]) for unit in units) / len(units),
        "ci95": [_percentile(samples, 0.025), _percentile(samples, 0.975)],
    }


def _percentage_points(receipt: Mapping[str, Any]) -> dict[str, Any]:
    converted = dict(receipt)
    if converted.get("available") is True:
        converted["mean"] = 100.0 * float(converted["mean"])
        converted["ci95"] = [100.0 * float(value) for value in converted["ci95"]]
    converted["scale"] = "percentage_points"
    return converted


def _diagnostics(
    records: Sequence[Mapping[str, Any]], predictions: Mapping[str, float]
) -> dict[str, Any]:
    scores = [float(predictions[str(record["record_id"])]) for record in records]
    secondary_benefit = [int(record["secondary_effect"]) > 0 for record in records]
    primary_benefit = [int(record["primary_effect"]) > 0 for record in records]
    harm = [int(record["secondary_effect"]) < 0 for record in records]
    return {
        "record_count": len(records),
        "score_min": min(scores),
        "score_max": max(scores),
        "score_mean": math.fsum(scores) / len(scores),
        "score_unique_count": len(set(scores)),
        "secondary_benefit_count": sum(secondary_benefit),
        "primary_benefit_count": sum(primary_benefit),
        "harm_count": sum(harm),
        "secondary_benefit_roc_auc": roc_auc(secondary_benefit, scores),
        "primary_benefit_roc_auc": roc_auc(primary_benefit, scores),
        "harm_roc_auc_using_negative_score": roc_auc(
            harm, [-value for value in scores]
        ),
        "secondary_mass_spearman": spearman_correlation(
            scores, [float(record["secondary_mass_effect"]) for record in records]
        ),
        "primary_mass_spearman": spearman_correlation(
            scores, [float(record["primary_mass_effect"]) for record in records]
        ),
    }


def one_branch_policy_summary(
    records: Sequence[Mapping[str, Any]],
    predictions: Mapping[str, float],
    *,
    threshold: float = 0.0,
    namespace: str,
) -> dict[str, Any]:
    """Use real evidence only when predicted net correctness change is positive."""

    units: list[dict[str, Any]] = []
    for record in records:
        record_id = str(record["record_id"])
        score = float(predictions[record_id])
        accept = score > threshold
        initial = int(record["initial_correct"])
        real = int(record["real_correct"])
        neutral = int(record["neutral_correct"])
        units.append(
            {
                "repo": str(record["repo"]),
                "accepted": accept,
                "uplift": (real - initial) if accept else 0,
                "information_specific_uplift": (real - neutral) if accept else 0,
                "mass_uplift": (
                    float(record["real_mass"]) - float(record["initial_mass"])
                    if accept
                    else 0.0
                ),
                "initial": initial,
                "policy": real if accept else initial,
                "neutral_policy": neutral if accept else initial,
            }
        )
    count = len(units)
    baseline_correct = sum(unit["initial"] for unit in units)
    policy_correct = sum(unit["policy"] for unit in units)
    neutral_policy_correct = sum(unit["neutral_policy"] for unit in units)
    recoveries = sum(unit["uplift"] > 0 for unit in units)
    harms = sum(unit["uplift"] < 0 for unit in units)
    return {
        "decision_rule": f"accept real evidence when predicted value > {threshold:g}",
        "threshold": threshold,
        "issue_count": count,
        "trigger_count": sum(unit["accepted"] for unit in units),
        "trigger_fraction": sum(unit["accepted"] for unit in units) / count,
        "baseline_correct_count": baseline_correct,
        "baseline_accuracy": baseline_correct / count,
        "policy_correct_count": policy_correct,
        "policy_accuracy": policy_correct / count,
        "uplift_correct_count": policy_correct - baseline_correct,
        "uplift_percentage_points": 100.0
        * (policy_correct - baseline_correct)
        / count,
        "neutral_control_policy_correct_count": neutral_policy_correct,
        "information_specific_correct_count": policy_correct
        - neutral_policy_correct,
        "recovery_count": recoveries,
        "harm_count": harms,
        "paired_exact_p": paired_exact_p(recoveries, harms),
        "secondary_mass_increment": math.fsum(unit["mass_uplift"] for unit in units),
        "cluster_bootstrap_uplift_percentage_points": _percentage_points(
            cluster_bootstrap_mean_ci(
                units,
                value_name="uplift",
                namespace=f"{namespace}:accuracy",
            )
        ),
        "cluster_bootstrap_information_specific_percentage_points": _percentage_points(
            cluster_bootstrap_mean_ci(
                units,
                value_name="information_specific_uplift",
                namespace=f"{namespace}:information",
            )
        ),
    }


def _fit_prediction_model(
    fit_records: Sequence[Mapping[str, Any]],
    dev_records: Sequence[Mapping[str, Any]],
    *,
    feature_names: Sequence[str],
    target_name: str,
) -> tuple[dict[str, float], dict[str, float], dict[str, Any]]:
    require_features(fit_records, feature_names)
    require_features(dev_records, feature_names)
    oof, folds = grouped_oof_predictions(
        fit_records,
        feature_names,
        target_name,
        group_name="repo",
        id_name="record_id",
        alpha=RIDGE_ALPHA,
    )
    model = fit_ridge(
        fit_records, feature_names, target_name, alpha=RIDGE_ALPHA
    )
    dev_predictions = {
        str(record["record_id"]): predict_ridge(model, record)
        for record in dev_records
    }
    return oof, dev_predictions, {
        "feature_names": list(feature_names),
        "target_name": target_name,
        "ridge_alpha": RIDGE_ALPHA,
        "grouped_oof_folds": folds,
        "full_fit_model": model,
    }


def fit_to_dev_suite(
    fit_records: Sequence[Mapping[str, Any]],
    dev_records: Sequence[Mapping[str, Any]],
    *,
    feature_sets: Mapping[str, Sequence[str]],
    model_key: str,
) -> dict[str, Any]:
    """Fit only on FIT and evaluate a frozen expected-value rule on DEV."""

    methods: dict[str, Any] = {}
    for method_name, feature_names in feature_sets.items():
        targets: dict[str, Any] = {}
        fit_predictions_by_target: dict[str, dict[str, float]] = {}
        dev_predictions_by_target: dict[str, dict[str, float]] = {}
        for target_name in ("secondary_effect", "primary_effect"):
            fit_oof, dev_predictions, receipt = _fit_prediction_model(
                fit_records,
                dev_records,
                feature_names=feature_names,
                target_name=target_name,
            )
            target_key = (
                "agent_value" if target_name == "secondary_effect" else "information_value"
            )
            fit_predictions_by_target[target_name] = fit_oof
            dev_predictions_by_target[target_name] = dev_predictions
            targets[target_key] = {
                "model_receipt": receipt,
                "fit_grouped_oof_diagnostics": _diagnostics(fit_records, fit_oof),
                "dev_diagnostics": _diagnostics(dev_records, dev_predictions),
                "dev_policy": one_branch_policy_summary(
                    dev_records,
                    dev_predictions,
                    namespace=f"legacy:{model_key}:{method_name}:{target_name}",
                ),
            }
        fit_dual = {
            record_id: min(
                fit_predictions_by_target["secondary_effect"][record_id],
                fit_predictions_by_target["primary_effect"][record_id],
            )
            for record_id in fit_predictions_by_target["secondary_effect"]
        }
        dev_dual = {
            record_id: min(
                dev_predictions_by_target["secondary_effect"][record_id],
                dev_predictions_by_target["primary_effect"][record_id],
            )
            for record_id in dev_predictions_by_target["secondary_effect"]
        }
        methods[method_name] = {
            "feature_names": list(feature_names),
            "targets": targets,
            "dual_gate": {
                "rule": (
                    "accept only when both the fitted real-minus-initial value and "
                    "the fitted real-minus-neutral value are positive"
                ),
                "fit_grouped_oof_diagnostics": _diagnostics(
                    fit_records, fit_dual
                ),
                "dev_diagnostics": _diagnostics(dev_records, dev_dual),
                "dev_policy": one_branch_policy_summary(
                    dev_records,
                    dev_dual,
                    namespace=f"legacy:{model_key}:{method_name}:dual-gate",
                ),
            },
        }
    return methods


def fit_to_dev_cross_gate(
    fit_records: Sequence[Mapping[str, Any]],
    dev_records: Sequence[Mapping[str, Any]],
    *,
    agent_feature_names: Sequence[str],
    information_feature_names: Sequence[str],
    model_key: str,
    method_name: str,
) -> dict[str, Any]:
    """Fit distinct agent-value and factual-information gates on FIT."""

    agent_fit, agent_dev, agent_receipt = _fit_prediction_model(
        fit_records,
        dev_records,
        feature_names=agent_feature_names,
        target_name="secondary_effect",
    )
    information_fit, information_dev, information_receipt = _fit_prediction_model(
        fit_records,
        dev_records,
        feature_names=information_feature_names,
        target_name="primary_effect",
    )
    fit_dual = {
        record_id: min(agent_fit[record_id], information_fit[record_id])
        for record_id in agent_fit
    }
    dev_dual = {
        record_id: min(agent_dev[record_id], information_dev[record_id])
        for record_id in agent_dev
    }
    return {
        "rule": (
            "accept only when a post-read agent-value model predicts improvement "
            "over the initial decision and a paired-contrast model predicts "
            "improvement over the neutral control"
        ),
        "agent_value_model": agent_receipt,
        "information_value_model": information_receipt,
        "fit_grouped_oof_diagnostics": _diagnostics(fit_records, fit_dual),
        "dev_diagnostics": _diagnostics(dev_records, dev_dual),
        "dev_policy": one_branch_policy_summary(
            dev_records,
            dev_dual,
            namespace=f"legacy:{model_key}:{method_name}:cross-gate",
        ),
    }


def scalar_diagnostics(
    records: Sequence[Mapping[str, Any]], feature_names: Sequence[str]
) -> dict[str, Any]:
    """Report each fixed score without selecting a favorable threshold."""

    results: dict[str, Any] = {}
    for name in feature_names:
        require_features(records, (name,))
        predictions = {
            str(record["record_id"]): float(record[name]) for record in records
        }
        results[name] = _diagnostics(records, predictions)
    return results


def _by_task(
    records: Sequence[Mapping[str, Any]], predictions: Mapping[str, float]
) -> dict[str, list[tuple[Mapping[str, Any], float]]]:
    tasks: dict[str, list[tuple[Mapping[str, Any], float]]] = defaultdict(list)
    for record in records:
        tasks[str(record["task_id"])].append(
            (record, float(predictions[str(record["record_id"])]))
        )
    if any(len(rows) != 5 for rows in tasks.values()):
        raise ValueError("expanded policy requires exactly five branches per task")
    return tasks


def expanded_policy_summary(
    records: Sequence[Mapping[str, Any]],
    accept_predictions: Mapping[str, float],
    *,
    budget: int,
    namespace: str,
    order_predictions: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Simulate up to ``budget`` saved inspections and retain the best score.

    The branches are independent one-read counterfactuals, not a claimed live
    multi-turn trace.  With ``budget=1`` this is an exact one-read policy.
    Larger budgets are an offline headroom diagnostic.
    """

    if not 1 <= budget <= 5:
        raise ValueError("expanded inspection budget must be in [1, 5]")
    tasks = _by_task(records, accept_predictions)
    units: list[dict[str, Any]] = []
    inspected_gold = 0
    for task_id, rows in tasks.items():
        if order_predictions is None:
            ordered = sorted(rows, key=lambda item: int(item[0]["candidate_rank"]))
            order_rule = "descending initial action probability"
        else:
            ordered = sorted(
                rows,
                key=lambda item: (
                    -float(order_predictions[str(item[0]["record_id"])]),
                    int(item[0]["candidate_index"]),
                ),
            )
            order_rule = "descending separately fitted acquisition score"
        inspected = ordered[:budget]
        inspected_gold += int(
            any(bool(record["inspected_canonical_path"]) for record, _ in inspected)
        )
        selected, selected_score = max(
            inspected,
            key=lambda item: (
                item[1],
                -int(item[0]["candidate_index"]),
            ),
        )
        accept = selected_score > 0.0
        initial = int(selected["initial_correct"])
        real = int(selected["real_correct"])
        neutral = int(selected["neutral_correct"])
        units.append(
            {
                "task_id": task_id,
                "repo": str(selected["repo"]),
                "accepted": accept,
                "uplift": (real - initial) if accept else 0,
                "information_specific_uplift": (real - neutral) if accept else 0,
                "initial": initial,
                "policy": real if accept else initial,
                "neutral_policy": neutral if accept else initial,
            }
        )
    count = len(units)
    baseline = sum(unit["initial"] for unit in units)
    policy = sum(unit["policy"] for unit in units)
    neutral_policy = sum(unit["neutral_policy"] for unit in units)
    recoveries = sum(unit["uplift"] > 0 for unit in units)
    harms = sum(unit["uplift"] < 0 for unit in units)
    return {
        "task_count": count,
        "inspection_budget": budget,
        "order_rule": order_rule,
        "selection_rule": "among inspected branches, accept the largest predicted value only if positive",
        "trigger_count": sum(unit["accepted"] for unit in units),
        "trigger_fraction": sum(unit["accepted"] for unit in units) / count,
        "canonical_file_inspected_count": inspected_gold,
        "canonical_file_inspected_fraction": inspected_gold / count,
        "baseline_correct_count": baseline,
        "baseline_accuracy": baseline / count,
        "policy_correct_count": policy,
        "policy_accuracy": policy / count,
        "uplift_correct_count": policy - baseline,
        "uplift_percentage_points": 100.0 * (policy - baseline) / count,
        "neutral_control_policy_correct_count": neutral_policy,
        "information_specific_correct_count": policy - neutral_policy,
        "recovery_count": recoveries,
        "harm_count": harms,
        "paired_exact_p": paired_exact_p(recoveries, harms),
        "cluster_bootstrap_uplift_percentage_points": _percentage_points(
            cluster_bootstrap_mean_ci(
                units,
                value_name="uplift",
                namespace=f"{namespace}:accuracy",
            )
        ),
    }


def expanded_oof_suite(
    records: Sequence[Mapping[str, Any]],
    *,
    feature_sets: Mapping[str, Sequence[str]],
    model_key: str,
) -> dict[str, Any]:
    """Repository-held-out analysis of the five saved branches per task."""

    predictions_by_method: dict[str, dict[str, float]] = {}
    information_predictions_by_method: dict[str, dict[str, float]] = {}
    dual_predictions_by_method: dict[str, dict[str, float]] = {}
    methods: dict[str, Any] = {}
    for method_name, feature_names in feature_sets.items():
        require_features(records, feature_names)
        target_models: dict[str, Any] = {}
        target_predictions: dict[str, dict[str, float]] = {}
        for target_name in ("secondary_effect", "primary_effect"):
            predictions, folds = grouped_oof_predictions(
                records,
                feature_names,
                target_name,
                group_name="repo",
                id_name="record_id",
                alpha=RIDGE_ALPHA,
            )
            target_predictions[target_name] = predictions
            target_models[target_name] = {
                "target_name": target_name,
                "ridge_alpha": RIDGE_ALPHA,
                "grouped_oof_folds": folds,
                "full_fit_model": fit_ridge(
                    records,
                    feature_names,
                    target_name,
                    alpha=RIDGE_ALPHA,
                ),
                "branch_diagnostics": _diagnostics(records, predictions),
            }
        predictions = target_predictions["secondary_effect"]
        information_predictions = target_predictions["primary_effect"]
        dual_predictions = {
            record_id: min(predictions[record_id], information_predictions[record_id])
            for record_id in predictions
        }
        predictions_by_method[method_name] = predictions
        information_predictions_by_method[method_name] = information_predictions
        dual_predictions_by_method[method_name] = dual_predictions
        methods[method_name] = {
            "feature_names": list(feature_names),
            "target_models": target_models,
            "grouped_oof_predictions": {
                "agent_value": predictions,
                "information_value": information_predictions,
                "dual_gate": dual_predictions,
            },
            # Backward-compatible aliases keep the agent-value result easy to
            # inspect in tables and existing reporting snippets.
            "target_name": "secondary_effect",
            "ridge_alpha": RIDGE_ALPHA,
            "grouped_oof_folds": target_models["secondary_effect"][
                "grouped_oof_folds"
            ],
            "full_fit_model": target_models["secondary_effect"]["full_fit_model"],
            "branch_diagnostics": _diagnostics(records, predictions),
            "initial_rank_order_policies": {
                f"budget_{budget}": expanded_policy_summary(
                    records,
                    predictions,
                    budget=budget,
                    namespace=f"expanded:{model_key}:{method_name}:rank:{budget}",
                )
                for budget in range(1, 6)
            },
            "model_ranked_one_read": expanded_policy_summary(
                records,
                predictions,
                budget=1,
                order_predictions=predictions,
                namespace=f"expanded:{model_key}:{method_name}:model-ranked:1",
            ),
            "information_value": {
                "branch_diagnostics": _diagnostics(
                    records, information_predictions
                ),
                "initial_rank_order_policies": {
                    f"budget_{budget}": expanded_policy_summary(
                        records,
                        information_predictions,
                        budget=budget,
                        namespace=(
                            f"expanded:{model_key}:{method_name}:information:{budget}"
                        ),
                    )
                    for budget in range(1, 6)
                },
            },
            "dual_gate": {
                "rule": (
                    "accept only when both the fitted real-minus-initial value and "
                    "the fitted real-minus-neutral value are positive"
                ),
                "branch_diagnostics": _diagnostics(records, dual_predictions),
                "initial_rank_order_policies": {
                    f"budget_{budget}": expanded_policy_summary(
                        records,
                        dual_predictions,
                        budget=budget,
                        namespace=(
                            f"expanded:{model_key}:{method_name}:dual:{budget}"
                        ),
                    )
                    for budget in range(1, 6)
                },
            },
        }

    two_stage: dict[str, Any] = {}
    for acquisition_name in (
        "pre_action_logits",
        "pre_context",
        "pre_context_plus_action_logits",
    ):
        if acquisition_name not in predictions_by_method:
            continue
        for acceptance_name in (
            "paired_switch_lve",
            "paired_evidence_contrast",
            "combined_logits",
        ):
            if acceptance_name not in predictions_by_method:
                continue
            key = f"{acquisition_name}__then__{acceptance_name}"
            two_stage[key] = {
                f"budget_{budget}": expanded_policy_summary(
                    records,
                    predictions_by_method[acceptance_name],
                    budget=budget,
                    order_predictions=predictions_by_method[acquisition_name],
                    namespace=f"expanded:{model_key}:{key}:{budget}",
                )
                for budget in range(1, 6)
            }
            dual_key = f"{acquisition_name}__then__{acceptance_name}_dual_gate"
            two_stage[dual_key] = {
                f"budget_{budget}": expanded_policy_summary(
                    records,
                    dual_predictions_by_method[acceptance_name],
                    budget=budget,
                    order_predictions=predictions_by_method[acquisition_name],
                    namespace=f"expanded:{model_key}:{dual_key}:{budget}",
                )
                for budget in range(1, 6)
            }
    return {"methods": methods, "two_stage_policies": two_stage}


def expanded_oof_cross_gate(
    records: Sequence[Mapping[str, Any]],
    *,
    agent_feature_names: Sequence[str],
    information_feature_names: Sequence[str],
    model_key: str,
    method_name: str,
) -> dict[str, Any]:
    """Repository-held-out version of the distinct two-score gate."""

    require_features(records, agent_feature_names)
    require_features(records, information_feature_names)
    agent_predictions, agent_folds = grouped_oof_predictions(
        records,
        agent_feature_names,
        "secondary_effect",
        group_name="repo",
        id_name="record_id",
        alpha=RIDGE_ALPHA,
    )
    information_predictions, information_folds = grouped_oof_predictions(
        records,
        information_feature_names,
        "primary_effect",
        group_name="repo",
        id_name="record_id",
        alpha=RIDGE_ALPHA,
    )
    dual_predictions = {
        record_id: min(agent_predictions[record_id], information_predictions[record_id])
        for record_id in agent_predictions
    }
    return {
        "rule": (
            "accept only when the post-read agent-value prediction and the "
            "paired factual-information prediction are both positive"
        ),
        "agent_feature_names": list(agent_feature_names),
        "information_feature_names": list(information_feature_names),
        "agent_grouped_oof_folds": agent_folds,
        "information_grouped_oof_folds": information_folds,
        "agent_full_fit_model": fit_ridge(
            records,
            agent_feature_names,
            "secondary_effect",
            alpha=RIDGE_ALPHA,
        ),
        "information_full_fit_model": fit_ridge(
            records,
            information_feature_names,
            "primary_effect",
            alpha=RIDGE_ALPHA,
        ),
        "grouped_oof_predictions": dual_predictions,
        "branch_diagnostics": _diagnostics(records, dual_predictions),
        "initial_rank_order_policies": {
            f"budget_{budget}": expanded_policy_summary(
                records,
                dual_predictions,
                budget=budget,
                namespace=f"expanded:{model_key}:{method_name}:cross:{budget}",
            )
            for budget in range(1, 6)
        },
    }


def expanded_baselines(records: Sequence[Mapping[str, Any]], *, model_key: str) -> dict[str, Any]:
    """Fixed top-one and unattainable oracle references for expanded FIT."""

    tasks: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for record in records:
        tasks[str(record["task_id"])].append(record)
    baseline = 0
    top1_real = 0
    top1_neutral = 0
    hash_random_real = 0
    hash_random_neutral = 0
    runner_up_real = 0
    least_likely_real = 0
    any_real = 0
    any_neutral = 0
    best_branch_with_initial = 0
    for rows in tasks.values():
        if len(rows) != 5:
            raise ValueError("expanded baseline requires five branches per task")
        initial = int(rows[0]["initial_correct"])
        top1 = next(row for row in rows if int(row["candidate_rank"]) == 1)
        hash_random = next(row for row in rows if bool(row["selected_by_hash_random"]))
        runner_up = next(row for row in rows if bool(row["selected_by_runner_up_logit"]))
        least_likely = next(
            row for row in rows if bool(row["selected_by_least_likely_logit"])
        )
        baseline += initial
        top1_real += int(top1["real_correct"])
        top1_neutral += int(top1["neutral_correct"])
        hash_random_real += int(hash_random["real_correct"])
        hash_random_neutral += int(hash_random["neutral_correct"])
        runner_up_real += int(runner_up["real_correct"])
        least_likely_real += int(least_likely["real_correct"])
        any_real += int(any(int(row["real_correct"]) for row in rows))
        any_neutral += int(any(int(row["neutral_correct"]) for row in rows))
        best_branch_with_initial += int(
            bool(initial) or any(int(row["real_correct"]) for row in rows)
        )
    count = len(tasks)
    return {
        "task_count": count,
        "initial_correct_count": baseline,
        "initial_accuracy": baseline / count,
        "always_read_top1_real_correct_count": top1_real,
        "always_read_top1_real_accuracy": top1_real / count,
        "always_read_top1_uplift_percentage_points": 100.0
        * (top1_real - baseline)
        / count,
        "top1_information_specific_correct_count": top1_real - top1_neutral,
        "hash_random_real_correct_count": hash_random_real,
        "hash_random_real_accuracy": hash_random_real / count,
        "hash_random_uplift_percentage_points": 100.0
        * (hash_random_real - baseline)
        / count,
        "hash_random_information_specific_correct_count": hash_random_real
        - hash_random_neutral,
        "runner_up_real_correct_count": runner_up_real,
        "runner_up_real_accuracy": runner_up_real / count,
        "least_likely_real_correct_count": least_likely_real,
        "least_likely_real_accuracy": least_likely_real / count,
        "any_real_branch_correct_count": any_real,
        "any_real_branch_correct_accuracy": any_real / count,
        "any_neutral_branch_correct_count": any_neutral,
        "oracle_choose_initial_or_any_real_correct_count": best_branch_with_initial,
        "oracle_choose_initial_or_any_real_accuracy": best_branch_with_initial / count,
        "oracle_note": "outcome-aware ceiling, not a deployable controller",
        "model_key": model_key,
    }
