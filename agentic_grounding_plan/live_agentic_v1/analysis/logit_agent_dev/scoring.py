"""Apply FIT-frozen scores and branch models to held-out DEV records."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Mapping, Sequence

from ...calibration.pipeline import canonical_ces, predict_ridge
from ..literature_controllers.metrics import (
    conformal_quantile,
    know_no_prediction_set,
)
from ..logit_agent_fit.initial_state import DIRECT_METHODS


def enrich_ces(
    records: Sequence[Mapping[str, Any]], fit_artifact: Mapping[str, Any]
) -> list[dict[str, Any]]:
    references = fit_artifact["q1_preinspection_reliability"]["references"]
    unsup = references["ces_unsup"][
        "sorted_full_fit_reference_token_entropies_nats"
    ]
    action = references["ces_action"][
        "sorted_full_fit_reference_token_entropies_nats"
    ]
    if not unsup or not action:
        raise ValueError("FIT CES reference is unexpectedly empty")
    enriched: list[dict[str, Any]] = []
    for source in records:
        row = dict(source)
        row["ces_unsup"] = float(canonical_ces(row["entropy_trace"], unsup)["ces"])
        row["ces_inverse"] = 1.0 - row["ces_unsup"]
        row["ces_action"] = float(canonical_ces(row["entropy_trace"], action)["ces"])
        enriched.append(row)
    return enriched


def initial_score_maps(
    records: Sequence[Mapping[str, Any]], fit_artifact: Mapping[str, Any]
) -> dict[str, dict[str, float]]:
    q1 = fit_artifact["q1_preinspection_reliability"]
    scores: dict[str, dict[str, float]] = {}
    for method_id in q1["standalone_methods"]:
        if method_id in {"ces_unsup", "ces_inverse", "ces_action"}:
            field = method_id
        else:
            field = DIRECT_METHODS[method_id][0]
        scores[method_id] = {
            str(row["task_id"]): float(row[field]) for row in records
        }
    for method_id, method in q1["learned_methods"].items():
        model = method["full_fit_model"]
        scores[method_id] = {
            str(row["task_id"]): float(predict_ridge(model, row)) for row in records
        }
    scores["jev_inverse_pmax"] = {
        str(row["task_id"]): 1.0 - float(row["choice_max_probability"])
        for row in records
    }
    return scores


def know_no_policy(
    fit_records: Sequence[Mapping[str, Any]],
    dev_path_probabilities: Mapping[str, Mapping[str, float]],
    *,
    alpha: float = 0.10,
) -> dict[str, Any]:
    calibration = conformal_quantile(
        [1.0 - float(row["initial_gold_mass"]) for row in fit_records],
        alpha=alpha,
    )
    sets = {
        task_id: know_no_prediction_set(probabilities, qhat=float(calibration["qhat"]))
        for task_id, probabilities in dev_path_probabilities.items()
    }
    return {
        "calibration": calibration,
        "prediction_sets": {key: list(value) for key, value in sets.items()},
        "triggered_ids": {key for key, value in sets.items() if len(value) != 1},
        "scores": {key: float(len(value)) for key, value in sets.items()},
        "mean_set_size": sum(len(value) for value in sets.values()) / len(sets),
        "empty_set_count": sum(not value for value in sets.values()),
        "singleton_set_count": sum(len(value) == 1 for value in sets.values()),
    }


def branch_predictions(
    records: Sequence[Mapping[str, Any]], model: Mapping[str, Any]
) -> dict[str, float]:
    return {
        str(row["record_id"]): float(predict_ridge(model, row)) for row in records
    }


def select_by_scores(
    records: Sequence[Mapping[str, Any]], scores: Mapping[str, float]
) -> dict[str, Mapping[str, Any]]:
    by_task: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in records:
        by_task[str(row["task_id"])].append(row)
    selected: dict[str, Mapping[str, Any]] = {}
    for task_id, rows in by_task.items():
        if len(rows) != 5:
            raise ValueError(f"{task_id} does not have five candidate branches")
        selected[task_id] = max(
            rows,
            key=lambda row: (
                float(scores[str(row["record_id"])]),
                -int(row["candidate_index"]),
            ),
        )
    return selected


def select_fixed(
    records: Sequence[Mapping[str, Any]], rule: str
) -> dict[str, Mapping[str, Any]]:
    by_task: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in records:
        by_task[str(row["task_id"])].append(row)
    selected: dict[str, Mapping[str, Any]] = {}
    for task_id, rows in by_task.items():
        if len(rows) != 5:
            raise ValueError(f"{task_id} does not have five candidate branches")
        if rule == "initial_top1":
            candidates = [row for row in rows if int(row["candidate_rank"]) == 1]
        elif rule == "hash_random":
            candidates = [row for row in rows if bool(row["selected_by_hash_random"])]
        elif rule == "runner_up":
            candidates = [row for row in rows if bool(row["selected_by_runner_up_logit"])]
        elif rule == "least_likely":
            candidates = [
                row for row in rows if bool(row["selected_by_least_likely_logit"])
            ]
        else:
            raise ValueError(f"unknown fixed acquisition rule {rule}")
        if len(candidates) != 1:
            raise ValueError(f"{task_id}: {rule} selected {len(candidates)} branches")
        selected[task_id] = candidates[0]
    return selected
