"""Issue-level metrics for the prospective all-candidate DEV analysis.

The functions in this module operate on one row per software issue.  Tokens,
label rotations, and the five saved file branches never become independent
observations.  Repository-stratified bootstrap resamples use the frozen seed
and replicate count from ``LCPL_TEST_ANALYSIS_PLAN.md``.
"""

from __future__ import annotations

from collections import defaultdict
import hashlib
import math
import random
from typing import Any, Mapping, Sequence

from ...core.artifacts import object_sha256
from ..literature_controllers.metrics import roc_auc


BOOTSTRAP_SEED = 20261122
BOOTSTRAP_REPLICATES = 10_000
RANDOM_POLICY_NAMESPACE = "lcpl-budget-matched-random-evidence-v1"


def average_precision(labels: Sequence[int | bool], scores: Sequence[float]) -> float | None:
    """Threshold-grouped, non-interpolated average precision."""

    if len(labels) != len(scores) or not labels:
        raise ValueError("average-precision inputs must be nonempty and aligned")
    positive_count = sum(bool(label) for label in labels)
    if positive_count == 0:
        return None
    grouped: dict[float, list[int]] = {}
    for label, score in zip(labels, scores):
        bucket = grouped.setdefault(float(score), [0, 0])
        bucket[0] += int(bool(label))
        bucket[1] += int(not bool(label))
    true_positive = 0
    false_positive = 0
    previous_recall = 0.0
    area = 0.0
    for score in sorted(grouped, reverse=True):
        positives, negatives = grouped[score]
        true_positive += positives
        false_positive += negatives
        recall = true_positive / positive_count
        precision = true_positive / (true_positive + false_positive)
        area += (recall - previous_recall) * precision
        previous_recall = recall
    return area


def ranking_diagnostics(
    records: Sequence[Mapping[str, Any]], scores: Mapping[str, float]
) -> dict[str, Any]:
    aligned = [row for row in records if str(row["task_id"]) in scores]
    values = [float(scores[str(row["task_id"])]) for row in aligned]
    labels = [int(row["initial_error"]) for row in aligned]
    if not aligned:
        return {
            "scoreable_issue_count": 0,
            "initial_error_count": 0,
            "initial_error_roc_auc": None,
            "initial_error_average_precision": None,
        }
    return {
        "scoreable_issue_count": len(aligned),
        "initial_error_count": sum(labels),
        "initial_error_prevalence": sum(labels) / len(labels),
        "initial_error_roc_auc": roc_auc(labels, values),
        "initial_error_average_precision": average_precision(labels, values),
        "score_min": min(values),
        "score_max": max(values),
        "score_unique_count": len(set(values)),
    }


def top_k_ids(scores: Mapping[str, float], count: int) -> set[str]:
    """Select largest scores with task ID as the frozen exact-tie break."""

    if count < 0 or count > len(scores):
        raise ValueError("top-k count is outside the score map")
    ordered = sorted(scores, key=lambda task_id: (-float(scores[task_id]), task_id))
    return set(ordered[:count])


def deterministic_random_ids(
    task_ids: Sequence[str], *, model_key: str, count: int
) -> set[str]:
    if count < 0 or count > len(task_ids):
        raise ValueError("random-control count is outside the task set")
    ordered = sorted(
        (str(task_id) for task_id in task_ids),
        key=lambda task_id: hashlib.sha256(
            f"{RANDOM_POLICY_NAMESPACE}|{model_key}|expanded-dev|{count}|{task_id}".encode()
        ).hexdigest(),
    )
    return set(ordered[:count])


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


def repository_stratified_ci(
    units: Sequence[Mapping[str, Any]], *, value_name: str
) -> dict[str, Any]:
    """Fixed-repository task bootstrap for an issue-level mean effect."""

    by_repo: dict[str, list[float]] = defaultdict(list)
    for unit in units:
        by_repo[str(unit["repo"])].append(float(unit[value_name]))
    rng = random.Random(BOOTSTRAP_SEED)
    replicates: list[float] = []
    for _ in range(BOOTSTRAP_REPLICATES):
        sample: list[float] = []
        for repo in sorted(by_repo):
            values = by_repo[repo]
            sample.extend(values[rng.randrange(len(values))] for _ in values)
        replicates.append(100.0 * math.fsum(sample) / len(sample))
    point = 100.0 * math.fsum(float(unit[value_name]) for unit in units) / len(units)
    return {
        "point_percentage_points": point,
        "ci95_percentage_points": [
            _percentile(replicates, 0.025),
            _percentile(replicates, 0.975),
        ],
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "strata": "repository",
    }


def policy_summary(
    selected_by_task: Mapping[str, Mapping[str, Any]],
    *,
    inspected_ids: set[str],
    accepted_ids: set[str],
    with_ci: bool = True,
) -> dict[str, Any]:
    """Evaluate one frozen inspection and acceptance schedule.

    ``selected_by_task`` fixes the acquisition rule.  ``inspected_ids`` fixes
    the inspection budget, while ``accepted_ids`` says which saved revisions
    replace the initial answer.  The matched-neutral policy uses the identical
    acquisition, inspection, and acceptance schedule.
    """

    task_ids = set(selected_by_task)
    if not accepted_ids.issubset(inspected_ids) or not inspected_ids.issubset(task_ids):
        raise ValueError("policy schedule contains an unknown or uninspected task")
    units: list[dict[str, Any]] = []
    for task_id in sorted(selected_by_task):
        row = selected_by_task[task_id]
        initial = int(row["initial_correct"])
        accepted = task_id in accepted_ids
        real = int(row["real_correct"]) if accepted else initial
        neutral = int(row["neutral_correct"]) if accepted else initial
        units.append(
            {
                "task_id": task_id,
                "repo": str(row["repo"]),
                "initial": initial,
                "real_policy": real,
                "neutral_policy": neutral,
                "uplift": real - initial,
                "information_specific_uplift": real - neutral,
                "inspected": task_id in inspected_ids,
                "accepted": accepted,
            }
        )
    count = len(units)
    baseline = sum(unit["initial"] for unit in units)
    real_correct = sum(unit["real_policy"] for unit in units)
    neutral_correct = sum(unit["neutral_policy"] for unit in units)
    recoveries = sum(unit["uplift"] > 0 for unit in units)
    harms = sum(unit["uplift"] < 0 for unit in units)
    repo_effects: dict[str, dict[str, int]] = {}
    for repo in sorted({str(unit["repo"]) for unit in units}):
        rows = [unit for unit in units if unit["repo"] == repo]
        repo_effects[repo] = {
            "issue_count": len(rows),
            "inspected_count": sum(bool(unit["inspected"]) for unit in rows),
            "accepted_count": sum(bool(unit["accepted"]) for unit in rows),
            "uplift_correct_count": sum(int(unit["uplift"]) for unit in rows),
            "information_specific_correct_count": sum(
                int(unit["information_specific_uplift"]) for unit in rows
            ),
        }
    result = {
        "task_count": count,
        "inspection_count": len(inspected_ids),
        "accepted_revision_count": len(accepted_ids),
        "baseline_correct_count": baseline,
        "baseline_accuracy": baseline / count,
        "real_policy_correct_count": real_correct,
        "real_policy_accuracy": real_correct / count,
        "neutral_policy_correct_count": neutral_correct,
        "neutral_policy_accuracy": neutral_correct / count,
        "uplift_correct_count": real_correct - baseline,
        "uplift_percentage_points": 100.0 * (real_correct - baseline) / count,
        "information_specific_correct_count": real_correct - neutral_correct,
        "information_specific_percentage_points": 100.0
        * (real_correct - neutral_correct)
        / count,
        "recovery_count": recoveries,
        "harm_count": harms,
        "leave_one_repository_out_effects": repo_effects,
        "inspected_task_ids_sha256": object_sha256(sorted(inspected_ids)),
        "accepted_task_ids_sha256": object_sha256(sorted(accepted_ids)),
    }
    result["uplift_ci"] = (
        repository_stratified_ci(units, value_name="uplift") if with_ci else None
    )
    result["information_specific_ci"] = (
        repository_stratified_ci(units, value_name="information_specific_uplift")
        if with_ci
        else None
    )
    return result


def acquisition_summary(
    selected_by_task: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    task_ids = set(selected_by_task)
    result = policy_summary(
        selected_by_task, inspected_ids=task_ids, accepted_ids=task_ids
    )
    result["canonical_file_selected_count"] = sum(
        bool(row["inspected_canonical_path"]) for row in selected_by_task.values()
    )
    result["canonical_file_selected_fraction"] = (
        result["canonical_file_selected_count"] / result["task_count"]
    )
    return result


def constraint_receipt(
    summary: Mapping[str, Any],
    *,
    random_correct_count: int,
    fit_eligible: bool,
) -> dict[str, bool]:
    initially_correct_exposures = 0
    # Recover exposure and harm counts from the selected policy's repository
    # summaries are insufficient, so callers append these two fields before
    # invoking this helper.
    initially_correct_exposures = int(summary["initially_correct_exposures"])
    harm_count = int(summary["harm_count"])
    constraints = {
        "fit_construction_eligible": bool(fit_eligible),
        "minimum_trigger_count": int(summary["inspection_count"]) >= 15,
        "maximum_trigger_count": int(summary["inspection_count"]) <= 17,
        "minimum_initially_correct_exposures": initially_correct_exposures >= 5,
        "maximum_empirical_evidence_damage_rate": bool(
            initially_correct_exposures
            and harm_count / initially_correct_exposures <= 0.10
        ),
        "nonnegative_accuracy_vs_no_guidance": int(summary["uplift_correct_count"]) >= 0,
        "nonnegative_accuracy_vs_budget_matched_random": int(
            summary["real_policy_correct_count"]
        )
        >= int(random_correct_count),
        "nonnegative_accuracy_vs_token_matched_neutral": int(
            summary["information_specific_correct_count"]
        )
        >= 0,
    }
    return constraints
