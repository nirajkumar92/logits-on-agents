"""Descriptive error capture at fixed review budgets from sealed TEST scores.

The caller supplies only pre-decision scores and protected initial-error labels.
No score is fitted, threshold selected, or actor inference performed here.
Returned results contain aggregate counts only, never issue-level labels.
"""

from __future__ import annotations

import math
from typing import Mapping, Sequence

from .literature_controllers.metrics import roc_auc


BUDGET_FRACTIONS = (0.10, 0.20, 0.30)


def review_budget_summary(
    errors: Mapping[str, int],
    scores_by_method: Mapping[str, Mapping[str, float]],
    *,
    budgets: Sequence[float] = BUDGET_FRACTIONS,
) -> dict:
    """Rank each model's own issues and count errors in the top budget.

    Scores absent on an issue are ineligible and rank below every finite score.
    Ties are broken by task ID. This is a retrospective ranking curve, not an
    estimated deployment threshold or an observed human-review benefit.
    """
    if not errors or any(value not in (0, 1) for value in errors.values()):
        raise ValueError("Expected nonempty binary initial-error labels")
    task_ids = sorted(errors)
    n = len(task_ids)
    n_errors = sum(errors.values())
    if n_errors in (0, n):
        raise ValueError("Both correct and incorrect initial decisions are required")
    fractions = tuple(float(x) for x in budgets)
    if not fractions or any(not 0 < x < 1 for x in fractions):
        raise ValueError("Review budget fractions must lie strictly between zero and one")
    output = {
        "issue_count": n,
        "initial_error_count": n_errors,
        "initial_error_rate": n_errors / n,
        "budget_fractions": list(fractions),
        "methods": {},
    }
    for method, input_scores in scores_by_method.items():
        if set(input_scores) - set(task_ids):
            raise ValueError(f"{method}: scores for unknown issues")
        scores = {task: float(value) for task, value in input_scores.items()}
        if not scores or any(not math.isfinite(value) for value in scores.values()):
            raise ValueError(f"{method}: scores must be nonempty and finite")
        ranked = sorted(task_ids, key=lambda task: (-scores.get(task, -math.inf), task))
        scoreable = [task for task in task_ids if task in scores]
        scoreable_errors = sum(errors[task] for task in scoreable)
        auc = (
            roc_auc([errors[task] for task in scoreable],
                    [scores[task] for task in scoreable])
            if 0 < scoreable_errors < len(scoreable) else None
        )
        budget_rows = []
        for fraction in fractions:
            k = math.ceil(n * fraction)
            if k > len(scoreable):
                raise ValueError(f"{method}: {k} review slots exceed {len(scoreable)} scoreable issues")
            found = sum(errors[task] for task in ranked[:k])
            budget_rows.append({
                "nominal_fraction": fraction,
                "review_count": k,
                "actual_fraction": k / n,
                "errors_caught": found,
                "correct_decisions_flagged": k - found,
                "error_recall": found / n_errors,
                "alert_precision": found / k,
                "residual_error_rate": (n_errors - found) / (n - k),
                "expected_random_errors_caught": k * n_errors / n,
            })
        output["methods"][method] = {
            "scoreable_issue_count": len(scoreable),
            "scoreable_error_count": scoreable_errors,
            "scoreable_auroc": auc,
            "budgets": budget_rows,
        }
    return output
