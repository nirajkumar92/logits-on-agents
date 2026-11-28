"""FIT-only candidate-ranking models for factual acquisition.

Acquisition is a within-issue ranking problem.  A model that merely predicts
that an issue is difficult can assign all five files the same score and still
look useful in a branch-level regression.  This module therefore reports three
explicit candidate-level targets: the canonical file, relative agent-value
mass, and relative real-versus-neutral information mass.
"""

from __future__ import annotations

from collections import defaultdict
import math
from typing import Any, Mapping, Sequence

from ...calibration.pipeline import fit_ridge, grouped_oof_predictions
from ..evidence_value.modeling import paired_exact_p
from ..literature_controllers.metrics import roc_auc, spearman_correlation


RIDGE_ALPHA = 1.0
TARGETS = {
    "canonical_path": "acquisition_canonical_target",
    "relative_agent_mass": "acquisition_relative_agent_mass_target",
    "relative_information_mass": "acquisition_relative_information_mass_target",
}


def _enrich(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    by_task: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for record in records:
        by_task[str(record["task_id"])].append(record)
    enriched: list[dict[str, Any]] = []
    for task_id, rows in by_task.items():
        if len(rows) != 5:
            raise ValueError(f"acquisition task {task_id} does not have five files")
        agent_mean = math.fsum(float(row["secondary_mass_effect"]) for row in rows) / 5
        information_mean = (
            math.fsum(float(row["primary_mass_effect"]) for row in rows) / 5
        )
        for row in rows:
            enriched.append(
                {
                    **dict(row),
                    "acquisition_canonical_target": float(
                        bool(row["inspected_canonical_path"])
                    ),
                    "acquisition_relative_agent_mass_target": float(
                        row["secondary_mass_effect"]
                    )
                    - agent_mean,
                    "acquisition_relative_information_mass_target": float(
                        row["primary_mass_effect"]
                    )
                    - information_mean,
                }
            )
    return enriched


def acquisition_ranking_summary(
    records: Sequence[Mapping[str, Any]],
    predictions: Mapping[str, float],
) -> dict[str, Any]:
    by_task: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for record in records:
        by_task[str(record["task_id"])].append(record)
    selected: list[Mapping[str, Any]] = []
    for rows in by_task.values():
        selected.append(
            max(
                rows,
                key=lambda row: (
                    float(predictions[str(row["record_id"])]),
                    -int(row["candidate_index"]),
                ),
            )
        )
    count = len(selected)
    baseline = sum(int(row["initial_correct"]) for row in selected)
    real = sum(int(row["real_correct"]) for row in selected)
    neutral = sum(int(row["neutral_correct"]) for row in selected)
    recoveries = sum(
        int(row["initial_correct"]) == 0 and int(row["real_correct"]) == 1
        for row in selected
    )
    harms = sum(
        int(row["initial_correct"]) == 1 and int(row["real_correct"]) == 0
        for row in selected
    )
    return {
        "task_count": count,
        "selection_rule": "largest grouped-OOF candidate score within each issue",
        "canonical_file_selected_count": sum(
            bool(row["inspected_canonical_path"]) for row in selected
        ),
        "canonical_file_selected_fraction": sum(
            bool(row["inspected_canonical_path"]) for row in selected
        )
        / count,
        "baseline_correct_count": baseline,
        "baseline_accuracy": baseline / count,
        "selected_real_correct_count": real,
        "selected_real_accuracy": real / count,
        "always_use_selected_uplift_correct_count": real - baseline,
        "always_use_selected_uplift_percentage_points": 100.0
        * (real - baseline)
        / count,
        "selected_information_specific_correct_count": real - neutral,
        "recovery_count": recoveries,
        "harm_count": harms,
        "paired_exact_p": paired_exact_p(recoveries, harms),
        "selected_agent_mass_increment": math.fsum(
            float(row["secondary_mass_effect"]) for row in selected
        ),
        "selected_information_mass_increment": math.fsum(
            float(row["primary_mass_effect"]) for row in selected
        ),
    }


def _diagnostics(
    records: Sequence[Mapping[str, Any]],
    predictions: Mapping[str, float],
    *,
    target_name: str,
) -> dict[str, Any]:
    values = [float(predictions[str(row["record_id"])]) for row in records]
    targets = [float(row[target_name]) for row in records]
    canonical = [bool(row["inspected_canonical_path"]) for row in records]
    return {
        "branch_count": len(records),
        "score_unique_count": len(set(values)),
        "target_spearman": spearman_correlation(values, targets),
        "canonical_path_roc_auc": roc_auc(canonical, values),
    }


def run_acquisition_analysis(
    records: Sequence[Mapping[str, Any]],
    *,
    feature_sets: Mapping[str, Sequence[str]],
    model_key: str,
) -> dict[str, Any]:
    enriched = _enrich(records)
    methods: dict[str, Any] = {}
    for method_name, features in feature_sets.items():
        targets: dict[str, Any] = {}
        for target_id, target_name in TARGETS.items():
            predictions, folds = grouped_oof_predictions(
                enriched,
                features,
                target_name,
                group_name="repo",
                id_name="record_id",
                alpha=RIDGE_ALPHA,
            )
            targets[target_id] = {
                "target_field": target_name,
                "grouped_oof_folds": folds,
                "grouped_oof_predictions": predictions,
                "full_fit_model": fit_ridge(
                    enriched,
                    features,
                    target_name,
                    alpha=RIDGE_ALPHA,
                ),
                "branch_diagnostics": _diagnostics(
                    enriched, predictions, target_name=target_name
                ),
                "one_read_ranking": acquisition_ranking_summary(
                    enriched, predictions
                ),
            }
        methods[method_name] = {
            "feature_names": list(features),
            "ridge_alpha": RIDGE_ALPHA,
            "model_key": model_key,
            "targets": targets,
        }
    return {
        "scientific_status": "FIT-only leave-one-repository-out candidate ranking",
        "why_separate": (
            "all five candidates from one issue share its baseline difficulty; "
            "within-issue targets prevent that shared signal from masquerading as "
            "file-selection ability"
        ),
        "targets": {
            "canonical_path": "whether the inspected candidate is the protected gold file",
            "relative_agent_mass": (
                "real-evidence change in gold-path probability, centered within issue"
            ),
            "relative_information_mass": (
                "real-minus-neutral gold-path probability change, centered within issue"
            ),
        },
        "methods": methods,
    }
