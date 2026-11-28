from __future__ import annotations

import math

import pytest

from ..analysis.evidence_value.features import distribution_features
from ..analysis.evidence_value.modeling import (
    expanded_baselines,
    expanded_policy_summary,
    one_branch_policy_summary,
    paired_exact_p,
)


def _decision(a: float, *, choice: str = "a") -> dict[str, object]:
    return {
        "choice_path": choice,
        "path_probabilities": {"a": a, "b": 1.0 - a},
    }


def test_distribution_features_respect_causal_contrasts() -> None:
    features = distribution_features(
        _decision(0.60),
        _decision(0.80),
        _decision(0.50),
        inspected_path="a",
    )
    assert features["paired_entropy_reduction"] > 0.0
    assert features["paired_max_probability_gain"] == pytest.approx(0.30)
    assert features["paired_margin_gain"] == pytest.approx(0.60)
    assert features["paired_initial_choice_log_support"] == pytest.approx(
        math.log(0.8 / 0.5)
    )
    assert features["post_real_initial_choice_log_support"] == pytest.approx(
        math.log(0.8 / 0.6)
    )
    assert features["paired_js_divergence"] > 0.0
    assert features["paired_total_variation"] == pytest.approx(0.30)
    assert features["paired_switch_log_odds_gain"] == 0.0


def test_switch_lve_is_content_specific_log_odds_gain() -> None:
    features = distribution_features(
        _decision(0.60, choice="a"),
        _decision(0.30, choice="b"),
        _decision(0.55, choice="a"),
    )
    expected = math.log(0.70 / 0.30) - math.log(0.45 / 0.55)
    assert features["paired_switch_log_odds_gain"] == pytest.approx(expected)
    assert features["diagnostic_content_specific_switch"] == 1.0


def test_distribution_features_reject_mismatched_supports() -> None:
    with pytest.raises(ValueError, match="supports differ"):
        distribution_features(
            _decision(0.6),
            _decision(0.7),
            {
                "choice_path": "a",
                "path_probabilities": {"a": 0.5, "c": 0.5},
            },
        )


def test_one_branch_policy_uses_positive_expected_value_only() -> None:
    records = [
        {
            "record_id": "one",
            "repo": "r1",
            "initial_correct": 0,
            "real_correct": 1,
            "neutral_correct": 0,
            "initial_mass": 0.2,
            "real_mass": 0.8,
        },
        {
            "record_id": "two",
            "repo": "r1",
            "initial_correct": 1,
            "real_correct": 0,
            "neutral_correct": 1,
            "initial_mass": 0.8,
            "real_mass": 0.2,
        },
        {
            "record_id": "three",
            "repo": "r2",
            "initial_correct": 1,
            "real_correct": 1,
            "neutral_correct": 1,
            "initial_mass": 0.7,
            "real_mass": 0.9,
        },
        {
            "record_id": "four",
            "repo": "r2",
            "initial_correct": 0,
            "real_correct": 1,
            "neutral_correct": 1,
            "initial_mass": 0.1,
            "real_mass": 0.6,
        },
    ]
    predictions = {"one": 0.2, "two": -0.2, "three": 0.0, "four": 0.1}
    result = one_branch_policy_summary(
        records, predictions, namespace="unit-one-branch"
    )
    assert result["trigger_count"] == 2
    assert result["baseline_correct_count"] == 2
    assert result["policy_correct_count"] == 4
    assert result["uplift_correct_count"] == 2
    assert result["information_specific_correct_count"] == 1
    assert result["recovery_count"] == 2
    assert result["harm_count"] == 0


def test_expanded_policy_separates_acquisition_and_acceptance() -> None:
    records = []
    accept_predictions: dict[str, float] = {}
    order_predictions: dict[str, float] = {}
    for task_index, repo in enumerate(("r1", "r2")):
        for candidate in range(5):
            record_id = f"t{task_index}::{candidate}"
            is_helpful = candidate == 3
            records.append(
                {
                    "record_id": record_id,
                    "task_id": f"t{task_index}",
                    "candidate_index": candidate,
                    "candidate_rank": candidate + 1,
                    "repo": repo,
                    "initial_correct": 0,
                    "real_correct": int(is_helpful),
                    "neutral_correct": 0,
                    "inspected_canonical_path": is_helpful,
                }
            )
            accept_predictions[record_id] = 1.0 if is_helpful else -1.0
            order_predictions[record_id] = 2.0 if is_helpful else -candidate
    top1 = expanded_policy_summary(
        records,
        accept_predictions,
        budget=1,
        namespace="unit-expanded-rank",
    )
    two_stage = expanded_policy_summary(
        records,
        accept_predictions,
        budget=1,
        order_predictions=order_predictions,
        namespace="unit-expanded-two-stage",
    )
    assert top1["uplift_correct_count"] == 0
    assert two_stage["uplift_correct_count"] == 2
    assert two_stage["canonical_file_inspected_count"] == 2


def test_exact_p_is_symmetric() -> None:
    assert paired_exact_p(4, 1) == paired_exact_p(1, 4)
    assert paired_exact_p(0, 0) == 1.0


def test_expanded_baselines_include_frozen_acquisition_controls() -> None:
    records = []
    for task_index in range(2):
        for candidate in range(5):
            records.append(
                {
                    "task_id": f"t{task_index}",
                    "candidate_rank": candidate + 1,
                    "initial_correct": int(task_index == 0),
                    "real_correct": int(candidate == task_index),
                    "neutral_correct": 0,
                    "selected_by_hash_random": candidate == 2,
                    "selected_by_runner_up_logit": candidate == 1,
                    "selected_by_least_likely_logit": candidate == 4,
                }
            )
    result = expanded_baselines(records, model_key="fake")
    assert result["task_count"] == 2
    assert result["initial_correct_count"] == 1
    assert result["always_read_top1_real_correct_count"] == 1
    assert result["hash_random_real_correct_count"] == 0
    assert result["runner_up_real_correct_count"] == 1
    assert result["least_likely_real_correct_count"] == 0
