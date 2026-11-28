from __future__ import annotations

import pytest

from ..analysis.logit_agent_fit.initial_state import _auc, _reference
from ..analysis.logit_agent_fit.stability import _allocation
from ..analysis.logit_agent_fit.acquisition import acquisition_ranking_summary


def test_tie_aware_auc_matches_pairwise_definition() -> None:
    assert _auc([1, 0, 1, 0], [0.9, 0.1, 0.2, 0.2]) == pytest.approx(0.875)
    assert _auc([1, 1], [0.1, 0.2]) is None


def test_ces_fit_member_is_left_out_as_a_whole_issue() -> None:
    records = [
        {
            "task_id": "a",
            "repo": "r1",
            "entropy_trace": (1.0, 2.0),
        },
        {
            "task_id": "b",
            "repo": "r2",
            "entropy_trace": (3.0, 4.0),
        },
        {
            "task_id": "c",
            "repo": "r3",
            "entropy_trace": (5.0, 6.0),
        },
    ]
    scores, receipt = _reference(
        records,
        {"a", "b"},
        minimums={"issues": 2, "repositories": 2, "tokens": 4},
        name="test",
    )
    assert receipt["available_for_dev"] is True
    assert receipt["whole_issue_leave_one_out_fit_scores"]["a"][
        "reference_token_count"
    ] == 2.0
    assert receipt["whole_issue_leave_one_out_fit_scores"]["c"][
        "reference_token_count"
    ] == 4.0
    assert set(scores) == {"a", "b", "c"}


def test_repository_allocation_has_exact_size_and_capacity() -> None:
    capacities = {"a": 5, "b": 3, "c": 2}
    allocation = _allocation(capacities, 7)
    assert sum(allocation.values()) == 7
    assert all(0 <= allocation[key] <= capacities[key] for key in capacities)
    assert all(allocation[key] >= 1 for key in capacities)


def test_acquisition_ranking_is_within_issue() -> None:
    records = []
    predictions = {}
    for task_index in range(2):
        for candidate in range(5):
            record_id = f"t{task_index}::{candidate}"
            selected = candidate == task_index + 1
            records.append(
                {
                    "record_id": record_id,
                    "task_id": f"t{task_index}",
                    "candidate_index": candidate,
                    "initial_correct": 0,
                    "real_correct": int(selected),
                    "neutral_correct": 0,
                    "inspected_canonical_path": selected,
                    "secondary_mass_effect": 0.5 if selected else 0.0,
                    "primary_mass_effect": 0.4 if selected else 0.0,
                }
            )
            predictions[record_id] = 1.0 if selected else -float(candidate)
    result = acquisition_ranking_summary(records, predictions)
    assert result["canonical_file_selected_count"] == 2
    assert result["selected_real_correct_count"] == 2
    assert result["always_use_selected_uplift_correct_count"] == 2
    assert result["selected_information_specific_correct_count"] == 2
