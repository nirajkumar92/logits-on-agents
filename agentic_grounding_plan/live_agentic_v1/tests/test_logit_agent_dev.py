"""Small hand-checks for prospective DEV metrics."""

from __future__ import annotations

import unittest

from agentic_grounding_plan.live_agentic_v1.analysis.logit_agent_dev.metrics import (
    average_precision,
    policy_summary,
    top_k_ids,
)


class DevMetricTests(unittest.TestCase):
    def test_average_precision_groups_ties(self) -> None:
        self.assertAlmostEqual(
            average_precision([1, 0, 1, 0], [0.9, 0.2, 0.2, 0.1]),
            5.0 / 6.0,
        )

    def test_top_k_uses_task_id_for_exact_ties(self) -> None:
        self.assertEqual(top_k_ids({"b": 2.0, "a": 2.0, "c": 1.0}, 1), {"a"})

    def test_policy_separates_total_and_information_effects(self) -> None:
        selected = {
            "recover": {
                "task_id": "recover",
                "repo": "r1",
                "initial_correct": 0,
                "real_correct": 1,
                "neutral_correct": 0,
            },
            "generic": {
                "task_id": "generic",
                "repo": "r2",
                "initial_correct": 0,
                "real_correct": 1,
                "neutral_correct": 1,
            },
            "skip": {
                "task_id": "skip",
                "repo": "r2",
                "initial_correct": 1,
                "real_correct": 0,
                "neutral_correct": 0,
            },
        }
        result = policy_summary(
            selected,
            inspected_ids={"recover", "generic"},
            accepted_ids={"recover", "generic"},
        )
        self.assertEqual(result["uplift_correct_count"], 2)
        self.assertEqual(result["information_specific_correct_count"], 1)
        self.assertEqual(result["recovery_count"], 2)
        self.assertEqual(result["harm_count"], 0)


if __name__ == "__main__":
    unittest.main()
