"""Hand-calculated checks for the published-controller amendment."""

from __future__ import annotations

import math
import unittest

from agentic_grounding_plan.live_agentic_v1.analysis.literature_controllers.metrics import (
    action_space_metrics,
    conformal_quantile,
    know_no_prediction_set,
    roc_auc,
    spearman_correlation,
    targ_prefix_metrics,
    uala_single_inference_metrics,
)
from agentic_grounding_plan.live_agentic_v1.analysis.literature_controllers.study import (
    _policy_summary,
)
from agentic_grounding_plan.live_agentic_v1.analysis.literature_controllers.comparison import (
    holm_adjust,
    paired_exact_p,
    random_subset_two_sided_p,
    fit_length_residual,
    apply_length_residual,
    top_k_ids,
)


class LiteratureMetricTests(unittest.TestCase):
    def setUp(self) -> None:
        self.note = {
            "token_trace": [
                {
                    "full_vocab_entropy_nats": 1.0,
                    "top1_top2_logit_margin": 3.0,
                    "selected_token_logprob": -0.1,
                    "selected_token_nll": 0.1,
                },
                {
                    "full_vocab_entropy_nats": 3.0,
                    "top1_top2_logit_margin": 0.0,
                    "selected_token_logprob": -2.1,
                    "selected_token_nll": 2.1,
                },
            ]
        }

    def test_targ_matches_equations(self) -> None:
        result = targ_prefix_metrics(self.note, prefix_tokens=20, beta=3.0)
        self.assertAlmostEqual(result["entropy"], 2.0)
        self.assertAlmostEqual(
            result["margin_uncertainty"],
            (math.exp(-1.0) + 1.0) / 2.0,
        )
        self.assertEqual(result["observed_prefix_tokens"], 2)
        self.assertFalse(result["fixed_prefix_complete"])

    def test_uala_position_softmax_and_log_forms(self) -> None:
        result = uala_single_inference_metrics(self.note)
        z0 = math.exp(-0.1) / (math.exp(-0.1) + math.exp(-2.1))
        z1 = 1.0 - z0
        self.assertAlmostEqual(result["entropy"], -(z0 * math.log(z0) + z1 * math.log(z1)))
        self.assertAlmostEqual(result["average"], math.log(2.0))
        self.assertAlmostEqual(result["normalized_product"], result["log_sum"])

    def test_action_entropy_and_margin(self) -> None:
        result = action_space_metrics(
            {"path_probabilities": {"a": 0.7, "b": 0.2, "c": 0.1}}
        )
        self.assertAlmostEqual(
            result["entropy_nats"],
            -(0.7 * math.log(0.7) + 0.2 * math.log(0.2) + 0.1 * math.log(0.1)),
        )
        self.assertAlmostEqual(result["top1_top2_logit_gap"], math.log(3.5))

    def test_knowno_quantile_and_set(self) -> None:
        detail = conformal_quantile([0.1, 0.2, 0.3, 0.4], alpha=0.2)
        self.assertEqual(detail["order_statistic_one_based"], 4)
        self.assertAlmostEqual(detail["qhat"], 0.4)
        prediction_set = know_no_prediction_set(
            {"a": 0.65, "b": 0.25, "c": 0.10}, qhat=0.4
        )
        self.assertEqual(prediction_set, ("a",))

    def test_tie_aware_auc(self) -> None:
        self.assertAlmostEqual(roc_auc([1, 0, 1, 0], [0.9, 0.1, 0.2, 0.2]), 0.875)
        self.assertIsNone(roc_auc([1, 1], [0.1, 0.2]))

    def test_spearman_handles_ties_and_constants(self) -> None:
        self.assertAlmostEqual(spearman_correlation([1, 2, 3], [3, 2, 1]), -1.0)
        self.assertIsNone(spearman_correlation([1, 1, 1], [1, 2, 3]))


class PolicySummaryTests(unittest.TestCase):
    def test_policy_recovery_and_harm_are_counted(self) -> None:
        records = [
            {
                "task_id": "recover",
                "initial_correct": 0,
                "evidence_correct": 1,
                "placebo_correct": 0,
                "secondary_mass_effect": 0.4,
                "primary_mass_effect": 0.3,
            },
            {
                "task_id": "harm",
                "initial_correct": 1,
                "evidence_correct": 0,
                "placebo_correct": 1,
                "secondary_mass_effect": -0.2,
                "primary_mass_effect": -0.1,
            },
            {
                "task_id": "skip",
                "initial_correct": 1,
                "evidence_correct": 0,
                "placebo_correct": 0,
                "secondary_mass_effect": -0.3,
                "primary_mass_effect": 0.0,
            },
        ]
        result = _policy_summary(records, {"recover", "harm"})
        self.assertEqual(result["recovery_count"], 1)
        self.assertEqual(result["harm_count"], 1)
        self.assertEqual(result["policy_correct_count"], 2)
        self.assertEqual(result["uplift_correct_count"], 0)
        self.assertAlmostEqual(result["secondary_gold_mass_increment"], 0.2)


class ComparisonInferenceTests(unittest.TestCase):
    def test_paired_exact_sign_test(self) -> None:
        self.assertAlmostEqual(paired_exact_p(3, 0), 0.25)
        self.assertAlmostEqual(paired_exact_p(2, 2), 1.0)
        self.assertAlmostEqual(paired_exact_p(0, 0), 1.0)

    def test_holm_adjustment_is_monotone(self) -> None:
        adjusted = holm_adjust({"a": 0.01, "b": 0.04, "c": 0.03})
        self.assertAlmostEqual(adjusted["a"], 0.03)
        self.assertAlmostEqual(adjusted["c"], 0.06)
        self.assertAlmostEqual(adjusted["b"], 0.06)

    def test_random_subset_tail(self) -> None:
        self.assertAlmostEqual(
            random_subset_two_sided_p(
                total=4, beneficial=1, harmful=1, budget=1, observed_gain=1
            ),
            0.5,
        )
        self.assertAlmostEqual(
            random_subset_two_sided_p(
                total=4, beneficial=1, harmful=1, budget=1, observed_gain=0
            ),
            1.0,
        )

    def test_top_k_tie_break_is_deterministic(self) -> None:
        self.assertEqual(top_k_ids({"b": 2.0, "a": 2.0, "c": 1.0}, 1), {"a"})

    def test_fit_only_length_residual(self) -> None:
        records = [
            {"uala_average": 1.0, "metric": 3.0},
            {"uala_average": 2.0, "metric": 5.0},
            {"uala_average": 3.0, "metric": 7.0},
        ]
        model = fit_length_residual(records, "metric")
        self.assertAlmostEqual(model["intercept"], 1.0)
        self.assertAlmostEqual(model["slope"], 2.0)
        self.assertAlmostEqual(
            apply_length_residual(records[1], target="metric", model=model), 0.0
        )


if __name__ == "__main__":
    unittest.main()
