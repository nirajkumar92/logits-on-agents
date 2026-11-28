"""Tests for split and statistical-design invariants."""

from __future__ import annotations

import copy
import json
import math
import unittest

from agentic_grounding_plan.live_agentic_v1.statistical_design import (
    DEFAULT_MANIFEST,
    build_design,
    cluster_t_statistic,
    holm_adjust,
    paired_binary_summary,
    scaled_repo_sizes,
    sign_flip_pvalue,
    simulate_power_scenario,
    stratified_task_bootstrap_ci,
    validate_design,
    zero_event_upper_bound,
)


class ExactAnalysisTests(unittest.TestCase):
    def test_paired_binary_counts_and_exact_p(self):
        result = paired_binary_summary(
            [0, 0, 0, 1, 1, 1],
            [1, 1, 0, 1, 0, 1],
        )
        self.assertEqual(result["recovered"], 2)
        self.assertEqual(result["damaged"], 1)
        self.assertAlmostEqual(result["risk_difference"], 1 / 6)
        self.assertAlmostEqual(result["mcnemar_exact_one_sided_p"], 0.5)

    def test_sign_flip_exact_extreme(self):
        self.assertAlmostEqual(sign_flip_pvalue([1.0, 1.0, 1.0]), 1 / 8)

    def test_holm_adjustment_preserves_input_order(self):
        adjusted = holm_adjust([0.04, 0.01, 0.20])
        self.assertEqual(adjusted, [0.08, 0.03, 0.20])

    def test_zero_event_upper_bound(self):
        self.assertAlmostEqual(zero_event_upper_bound(20), 1 - 0.05 ** (1 / 20))
        self.assertGreater(zero_event_upper_bound(20), 0.10)

    def test_stratified_bootstrap_is_deterministic(self):
        records = [
            {"repo": "a", "difference": 1.0},
            {"repo": "a", "difference": 0.0},
            {"repo": "b", "difference": -1.0},
            {"repo": "b", "difference": 0.5},
        ]
        first = stratified_task_bootstrap_ci(records, draws=200, seed=3)
        second = stratified_task_bootstrap_ci(records, draws=200, seed=3)
        self.assertEqual(first, second)
        self.assertLessEqual(first[0], first[1])


class SimulationTests(unittest.TestCase):
    def test_scaled_repo_sizes(self):
        sizes = scaled_repo_sizes({"a": 15, "b": 10, "c": 5}, 50)
        self.assertEqual(sum(sizes.values()), 50)
        self.assertTrue(all(value >= 1 for value in sizes.values()))

    def test_cluster_statistic_direction(self):
        positive = cluster_t_statistic({"a": [0.1, 0.2], "b": [0.2, 0.3], "c": [0.1]})
        negative = cluster_t_statistic({"a": [-0.1, -0.2], "b": [-0.2, -0.3], "c": [-0.1]})
        self.assertGreater(positive, 0)
        self.assertLess(negative, 0)

    def test_power_simulation_is_seeded_and_not_observed(self):
        args = dict(
            repo_sizes={"a": 10, "b": 10, "c": 10},
            trials=20,
            seed=9,
            baseline_resolution=0.20,
            trigger_rate=0.20,
            recovery_probability=0.30,
            harm_probability=0.05,
        )
        first = simulate_power_scenario(**args)
        second = simulate_power_scenario(**args)
        self.assertEqual(first, second)
        self.assertEqual(first["trials"], 20)


class FrozenDesignTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        manifest = json.loads(DEFAULT_MANIFEST.read_text())
        cls.design = build_design(manifest, trials=5)

    def test_design_has_correct_independent_units(self):
        validate_design(self.design)
        self.assertFalse(self.design["observed_model_or_policy_results"])
        self.assertEqual(self.design["independent_units"]["fit_tasks_per_model"], 40)
        self.assertEqual(self.design["independent_units"]["dev_tasks_per_model"], 20)
        self.assertEqual(self.design["independent_units"]["test_tasks_per_model"], 70)
        self.assertEqual(self.design["independent_units"]["test_repository_clusters"], 11)

    def test_tampering_breaks_seal(self):
        tampered = copy.deepcopy(self.design)
        tampered["observed_model_or_policy_results"] = True
        with self.assertRaises(ValueError):
            validate_design(tampered)

    def test_multiplicity_and_harm_are_explicit(self):
        self.assertEqual(
            len(self.design["multiplicity"]["confirmatory_gatekeeping_order"]), 4
        )
        self.assertEqual(
            self.design["harm_and_intervention_budgets"]["dev_empirical_damage_rate_ceiling_among_triggered_baseline_successes"],
            0.10,
        )


if __name__ == "__main__":
    unittest.main()
