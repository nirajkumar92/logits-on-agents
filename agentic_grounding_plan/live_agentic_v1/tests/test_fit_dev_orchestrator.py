"""Tests for the no-TEST FIT/DEV orchestrator boundary."""

from __future__ import annotations

import inspect
import unittest

from agentic_grounding_plan.live_agentic_v1.scripts import run_fit_dev


class FitDevOrchestratorTests(unittest.TestCase):
    def test_model_order_and_generation_are_frozen(self):
        self.assertEqual(len(run_fit_dev.MODEL_KEYS), 5)
        self.assertEqual(run_fit_dev.MODEL_KEYS[0], "gemma3-1b")
        self.assertEqual(run_fit_dev.GENERATION, "lcpl_rank_matched_v4_modular")

    def test_orchestrator_has_no_test_execution_path(self):
        source = inspect.getsource(run_fit_dev)
        self.assertNotIn('"--split", "test"', source)
        self.assertNotIn("lcpl_test_runner", source)
        self.assertIn('actor_base + ["--split", "fit"]', source)
        self.assertIn('actor_base + ["--split", "dev"]', source)


if __name__ == "__main__":
    unittest.main()
