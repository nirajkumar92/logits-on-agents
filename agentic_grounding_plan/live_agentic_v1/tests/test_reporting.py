from __future__ import annotations

import unittest

from agentic_grounding_plan.live_agentic_v1.analysis.reporting import (
    build_reporting_bundle,
    headline_rows,
)


def estimate(mean: float) -> dict:
    return {
        "issue_count": 10,
        "sum": 10 * mean,
        "mean": mean,
        "bootstrap_standard_error": 0.01,
        "percentile_95pct_interval": [mean - 0.02, mean + 0.02],
    }


def policy(
    accuracy: float,
    uplift: float,
    information: float,
    *,
    triggers: float = 4.0,
    recoveries: float = 2.0,
    harms: float = 1.0,
) -> dict:
    return {
        "available": True,
        "issue_count": 10,
        "trigger_count": triggers,
        "correct_count": 10 * accuracy,
        "recovery_count": recoveries,
        "harm_count": harms,
        "estimates": {
            "policy_accuracy": estimate(accuracy),
            "uplift_vs_no_guidance": estimate(uplift),
            "information_specific_uplift_vs_placebo": estimate(information),
            "gold_mass_uplift_vs_no_guidance": estimate(uplift / 2),
            "gold_mass_information_specific_uplift": estimate(information / 2),
        },
    }


class ReportingTests(unittest.TestCase):
    def analysis(self) -> dict:
        models = [
            "gemma3-1b",
            "gemma2-2b",
            "gemma3-4b",
            "ministral3-3b",
            "mistral7b",
        ]
        headline = {}
        per_model = {}
        comparators = {
            "ces_unsup": 0.03,
            "ces_faithful": 0.025,
            "ces_action": 0.035,
            "entropy_mean": 0.02,
            "entropy_max": -0.01,
            "selected_nll_mean": 0.015,
            "choice_h": 0.04,
            "choice_h_no_note": 0.01,
            "choice_one_minus_margin": 0.02,
            "rotation_js": -0.02,
            "note_influence_js": 0.005,
            "value_logit_only": 0.05,
            "value_context_only": 0.01,
            "value_context_plus_logit": 0.06,
        }
        for index, model in enumerate(models):
            selected = policy(0.6, 0.05 + index / 100, 0.03)
            headline[model] = {
                "selected_logit_controller_id": "value_logit_only",
                "menu_only_no_note": policy(0.52, -0.03, 0.0, triggers=0),
                "initial_no_guidance": policy(0.55, 0.0, 0.0, triggers=0),
                "always_evidence": policy(0.62, 0.07, 0.04, triggers=10),
                "selected_logit": selected,
                "structured_note_minus_menu_only": {
                    "available": True,
                    "left_minus_right": estimate(0.03),
                },
                "selected_logit_minus_context_only": {
                    "available": True,
                    "left_minus_right": estimate(0.04),
                },
            }
            policies = {
                f"admissible/{controller}": policy(0.55 + value, value, value / 2)
                for controller, value in comparators.items()
            }
            if index == 0:
                policies["admissible/entropy_max"] = {
                    "available": False,
                    "reason": "no_frozen_dev_threshold",
                }
            per_model[model] = {"policies": policies}
        headline["five_model_macro"] = {
            "menu_only_no_note": policy(0.52, -0.03, 0.0, triggers=0),
            "initial_no_guidance": policy(0.55, 0.0, 0.0, triggers=0),
            "always_evidence": policy(0.62, 0.07, 0.04, triggers=10),
            "selected_logit": policy(0.61, 0.06, 0.03),
            "structured_note_minus_menu_only": {
                "available": True,
                "left_minus_right": estimate(0.03),
            },
            "selected_logit_minus_context_only": {
                "available": True,
                "left_minus_right": estimate(0.04),
            },
        }
        macro_policies = {
            f"admissible/{controller}": policy(0.55 + value, value, value / 2)
            for controller, value in comparators.items()
        }
        return {
            "model_keys": models,
            "headline": headline,
            "per_model": per_model,
            "five_model_macro": {"policies": macro_policies},
        }

    def test_bundle_contains_all_prespecified_paper_outputs(self):
        bundle = build_reporting_bundle(self.analysis())
        self.assertEqual(
            set(bundle),
            {
                "headline.csv",
                "headline_table.tex",
                "headline_forest.tex",
                "recovery_harm.tex",
                "metric_heatmap.tex",
            },
        )
        self.assertIn("Gemma 3 1B", bundle["headline_table.tex"])
        self.assertIn("Five-model macro", bundle["headline_forest.tex"])
        self.assertIn("Choice-H", bundle["metric_heatmap.tex"])
        self.assertIn("Rot.-JS", bundle["metric_heatmap.tex"])
        self.assertIn("CES-F", bundle["metric_heatmap.tex"])
        self.assertIn("NA", bundle["metric_heatmap.tex"])
        self.assertNotIn("nan", "".join(bundle.values()).lower())

    def test_headline_values_are_not_reselected(self):
        rows = headline_rows(self.analysis())
        self.assertEqual(len(rows), 6)
        self.assertEqual(rows[0]["selected_controller"], "value_logit_only")
        self.assertEqual(rows[-1]["selected_controller"], "model-specific")
        self.assertAlmostEqual(rows[0]["uplift"], 0.05)
        self.assertAlmostEqual(rows[0]["menu_only_accuracy"], 0.52)
        self.assertAlmostEqual(rows[0]["structured_note_effect"], 0.03)
        self.assertAlmostEqual(rows[-1]["information_uplift"], 0.03)


if __name__ == "__main__":
    unittest.main()
