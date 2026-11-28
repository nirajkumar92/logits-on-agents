from __future__ import annotations

from dataclasses import replace
import unittest

from agentic_grounding_plan.live_agentic_v1.analysis.ces_under_gate import (
    build_under_gate_diagnostic,
)
from agentic_grounding_plan.live_agentic_v1.analysis.ces_under_gate_reporting import (
    render_csv,
    render_markdown,
)
from agentic_grounding_plan.live_agentic_v1.calibration.pipeline import (
    build_reference_receipt,
    build_threshold_grid_receipt,
    build_value_model_receipt,
)
from agentic_grounding_plan.live_agentic_v1.tests.test_calibration_pipeline import (
    make_row,
)


class CesUnderGateTests(unittest.TestCase):
    def test_computes_but_does_not_promote_under_gate_references(self):
        fit_rows = [
            make_row(
                index,
                token_count=20,
                initial=int(index < 45),
                placebo=int(index % 4 == 0),
                evidence=int(index % 5 == 0),
            )
            for index in range(90)
        ]
        references = build_reference_receipt(fit_rows, {"synthetic": "fit"})
        self.assertFalse(
            references["references"]["ces_unsup"]["available_for_dev"]
        )
        self.assertFalse(
            references["references"]["ces_action"]["available_for_dev"]
        )
        models = build_value_model_receipt(fit_rows, references)
        grids = build_threshold_grid_receipt(fit_rows, references, models)
        fit = {
            "directory": "/synthetic/fit",
            "top": {
                "model_key": fit_rows[0].model_key,
                "regime_sha256": fit_rows[0].regime_sha256,
                "menu_construction_stratum": fit_rows[0].stratum,
                "artifact_sha256": "f" * 64,
            },
            "references": references,
            "models": models,
            "grids": grids,
        }
        dev_rows = [
            replace(
                make_row(
                    index,
                    split="dev",
                    token_count=20,
                    initial=int(index % 3 == 0),
                    placebo=int(index % 4 == 0),
                    evidence=int(index % 5 == 0),
                ),
                task_id=f"dev-{index:03d}",
            )
            for index in range(58)
        ]
        result = build_under_gate_diagnostic(
            fit_rows=fit_rows,
            dev_rows=dev_rows,
            fit_input_receipt={"synthetic": "fit"},
            dev_input_receipt={"synthetic": "dev"},
            fit=fit,
        )
        self.assertEqual(result["status"], "complete_exploratory_not_confirmatory")
        self.assertFalse(result["test_accessed"])
        self.assertFalse(result["test_execution_authorized"])
        self.assertFalse(result["interpretation"]["formal_gate_lowered_or_overridden"])
        for controller_id in ("ces_unsup", "ces_action"):
            controller = result["controllers"][controller_id]
            self.assertEqual(
                controller["status"], "exploratory_under_gate_scores_computed"
            )
            self.assertFalse(controller["formal_available_for_dev"])
            self.assertFalse(controller["formal_gate_overridden"])
            self.assertEqual(
                set(controller["directions"]),
                {"canonical_high_ces", "low_ces_agent_control_sensitivity"},
            )
            for direction in controller["directions"].values():
                self.assertGreater(len(direction["fit_thresholds"]), 0)
                self.assertGreater(len(direction["dev_candidates"]), 0)
                self.assertTrue(
                    direction["discrimination"]["initial_error"]["roc_auc"][
                        "available"
                    ]
                )
            self.assertFalse(
                controller["directions"]["canonical_high_ces"][
                    "post_hoc_direction_sensitivity"
                ]
            )
            self.assertTrue(
                controller["directions"]["low_ces_agent_control_sensitivity"][
                    "post_hoc_direction_sensitivity"
                ]
            )
        self.assertEqual(
            result["controllers"]["ces_faithful"]["status"],
            "unavailable_no_numerical_reference",
        )
        result["artifact_sha256"] = "a" * 64
        markdown = render_markdown(result)
        csv_text = render_csv(result)
        self.assertIn("# Gemma 3 1B CES diagnostic", markdown)
        self.assertIn("canonical_high_ces", markdown)
        self.assertIn("low_ces_agent_control_sensitivity", markdown)
        self.assertIn("reference,direction,fit_quantile", csv_text)


if __name__ == "__main__":
    unittest.main()
