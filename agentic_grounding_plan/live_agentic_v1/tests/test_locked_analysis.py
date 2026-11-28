from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from agentic_grounding_plan.live_agentic_v1.analysis.locked_test import (
    _load_evaluations,
    analyze_loaded_study,
)
from agentic_grounding_plan.live_agentic_v1.analysis.reporting import (
    build_reporting_bundle,
)
from agentic_grounding_plan.live_agentic_v1.evaluation.locked_test import (
    evaluate_test_batch,
)
from agentic_grounding_plan.live_agentic_v1.runtime.locked_test_runner import (
    LockedTestRunner,
)
from agentic_grounding_plan.live_agentic_v1.test_protocol.catalog import (
    verify_locked_test_catalog,
)
from agentic_grounding_plan.live_agentic_v1.test_protocol.freeze import (
    verify_study_freeze,
)
from agentic_grounding_plan.live_agentic_v1.tests.test_formal_pipeline import (
    LabelPriorModel,
)
from agentic_grounding_plan.live_agentic_v1.tests.test_locked_protocol import (
    SyntheticLockedTestStudy,
)


class LockedAnalysisTests(unittest.TestCase):
    def test_all_models_share_one_repository_bootstrap_and_logit_selection(self):
        with tempfile.TemporaryDirectory() as temporary:
            study = SyntheticLockedTestStudy(Path(temporary))
            freeze = verify_study_freeze(
                study.freeze_path, locked_test_plan_path=study.plan_path
            )
            catalog = verify_locked_test_catalog(
                study.catalog_path,
                study_freeze_path=study.freeze_path,
                locked_test_plan_path=study.plan_path,
            )
            for model_key in freeze["model_keys"]:
                runner = LockedTestRunner(
                    model=LabelPriorModel(),
                    model_key=model_key,
                    model_entry=study.model_entries[model_key],
                    model_receipt={},
                    study_freeze=freeze,
                    catalog=catalog,
                    diagnostics_root=study.root / "diagnostics",
                    output_root=study.root / "runs",
                    controller_scorer=(
                        study.fake_score
                        if model_key != "fake_4"
                        else lambda *args, **kwargs: self.fail(
                            "fail-closed model must not score a controller"
                        )
                    ),
                )
                runner.run_item(catalog["items"][0])
                evaluate_test_batch(
                    run_root=study.root / "runs",
                    private_root=study.root / "protected",
                    study_freeze_path=study.freeze_path,
                    catalog_path=study.catalog_path,
                    locked_test_plan_path=study.plan_path,
                    output_root=study.root / "evaluations",
                    model_key=model_key,
                )
            loaded_freeze, loaded_catalog, rows = _load_evaluations(
                evaluation_root=study.root / "evaluations",
                study_freeze_path=study.freeze_path,
                catalog_path=study.catalog_path,
                locked_test_plan_path=study.plan_path,
            )
            result = analyze_loaded_study(
                freeze=loaded_freeze,
                catalog=loaded_catalog,
                rows=rows,
                bootstrap_replicates=200,
            )
            self.assertEqual(result["issue_count_per_model"], 1)
            self.assertEqual(result["repository_count"], 1)
            self.assertTrue(result["bootstrap"]["cross_model_task_resample_shared"])
            self.assertEqual(
                result["per_model"]["fake_0"]["selected_logit_controller_id"],
                "choice_h",
            )
            self.assertIsNone(
                result["per_model"]["fake_4"]["selected_logit_controller_id"]
            )
            self.assertEqual(
                result["per_model"]["fake_4"]["policies"]["selected_logit"][
                    "trigger_count"
                ],
                0.0,
            )
            self.assertTrue(
                result["per_model"]["fake_0"]["policies"][
                    "menu_only_no_note"
                ]["available"]
            )
            self.assertIn(
                "structured_note_minus_menu_only",
                result["per_model"]["fake_0"],
            )
            self.assertIn(
                "menu_only_no_note", result["headline"]["five_model_macro"]
            )
            oracle = result["per_model"]["fake_0"]["policies"][
                "hindsight_oracle_evaluator_only"
            ]
            self.assertTrue(oracle["available"])
            self.assertFalse(oracle["deployable"])
            self.assertGreaterEqual(
                oracle["correct_count"],
                result["per_model"]["fake_0"]["policies"]["no_guidance"][
                    "correct_count"
                ],
            )
            self.assertIn(
                "hindsight_oracle_evaluator_only",
                result["five_model_macro"]["policies"],
            )
            self.assertTrue(result["simultaneous_scalar_logit_family"]["available"])
            self.assertFalse(
                result["five_model_macro"]["selected_logit_minus_context_only"][
                    "available"
                ]
            )
            reporting = build_reporting_bundle(result)
            self.assertIn("headline_table.tex", reporting)
            self.assertIn("metric_heatmap.tex", reporting)
            self.assertNotIn("nan", "".join(reporting.values()).lower())


if __name__ == "__main__":
    unittest.main()
