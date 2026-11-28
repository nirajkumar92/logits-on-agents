"""Tests for the one-way all-model locked TEST orchestrator."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

try:  # Package import under pytest.
    from ..scripts import run_locked_test_study as RUN
except ImportError:  # Direct unittest discovery from live_agentic_v1.
    from scripts import run_locked_test_study as RUN


class RunLockedTestStudyTests(unittest.TestCase):
    def test_controller_map_covers_every_model_with_exact_paths(self):
        root = Path("/tmp/calibration-root")
        result = RUN.controller_inputs(root)
        resolved = root.resolve()
        self.assertEqual(tuple(result), RUN.MODEL_KEYS)
        for model_key in RUN.MODEL_KEYS:
            self.assertEqual(
                result[model_key]["fit_dir"], resolved / model_key / "fit"
            )
            self.assertEqual(
                result[model_key]["dev_selection_path"],
                resolved / model_key / "dev" / "dev_controller_selection.json",
            )

    def test_freeze_and_catalog_precede_sequential_test_then_analysis(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            freeze = {"artifact_sha256": "f" * 64}
            catalog = {"artifact_sha256": "c" * 64}
            commands: list[list[str]] = []
            with patch.object(
                RUN, "create_study_freeze", return_value=freeze
            ) as create, patch.object(
                RUN, "verify_study_freeze", return_value=freeze
            ) as verify, patch.object(
                RUN, "build_locked_test_catalog", return_value=(catalog, {})
            ) as build, patch.object(
                RUN, "_run", side_effect=lambda command: commands.append(list(command))
            ):
                result = RUN.run_study(
                    python="python",
                    model_manifest=root / "models.json",
                    calibration_root=root / "calibration",
                    locked_test_plan=root / "plan.json",
                    private_metadata=root / "private.json",
                    public_menu_root=root / "menus",
                    diagnostics_root=root / "diagnostics",
                    private_root=root / "private",
                    study_freeze=root / "freeze.json",
                    catalog=root / "catalog.json",
                    run_root=root / "runs",
                    evaluation_root=root / "evaluations",
                    analysis_output=root / "analysis.json",
                    reporting_dir=root / "reporting",
                    resume=True,
                )

            create.assert_called_once()
            verify.assert_called_once()
            build.assert_called_once()
            self.assertEqual(len(commands), 2 * len(RUN.MODEL_KEYS) + 2)
            for index, model_key in enumerate(RUN.MODEL_KEYS):
                actor = commands[2 * index]
                evaluator = commands[2 * index + 1]
                self.assertIn("runtime.locked_test_runner", actor[2])
                self.assertIn("--allow-locked-test-execution", actor)
                self.assertEqual(actor[actor.index("--model") + 1], model_key)
                self.assertIn("evaluation.locked_test", evaluator[2])
                self.assertEqual(
                    evaluator[evaluator.index("--model") + 1], model_key
                )
                self.assertIn("--resume", actor)
                self.assertIn("--resume", evaluator)
            self.assertIn("analysis.locked_test", commands[-2][2])
            self.assertIn("analysis.reporting", commands[-1][2])
            self.assertEqual(result["model_keys"], list(RUN.MODEL_KEYS))


if __name__ == "__main__":
    unittest.main()
