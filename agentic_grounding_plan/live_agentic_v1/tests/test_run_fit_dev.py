"""Tests for the modular FIT -> calibration -> stability -> DEV orchestrator."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

try:  # Package import under pytest.
    from ..scripts import run_fit_dev
except ImportError:  # Direct unittest discovery from live_agentic_v1.
    from scripts import run_fit_dev


class RunFitDevTests(unittest.TestCase):
    def test_stability_runs_after_fit_calibration_and_before_dev(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            paths = {
                "catalog": root / "catalog.json",
                "actor_root": root / "runs",
                "private_root": root / "private",
                "evaluation_root": root / "evaluations",
                "calibration_root": root / "calibration",
                "manifest": root / "models.json",
            }
            fit_dir = paths["calibration_root"] / "gemma3-1b" / "fit"
            fit_dir.mkdir(parents=True)
            (fit_dir / "threshold_grids.json").write_text(
                json.dumps({"status": "available"})
            )
            commands: list[list[str]] = []

            with patch.object(run_fit_dev, "_common_paths", return_value=paths), patch.object(
                run_fit_dev, "_run", side_effect=lambda command: commands.append(list(command))
            ):
                run_fit_dev.run_model(
                    "gemma3-1b", generation="generation", python="python"
                )

            def module_index(name: str, *, occurrence: int = 0) -> int:
                matches = [
                    index
                    for index, command in enumerate(commands)
                    if "-m" in command
                    and command[command.index("-m") + 1] == name
                ]
                return matches[occurrence]

            fit_index = module_index(
                "agentic_grounding_plan.live_agentic_v1.calibration.pipeline",
                occurrence=0,
            )
            stability_index = module_index(
                "agentic_grounding_plan.live_agentic_v1.calibration.stability"
            )
            dev_actor_index = next(
                index
                for index, command in enumerate(commands)
                if command[-2:] == ["--split", "dev"]
            )
            self.assertLess(fit_index, stability_index)
            self.assertLess(stability_index, dev_actor_index)
            stability = commands[stability_index]
            self.assertEqual(
                Path(stability[stability.index("--output") + 1]),
                paths["calibration_root"] / "gemma3-1b" / "fit_stability.json",
            )


if __name__ == "__main__":
    unittest.main()
