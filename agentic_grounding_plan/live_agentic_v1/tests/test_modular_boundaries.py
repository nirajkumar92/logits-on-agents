"""Tests that the formal LCPL study remains self-contained and modular."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import unittest

from agentic_grounding_plan.live_agentic_v1.runtime.formal_runner import (
    _runtime_source_receipts,
)


PACKAGE_ROOT = Path(__file__).resolve().parent.parent


class ModularBoundaryTests(unittest.TestCase):
    def test_formal_runtime_receipts_are_canonical_internal_modules(self):
        receipts = _runtime_source_receipts()
        self.assertEqual(
            set(receipts),
            {
                "core/artifacts.py",
                "core/branches.py",
                "data/source_materialization.py",
                "harness/decision_menu.py",
                "models/loader.py",
                "models/mlx_adapter.py",
                "protocols/LOGIT_METRIC_REGISTRY.md",
                "runtime/formal_runner.py",
            },
        )
        for relative, digest in receipts.items():
            path = (PACKAGE_ROOT / relative).resolve()
            self.assertTrue(path.is_relative_to(PACKAGE_ROOT.resolve()))
            self.assertTrue(path.is_file())
            self.assertEqual(len(digest), 64)

    def test_models_and_frozen_sources_resolve_under_study_root(self):
        manifest = json.loads((PACKAGE_ROOT / "model_manifest.json").read_text())
        for model in manifest["models"].values():
            path = Path(model["local_path"]).resolve()
            self.assertTrue(path.is_relative_to(PACKAGE_ROOT.resolve()))
            self.assertTrue(path.is_dir())
        catalog = json.loads(
            (
                PACKAGE_ROOT
                / "manifests"
                / "lcpl_fit_dev_rank_matched_catalog_v1.json"
            ).read_text()
        )
        for item in catalog["items"]:
            path = Path(item["source_path"]).resolve()
            self.assertTrue(path.is_relative_to(PACKAGE_ROOT.resolve()))
            self.assertTrue(path.is_dir())

    def test_formal_import_does_not_load_legacy_agent_stack(self):
        code = """
import sys
from agentic_grounding_plan.live_agentic_v1.runtime import formal_runner
assert 'agentic_grounding_plan.live_agentic_v1.core.episode' not in sys.modules
assert 'agentic_grounding_plan.live_agentic_v1.live_harness' not in sys.modules
assert not any(name.startswith('minisweagent') for name in sys.modules)
assert formal_runner._runtime_source_receipts()
"""
        completed = subprocess.run(
            [sys.executable, "-c", code],
            cwd=PACKAGE_ROOT.parents[1],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)


if __name__ == "__main__":
    unittest.main()
