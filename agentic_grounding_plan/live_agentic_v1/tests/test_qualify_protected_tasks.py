"""Tests for protected-task qualification."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from agentic_grounding_plan.live_agentic_v1.protected_evaluation import (
    ProtectedTaskDefinition,
    make_evaluator_receipt,
)
from agentic_grounding_plan.live_agentic_v1.qualify_protected_tasks import (
    _task_selection,
    _write_actor_handle,
    build_commands,
    run,
)


def sha(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


class ProtectedQualificationCLITests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.python = Path("/usr/bin/python3")

    def test_django_and_sympy_commands_are_frozen_without_a_shell(self):
        django = self.root / "django"
        (django / "tests/example").mkdir(parents=True)
        (django / "tests/example/tests.py").write_text("# public\n")
        row = {
            "repo": "django/django",
            "test_patch": "+++ b/tests/example/tests.py\n",
        }
        public, protected = build_commands(row, django, self.python, timeout_seconds=17)
        self.assertIn("example.tests", public.argv_template)
        self.assertIn("{report}", public.argv_template)
        self.assertEqual(public.timeout_seconds, 17)
        self.assertEqual(public.report_format, "json")
        self.assertEqual(protected.report_format, "json")

        sympy = self.root / "sympy"
        (sympy / "sympy/core/tests").mkdir(parents=True)
        (sympy / "sympy/core/tests/test_basic.py").write_text("# public\n")
        row = {
            "repo": "sympy/sympy",
            "test_patch": "+++ b/sympy/core/tests/test_basic.py\n",
        }
        public, protected = build_commands(row, sympy, self.python, timeout_seconds=19)
        self.assertEqual(public.report_format, "junit")
        self.assertIn("--junitxml={report}", public.argv_template)
        self.assertIn("sympy/core/tests/test_basic.py", protected.argv_template)

    def test_fit_dev_requires_explicit_post_review_flag(self):
        with self.assertRaisesRegex(PermissionError, "guarded until root review"):
            run(argparse.Namespace(partition="fit", allow_fit_dev_after_review=False))

    def test_selection_is_partition_bounded_and_deterministic(self):
        manifest = {
            "partitions": {
                "fit": [
                    {"task_id": "d1", "repo": "django/django"},
                    {"task_id": "s1", "repo": "sympy/sympy"},
                    {"task_id": "x1", "repo": "unsupported/repo"},
                ]
            }
        }
        selected = _task_selection(manifest, "fit", [], 1)
        self.assertEqual([row["task_id"] for row in selected], ["d1"])
        with self.assertRaisesRegex(ValueError, "not in fit"):
            _task_selection(manifest, "fit", ["missing"], None)

    def test_actor_handle_file_contains_no_command_patch_or_case_material(self):
        base = self.root / "base"
        base.mkdir()
        (base / "app.py").write_text("buggy\n")
        source = base / "tests/test_app.py"
        source.parent.mkdir()
        source.write_text("# public\n")
        row = {
            "repo": "sympy/sympy",
            "test_patch": "+++ b/tests/test_app.py\n",
        }
        public, protected = build_commands(row, base, self.python, timeout_seconds=5)
        definition = ProtectedTaskDefinition(
            task_id="repo__task-1",
            split="engineering_smoke",
            base_commit="abc",
            source_archive_sha256=sha("archive"),
            environment_receipt_sha256=sha("environment"),
            public_preflight_command=public,
            protected_command=protected,
            test_patch="--- a/app.py\n+++ b/app.py\n@@ -1 +1 @@\n-buggy\n+broken\n",
            gold_patch="--- a/app.py\n+++ b/app.py\n@@ -1 +1 @@\n-buggy\n+fixed\n",
            fail_to_pass=("private.case",),
        )
        receipt = make_evaluator_receipt(
            definition,
            base,
            protocol_sha256=sha("protocol"),
            task_manifest_sha256=sha("manifest"),
        )
        destination = self.root / "public" / "handle.json"
        handle = _write_actor_handle(destination, receipt)
        self.assertEqual(json.loads(destination.read_text()), handle)
        rendered = destination.read_text()
        for secret in ("argv_template", "private.case", "gold_patch", "test_patch"):
            self.assertNotIn(secret, rendered)


if __name__ == "__main__":
    unittest.main()
