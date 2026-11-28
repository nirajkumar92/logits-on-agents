"""Tests for protected evaluation boundaries."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unittest

from agentic_grounding_plan.live_agentic_v1.branch_runner import (
    CounterfactualBranchRunner,
    PrefixState,
)
from agentic_grounding_plan.live_agentic_v1.protected_evaluation import (
    EVALUATION_SCHEMA,
    QUALIFICATION_SCHEMA,
    FrozenCommand,
    ProtectedTaskDefinition,
    ProtectedTaskEvaluator,
    actor_safe_handle,
    make_evaluator_receipt,
    load_evaluator_receipt,
    object_sha256,
    validate_evaluator_receipt,
    verify_artifact,
    write_evaluator_receipt,
)


def sha(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


TEST_PATCH = """diff --git a/tests/protected_test.py b/tests/protected_test.py
new file mode 100644
--- /dev/null
+++ b/tests/protected_test.py
@@ -0,0 +1 @@
+protected test material
"""

GOLD_PATCH = """diff --git a/app.py b/app.py
--- a/app.py
+++ b/app.py
@@ -1 +1 @@
-buggy
+fixed
"""


class FakeCommandRunner:
    def __init__(self, *, fail_public: bool = False):
        self.fail_public = fail_public
        self.invocations = []

    def __call__(self, workspace, invocation):
        self.invocations.append(invocation)
        if invocation.stage == "public_base":
            cases = {"public.smoke": "failed" if self.fail_public else "passed"}
        else:
            fixed = (workspace / "app.py").read_text() == "fixed\n"
            regressed = (workspace / "regress.txt").exists()
            cases = {
                "suite.test_bug": "passed" if fixed else "failed",
                "suite.test_existing": "failed" if regressed else "passed",
            }
        invocation.report_path.parent.mkdir(parents=True, exist_ok=True)
        invocation.report_path.write_text(
            json.dumps(
                {
                    "tests": [
                        {"id": identifier, "status": status}
                        for identifier, status in cases.items()
                    ]
                }
            )
        )
        return {
            "returncode": 0 if all(status == "passed" for status in cases.values()) else 1,
            "timed_out": False,
            "duration_seconds": 0.01,
            "stdout": f"ran {invocation.stage}\n",
            "stderr": "",
            "cases": cases,
            "infrastructure_error": None,
            "runtime_metadata": {"fake": True},
        }


class ProtectedEvaluationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.base = self.root / "base"
        self.base.mkdir()
        (self.base / "app.py").write_text("buggy\n")
        (self.base / "README.md").write_text("public documentation\n")
        public = FrozenCommand(
            argv_template=("/usr/bin/fake-test", "--report", "{report}", "public"),
            report_relative_path=".evaluator/public.json",
            report_format="json",
            timeout_seconds=10,
        )
        protected = FrozenCommand(
            argv_template=("/usr/bin/fake-test", "--report", "{report}", "protected"),
            report_relative_path=".evaluator/protected.json",
            report_format="json",
            timeout_seconds=10,
        )
        self.definition = ProtectedTaskDefinition(
            task_id="repo__project-1",
            split="fit",
            base_commit="abc123",
            source_archive_sha256=sha("archive"),
            environment_receipt_sha256=sha("environment"),
            public_preflight_command=public,
            protected_command=protected,
            test_patch=TEST_PATCH,
            gold_patch=GOLD_PATCH,
            fail_to_pass=("suite.test_bug",),
            pass_to_pass=("suite.test_existing",),
        )
        self.receipt = make_evaluator_receipt(
            self.definition,
            self.base,
            protocol_sha256=sha("protocol"),
            task_manifest_sha256=sha("manifest"),
        )

    def make_evaluator(self, runner=None):
        return ProtectedTaskEvaluator(
            self.receipt, self.base, runner or FakeCommandRunner()
        )

    def qualify(self, runner=None):
        evaluator = self.make_evaluator(runner)
        qualification = evaluator.qualify(self.root / "qualification")
        return evaluator, qualification

    def candidate(self, name, *, fixed=False, regressed=False, protected_edit=False):
        path = self.root / name
        shutil.copytree(self.base, path)
        if fixed:
            (path / "app.py").write_text("fixed\n")
        if regressed:
            (path / "regress.txt").write_text("regression\n")
        if protected_edit:
            (path / "tests").mkdir()
            (path / "tests" / "protected_test.py").write_text("actor tampering\n")
        return path

    def test_actor_handle_is_opaque_and_receipt_is_sealed(self):
        validated = validate_evaluator_receipt(self.receipt)
        self.assertEqual(validated["protected_command_sha256"], object_sha256(
            self.definition.protected_command.to_dict()
        ))
        handle = actor_safe_handle(self.receipt)
        self.assertEqual(
            set(handle),
            {"schema_version", "evaluator_id", "evaluator_receipt_sha256"},
        )
        rendered = json.dumps(handle)
        self.assertNotIn("protected_test", rendered)
        self.assertNotIn("test_bug", rendered)
        self.assertNotIn("argv", rendered)

        receipt_path = write_evaluator_receipt(
            self.root / "private" / "evaluator_receipt.json", self.receipt
        )
        self.assertEqual(
            load_evaluator_receipt(receipt_path)["artifact_sha256"],
            self.receipt["artifact_sha256"],
        )
        with self.assertRaises(FileExistsError):
            write_evaluator_receipt(receipt_path, self.receipt)

        tampered = copy.deepcopy(self.receipt)
        tampered["protected_command"]["argv_template"].append("secret-selector")
        with self.assertRaisesRegex(ValueError, "seal mismatch"):
            validate_evaluator_receipt(tampered)

    def test_qualification_separates_infrastructure_and_oracle_from_outcome(self):
        before = (self.base / "app.py").read_text()
        runner = FakeCommandRunner()
        _, qualification = self.qualify(runner)
        verify_artifact(qualification, QUALIFICATION_SCHEMA)
        self.assertTrue(qualification["qualified"])
        self.assertEqual(qualification["status"], "qualified")
        self.assertTrue(
            qualification["infrastructure_preflight"]["public_environment_ok"]
        )
        self.assertTrue(
            qualification["repair_oracle_verification"]["base_failure_reproduced"]
        )
        self.assertTrue(
            qualification["repair_oracle_verification"]["gold_repair_resolved"]
        )
        self.assertTrue(
            qualification["repair_oracle_verification"]["not_a_model_outcome"]
        )
        self.assertEqual((self.base / "app.py").read_text(), before)
        self.assertEqual([item.stage for item in runner.invocations], [
            "public_base", "protected_base", "protected_gold"
        ])
        self.assertTrue(list((self.root / "qualification").rglob("stdout.log")))
        self.assertTrue(list((self.root / "qualification").rglob("execution.json")))

    def test_exact_resolution_and_f2p_p2p_scores(self):
        evaluator, qualification = self.qualify()
        fixed = self.candidate("fixed", fixed=True)
        result = evaluator.evaluate(fixed, qualification, self.root / "fixed-eval")
        verify_artifact(result, EVALUATION_SCHEMA)
        self.assertEqual(result["status"], "evaluated")
        self.assertTrue(result["scores"]["exact_protected_resolution"])
        self.assertEqual(result["scores"]["fail_to_pass"]["progress_fraction"], 1.0)
        self.assertEqual(result["scores"]["pass_to_pass"]["regressions"], 0)
        self.assertEqual((fixed / "app.py").read_text(), "fixed\n")
        expected_input = object_sha256({
            "candidate_workspace_sha256": result["candidate_workspace_sha256"],
            "evaluator_receipt_sha256": self.receipt["artifact_sha256"],
        })
        self.assertEqual(result["evaluator_input_sha256"], expected_input)

        broken = self.candidate("broken")
        broken_result = evaluator.evaluate(
            broken, qualification, self.root / "broken-eval"
        )
        self.assertEqual(broken_result["status"], "evaluated")
        self.assertFalse(broken_result["scores"]["exact_protected_resolution"])
        self.assertEqual(
            broken_result["scores"]["fail_to_pass"]["progress_fraction"], 0.0
        )

        regressed = self.candidate("regressed", fixed=True, regressed=True)
        regression = evaluator.evaluate(
            regressed, qualification, self.root / "regressed-eval"
        )
        self.assertFalse(regression["scores"]["exact_protected_resolution"])
        self.assertEqual(regression["scores"]["fail_to_pass"]["passed"], 1)
        self.assertEqual(regression["scores"]["pass_to_pass"]["regressions"], 1)

    def test_actor_test_edits_are_discarded_before_protected_evaluation(self):
        evaluator, qualification = self.qualify()
        candidate = self.candidate(
            "tampered-candidate", fixed=True, protected_edit=True
        )
        result = evaluator.evaluate(
            candidate, qualification, self.root / "tampered-eval"
        )
        self.assertTrue(result["scores"]["exact_protected_resolution"])
        self.assertEqual(
            result["protected_edit_paths_discarded"], ["tests/protected_test.py"]
        )
        self.assertEqual(
            (candidate / "tests" / "protected_test.py").read_text(), "actor tampering\n"
        )

    def test_infrastructure_failure_is_not_a_repair_outcome(self):
        runner = FakeCommandRunner(fail_public=True)
        evaluator = self.make_evaluator(runner)
        qualification = evaluator.qualify(self.root / "bad-qualification")
        self.assertFalse(qualification["qualified"])
        self.assertEqual(qualification["status"], "infrastructure_failed")
        self.assertFalse(
            qualification["infrastructure_preflight"]["public_environment_ok"]
        )
        with self.assertRaisesRegex(PermissionError, "lacks a successful"):
            evaluator.evaluate(
                self.candidate("candidate", fixed=True),
                qualification,
                self.root / "should-not-run",
            )
        self.assertFalse((self.root / "should-not-run").exists())

    def test_branch_callback_checks_opaque_handle_before_evaluation(self):
        evaluator, qualification = self.qualify()
        callback = evaluator.make_branch_callback(qualification)

        class Context:
            task_id = "wrong-task"
            evaluator_id = self.receipt["evaluator_id"]
            evaluator_receipt_sha256 = self.receipt["artifact_sha256"]
            workspace = self.base
            output_directory = self.root / "callback-eval"

        with self.assertRaisesRegex(ValueError, "branch task"):
            callback(Context())
        self.assertFalse((self.root / "callback-eval").exists())

    def test_real_protected_evaluator_is_post_inference_branch_outcome(self):
        evaluator, qualification = self.qualify()
        callback = evaluator.make_branch_callback(qualification)
        handle = evaluator.handle

        def policy_executor(context):
            if context.branch_name == "check":
                (context.workspace / "app.py").write_text("fixed\n")
            return {
                "agent_class": "PolicyAgent",
                "policy_event_schema": "live-agent-policy-v1",
                "policy_arm": context.arm,
                "seed_schedule_sha256": context.seed_schedule_sha256,
                "generation_seed_audit": {
                    "seed_schedule_sha256": context.seed_schedule_sha256,
                    "all_match": True,
                    "uses": [],
                },
                "initial_proposal_sha256": sha("identical pre-action proposal"),
                "checkpoint_original_proposal_sha256": context.original_proposal_sha256,
                "actor_exit_status": "Submitted",
                "actor_terminal_class": "submitted",
                "candidate_workspace_evaluable": True,
                "messages": [
                    *context.transcript,
                    {"role": "assistant", "content": context.branch_name},
                ],
                "policy_events": [{
                    "event_schema": "live-agent-policy-v1",
                    "trigger_decision": {"trigger": context.trigger_current_decision},
                }],
                "resource_counts": {
                    "model_calls": 1,
                    "tool_calls": 1,
                    "generated_tokens": 10,
                    "wall_seconds": 0.01,
                },
            }

        prefix = PrefixState(
            source_workspace=self.base,
            task_id=self.definition.task_id,
            model_id="fake-model",
            model_revision="revision-1",
            split="fit",
            decision_step=1,
            parent_run_id="parent",
            transcript=[{"role": "user", "content": "public issue only"}],
            model_rng_metadata={"seed": 1},
            continuation_seed_schedule={"proposal": 1, "continuation": 2},
            continuation_config={
                "episode_configuration": {"arm": "P0", "step_limit": 4},
                "model_calls_before_proposal": 0,
                "remaining_wall_seconds": 60,
                "decision_count_before_proposal": 0,
                "consecutive_format_errors_before_proposal": 0,
            },
            protocol_sha256=sha("protocol"),
            task_manifest_sha256=sha("manifest"),
            evaluator_id=handle["evaluator_id"],
            evaluator_receipt_sha256=handle["evaluator_receipt_sha256"],
            original_proposal_sha256=sha("original proposal artifact"),
            expected_proposal_sha256=sha("identical pre-action proposal"),
            checkpoint_id="d" * 64,
            checkpoint_artifact_sha256="e" * 64,
        )
        pair = CounterfactualBranchRunner(
            self.root / "branches", policy_executor, callback
        ).run_pair(prefix)
        self.assertEqual(pair["status"], "completed")
        self.assertFalse(
            pair["paired_outcomes"]["no_check"]["exact_protected_resolution"]
        )
        self.assertTrue(
            pair["paired_outcomes"]["check"]["exact_protected_resolution"]
        )
        self.assertEqual(
            set(pair["paired_evaluator_input_sha256"]), {"no_check", "check"}
        )


if __name__ == "__main__":
    unittest.main()
