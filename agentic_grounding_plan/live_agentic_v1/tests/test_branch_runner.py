"""Tests for sealed counterfactual branch execution."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from agentic_grounding_plan.live_agentic_v1.branch_runner import (
    CounterfactualBranchRunner,
    FREEZE_SCHEMA_VERSION,
    PrefixState,
    exact_tree_snapshot,
    make_freeze_receipt,
    proposal_replay_fingerprint,
    verify_sealed,
)
from agentic_grounding_plan.live_agentic_v1.protected_evaluation import (
    EVALUATION_SCHEMA,
    seal_artifact,
)


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


class FakePolicyExecutor:
    def __init__(self, *, mismatch_proposal: bool = False, fail_branch: str | None = None):
        self.contexts = []
        self.mismatch_proposal = mismatch_proposal
        self.fail_branch = fail_branch

    def __call__(self, context):
        self.contexts.append(context)
        self.assert_prefix(context)
        if context.branch_name == self.fail_branch:
            raise RuntimeError("injected continuation failure")
        value = "checked\n" if context.branch_name == "check" else "normal\n"
        (context.workspace / "result.txt").write_text(value)
        proposal = sha("same proposal")
        if self.mismatch_proposal and context.branch_name == "check":
            proposal = sha("different proposal")
        messages = [*context.transcript, {"role": "assistant", "content": value.strip()}]
        events = [{
            "event_schema": "live-agent-policy-v1",
            "branch": context.branch_name,
            "trigger_decision": {"trigger": context.trigger_current_decision},
        }]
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
            "initial_proposal_sha256": proposal,
            "checkpoint_original_proposal_sha256": context.original_proposal_sha256,
            "actor_exit_status": "Submitted",
            "actor_terminal_class": "submitted",
            "candidate_workspace_evaluable": True,
            "messages": messages,
            "policy_events": events,
            "resource_counts": {
                "model_calls": 3 if context.branch_name == "check" else 1,
                "tool_calls": 2 if context.branch_name == "check" else 1,
                "generated_tokens": 30 if context.branch_name == "check" else 10,
                "wall_seconds": .2 if context.branch_name == "check" else .1,
            },
        }

    @staticmethod
    def assert_prefix(context):
        assert (context.workspace / "target.py").read_text() == "print('base')\n"
        assert context.transcript[0]["content"] == "prefix"
        assert context.model_rng_metadata["actor_seed"] == 17
        assert context.continuation_seed_schedule["proposal"] == 101
        assert context.evaluator_id == "opaque-protected-evaluator"
        assert context.evaluator_receipt_sha256 == "c" * 64
        assert not hasattr(context, "evaluator_spec")


class FakeProtectedEvaluator:
    def __init__(self, *, fail_branch: str | None = None, mismatch_input: bool = False):
        self.contexts = []
        self.fail_branch = fail_branch
        self.mismatch_input = mismatch_input

    def __call__(self, context):
        self.contexts.append(context)
        status = "evaluation_error" if context.branch_name == self.fail_branch else "evaluated"
        evaluator_input = "d" * 64 if self.mismatch_input else context.evaluator_input_sha256
        body = {
            "schema_version": EVALUATION_SCHEMA,
            "artifact_type": "protected_repair_evaluation",
            "task_id": context.task_id,
            "split": context.split,
            "evaluator_id": context.evaluator_id,
            "evaluator_receipt_sha256": context.evaluator_receipt_sha256,
            "candidate_workspace_sha256": context.candidate_workspace_sha256,
            "evaluator_input_sha256": evaluator_input,
            "status": status,
            "error": {"type": "Injected", "message": "failure"} if status != "evaluated" else None,
            "scores": {
                "exact_protected_resolution": context.branch_name == "check",
                "fail_to_pass": {"available": True, "total": 1, "passed": int(context.branch_name == "check")},
                "pass_to_pass": {"available": False, "total": 0, "regressions": 0},
            },
            "evaluator_resource_counts": {
                "test_invocations": 1,
                "wall_seconds": 0.05,
                "collected_tests": 1,
            },
        }
        return seal_artifact(body)


class BranchRunnerTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.source = self.root / "source"
        self.source.mkdir()
        (self.source / "target.py").write_text("print('base')\n")
        (self.source / ".git").mkdir()
        (self.source / ".git" / "config").write_text("[core]\n")
        (self.source / "link.py").symlink_to("target.py")
        self.prefix = PrefixState(
            source_workspace=self.source,
            task_id="django__django-1",
            model_id="gemma3-1b",
            model_revision="abc123",
            split="fit",
            decision_step=2,
            parent_run_id="parent-1",
            transcript=[{"role": "user", "content": "prefix"}],
            model_rng_metadata={"actor_seed": 17, "query_index": 2},
            continuation_seed_schedule={"proposal": 101, "verification": 102, "reconsider": 103, "continuation:3": 104},
            continuation_config={
                "episode_configuration": {
                    "arm": "P0",
                    "step_limit": 8,
                },
                "model_calls_before_proposal": 1,
                "remaining_wall_seconds": 100,
                "decision_count_before_proposal": 1,
                "consecutive_format_errors_before_proposal": 0,
            },
            protocol_sha256="a" * 64,
            task_manifest_sha256="b" * 64,
            evaluator_id="opaque-protected-evaluator",
            evaluator_receipt_sha256="c" * 64,
            original_proposal_sha256=sha("original proposal artifact"),
            expected_proposal_sha256=sha("same proposal"),
            checkpoint_id="d" * 64,
            checkpoint_artifact_sha256="e" * 64,
        )

    def test_pair_clones_exact_prefix_and_seals_outputs(self):
        before = exact_tree_snapshot(self.source)
        executor = FakePolicyExecutor()
        output = self.root / "out"
        evaluator = FakeProtectedEvaluator()
        result = CounterfactualBranchRunner(output, executor, evaluator).run_pair(self.prefix)
        self.assertEqual(result["status"], "completed")
        self.assertTrue(result["prefix_checks"]["initial_proposal_equivalent"])
        self.assertEqual(exact_tree_snapshot(self.source), before)
        self.assertEqual(len(executor.contexts), 2)
        self.assertEqual(len(evaluator.contexts), 2)
        workspaces = {context.branch_name: context.workspace for context in executor.contexts}
        self.assertEqual((workspaces["no_check"] / "result.txt").read_text(), "normal\n")
        self.assertEqual((workspaces["check"] / "result.txt").read_text(), "checked\n")
        self.assertNotEqual(workspaces["no_check"], workspaces["check"])
        pair_path = next(output.rglob("pair_result.json"))
        reopened = json.loads(pair_path.read_text())
        verify_sealed(reopened, schema_version="live-agent-counterfactual-v1")
        self.assertIn(
            "core/branches.py",
            reopened["prefix_identity"]["counterfactual_implementation_sha256"],
        )
        for branch_path in output.rglob("branch_result.json"):
            verify_sealed(json.loads(branch_path.read_text()), schema_version="live-agent-counterfactual-v1")
        self.assertTrue(list(output.rglob("model.patch")))
        self.assertTrue(list(output.rglob("changes.json")))

    def test_replay_fingerprint_binds_native_logit_metrics_not_timing(self):
        message = {
            "role": "assistant",
            "content": "```bash\npwd\n```",
            "extra": {
                "actions": [{"command": "pwd"}],
                "generation": {
                    "prompt_sha256": "a" * 64,
                    "generation_seed": 17,
                    "seconds": 0.1,
                    "tokens": [{
                        "token_id": 1,
                        "token_text": "x",
                        "eos": False,
                        "full_vocab_entropy_nats": 1.25,
                        "selected_token_logprob": -0.5,
                    }],
                },
            },
        }
        original = proposal_replay_fingerprint(message)
        timing_only = json.loads(json.dumps(message))
        timing_only["extra"]["generation"]["seconds"] = 9.9
        self.assertEqual(proposal_replay_fingerprint(timing_only), original)
        changed_logit = json.loads(json.dumps(message))
        changed_logit["extra"]["generation"]["tokens"][0][
            "full_vocab_entropy_nats"
        ] = 1.5
        self.assertNotEqual(proposal_replay_fingerprint(changed_logit), original)

    def test_pair_identity_rejects_invalid_implementation_hash(self):
        with self.assertRaisesRegex(ValueError, "SHA256"):
            CounterfactualBranchRunner(
                self.root / "out",
                FakePolicyExecutor(),
                FakeProtectedEvaluator(),
                implementation_sha256={"counterfactual_runner.py": "not-a-hash"},
            )

    def test_different_initial_proposal_invalidates_pair(self):
        result = CounterfactualBranchRunner(
            self.root / "out", FakePolicyExecutor(mismatch_proposal=True), FakeProtectedEvaluator()
        ).run_pair(self.prefix)
        self.assertEqual(result["status"], "invalid_pair")
        self.assertFalse(result["prefix_checks"]["initial_proposal_equivalent"])

    def test_one_branch_failure_is_saved_and_other_branch_still_runs(self):
        executor = FakePolicyExecutor(fail_branch="no_check")
        result = CounterfactualBranchRunner(
            self.root / "out", executor, FakeProtectedEvaluator()
        ).run_pair(self.prefix)
        self.assertEqual(result["status"], "invalid_pair")
        self.assertEqual(result["branch_status"]["no_check"], "error")
        self.assertEqual(result["branch_status"]["check"], "completed")
        self.assertEqual(len(executor.contexts), 2)
        failed = [json.loads(path.read_text()) for path in (self.root / "out").rglob("branch_result.json")]
        failed = next(value for value in failed if value["branch_name"] == "no_check")
        self.assertEqual(failed["error"]["type"], "RuntimeError")

    def test_executor_contract_failure_is_visible(self):
        def broken_executor(context):
            return {"policy_arm": context.arm}

        result = CounterfactualBranchRunner(
            self.root / "out", broken_executor, FakeProtectedEvaluator()
        ).run_pair(self.prefix)
        self.assertEqual(result["status"], "invalid_pair")
        for path in (self.root / "out").rglob("branch_result.json"):
            record = json.loads(path.read_text())
            self.assertEqual(record["status"], "error")
            self.assertEqual(record["error"]["type"], "ValueError")

    def test_executor_cannot_self_report_protected_outcome(self):
        class LeakingExecutor(FakePolicyExecutor):
            def __call__(self, context):
                result = super().__call__(context)
                result["outcome"] = {"claimed_success": True}
                return result

        evaluator = FakeProtectedEvaluator()
        result = CounterfactualBranchRunner(
            self.root / "out", LeakingExecutor(), evaluator
        ).run_pair(self.prefix)
        self.assertEqual(result["status"], "invalid_pair")
        self.assertEqual(len(evaluator.contexts), 0)
        for path in (self.root / "out").rglob("branch_result.json"):
            record = json.loads(path.read_text())
            self.assertIn("protected evaluator boundary", record["error"]["message"])

    def test_evaluator_failure_or_wrong_input_hash_invalidates_pair(self):
        failed = CounterfactualBranchRunner(
            self.root / "failed", FakePolicyExecutor(),
            FakeProtectedEvaluator(fail_branch="check"),
        ).run_pair(self.prefix)
        self.assertEqual(failed["status"], "invalid_pair")
        self.assertEqual(failed["branch_status"]["check"], "evaluation_error")
        self.assertEqual(failed["branch_status"]["no_check"], "completed")

        mismatched = CounterfactualBranchRunner(
            self.root / "mismatch", FakePolicyExecutor(),
            FakeProtectedEvaluator(mismatch_input=True),
        ).run_pair(self.prefix)
        self.assertEqual(mismatched["status"], "invalid_pair")
        self.assertEqual(
            set(mismatched["branch_status"].values()), {"evaluation_error"}
        )

    def test_evaluator_exception_detail_stays_in_protected_directory(self):
        def private_failure(_context):
            raise RuntimeError("SECRET_PRIVATE_COMMAND --hidden-test")

        result = CounterfactualBranchRunner(
            self.root / "out", FakePolicyExecutor(), private_failure
        ).run_pair(self.prefix)
        self.assertEqual(result["status"], "invalid_pair")
        for path in (self.root / "out").rglob("branch_result.json"):
            branch = json.loads(path.read_text())
            self.assertEqual(branch["error"]["type"], "ProtectedEvaluatorException")
            self.assertNotIn("SECRET_PRIVATE_COMMAND", path.read_text())
        private_errors = list(
            (self.root / "out").rglob("protected_evaluation/private_error.json")
        )
        self.assertEqual(len(private_errors), 2)
        self.assertTrue(
            all("SECRET_PRIVATE_COMMAND" in path.read_text() for path in private_errors)
        )

    def test_protected_evaluator_cannot_mutate_candidate_workspace(self):
        class MutatingEvaluator(FakeProtectedEvaluator):
            def __call__(self, context):
                result = super().__call__(context)
                (context.workspace / "evaluator-leak.txt").write_text("forbidden\n")
                return result

        result = CounterfactualBranchRunner(
            self.root / "out", FakePolicyExecutor(), MutatingEvaluator()
        ).run_pair(self.prefix)
        self.assertEqual(result["status"], "invalid_pair")
        self.assertEqual(set(result["branch_status"].values()), {"evaluation_error"})
        for path in (self.root / "out").rglob("branch_result.json"):
            record = json.loads(path.read_text())
            self.assertFalse(record["evaluation_workspace_unchanged"])
            self.assertEqual(record["error"]["type"], "EvaluatorMutationError")

    def test_check_branch_without_actual_intervention_is_invalid(self):
        class MissingIntervention(FakePolicyExecutor):
            def __call__(self, context):
                result = super().__call__(context)
                result["policy_events"][0]["trigger_decision"]["trigger"] = False
                return result

        result = CounterfactualBranchRunner(
            self.root / "out", MissingIntervention(), FakeProtectedEvaluator()
        ).run_pair(self.prefix)
        self.assertEqual(result["status"], "invalid_pair")
        self.assertEqual(result["branch_status"]["no_check"], "completed")
        self.assertEqual(result["branch_status"]["check"], "error")

    def test_existing_pair_directory_is_never_overwritten(self):
        runner = CounterfactualBranchRunner(
            self.root / "out", FakePolicyExecutor(), FakeProtectedEvaluator()
        )
        runner.run_pair(self.prefix)
        with self.assertRaises(FileExistsError):
            runner.run_pair(self.prefix)

    def test_test_split_requires_matching_sealed_freeze_receipt(self):
        test_prefix = PrefixState(**(self.prefix.__dict__ | {"split": "test"}))
        executor = FakePolicyExecutor()
        with self.assertRaisesRegex(PermissionError, "TEST is locked"):
            CounterfactualBranchRunner(
                self.root / "out", executor, FakeProtectedEvaluator()
            ).run_pair(test_prefix)
        self.assertFalse((self.root / "out").exists())

        receipt_path = self.root / "freeze.json"
        receipt = make_freeze_receipt(
            protocol_sha256=test_prefix.protocol_sha256,
            test_manifest_sha256=test_prefix.task_manifest_sha256,
            frozen_inputs={
                "models": ["gemma3-1b"],
                "policy": "strict",
                "evaluator_receipts_sha256_by_task": {
                    test_prefix.task_id: test_prefix.evaluator_receipt_sha256
                },
            },
        )
        self.assertEqual(receipt["schema_version"], FREEZE_SCHEMA_VERSION)
        receipt_path.write_text(json.dumps(receipt))
        result = CounterfactualBranchRunner(
            self.root / "out", executor, FakeProtectedEvaluator(), freeze_receipt_path=receipt_path
        ).run_pair(test_prefix)
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["freeze_receipt_sha256"], receipt["artifact_sha256"])

    def test_test_lock_is_checked_before_transcript_or_workspace_access(self):
        class PrivateTranscript:
            def __len__(self):
                raise AssertionError("TEST transcript was inspected before authorization")

            def __iter__(self):
                raise AssertionError("TEST transcript was inspected before authorization")

        test_prefix = PrefixState(**(
            self.prefix.__dict__
            | {
                "split": "test",
                "source_workspace": self.root / "unmaterialized-test-workspace",
                "transcript": PrivateTranscript(),
            }
        ))
        with self.assertRaisesRegex(PermissionError, "TEST is locked"):
            CounterfactualBranchRunner(
                self.root / "out", FakePolicyExecutor(), FakeProtectedEvaluator()
            ).run_pair(test_prefix)
        self.assertFalse((self.root / "out").exists())

    def test_bad_or_mismatched_freeze_receipt_is_rejected_before_clone(self):
        test_prefix = PrefixState(**(self.prefix.__dict__ | {"split": "test"}))
        receipt_path = self.root / "freeze.json"
        receipt = make_freeze_receipt(
            protocol_sha256="c" * 64,
            test_manifest_sha256=test_prefix.task_manifest_sha256,
            frozen_inputs={},
        )
        receipt_path.write_text(json.dumps(receipt))
        with self.assertRaisesRegex(PermissionError, "protocol hash"):
            CounterfactualBranchRunner(
                self.root / "out", FakePolicyExecutor(), FakeProtectedEvaluator(), freeze_receipt_path=receipt_path
            ).run_pair(test_prefix)
        self.assertFalse((self.root / "out").exists())

        receipt["status"] = "changed"
        receipt_path.write_text(json.dumps(receipt))
        with self.assertRaisesRegex(ValueError, "seal mismatch"):
            CounterfactualBranchRunner(
                self.root / "out", FakePolicyExecutor(), FakeProtectedEvaluator(), freeze_receipt_path=receipt_path
            ).run_pair(test_prefix)

    def test_source_and_output_must_be_separate_trees(self):
        runner = CounterfactualBranchRunner(
            self.source / "nested-output", FakePolicyExecutor(), FakeProtectedEvaluator()
        )
        with self.assertRaisesRegex(ValueError, "must not contain"):
            runner.run_pair(self.prefix)


if __name__ == "__main__":
    unittest.main()
