from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
from types import SimpleNamespace
import sys
import tempfile
import unittest

from agentic_grounding_plan.live_agentic_v1.branch_runner import (
    BranchContext,
    proposal_replay_fingerprint,
)
from agentic_grounding_plan.live_agentic_v1.counterfactual_runner import (
    MLXPolicyBranchExecutor,
    PROTECTED_ENGINEERING_SMOKE,
    actor_handle_path,
    resolve_private_evaluator,
)
from agentic_grounding_plan.live_agentic_v1.tests.test_episode_runner import (
    FakeEnvironment,
    packet,
)
from minisweagent.exceptions import FormatError


def digest(value):
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, separators=(",", ":")
    ).encode()).hexdigest()


class ScheduledFakeModel:
    def __init__(self, *, malformed_verification_once=False):
        self.malformed_verification_once = malformed_verification_once
        self.config = SimpleNamespace(
            model_id="fake/model",
            revision="revision-1",
            seed=17,
            temperature=0.0,
            max_tokens=128,
            max_context_tokens=2048,
        )
        self.records = []
        self.reset(seed=17, temperature=0.0)

    def reset(self, *, seed, temperature=None):
        self.config.seed = seed
        if temperature is not None:
            self.config.temperature = temperature
        self.records = []
        self.counts = {"ordinary": 0, "verification": 0, "reconsideration": 0}
        self.schedule = None
        self.schedule_sha = None

    def configure_query_seed_schedule(self, schedule, *, schedule_sha256):
        self.schedule = dict(schedule)
        self.schedule_sha = schedule_sha256
        if digest(self.schedule) != schedule_sha256:
            raise ValueError("bad fake schedule")

    @staticmethod
    def format_message(**kwargs):
        return dict(kwargs)

    @staticmethod
    def format_observation_messages(message, outputs, template_vars=None):
        del message, template_vars
        return [{
            "role": "user",
            "content": f"<returncode>{value['returncode']}</returncode>\n<output>{value['output']}</output>",
            "extra": {"execution": value},
        } for value in outputs]

    def get_template_vars(self, **kwargs):
        return kwargs

    def serialize(self):
        return {"info": {"config": {"model": {"model_id": self.config.model_id}}}}

    @staticmethod
    def _message(content, seed, key):
        blocks = re.findall(r"```bash\s*\n(.*?)```", content, flags=re.DOTALL)
        tokens = [{
            "index": index + 1,
            "token_id": ord(character),
            "token_text": character,
            "char_start": index,
            "char_end": index + 1,
            "eos": False,
        } for index, character in enumerate(content)]
        generation = {
            "generation_seed": seed,
            "prompt_sha256": "a" * 64,
            "tokens": tokens,
            "generation_tokens": len(tokens),
            "query_seed_key": key,
        }
        return {
            "role": "assistant",
            "content": content,
            "extra": {
                "cost": 0.0,
                "actions": [{"command": blocks[0].strip()}] if len(blocks) == 1 else [],
                "generation": generation,
            },
        }

    def query(self, messages, **kwargs):
        del kwargs
        phase = str(messages[-1].get("extra", {}).get("policy_phase", ""))
        if phase.startswith("verification"):
            family = "verification"
            key = f"verification:{self.counts[family] + 1}"
            content = (
                "I forgot the required shell block."
                if self.malformed_verification_once and self.counts[family] == 0
                else "```bash\npwd\n```"
            )
        elif phase.startswith("reconsider"):
            family = "reconsideration"
            key = f"reconsideration:{self.counts[family] + 1}"
            content = packet("INSPECT", "echo checked")
        else:
            family = "ordinary"
            key = "proposal" if self.counts[family] == 0 else f"continuation:{self.counts[family]}"
            content = (
                packet("INSPECT", "echo inspect")
                if self.counts[family] == 0
                else packet("FINISH", "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT")
            )
        self.counts[family] += 1
        message = self._message(content, self.schedule[key], key)
        self.records.append(message["extra"]["generation"])
        if family == "verification" and not message["extra"]["actions"]:
            raise FormatError(
                message,
                {
                    "role": "user",
                    "content": "Return exactly one bash block.",
                    "extra": {
                        "policy_phase": "verification_bash_format_correction",
                        "seed_phase": "verification",
                    },
                },
            )
        return message


class CounterfactualIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.base = self.root / "base"
        self.base.mkdir()
        (self.base / "target.py").write_text("base\n")
        self.schedule = {
            "proposal": 101,
            "continuation:1": 102,
            "continuation:2": 103,
            "verification:1": 201,
            "verification:2": 202,
            "reconsideration:1": 301,
        }
        target = ScheduledFakeModel._message(
            packet("INSPECT", "echo inspect"), 101, "proposal"
        )
        self.expected = proposal_replay_fingerprint(target)
        self.continuation = {
            "episode_configuration": {
                "arm": "P0",
                "seed": 17,
                "temperature": 0.0,
                "step_limit": 8,
                "max_tokens": 128,
                "context_tokens": 2048,
                "wall_seconds": 120,
                "command_timeout": 10,
                "max_output_chars": 1000,
                "max_interventions": 1,
                "eligible_action_types": ["INSPECT", "TEST", "EDIT", "FINISH", "OTHER"],
            },
            "model_calls_before_proposal": 0,
            "remaining_wall_seconds": 120,
            "decision_count_before_proposal": 0,
            "consecutive_format_errors_before_proposal": 0,
            "format_error_limit": 3,
            "cost_limit": 0.0,
        }

    def context(self, branch_name, workspace):
        arm = "P_ALWAYS" if branch_name == "check" else "P0"
        return BranchContext(
            pair_id="1" * 64,
            branch_name=branch_name,
            arm=arm,
            trigger_current_decision=branch_name == "check",
            workspace=workspace,
            output_directory=workspace.parent,
            transcript=(
                {"role": "system", "content": "structured EVIDENCE_BASIS: EXPECTED_EFFECT:"},
                {"role": "user", "content": "fix the public issue"},
            ),
            model_rng_metadata={"actor_seed": 17},
            continuation_seed_schedule=self.schedule,
            continuation_config=self.continuation,
            seed_schedule_sha256=digest(self.schedule),
            task_id="repo__repo-1",
            model_id="fake/model",
            model_revision="revision-1",
            split="engineering_smoke",
            decision_step=1,
            parent_run_id="2" * 64,
            protocol_sha256="3" * 64,
            task_manifest_sha256="4" * 64,
            evaluator_id="opaque",
            evaluator_receipt_sha256="5" * 64,
            prefix_exact_workspace_sha256="6" * 64,
            prefix_scientific_workspace_sha256="7" * 64,
            prefix_transcript_sha256="8" * 64,
            prefix_rng_sha256="9" * 64,
            original_proposal_sha256="c" * 64,
            expected_proposal_sha256=self.expected,
            checkpoint_id="a" * 64,
            checkpoint_artifact_sha256="b" * 64,
        )

    def test_real_executor_keeps_continuation_seed_after_extra_check_calls(self):
        model = ScheduledFakeModel()
        executor = MLXPolicyBranchExecutor(
            model=model,
            model_key="fake",
            actor_task={
                "task_id": "repo__repo-1",
                "python_executable": sys.executable,
                "extra_pytest_plugins": [],
            },
            environment_factory=FakeEnvironment,
        )
        results = {}
        for name in ("no_check", "check"):
            branch = self.root / name
            workspace = branch / "workspace"
            workspace.mkdir(parents=True)
            (workspace / "target.py").write_text("base\n")
            results[name] = executor(self.context(name, workspace))
            self.assertTrue(results[name]["generation_seed_audit"]["all_match"])
            self.assertEqual(results[name]["initial_proposal_sha256"], self.expected)
            self.assertEqual(
                results[name]["checkpoint_original_proposal_sha256"], "c" * 64
            )
            self.assertEqual(results[name]["actor_exit_status"], "Submitted")
        no_check = {
            use["key"]: use["observed_seed"]
            for use in results["no_check"]["generation_seed_audit"]["uses"]
        }
        check = {
            use["key"]: use["observed_seed"]
            for use in results["check"]["generation_seed_audit"]["uses"]
        }
        self.assertEqual(no_check["continuation:1"], check["continuation:1"])
        self.assertIn("verification:1", check)
        self.assertIn("reconsideration:1", check)

    def test_reviewed_private_receipts_resolve_by_hash(self):
        for task_id, expected in PROTECTED_ENGINEERING_SMOKE.items():
            handle = actor_handle_path(task_id)
            self.assertEqual(handle.stem, expected["evaluator_receipt_sha256"])
            evaluator, qualification = resolve_private_evaluator(task_id)
            self.assertEqual(
                evaluator["artifact_sha256"], expected["evaluator_receipt_sha256"]
            )
            self.assertEqual(
                qualification["artifact_sha256"],
                expected["qualification_receipt_sha256"],
            )
        with self.assertRaises(PermissionError):
            actor_handle_path("django__django-16527")

    def test_verification_format_repair_stays_inside_check_phase(self):
        model = ScheduledFakeModel(malformed_verification_once=True)
        executor = MLXPolicyBranchExecutor(
            model=model,
            model_key="fake",
            actor_task={
                "task_id": "repo__repo-1",
                "python_executable": sys.executable,
                "extra_pytest_plugins": [],
            },
            environment_factory=FakeEnvironment,
        )
        branch = self.root / "format-repair"
        workspace = branch / "workspace"
        workspace.mkdir(parents=True)
        (workspace / "target.py").write_text("base\n")
        result = executor(self.context("check", workspace))
        keys = [use["key"] for use in result["generation_seed_audit"]["uses"]]
        self.assertEqual(
            keys,
            [
                "proposal",
                "verification:1",
                "verification:2",
                "reconsideration:1",
                "continuation:1",
            ],
        )
        self.assertEqual(result["actor_exit_status"], "Submitted")
        self.assertTrue(result["generation_seed_audit"]["all_match"])


if __name__ == "__main__":
    unittest.main()
