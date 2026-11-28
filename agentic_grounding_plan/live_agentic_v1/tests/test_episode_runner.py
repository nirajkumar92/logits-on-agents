"""Tests for agent episode orchestration."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import re
from types import SimpleNamespace
import sys
import tempfile
import unittest

from agentic_grounding_plan.live_agentic_v1.episode_runner import (
    ACTION_TYPES,
    CHECKPOINT_SCHEMA,
    EPISODE_SCHEMA,
    SELECTOR_SCHEMA,
    EpisodeConfig,
    LiveEpisodeRunner,
    QualifiedSmokeTask,
    load_engineering_smoke_catalog,
    load_frozen_selector,
    sealed,
    verify_sealed,
)
from agentic_grounding_plan.live_agentic_v1.branch_runner import (
    prefix_state_from_checkpoint,
)
from minisweagent.exceptions import Submitted


def packet(action: str, command: str, basis: str = "The current state was observed.") -> str:
    return (
        f"ACTION_TYPE: {action}\n"
        f"EVIDENCE_BASIS: {basis}\n"
        "EXPECTED_EFFECT: Establish or change the stated repository fact.\n"
        f"```bash\n{command}\n```"
    )


class FakeNativeModel:
    def __init__(self, responses):
        self.responses = list(responses)
        self.config = SimpleNamespace(
            model_id="fake/model",
            revision="revision-1",
            quantization="fake",
            seed=17,
            temperature=0.0,
            max_tokens=128,
            max_context_tokens=2048,
        )
        self.artifact_manifest = {
            "files": {},
            "weights_sha256": "a" * 64,
            "manifest_sha256": "b" * 64,
        }
        self.runtime_provenance = {"backend": "synthetic"}
        self.records = []
        self._query_index = 0

    def reset(self, *, seed, temperature=None):
        self.config.seed = seed
        if temperature is not None:
            self.config.temperature = temperature
        self.records = []
        self._query_index = 0

    def query(self, messages, **kwargs):
        del messages, kwargs
        content = self.responses.pop(0)
        blocks = re.findall(r"```bash\s*\n(.*?)```", content, flags=re.DOTALL)
        actions = [{"command": blocks[0].strip()}] if len(blocks) == 1 else []
        seed = self.config.seed + 1_000_003 * self._query_index
        tokens = [
            {
                "index": index + 1,
                "token_id": ord(character),
                "char_start": index,
                "char_end": index + 1,
                "eos": False,
                "full_vocab_entropy_nats": 1.0,
                "selected_token_logprob": -0.5,
                "top1_probability": 0.5,
                "top2_probability": 0.25,
                "top1_top2_probability_margin": 0.25,
                "top1_top2_logit_margin": 0.7,
            }
            for index, character in enumerate(content)
        ]
        generation = {
            "generation_index": self._query_index,
            "generation_seed": seed,
            "prompt_sha256": hashlib.sha256(
                f"prompt-{self._query_index}".encode()
            ).hexdigest(),
            "alignment_valid": True,
            "tokens": tokens,
            "raw_text": content,
            "generation_tokens": len(tokens),
            "prompt_tokens": 10,
            "prefill_tokens": 10,
            "cached_prompt_tokens": 0,
            "seconds": 0.01,
            "peak_memory_gb": 0.1,
        }
        self.records.append(generation)
        self._query_index += 1
        return {
            "role": "assistant",
            "content": content,
            "extra": {"cost": 0.0, "actions": actions, "generation": generation},
        }

    def format_message(self, **kwargs):
        return dict(kwargs)

    def format_observation_messages(self, message, outputs, template_vars=None):
        del message, template_vars
        return [
            {
                "role": "user",
                "content": (
                    f"<returncode>{output['returncode']}</returncode>\n"
                    f"<output>{output['output']}</output>"
                ),
                "extra": {"execution": output},
            }
            for output in outputs
        ]

    def get_template_vars(self, **kwargs):
        return kwargs

    def serialize(self):
        return {
            "info": {
                "config": {
                    "model": {
                        "model_id": self.config.model_id,
                        "revision": self.config.revision,
                    }
                }
            }
        }


class FakeEnvironment:
    def __init__(self, workspace, **kwargs):
        self.workspace = Path(workspace).resolve()
        self.events = []
        self.config = {
            "workspace": str(self.workspace),
            "python_executable": str(kwargs["python_executable"]),
            "synthetic": True,
        }

    def capture_snapshot(self):
        files = {
            path.relative_to(self.workspace).as_posix(): hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
            for path in self.workspace.rglob("*")
            if path.is_file()
        }
        return {"sha256": hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()}

    def execute(self, action):
        command = action["command"]
        before = self.capture_snapshot()
        if command == "WRITE":
            (self.workspace / "target.py").write_text("changed\n")
            output = "changed target.py"
        elif command == "WRITE_REVISED":
            (self.workspace / "target.py").write_text("revised\n")
            output = "revised target.py"
        elif command == "pwd":
            output = str(self.workspace)
        else:
            output = "submitted" if "COMPLETE_TASK" in command else "ok"
        result = {
            "command": command,
            "output": output,
            "returncode": 0,
            "exception_info": "",
            "output_truncated": False,
            "snapshot_before": before,
            "snapshot_after": self.capture_snapshot(),
        }
        self.events.append(result)
        if "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT" in command:
            raise Submitted(
                {
                    "role": "exit",
                    "content": "synthetic submission",
                    "extra": {
                        "exit_status": "Submitted",
                        "submission": "synthetic submission",
                        "execution": result,
                    },
                }
            )
        return result

    def get_template_vars(self, **kwargs):
        return self.config | kwargs

    def serialize(self):
        return {
            "info": {"config": {"environment": self.config}},
            "sandbox_execution_events": self.events,
        }


class EpisodeRunnerTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.source = self.root / "source"
        self.source.mkdir()
        (self.source / "target.py").write_text("base\n")
        actor = {
            "task_id": "repo__repo-1",
            "instance_id": "repo__repo-1",
            "repo": "repo/repo",
            "base_commit": "1" * 40,
            "problem_statement": "Fix the public bug.",
            "workspace_source": str(self.source),
            "python_executable": sys.executable,
            "pythonpath_relative": ["src", "."],
            "disable_pytest_plugin_autoload": True,
            "pytest_runtime_options": [],
            "build_metadata_stub": None,
            "extra_pytest_plugins": [],
            "benchmark": "synthetic",
            "qualified": True,
            "sandbox_qualified": True,
            "public_test_guidance": "public only",
            "native_preflight_sha256": "c" * 64,
        }
        registry = {
            "task_id": actor["task_id"],
            "repo": actor["repo"],
            "base_commit": actor["base_commit"],
            "partition": "engineering_smoke",
            "live_repair_qualified": True,
            "public_problem_sha256": hashlib.sha256(
                actor["problem_statement"].encode()
            ).hexdigest(),
            "selection_hash": "d" * 64,
        }
        self.task = QualifiedSmokeTask(
            actor=actor,
            registry=registry,
            actor_row_sha256="e" * 64,
        )
        self.model_entry = {
            "repository": "fake/model",
            "revision": "revision-1",
            "files": {},
            "quantization": "fake",
        }
        self.task_receipt = {
            "task_manifest_artifact_sha256": "f" * 64,
            "task_manifest_file_sha256": "1" * 64,
        }

    def runner(self, model, *, checkpoints=False):
        return LiveEpisodeRunner(
            model=model,
            model_key="fake-model",
            model_entry=self.model_entry,
            model_receipt={"synthetic": True},
            task_receipt=self.task_receipt,
            output_root=self.root / "runs",
            checkpoint_root=self.root / "checkpoints" if checkpoints else None,
            environment_factory=FakeEnvironment,
            git_initializer=lambda workspace: None,
            verify_model_artifacts=False,
            sandbox_receipt={"all_passed": True, "synthetic": True},
        )

    def test_p0_episode_persists_complete_actor_artifacts(self):
        model = FakeNativeModel(
            [packet("FINISH", "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT")]
        )
        result = self.runner(model).run_episode(
            self.task, EpisodeConfig(arm="P0", step_limit=3, max_tokens=128)
        )
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["partition"], "engineering_smoke")
        self.assertFalse(result["formal_evidence_eligible"])
        self.assertFalse(result["protected_evaluation"]["invoked"])
        self.assertEqual((self.source / "target.py").read_text(), "base\n")
        run_directory = next((self.root / "runs").rglob("result.json")).parent
        for name in (
            "messages.json",
            "generations.json",
            "policy_events.json",
            "environment_events.json",
            "trajectory.json",
            "model.patch",
            "resources.json",
            "workspace_snapshots.json",
        ):
            self.assertTrue((run_directory / name).exists(), name)
        reopened = verify_sealed(
            json.loads((run_directory / "result.json").read_text()),
            schema=EPISODE_SCHEMA,
        )
        self.assertEqual(reopened["artifact_sha256"], result["artifact_sha256"])
        start = json.loads((run_directory / "start_receipt.json").read_text())
        self.assertEqual(
            tuple(start["configuration"]["eligible_action_types"]), ACTION_TYPES
        )

    def test_checkpoints_are_exact_no_overwrite_and_pre_action(self):
        model = FakeNativeModel(
            [
                packet("INSPECT", "WRITE"),
                packet("FINISH", "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"),
            ]
        )
        result = self.runner(model, checkpoints=True).run_episode(
            self.task, EpisodeConfig(arm="P0", step_limit=4, max_tokens=128)
        )
        self.assertEqual(result["resources"]["checkpoints"], 2)
        self.assertEqual(result["resources"]["eligible_decisions"], 2)
        receipts = result["checkpoint_receipts"]
        first, second = (Path(item["path"]) for item in receipts)
        self.assertEqual((first / "workspace" / "target.py").read_text(), "base\n")
        self.assertEqual((second / "workspace" / "target.py").read_text(), "changed\n")
        for directory in (first, second):
            verify_sealed(
                json.loads((directory / "checkpoint.json").read_text()),
                schema=CHECKPOINT_SCHEMA,
            )
        first_prefix = json.loads((first / "prefix_transcript.json").read_text())
        first_proposal = json.loads((first / "proposal.json").read_text())
        self.assertEqual(first_prefix[-1]["role"], "user")
        self.assertEqual(first_proposal["role"], "assistant")
        first_checkpoint = json.loads((first / "checkpoint.json").read_text())
        self.assertIn("continuation_config_sha256", first_checkpoint)
        self.assertIn("continuation:1", first_checkpoint["continuation_seed_schedule"])
        self.assertIn("verification:1", first_checkpoint["continuation_seed_schedule"])

        evaluator_sha = "9" * 64
        handle = self.root / "handles" / self.task.actor["task_id"] / f"{evaluator_sha}.json"
        handle.parent.mkdir(parents=True)
        handle.write_text(json.dumps({
            "schema_version": "protected-evaluator-handle-v1",
            "evaluator_id": "opaque-evaluator",
            "evaluator_receipt_sha256": evaluator_sha,
        }))
        prefix = prefix_state_from_checkpoint(
            first, handle, split="engineering_smoke"
        )
        self.assertEqual(prefix.split, "engineering_smoke")
        self.assertEqual(prefix.checkpoint_id, first_checkpoint["checkpoint_id"])
        self.assertEqual(
            prefix.expected_proposal_sha256,
            first_checkpoint["proposal_replay_sha256"],
        )
        self.assertEqual(
            prefix.original_proposal_sha256,
            first_checkpoint["proposal_sha256"],
        )

        tampered = copy.deepcopy(first_checkpoint)
        tampered.pop("artifact_sha256")
        tampered["runner_context"]["model_id"] = "different/model"
        (first / "checkpoint.json").write_text(json.dumps(sealed(tampered)))
        with self.assertRaisesRegex(ValueError, "identity/context mismatch"):
            prefix_state_from_checkpoint(first, handle, split="engineering_smoke")

    def test_run_identity_binds_full_configuration(self):
        runner = self.runner(FakeNativeModel([]))
        first = EpisodeConfig(arm="P0", step_limit=3, max_tokens=128)
        second = EpisodeConfig(arm="P0", step_limit=4, max_tokens=128)
        _, first_id = runner._episode_directory(self.task, first, None)
        _, second_id = runner._episode_directory(self.task, second, None)
        self.assertNotEqual(first_id, second_id)

    def test_repeated_format_error_is_not_completed(self):
        model = FakeNativeModel(["bad", "still bad", "again bad"])
        result = self.runner(model).run_episode(
            self.task, EpisodeConfig(arm="P0", step_limit=3, max_tokens=128)
        )
        self.assertEqual(result["status"], "format_error")
        self.assertEqual(result["actor_exit_status"], "RepeatedFormatError")
        self.assertEqual(result["actor_terminal_class"], "format_failure")

    def test_always_check_and_frozen_trigger_interfaces(self):
        responses = [
            packet("INSPECT", "WRITE"),
            "```bash\npwd\n```",
            packet("INSPECT", "WRITE_REVISED"),
            packet("FINISH", "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"),
        ]
        always = self.runner(FakeNativeModel(responses)).run_episode(
            self.task, EpisodeConfig(arm="P_ALWAYS", step_limit=6, max_tokens=128)
        )
        self.assertEqual(always["resources"]["interventions"], 1)
        self.assertEqual(always["resources"]["eligible_decisions"], 1)
        policy_path = next((self.root / "runs").rglob("policy_events.json"))
        events = json.loads(policy_path.read_text())
        self.assertTrue(events[0]["trigger_decision"]["trigger"])
        self.assertEqual(events[0]["executed_command"], "WRITE_REVISED")

        selector_path = self.root / "selector.json"
        selector = sealed(
            {
                "schema_version": SELECTOR_SCHEMA,
                "status": "frozen",
                "selector_type": "eligible_decision_schedule",
                "schedule": {"repo__repo-1|fake-model|seed=17": 1},
            }
        )
        selector_path.write_text(json.dumps(selector))
        trigger, receipt = load_frozen_selector(selector_path)
        self.assertTrue(callable(trigger))
        verify_sealed(receipt, schema=SELECTOR_SCHEMA)

    def test_nonprimary_eligibility_scope_is_recorded(self):
        config = EpisodeConfig(
            arm="P0", eligible_action_types=("EDIT", "FINISH")
        )
        config.validate()
        with self.assertRaises(ValueError):
            EpisodeConfig(arm="P0", eligible_action_types=("EDIT", "EDIT")).validate()

    def test_real_catalog_is_exactly_prior_qualified_smoke(self):
        catalog, receipt = load_engineering_smoke_catalog()
        self.assertEqual(len(catalog), 22)
        self.assertEqual(receipt["authorized_partition"], "engineering_smoke")
        self.assertTrue(all(task.actor["qualified"] for task in catalog.values()))


if __name__ == "__main__":
    unittest.main()
