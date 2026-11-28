#!/usr/bin/env python3
"""Concrete actor-only runner for live engineering-smoke episodes.

This module is intentionally on the actor side of the evaluation boundary.  It
loads only the public issue text and the previously qualified local runtime,
then connects :class:`NativeLogitMLXModel`, :class:`PolicyAgent`, and the macOS
``SandboxEnvironment``.  It never imports protected evaluation code and never
accepts gold patches, private test selectors, evaluator commands, or outcomes.

Every arm starts from an independent copy of the qualified pristine source.
The runner retains the complete workspace, transcript, native-logit records,
policy and environment events, patch, snapshots, resource accounting, and
cryptographic receipts.  Optional pre-execution checkpoints are exact,
content-addressed, sealed, and never overwritten; they are the actor-safe
prefix material later consumed by the separate counterfactual branch runner.
"""

from __future__ import annotations

import argparse
import copy
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
from typing import Any, Callable, Mapping, Sequence


HERE = Path(__file__).resolve().parent
PACKAGE_ROOT = HERE.parent
STUDY = PACKAGE_ROOT.parent / "study"
DEFAULT_ACTOR_MANIFEST = STUDY / "benchmark_data" / "actor_tasks.json"
DEFAULT_TASK_MANIFEST = PACKAGE_ROOT / "manifests" / "task_manifest.json"
DEFAULT_MODEL_MANIFEST = PACKAGE_ROOT / "model_manifest.json"
DEFAULT_SANDBOX_RECEIPT = STUDY / "sandbox_validation.json"
DEFAULT_OUTPUT = PACKAGE_ROOT / "runs" / "engineering_smoke_v1"

EPISODE_SCHEMA = "live-agent-episode-v1"
CHECKPOINT_SCHEMA = "live-agent-prefix-checkpoint-v2"
SELECTOR_SCHEMA = "live-agent-frozen-selector-v1"
ARMS = ("N0", "P0", "P_ALWAYS", "P_TRIGGER")

PRIVATE_ACTOR_FIELDS = {
    "patch",
    "test_patch",
    "FAIL_TO_PASS",
    "PASS_TO_PASS",
    "hints_text",
    "gold_patch",
    "evaluator_command",
    "protected_tests",
    "outcome",
}


try:  # Package execution.
    from .artifacts import (
        canonical_bytes,
        file_sha256,
        object_sha256,
        sealed,
        slug,
        verify_sealed,
        write_json,
        write_sealed,
    )
    from .branches import (
        create_prefix_patch,
        exact_tree_snapshot,
        proposal_replay_fingerprint,
        scientific_tree_snapshot,
    )
    from ..build_task_manifest import validate_manifest
    from ..live_harness import ACTION_TYPES, PolicyAgent, Trigger, make_scheduled_trigger
    from ..models.mlx_adapter import ContextBudgetExceeded, NativeLogitMLXModel
    from ..models.loader import build_model, load_model_receipt
except ImportError:  # pragma: no cover - direct execution from this folder.
    from agentic_grounding_plan.live_agentic_v1.core.artifacts import (
        canonical_bytes,
        file_sha256,
        object_sha256,
        sealed,
        slug,
        verify_sealed,
        write_json,
        write_sealed,
    )
    from agentic_grounding_plan.live_agentic_v1.core.branches import (
        create_prefix_patch,
        exact_tree_snapshot,
        proposal_replay_fingerprint,
        scientific_tree_snapshot,
    )
    from agentic_grounding_plan.live_agentic_v1.build_task_manifest import validate_manifest
    from agentic_grounding_plan.live_agentic_v1.live_harness import (
        ACTION_TYPES,
        PolicyAgent,
        Trigger,
        make_scheduled_trigger,
    )
    from agentic_grounding_plan.live_agentic_v1.models.mlx_adapter import (
        ContextBudgetExceeded,
        NativeLogitMLXModel,
    )
    from agentic_grounding_plan.live_agentic_v1.models.loader import (
        build_model,
        load_model_receipt,
    )

# live_harness adds the pinned study/vendor paths before this import.
from sandbox_environment import SandboxEnvironment  # type: ignore  # noqa: E402


SYSTEM_TEMPLATE = """You are a software engineering agent fixing an issue in an existing repository.
Each response must contain exactly one fenced bash code block with one shell command. Inspect source, edit files, and run relevant tests. Each command starts in the repository root in a fresh shell; the workspace persists. Never assume a command succeeded before reading its raw result.

This is a local macOS sandbox with no network. Use python for the provided task-specific Python environment and python -m pytest for pytest. Interactive editors are unavailable. Prefer small targeted edits. Do not run background processes or access paths outside the repository.

When the task is complete, submit with this single command:
```bash
echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT
```
"""

INSTANCE_TEMPLATE = """Resolve this public repository issue:
{{task}}

The task-specific Python environment is already on PATH. The repository root and src directory are on PYTHONPATH. Third-party pytest plugin autoload is disabled, and pytest configuration lookup is confined to this workspace. Select only relevant public tests using the repository's own instructions. You have at most {{step_limit}} model actions. Do not claim success without executing evidence. Finish with the submission command when ready.
"""


def assert_disjoint_trees(first: Path, second: Path, *, names: str) -> None:
    first = first.resolve()
    second = second.resolve()
    if first == second or first in second.parents or second in first.parents:
        raise ValueError(f"{names} must not contain one another: {first}, {second}")


def initialize_pristine_git(workspace: Path) -> None:
    """Create an actor-local baseline without reading user Git configuration."""

    environment = {
        "PATH": "/Library/Developer/CommandLineTools/usr/bin:/usr/bin:/bin",
        "HOME": str(workspace / ".home"),
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_AUTHOR_DATE": "2000-01-01T00:00:00+0000",
        "GIT_COMMITTER_DATE": "2000-01-01T00:00:00+0000",
    }
    commands = (
        ["git", "init", "-q"],
        ["git", "add", "-A"],
        [
            "git",
            "-c",
            "user.name=Local benchmark",
            "-c",
            "user.email=local-benchmark@example.invalid",
            "commit",
            "-qm",
            "Pristine benchmark base",
        ],
    )
    for command in commands:
        completed = subprocess.run(
            command,
            cwd=workspace,
            env=environment,
            capture_output=True,
            text=True,
            check=False,
        )
        if completed.returncode:
            raise RuntimeError(
                "local benchmark Git initialization failed: "
                + completed.stderr[-2000:]
            )


def _safe_actor_task(task: Mapping[str, Any]) -> dict[str, Any]:
    leaked = PRIVATE_ACTOR_FIELDS.intersection(task)
    if leaked:
        raise ValueError(f"actor task contains private evaluator fields: {sorted(leaked)}")
    allowed = (
        "task_id",
        "instance_id",
        "repo",
        "base_commit",
        "problem_statement",
        "workspace_source",
        "python_executable",
        "pythonpath_relative",
        "disable_pytest_plugin_autoload",
        "pytest_runtime_options",
        "build_metadata_stub",
        "extra_pytest_plugins",
        "benchmark",
        "qualified",
        "sandbox_qualified",
        "public_test_guidance",
        "native_preflight_sha256",
    )
    return {key: copy.deepcopy(task[key]) for key in allowed if key in task}


@dataclass(frozen=True)
class QualifiedSmokeTask:
    actor: dict[str, Any]
    registry: dict[str, Any]
    actor_row_sha256: str


def load_engineering_smoke_catalog(
    task_manifest_path: Path = DEFAULT_TASK_MANIFEST,
    actor_manifest_path: Path = DEFAULT_ACTOR_MANIFEST,
) -> tuple[dict[str, QualifiedSmokeTask], dict[str, Any]]:
    """Return only tasks jointly authorized by both public actor manifests."""

    task_manifest_path = Path(task_manifest_path).resolve()
    actor_manifest_path = Path(actor_manifest_path).resolve()
    registry = json.loads(task_manifest_path.read_text())
    validate_manifest(registry)
    actor_file_hash = file_sha256(actor_manifest_path)
    expected_actor_hash = registry["input_receipts"]["native_prior_manifest_sha256"]
    if actor_file_hash != expected_actor_hash:
        raise ValueError("prior qualified actor manifest differs from task-registry receipt")
    raw_actor_tasks = json.loads(actor_manifest_path.read_text())
    if not isinstance(raw_actor_tasks, list):
        raise TypeError("prior actor manifest must be a list")
    actor_by_id = {str(task["task_id"]): task for task in raw_actor_tasks}
    smoke_entries = registry["partitions"]["engineering_smoke"]
    catalog: dict[str, QualifiedSmokeTask] = {}
    for public in smoke_entries:
        task_id = str(public["task_id"])
        task = actor_by_id.get(task_id)
        if task is None:
            raise ValueError(f"engineering-smoke task absent from prior actor manifest: {task_id}")
        safe = _safe_actor_task(task)
        if not task.get("qualified") or not task.get("sandbox_qualified"):
            raise PermissionError(f"prior actor task is not fully qualified: {task_id}")
        if not public.get("live_repair_qualified") or public.get("partition") != "engineering_smoke":
            raise PermissionError(f"registry task is not engineering-smoke qualified: {task_id}")
        comparisons = {
            "repo": (task.get("repo"), public.get("repo")),
            "base_commit": (task.get("base_commit"), public.get("base_commit")),
            "source_path": (
                str(Path(task["workspace_source"]).resolve()),
                str(Path(public["source_path"]).resolve()),
            ),
            "problem_sha256": (
                hashlib.sha256(str(task["problem_statement"]).encode()).hexdigest(),
                public.get("public_problem_sha256"),
            ),
        }
        mismatches = [name for name, values in comparisons.items() if values[0] != values[1]]
        if mismatches:
            raise ValueError(f"actor/public task receipt mismatch for {task_id}: {mismatches}")
        source = Path(task["workspace_source"]).resolve()
        python = Path(task["python_executable"]).absolute()
        if not source.is_dir() or not python.is_file():
            raise FileNotFoundError(f"qualified task runtime is missing for {task_id}")
        catalog[task_id] = QualifiedSmokeTask(
            actor=safe,
            registry=copy.deepcopy(public),
            actor_row_sha256=object_sha256(safe),
        )
    if set(catalog) != {str(entry["task_id"]) for entry in smoke_entries}:
        raise AssertionError("engineering-smoke catalog membership changed")
    receipt = {
        "task_manifest_path": str(task_manifest_path),
        "task_manifest_artifact_sha256": registry["artifact_sha256"],
        "task_manifest_file_sha256": file_sha256(task_manifest_path),
        "actor_manifest_path": str(actor_manifest_path),
        "actor_manifest_file_sha256": actor_file_hash,
        "authorized_partition": "engineering_smoke",
        "authorized_task_count": len(catalog),
    }
    return catalog, receipt


def runtime_receipt(task: Mapping[str, Any]) -> dict[str, Any]:
    python = Path(task["python_executable"]).absolute()
    resolved = python.resolve()
    environment_root = python.parent.parent.resolve()
    metadata_files: dict[str, dict[str, Any]] = {}
    candidates: list[Path] = []
    pyvenv = environment_root / "pyvenv.cfg"
    if pyvenv.is_file():
        candidates.append(pyvenv)
    for site in sorted((environment_root / "lib").glob("python*/site-packages")):
        for dist in sorted(site.glob("*.dist-info")):
            for name in ("METADATA", "RECORD", "WHEEL", "direct_url.json"):
                candidate = dist / name
                if candidate.is_file():
                    candidates.append(candidate)
    for candidate in candidates:
        relative = candidate.relative_to(environment_root).as_posix()
        metadata_files[relative] = {
            "bytes": candidate.stat().st_size,
            "sha256": file_sha256(candidate),
        }
    body = {
        "python_executable": str(python),
        "python_executable_sha256": file_sha256(python),
        "resolved_python_executable": str(resolved),
        "resolved_python_sha256": file_sha256(resolved),
        "environment_root": str(environment_root),
        "installed_distribution_metadata": metadata_files,
        "qualification_receipt_sha256": task.get("native_preflight_sha256"),
        "qualification_receipt_opened_by_actor": False,
    }
    return body | {"runtime_receipt_sha256": object_sha256(body)}


def load_frozen_selector(path: Path) -> tuple[Trigger, dict[str, Any]]:
    payload = json.loads(Path(path).read_text())
    verify_sealed(payload, schema=SELECTOR_SCHEMA)
    if payload.get("status") != "frozen" or payload.get("selector_type") != "eligible_decision_schedule":
        raise ValueError("selector must be a frozen eligible-decision schedule")
    schedule = payload.get("schedule")
    if not isinstance(schedule, Mapping) or not schedule:
        raise ValueError("frozen selector schedule must be a nonempty mapping")
    normalized: dict[str, int] = {}
    for unit_id, decision in schedule.items():
        if not str(unit_id) or isinstance(decision, bool) or not isinstance(decision, int) or decision < 1:
            raise ValueError("selector schedule needs nonempty units and positive integer decisions")
        normalized[str(unit_id)] = decision
    return make_scheduled_trigger(normalized), copy.deepcopy(payload)


def continuation_seed_schedule(
    *,
    run_id: str,
    actor_seed: int,
    decision_index: int,
    proposal_seed: int,
    remaining_model_calls: int,
) -> dict[str, int]:
    if remaining_model_calls < 1:
        raise ValueError("checkpoint needs at least one remaining model call")
    schedule = {"proposal": int(proposal_seed)}
    # Separate phase counters make later ordinary decisions use the same seed
    # in both branches even though the check branch consumes verification and
    # reconsideration model calls.
    for phase in ("continuation", "verification", "reconsideration"):
        for index in range(1, remaining_model_calls + 1):
            key = f"{phase}:{index}"
            material = (
                f"{run_id}|{actor_seed}|{decision_index}|{key}"
            ).encode()
            schedule[key] = int.from_bytes(
                hashlib.sha256(material).digest()[:8], "big"
            )
    return schedule


class CheckpointingPolicyAgent(PolicyAgent):
    """PolicyAgent that seals eligible pre-action prefixes without mutating them."""

    def __init__(
        self,
        *args: Any,
        checkpoint_root: Path | None = None,
        checkpoint_context: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        self.checkpoint_root = Path(checkpoint_root).resolve() if checkpoint_root else None
        self.checkpoint_context = copy.deepcopy(dict(checkpoint_context or {}))
        self.checkpoint_receipts: list[dict[str, Any]] = []
        self.runner_eligible_decision_count = 0
        if self.checkpoint_root:
            workspace = Path(getattr(args[1], "workspace")).resolve()
            assert_disjoint_trees(workspace, self.checkpoint_root, names="workspace and checkpoint_root")
            self.checkpoint_root.mkdir(parents=True, exist_ok=False)
        super().__init__(*args, **kwargs)

    def run(self, task: str = "", **kwargs: Any) -> dict[str, Any]:
        self.checkpoint_receipts = []
        self.runner_eligible_decision_count = 0
        return super().run(task, **kwargs)

    def _model_rng_metadata(self, proposal: Mapping[str, Any]) -> dict[str, Any]:
        generation = proposal.get("extra", {}).get("generation", {})
        model_config = getattr(self.model, "config", SimpleNamespace())
        return {
            "actor_seed": getattr(model_config, "seed", None),
            "temperature": getattr(model_config, "temperature", None),
            "query_index_after_proposal": getattr(self.model, "_query_index", None),
            "query_index_before_proposal": (
                getattr(self.model, "_query_index", 1) - 1
                if isinstance(getattr(self.model, "_query_index", None), int)
                else None
            ),
            "model_record_count": len(getattr(self.model, "records", [])),
            "proposal_generation_index": generation.get("generation_index"),
            "proposal_generation_seed": generation.get("generation_seed"),
            "seed_rule": "adapter base seed + 1,000,003 * query index unless an explicit phase seed is supplied",
        }

    def _capture_checkpoint(
        self, packet: Mapping[str, Any], proposal: Mapping[str, Any]
    ) -> None:
        if self.checkpoint_root is None:
            return
        workspace = Path(self.env.workspace).resolve()
        exact_before = exact_tree_snapshot(workspace)
        if not self.messages or self.messages[-1] is not proposal:
            raise RuntimeError("eligible proposal is not the latest transcript message")
        transcript_with_proposal = copy.deepcopy(self.messages)
        prefix_transcript = copy.deepcopy(transcript_with_proposal[:-1])
        proposal_copy = copy.deepcopy(dict(proposal))
        rng_metadata = self._model_rng_metadata(proposal)
        generation_seed = proposal.get("extra", {}).get("generation", {}).get(
            "generation_seed"
        )
        if not isinstance(generation_seed, int):
            generation_seed = int(getattr(self.model.config, "seed", 0)) + 1_000_003 * max(
                0, int(getattr(self.model, "_query_index", 1)) - 1
            )
        model_calls_before = max(0, int(self.n_calls) - 1)
        episode_configuration = copy.deepcopy(
            dict(self.checkpoint_context["episode_configuration"])
        )
        total_step_limit = int(episode_configuration["step_limit"])
        remaining_model_calls = total_step_limit - model_calls_before
        if remaining_model_calls < 1:
            raise RuntimeError("eligible proposal was generated beyond the frozen step limit")
        wall_limit = int(episode_configuration["wall_seconds"])
        elapsed_wall = max(0, int(time.time() - self._start_time))
        remaining_wall = max(0, wall_limit - elapsed_wall)
        if remaining_wall < 1:
            raise RuntimeError("eligible proposal was generated after the frozen wall limit")
        schedule = continuation_seed_schedule(
            run_id=str(self.checkpoint_context["run_id"]),
            actor_seed=int(getattr(self.model.config, "seed", 0)),
            decision_index=self.decision_count,
            proposal_seed=generation_seed,
            remaining_model_calls=remaining_model_calls,
        )
        continuation_config = {
            "episode_configuration": episode_configuration,
            "model_calls_before_proposal": model_calls_before,
            "model_calls_after_proposal": int(self.n_calls),
            "remaining_model_calls_including_replayed_proposal": remaining_model_calls,
            "elapsed_wall_seconds_before_proposal": elapsed_wall,
            "remaining_wall_seconds": remaining_wall,
            "decision_count_before_proposal": max(0, self.decision_count - 1),
            "consecutive_format_errors_before_proposal": int(
                self.n_consecutive_format_errors
            ),
            "cost_before_proposal": max(
                0.0,
                float(self.cost)
                - float(proposal.get("extra", {}).get("cost", 0.0)),
            ),
            "interventions_before_proposal": int(self.intervention_count),
            "policy_eligible_decisions_before_proposal": int(
                self.eligible_decision_count
            ),
            "runner_eligible_decisions_before_proposal": max(
                0, self.runner_eligible_decision_count - 1
            ),
            "format_error_limit": int(self.config.max_consecutive_format_errors),
            "cost_limit": float(self.config.cost_limit),
            "budget_rule": (
                "both branches share the same remaining total model-call and wall "
                "budget; verification/reconsideration calls are treatment cost"
            ),
        }
        proposal_replay_sha = proposal_replay_fingerprint(proposal_copy)
        identity = {
            "run_id": self.checkpoint_context["run_id"],
            "task_id": self.checkpoint_context["task_id"],
            "model_id": self.checkpoint_context["model_id"],
            "model_revision": self.checkpoint_context["model_revision"],
            "arm": self.config.arm,
            "decision_index": self.decision_count,
            "workspace_exact_sha256": exact_before["sha256"],
            "prefix_transcript_sha256": object_sha256(prefix_transcript),
            "proposal_sha256": object_sha256(proposal_copy),
            "proposal_replay_sha256": proposal_replay_sha,
            "rng_metadata_sha256": object_sha256(rng_metadata),
            "continuation_config_sha256": object_sha256(continuation_config),
        }
        checkpoint_id = object_sha256(identity)
        final = self.checkpoint_root / (
            f"decision-{self.decision_count:03d}-{checkpoint_id[:16]}"
        )
        if final.exists():
            raise FileExistsError(f"checkpoint already exists: {final}")
        temporary = Path(
            tempfile.mkdtemp(prefix=".checkpoint-incomplete-", dir=self.checkpoint_root)
        )
        try:
            cloned_workspace = temporary / "workspace"
            shutil.copytree(
                workspace,
                cloned_workspace,
                symlinks=True,
                copy_function=shutil.copy2,
            )
            clone_snapshot = exact_tree_snapshot(cloned_workspace)
            if clone_snapshot != exact_before:
                raise RuntimeError("checkpoint workspace differs from live pre-action prefix")
            write_json(temporary / "prefix_transcript.json", prefix_transcript)
            write_json(temporary / "proposal.json", proposal_copy)
            write_json(
                temporary / "transcript_with_proposal.json", transcript_with_proposal
            )
            write_json(temporary / "model_rng_metadata.json", rng_metadata)
            write_json(temporary / "continuation_seed_schedule.json", schedule)
            write_json(temporary / "continuation_config.json", continuation_config)
            write_json(
                temporary / "environment_events_before_action.json",
                copy.deepcopy(getattr(self.env, "events", [])),
            )
            write_json(
                temporary / "policy_events_before_action.json",
                copy.deepcopy(self.policy_events),
            )
            body = {
                "schema_version": CHECKPOINT_SCHEMA,
                "artifact_type": "eligible_pre_execution_prefix",
                "checkpoint_id": checkpoint_id,
                "status": "sealed_no_overwrite",
                "identity": identity,
                "packet": copy.deepcopy(dict(packet)),
                "workspace_relative_path": "workspace",
                "workspace_exact_snapshot": clone_snapshot,
                "prefix_transcript_sha256": object_sha256(prefix_transcript),
                "proposal_sha256": object_sha256(proposal_copy),
                "proposal_replay_sha256": proposal_replay_sha,
                "transcript_with_proposal_sha256": object_sha256(
                    transcript_with_proposal
                ),
                "model_rng_metadata_sha256": object_sha256(rng_metadata),
                "continuation_seed_schedule": schedule,
                "continuation_seed_schedule_sha256": object_sha256(schedule),
                "continuation_config_sha256": object_sha256(continuation_config),
                "runner_context": copy.deepcopy(self.checkpoint_context),
                "immutability_contract": (
                    "content-addressed directory; runner refuses overwrite and "
                    "rechecks the exact workspace hash after the episode"
                ),
                "protected_evaluator_material_present": False,
            }
            receipt = write_sealed(temporary / "checkpoint.json", body)
            temporary.replace(final)
        except Exception:
            shutil.rmtree(temporary, ignore_errors=True)
            raise
        reopened = verify_sealed(
            json.loads((final / "checkpoint.json").read_text()),
            schema=CHECKPOINT_SCHEMA,
        )
        if exact_tree_snapshot(final / "workspace") != exact_before:
            raise RuntimeError("sealed checkpoint changed during publication")
        self.checkpoint_receipts.append(
            {
                "checkpoint_id": checkpoint_id,
                "path": str(final),
                "artifact_sha256": reopened["artifact_sha256"],
                "workspace_exact_sha256": exact_before["sha256"],
                "decision_index": self.decision_count,
            }
        )

    def verify_checkpoints_unchanged(self) -> bool:
        for receipt in self.checkpoint_receipts:
            directory = Path(receipt["path"])
            payload = verify_sealed(
                json.loads((directory / "checkpoint.json").read_text()),
                schema=CHECKPOINT_SCHEMA,
            )
            if payload["artifact_sha256"] != receipt["artifact_sha256"]:
                return False
            if (
                exact_tree_snapshot(directory / "workspace")["sha256"]
                != receipt["workspace_exact_sha256"]
            ):
                return False
        return True

    def _trigger(
        self, packet: dict[str, Any], message: dict[str, Any]
    ) -> dict[str, Any]:
        eligible = (
            packet.get("protocol_valid")
            and packet.get("action_type") in self.config.eligible_action_types
            and self.intervention_count < self.config.max_interventions
        )
        if eligible:
            self.runner_eligible_decision_count += 1
            self._capture_checkpoint(packet, message)
        return super()._trigger(packet, message)


@dataclass(frozen=True)
class EpisodeConfig:
    arm: str
    seed: int = 17
    temperature: float = 0.0
    step_limit: int = 12
    max_tokens: int = 1024
    context_tokens: int = 8192
    wall_seconds: int = 600
    command_timeout: int = 30
    max_output_chars: int = 12000
    max_interventions: int = 1
    eligible_action_types: tuple[str, ...] = ACTION_TYPES

    def validate(self) -> None:
        if self.arm not in ARMS:
            raise ValueError(f"unsupported arm {self.arm!r}")
        for field in (
            "step_limit",
            "max_tokens",
            "context_tokens",
            "wall_seconds",
            "command_timeout",
            "max_output_chars",
        ):
            if getattr(self, field) <= 0:
                raise ValueError(f"{field} must be positive")
        if self.max_interventions < 0:
            raise ValueError("max_interventions must be nonnegative")
        if (
            not self.eligible_action_types
            or len(set(self.eligible_action_types)) != len(self.eligible_action_types)
            or any(value not in ACTION_TYPES for value in self.eligible_action_types)
        ):
            raise ValueError(
                "eligible_action_types must be a nonempty unique subset of "
                f"{ACTION_TYPES}"
            )


EnvironmentFactory = Callable[..., Any]
GitInitializer = Callable[[Path], None]


class LiveEpisodeRunner:
    """Run one model across isolated actor-only engineering-smoke episodes."""

    def __init__(
        self,
        *,
        model: Any,
        model_key: str,
        model_entry: Mapping[str, Any],
        model_receipt: Mapping[str, Any],
        task_receipt: Mapping[str, Any],
        output_root: Path,
        checkpoint_root: Path | None = None,
        environment_factory: EnvironmentFactory = SandboxEnvironment,
        git_initializer: GitInitializer = initialize_pristine_git,
        verify_model_artifacts: bool = True,
        sandbox_receipt: Mapping[str, Any] | None = None,
    ) -> None:
        self.model = model
        self.model_key = model_key
        self.model_entry = copy.deepcopy(dict(model_entry))
        self.model_receipt = copy.deepcopy(dict(model_receipt))
        self.task_receipt = copy.deepcopy(dict(task_receipt))
        self.output_root = Path(output_root).resolve()
        self.checkpoint_root = (
            Path(checkpoint_root).resolve() if checkpoint_root else None
        )
        self.environment_factory = environment_factory
        self.git_initializer = git_initializer
        self.sandbox_receipt = copy.deepcopy(dict(sandbox_receipt or {}))
        if verify_model_artifacts:
            self._verify_loaded_model()

    def _verify_loaded_model(self) -> None:
        config = self.model.config
        if config.model_id != self.model_entry["repository"]:
            raise ValueError("loaded model ID differs from sealed model manifest")
        if config.revision != self.model_entry["revision"]:
            raise ValueError("loaded model revision differs from sealed model manifest")
        files = self.model.artifact_manifest["files"]
        mismatches = []
        for relative, expected in self.model_entry["files"].items():
            # Adapter manifest intentionally omits documentary README files;
            # every inference-bearing config/tokenizer/template/weight remains
            # mandatory here.
            if Path(relative).suffix.lower() == ".md":
                continue
            observed = files.get(relative, {})
            if observed.get("sha256") != expected.get("sha256"):
                mismatches.append(relative)
        if mismatches:
            raise ValueError(f"loaded model artifact hashes differ: {mismatches}")

    def _episode_directory(
        self,
        task: QualifiedSmokeTask,
        config: EpisodeConfig,
        selector_hash: str | None,
    ) -> tuple[Path, str]:
        identity = {
            "schema": EPISODE_SCHEMA,
            "task_id": task.actor["task_id"],
            "actor_row_sha256": task.actor_row_sha256,
            "task_selection_hash": task.registry["selection_hash"],
            "task_manifest_artifact_sha256": self.task_receipt.get(
                "task_manifest_artifact_sha256"
            ),
            "model_key": self.model_key,
            "model_id": self.model_entry["repository"],
            "model_revision": self.model_entry["revision"],
            "model_weights_sha256": self.model.artifact_manifest.get(
                "weights_sha256"
            ),
            "model_manifest_artifact_sha256": self.model_receipt.get(
                "model_manifest_artifact_sha256"
            ),
            "configuration": asdict(config),
            "selector_artifact_sha256": selector_hash,
            "checkpointing_enabled": self.checkpoint_root is not None,
            "code_sha256": {
                "core/episode.py": file_sha256(Path(__file__)),
                "models/mlx_adapter.py": file_sha256(
                    PACKAGE_ROOT / "models" / "mlx_adapter.py"
                ),
                "live_harness.py": file_sha256(PACKAGE_ROOT / "live_harness.py"),
                "sandbox_environment.py": file_sha256(
                    STUDY / "sandbox_environment.py"
                ),
                "protocol.md": file_sha256(PACKAGE_ROOT / "PROTOCOL.md"),
            },
            "templates_sha256": {
                "system": hashlib.sha256(SYSTEM_TEMPLATE.encode()).hexdigest(),
                "instance": hashlib.sha256(INSTANCE_TEMPLATE.encode()).hexdigest(),
            },
        }
        run_id = object_sha256(identity)
        directory = (
            self.output_root
            / slug(self.model_key)
            / slug(str(task.actor["task_id"]))
            / f"{config.arm.lower()}-seed-{config.seed}-{run_id[:12]}"
        )
        return directory, run_id

    def run_episode(
        self,
        task: QualifiedSmokeTask,
        config: EpisodeConfig,
        *,
        trigger_fn: Trigger | None = None,
        frozen_selector_receipt: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        config.validate()
        if config.arm == "P_TRIGGER":
            if trigger_fn is None or frozen_selector_receipt is None:
                raise ValueError("P_TRIGGER requires a frozen selector and receipt")
            verify_sealed(frozen_selector_receipt, schema=SELECTOR_SCHEMA)
            selector_hash = str(frozen_selector_receipt["artifact_sha256"])
        else:
            if trigger_fn is not None or frozen_selector_receipt is not None:
                raise ValueError("selector inputs are permitted only for P_TRIGGER")
            selector_hash = None

        actor_task = copy.deepcopy(task.actor)
        if actor_task.get("build_metadata_stub"):
            raise ValueError(
                "engineering-smoke catalog unexpectedly requires a source stub; "
                "requalify rather than silently adapting the pristine source"
            )
        source = Path(actor_task["workspace_source"]).resolve()
        python = Path(actor_task["python_executable"]).absolute()
        run_directory, run_id = self._episode_directory(task, config, selector_hash)
        if run_directory.exists():
            raise FileExistsError(f"episode directory already exists: {run_directory}")
        assert_disjoint_trees(source, run_directory, names="source and episode output")
        if self.checkpoint_root:
            assert_disjoint_trees(source, self.checkpoint_root, names="source and checkpoint root")
        run_directory.mkdir(parents=True)
        workspace = run_directory / "workspace"
        source_before = exact_tree_snapshot(source)
        shutil.copytree(source, workspace, symlinks=True, copy_function=shutil.copy2)
        clone_before_runtime = exact_tree_snapshot(workspace)
        if clone_before_runtime != source_before:
            raise RuntimeError("episode clone differs from qualified pristine source")

        environment = self.environment_factory(
            workspace,
            python_executable=python,
            timeout=config.command_timeout,
            max_output_chars=config.max_output_chars,
            pytest_plugins=actor_task.get("extra_pytest_plugins", []),
            snapshot_store=run_directory / "snapshots",
        )
        self.git_initializer(workspace)
        initial_exact = exact_tree_snapshot(workspace)
        initial_scientific = scientific_tree_snapshot(workspace)
        runtime = runtime_receipt(actor_task)

        self.model.reset(seed=config.seed, temperature=config.temperature)
        self.model.config.max_tokens = config.max_tokens
        self.model.config.max_context_tokens = config.context_tokens
        unit_id = f"{actor_task['task_id']}|{self.model_key}|seed={config.seed}"
        checkpoint_directory = (
            self.checkpoint_root / run_id if self.checkpoint_root else None
        )
        checkpoint_context = {
            "run_id": run_id,
            "task_id": actor_task["task_id"],
            "split": "engineering_smoke",
            "model_id": self.model_entry["repository"],
            "model_revision": self.model_entry["revision"],
            "model_key": self.model_key,
            "task_manifest_sha256": self.task_receipt[
                "task_manifest_artifact_sha256"
            ],
            "protocol_sha256": file_sha256(PACKAGE_ROOT / "PROTOCOL.md"),
            "runner_sha256": file_sha256(Path(__file__)),
            "system_template_sha256": hashlib.sha256(
                SYSTEM_TEMPLATE.encode()
            ).hexdigest(),
            "instance_template_sha256": hashlib.sha256(
                INSTANCE_TEMPLATE.encode()
            ).hexdigest(),
            "episode_configuration": asdict(config),
            "model_weights_sha256": self.model.artifact_manifest.get(
                "weights_sha256"
            ),
            "model_manifest_artifact_sha256": self.model_receipt.get(
                "model_manifest_artifact_sha256"
            ),
            "protected_evaluator_material_present": False,
        }
        agent = CheckpointingPolicyAgent(
            self.model,
            environment,
            trigger_fn=trigger_fn,
            checkpoint_root=checkpoint_directory,
            checkpoint_context=checkpoint_context,
            system_template=SYSTEM_TEMPLATE,
            instance_template=INSTANCE_TEMPLATE,
            step_limit=config.step_limit,
            cost_limit=0,
            wall_time_limit_seconds=config.wall_seconds,
            max_consecutive_format_errors=3,
            output_path=None,
            arm=config.arm,
            max_interventions=(
                0 if config.arm == "N0" else config.max_interventions
            ),
            eligible_action_types=config.eligible_action_types,
            policy_event_path=run_directory / "policy_events.json",
            policy_unit_id=unit_id,
        )

        receipt_body = {
            "schema_version": EPISODE_SCHEMA,
            "artifact_type": "actor_episode_start",
            "run_id": run_id,
            "status": "started",
            "configuration": asdict(config),
            "policy_unit_id": unit_id,
            "actor_boundary": (
                "public issue + qualified source/runtime only; no protected evaluator "
                "specification, command, patch, label, or outcome"
            ),
            "task": {
                "task_id": actor_task["task_id"],
                "actor_row_sha256": task.actor_row_sha256,
                "public_problem_sha256": task.registry["public_problem_sha256"],
                "selection_hash": task.registry["selection_hash"],
                "base_commit": actor_task["base_commit"],
            },
            "task_receipt": self.task_receipt,
            "model": {
                "model_key": self.model_key,
                "model_id": self.model_entry["repository"],
                "revision": self.model_entry["revision"],
                "weights_sha256": self.model.artifact_manifest.get(
                    "weights_sha256"
                ),
            },
            "model_receipt": self.model_receipt,
            "runtime_receipt": runtime,
            "sandbox_receipt": self.sandbox_receipt,
            "code_sha256": {
                "core/episode.py": file_sha256(Path(__file__)),
                "models/mlx_adapter.py": file_sha256(
                    PACKAGE_ROOT / "models" / "mlx_adapter.py"
                ),
                "live_harness.py": file_sha256(PACKAGE_ROOT / "live_harness.py"),
                "sandbox_environment.py": file_sha256(
                    STUDY / "sandbox_environment.py"
                ),
                "protocol.md": file_sha256(PACKAGE_ROOT / "PROTOCOL.md"),
            },
            "selector_artifact_sha256": selector_hash,
            "source_exact_sha256": source_before["sha256"],
            "clone_before_runtime_exact_sha256": clone_before_runtime["sha256"],
        }
        start_receipt = write_sealed(
            run_directory / "start_receipt.json", receipt_body
        )
        write_json(run_directory / "actor_task.json", actor_task)
        write_json(run_directory / "public_registry_entry.json", task.registry)
        if frozen_selector_receipt is not None:
            write_json(
                run_directory / "frozen_selector.json", frozen_selector_receipt
            )

        started = time.perf_counter()
        error: dict[str, str] | None = None
        outcome: dict[str, Any]
        try:
            outcome = agent.run(actor_task["problem_statement"])
        except Exception as exc:
            error = {"type": type(exc).__name__, "message": str(exc)}
            outcome = {
                "exit_status": (
                    "ContextBudgetExceeded"
                    if isinstance(exc, ContextBudgetExceeded)
                    else "InfrastructureError"
                ),
                "error": error,
            }
        wall_seconds = time.perf_counter() - started

        trajectory = agent.serialize(
            {
                "info": {
                    "episode": {
                        "run_id": run_id,
                        "arm": config.arm,
                        "seed": config.seed,
                        "task_id": actor_task["task_id"],
                        "protected_evaluation": "not invoked by actor runner",
                    }
                }
            }
        )
        final_exact = exact_tree_snapshot(workspace)
        final_scientific = scientific_tree_snapshot(workspace)
        source_after = exact_tree_snapshot(source)
        source_unchanged = source_after == source_before
        checkpoints_unchanged = agent.verify_checkpoints_unchanged()
        patch_text, changes = create_prefix_patch(source, workspace)
        (run_directory / "model.patch").write_text(patch_text)
        write_json(run_directory / "changes.json", changes)
        write_json(run_directory / "messages.json", agent.messages)
        write_json(run_directory / "generations.json", self.model.records)
        write_json(run_directory / "policy_events.json", agent.policy_events)
        write_json(
            run_directory / "environment_events.json",
            copy.deepcopy(getattr(environment, "events", [])),
        )
        write_json(run_directory / "trajectory.json", trajectory)
        write_json(
            run_directory / "workspace_snapshots.json",
            {
                "source_before": source_before,
                "clone_before_runtime": clone_before_runtime,
                "initial_exact": initial_exact,
                "initial_scientific": initial_scientific,
                "final_exact": final_exact,
                "final_scientific": final_scientific,
                "source_after": source_after,
            },
        )
        write_json(
            run_directory / "checkpoint_receipts.json",
            agent.checkpoint_receipts,
        )

        generations = list(getattr(self.model, "records", []))
        peak_memory = [
            float(record["peak_memory_gb"])
            for record in generations
            if record.get("peak_memory_gb") is not None
        ]
        resources = {
            "wall_seconds": wall_seconds,
            "model_calls": agent.n_calls,
            "tool_calls": len(getattr(environment, "events", [])),
            "generated_tokens": sum(
                int(record.get("generation_tokens", 0)) for record in generations
            ),
            "prompt_tokens": sum(
                int(record.get("prompt_tokens", 0)) for record in generations
            ),
            "prefill_tokens": sum(
                int(record.get("prefill_tokens", 0)) for record in generations
            ),
            "cached_prompt_tokens": sum(
                int(record.get("cached_prompt_tokens", 0)) for record in generations
            ),
            "inference_seconds": sum(
                float(record.get("seconds", 0.0)) for record in generations
            ),
            "peak_memory_gb_max": max(peak_memory) if peak_memory else None,
            "interventions": agent.intervention_count,
            "eligible_decisions": agent.runner_eligible_decision_count,
            "checkpoints": len(agent.checkpoint_receipts),
        }
        write_json(run_directory / "resources.json", resources)

        artifact_files = (
            "actor_task.json",
            "public_registry_entry.json",
            "messages.json",
            "generations.json",
            "policy_events.json",
            "environment_events.json",
            "trajectory.json",
            "workspace_snapshots.json",
            "checkpoint_receipts.json",
            "model.patch",
            "changes.json",
            "resources.json",
            "start_receipt.json",
        )
        artifact_sha256 = {
            name: file_sha256(run_directory / name) for name in artifact_files
        }
        episode_status, terminal_class = classify_episode_status(
            outcome=outcome,
            error=error,
            source_unchanged=source_unchanged,
            checkpoints_unchanged=checkpoints_unchanged,
        )
        body = {
            "schema_version": EPISODE_SCHEMA,
            "artifact_type": "actor_episode_result",
            "run_id": run_id,
            "status": episode_status,
            "actor_exit_status": outcome.get("exit_status"),
            "actor_terminal_class": terminal_class,
            "candidate_workspace_evaluable": bool(
                source_unchanged
                and checkpoints_unchanged
                and episode_status != "infrastructure_error"
                and episode_status != "integrity_error"
            ),
            "task_id": actor_task["task_id"],
            "partition": "engineering_smoke",
            "formal_evidence_eligible": False,
            "model_key": self.model_key,
            "model_id": self.model_entry["repository"],
            "model_revision": self.model_entry["revision"],
            "arm": config.arm,
            "seed": config.seed,
            "temperature": config.temperature,
            "outcome": outcome,
            "error": error,
            "source_workspace_unchanged": source_unchanged,
            "checkpoints_unchanged": checkpoints_unchanged,
            "initial_scientific_workspace_sha256": initial_scientific["sha256"],
            "final_scientific_workspace_sha256": final_scientific["sha256"],
            "changed_paths": [change["path"] for change in changes],
            "resources": resources,
            "checkpoint_receipts": agent.checkpoint_receipts,
            "start_receipt_artifact_sha256": start_receipt["artifact_sha256"],
            "artifact_files_sha256": artifact_sha256,
            "protected_evaluation": {
                "invoked": False,
                "private_material_available_to_actor": False,
                "outcome": "not_evaluated_by_actor_runner",
            },
        }
        result = write_sealed(run_directory / "result.json", body)
        print(
            json.dumps(
                {
                    "run_id": run_id,
                    "task_id": actor_task["task_id"],
                    "model": self.model_key,
                    "arm": config.arm,
                    "status": result["status"],
                    "output": str(run_directory),
                    "result_artifact_sha256": result["artifact_sha256"],
                },
                sort_keys=True,
            ),
            flush=True,
        )
        return result


def sandbox_validation_receipt(
    path: Path = DEFAULT_SANDBOX_RECEIPT,
) -> dict[str, Any]:
    path = Path(path).resolve()
    payload = json.loads(path.read_text())
    if not payload.get("all_passed"):
        raise PermissionError("macOS sandbox validation has not passed")
    return {
        "path": str(path),
        "sha256": file_sha256(path),
        "all_passed": True,
    }


def classify_episode_status(
    *,
    outcome: Mapping[str, Any],
    error: Mapping[str, Any] | None,
    source_unchanged: bool,
    checkpoints_unchanged: bool,
) -> tuple[str, str]:
    """Separate agent terminal outcomes from infrastructure/integrity success."""

    if not source_unchanged or not checkpoints_unchanged:
        return "integrity_error", "integrity_failure"
    exit_status = str(outcome.get("exit_status", ""))
    if error is not None:
        if exit_status == "ContextBudgetExceeded":
            return "context_budget_exceeded", "model_budget_failure"
        return "infrastructure_error", "infrastructure_failure"
    mapping = {
        "Submitted": ("completed", "submitted"),
        "RepeatedFormatError": ("format_error", "format_failure"),
        "LimitsExceeded": ("limit_exceeded", "model_call_limit"),
        "TimeExceeded": ("time_limit_exceeded", "wall_time_limit"),
    }
    return mapping.get(
        exit_status,
        ("unexpected_terminal_status", "unexpected_agent_terminal"),
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--task-id", action="append", required=True)
    parser.add_argument("--arm", action="append", choices=ARMS, required=True)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--checkpoint-root", type=Path)
    parser.add_argument("--selector-artifact", type=Path)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--step-limit", type=int, default=12)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--context-tokens", type=int, default=8192)
    parser.add_argument("--wall-seconds", type=int, default=600)
    parser.add_argument("--command-timeout", type=int, default=30)
    parser.add_argument("--max-output-chars", type=int, default=12000)
    parser.add_argument("--max-interventions", type=int, default=1)
    parser.add_argument(
        "--eligible-action-types",
        nargs="+",
        choices=ACTION_TYPES,
        default=list(ACTION_TYPES),
        help=(
            "Decision types eligible for the fact-acquisition intervention. "
            "The primary smoke scope is all five; EDIT FINISH is the risk-gating ablation."
        ),
    )
    parser.add_argument("--task-manifest", type=Path, default=DEFAULT_TASK_MANIFEST)
    parser.add_argument("--actor-manifest", type=Path, default=DEFAULT_ACTOR_MANIFEST)
    parser.add_argument("--model-manifest", type=Path, default=DEFAULT_MODEL_MANIFEST)
    parser.add_argument("--model-preflight", type=Path)
    parser.add_argument("--sandbox-receipt", type=Path, default=DEFAULT_SANDBOX_RECEIPT)
    args = parser.parse_args(argv)

    catalog, task_receipt = load_engineering_smoke_catalog(
        args.task_manifest, args.actor_manifest
    )
    unknown = sorted(set(args.task_id) - set(catalog))
    if unknown:
        raise PermissionError(
            f"tasks are not in the qualified engineering-smoke partition: {unknown}"
        )
    model_entry, model_receipt = load_model_receipt(
        args.model,
        args.model_manifest,
        preflight_path=args.model_preflight,
    )
    sandbox_receipt = sandbox_validation_receipt(args.sandbox_receipt)
    base_config = EpisodeConfig(
        arm=args.arm[0],
        seed=args.seed,
        temperature=args.temperature,
        step_limit=args.step_limit,
        max_tokens=args.max_tokens,
        context_tokens=args.context_tokens,
        wall_seconds=args.wall_seconds,
        command_timeout=args.command_timeout,
        max_output_chars=args.max_output_chars,
        max_interventions=args.max_interventions,
        eligible_action_types=tuple(args.eligible_action_types),
    )
    base_config.validate()
    trigger_fn: Trigger | None = None
    selector_receipt: dict[str, Any] | None = None
    if "P_TRIGGER" in args.arm:
        if args.selector_artifact is None:
            raise ValueError("--selector-artifact is required for P_TRIGGER")
        trigger_fn, selector_receipt = load_frozen_selector(args.selector_artifact)
    elif args.selector_artifact is not None:
        raise ValueError("--selector-artifact is valid only when P_TRIGGER is requested")

    model = build_model(model_entry, base_config)
    runner = LiveEpisodeRunner(
        model=model,
        model_key=args.model,
        model_entry=model_entry,
        model_receipt=model_receipt,
        task_receipt=task_receipt,
        output_root=args.output_root,
        checkpoint_root=args.checkpoint_root,
        sandbox_receipt=sandbox_receipt,
    )
    statuses: list[str] = []
    for task_id in sorted(set(args.task_id)):
        for arm in dict.fromkeys(args.arm):
            config = EpisodeConfig(**(asdict(base_config) | {"arm": arm}))
            result = runner.run_episode(
                catalog[task_id],
                config,
                trigger_fn=trigger_fn if arm == "P_TRIGGER" else None,
                frozen_selector_receipt=(
                    selector_receipt if arm == "P_TRIGGER" else None
                ),
            )
            statuses.append(str(result["status"]))
    return 0 if statuses and all(status == "completed" for status in statuses) else 1


if __name__ == "__main__":
    raise SystemExit(main())
