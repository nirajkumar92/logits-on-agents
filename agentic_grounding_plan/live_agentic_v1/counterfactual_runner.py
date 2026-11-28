#!/usr/bin/env python3
"""Run one sealed live check/no-check pair from an actor checkpoint.

This is the evaluator-side orchestrator.  The continuation executor receives
only the public issue/runtime and an opaque evaluator handle.  Private tests,
patches, commands, and qualification artifacts are resolved separately and
used only after each model continuation has ended.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

from .branch_runner import (
    CHECKPOINT_SCHEMA_VERSION,
    BranchContext,
    CounterfactualBranchRunner,
    PrefixState,
    prefix_state_from_checkpoint,
    proposal_replay_fingerprint,
    verify_sealed as verify_branch_artifact,
)
from .episode_runner import (
    DEFAULT_ACTOR_MANIFEST,
    DEFAULT_MODEL_MANIFEST,
    DEFAULT_SANDBOX_RECEIPT,
    DEFAULT_TASK_MANIFEST,
    INSTANCE_TEMPLATE,
    SYSTEM_TEMPLATE,
    EpisodeConfig,
    build_model,
    classify_episode_status,
    file_sha256,
    load_engineering_smoke_catalog,
    load_model_receipt,
    sandbox_validation_receipt,
    write_json,
)
from .live_harness import PolicyAgent
from minisweagent.exceptions import FormatError, InterruptAgentFlow
from .protected_evaluation import (
    QUALIFICATION_SCHEMA,
    ProtectedTaskEvaluator,
    SandboxCommandRunner,
    load_evaluator_receipt,
    verify_artifact,
)
from sandbox_environment import SandboxEnvironment  # type: ignore


HERE = Path(__file__).resolve().parent
DEFAULT_HANDLE_ROOT = HERE / "manifests" / "evaluator_handles"
DEFAULT_PRIVATE_ROOT = HERE / "protected_evaluator"
DEFAULT_OUTPUT_ROOT = HERE / "runs" / "counterfactual_smoke_v1"

# Reviewed protected engineering-smoke cohort.  Adding a task or replacing a
# receipt requires a new explicit code/protocol review; merely placing another
# JSON file in the handle directory cannot expand this set.
PROTECTED_ENGINEERING_SMOKE = {
    "django__django-16408": {
        "evaluator_receipt_sha256": "0966373f59864acedd34eb7146db15a210cda3b4309d97c04d013aeaf50feed7",
        "qualification_receipt_sha256": "5406322d306fd20cc1cc6105ed005af4c78765d75a86d2968d00eb131e96eb38",
    },
    "sympy__sympy-22714": {
        "evaluator_receipt_sha256": "f790d9e4fdc656b7d0e78424cb5f7bbfe0629e6f485d910b701139631ea7fcaa",
        "qualification_receipt_sha256": "10f82db63150793e7a929af2055455f5adf300c391ab5bd650e357c3042f1511",
    },
}


def actor_handle_path(task_id: str, handle_root: Path = DEFAULT_HANDLE_ROOT) -> Path:
    if task_id not in PROTECTED_ENGINEERING_SMOKE:
        raise PermissionError(
            f"task is not in the reviewed protected engineering-smoke cohort: {task_id}"
        )
    receipt_sha = PROTECTED_ENGINEERING_SMOKE[task_id]["evaluator_receipt_sha256"]
    path = Path(handle_root).resolve() / "engineering_smoke" / task_id / f"{receipt_sha}.json"
    if not path.is_file():
        raise FileNotFoundError(f"reviewed actor-safe evaluator handle is missing: {path}")
    handle = json.loads(path.read_text())
    if handle.get("evaluator_receipt_sha256") != receipt_sha:
        raise ValueError("reviewed actor-safe evaluator handle hash mismatch")
    return path


def resolve_private_evaluator(
    task_id: str,
    *,
    private_root: Path = DEFAULT_PRIVATE_ROOT,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Resolve the reviewed private generation by artifact hash, never recency.

    The top-level smoke receipts are intentionally retained failed generations;
    successful receipts live in content-addressed ``generations`` directories.
    """

    if task_id not in PROTECTED_ENGINEERING_SMOKE:
        raise PermissionError("unreviewed protected engineering-smoke task")
    expected = PROTECTED_ENGINEERING_SMOKE[task_id]
    task_root = Path(private_root).resolve() / "engineering_smoke" / task_id
    matches: list[tuple[Path, dict[str, Any]]] = []
    for path in sorted(task_root.glob("**/evaluator_receipt.json")):
        receipt = load_evaluator_receipt(path)
        if receipt["artifact_sha256"] == expected["evaluator_receipt_sha256"]:
            matches.append((path, receipt))
    if len(matches) != 1:
        raise ValueError(
            f"expected one reviewed evaluator receipt, observed {len(matches)}"
        )
    evaluator_path, evaluator_receipt = matches[0]
    qualification_matches: list[dict[str, Any]] = []
    for path in sorted(
        evaluator_path.parent.glob("qualification_attempts/*/qualification.json")
    ):
        qualification = verify_artifact(
            json.loads(path.read_text()), QUALIFICATION_SCHEMA
        )
        if (
            qualification["artifact_sha256"]
            == expected["qualification_receipt_sha256"]
        ):
            qualification_matches.append(qualification)
    if len(qualification_matches) != 1:
        raise ValueError(
            "reviewed protected qualification receipt is absent or ambiguous"
        )
    qualification = qualification_matches[0]
    if (
        not qualification.get("qualified")
        or qualification.get("status") != "qualified"
        or qualification.get("evaluator_receipt_sha256")
        != evaluator_receipt["artifact_sha256"]
    ):
        raise PermissionError("reviewed protected evaluator is not successfully qualified")
    return evaluator_receipt, qualification


class _ReplayBoundPolicyAgent(PolicyAgent):
    """Reject a replay mismatch before the target action can execute."""

    def __init__(self, *args: Any, expected_proposal_sha256: str, **kwargs: Any) -> None:
        self.expected_proposal_sha256 = expected_proposal_sha256
        self.replayed_proposal_sha256: str | None = None
        super().__init__(*args, **kwargs)

    def query(self) -> dict[str, Any]:
        first_target_query = self.replayed_proposal_sha256 is None
        try:
            message = super().query()
        except FormatError as exc:
            if first_target_query:
                raise RuntimeError(
                    "checkpoint proposal replay failed shell formatting before execution"
                ) from exc
            raise
        if first_target_query:
            observed = proposal_replay_fingerprint(message)
            if observed != self.expected_proposal_sha256:
                raise RuntimeError(
                    "checkpoint proposal replay differs from the sealed original"
                )
            self.replayed_proposal_sha256 = observed
        return message


class MLXPolicyBranchExecutor:
    """Resume a PolicyAgent from one verified checkpoint transcript."""

    def __init__(
        self,
        *,
        model: Any,
        model_key: str,
        actor_task: Mapping[str, Any],
        environment_factory: Any = SandboxEnvironment,
    ) -> None:
        self.model = model
        self.model_key = model_key
        self.actor_task = copy.deepcopy(dict(actor_task))
        self.environment_factory = environment_factory

    @staticmethod
    def _run_resumed(agent: _ReplayBoundPolicyAgent) -> dict[str, Any]:
        """Mirror DefaultAgent.run without clearing the restored transcript."""

        while True:
            try:
                agent.step()
                agent.n_consecutive_format_errors = 0
            except FormatError as exc:
                agent.cost += exc.messages[0].get("extra", {}).get("cost", 0.0)
                agent.n_consecutive_format_errors += 1
                if (
                    0 < agent.config.max_consecutive_format_errors
                    <= agent.n_consecutive_format_errors
                ):
                    agent.add_messages(
                        *exc.messages,
                        {
                            "role": "exit",
                            "content": "RepeatedFormatError",
                            "extra": {
                                "exit_status": "RepeatedFormatError",
                                "submission": "",
                            },
                        },
                    )
                else:
                    agent.add_messages(*exc.messages)
            except InterruptAgentFlow as exc:
                agent.add_messages(*exc.messages)
            if agent.messages and agent.messages[-1].get("role") == "exit":
                return copy.deepcopy(agent.messages[-1].get("extra", {}))

    def __call__(self, context: BranchContext) -> Mapping[str, Any]:
        if context.task_id != self.actor_task.get("task_id"):
            raise ValueError("branch checkpoint and actor task differ")
        if context.model_id != self.model.config.model_id:
            raise ValueError("branch checkpoint and loaded model differ")
        config = copy.deepcopy(dict(context.continuation_config))
        episode = copy.deepcopy(dict(config["episode_configuration"]))
        if episode.get("arm") != "P0":
            raise ValueError("counterfactual prefixes must originate from P0")
        if context.branch_name == "check" and not context.trigger_current_decision:
            raise ValueError("check branch must trigger at the checkpoint decision")

        self.model.reset(
            seed=int(episode["seed"]), temperature=float(episode["temperature"])
        )
        self.model.config.max_tokens = int(episode["max_tokens"])
        self.model.config.max_context_tokens = int(episode["context_tokens"])
        configure = getattr(self.model, "configure_query_seed_schedule", None)
        if not callable(configure):
            raise TypeError("branch model lacks semantic query-seed scheduling")
        configure(
            context.continuation_seed_schedule,
            schedule_sha256=context.seed_schedule_sha256,
        )

        python = Path(str(self.actor_task["python_executable"])).absolute()
        environment = self.environment_factory(
            context.workspace,
            python_executable=python,
            timeout=int(episode["command_timeout"]),
            max_output_chars=int(episode["max_output_chars"]),
            pytest_plugins=self.actor_task.get("extra_pytest_plugins", []),
            snapshot_store=context.output_directory / "snapshots",
        )
        prior_calls = int(config["model_calls_before_proposal"])
        agent = _ReplayBoundPolicyAgent(
            self.model,
            environment,
            expected_proposal_sha256=context.expected_proposal_sha256,
            system_template=SYSTEM_TEMPLATE,
            instance_template=INSTANCE_TEMPLATE,
            step_limit=int(episode["step_limit"]),
            cost_limit=float(config.get("cost_limit", 0.0)),
            wall_time_limit_seconds=int(config["remaining_wall_seconds"]),
            max_consecutive_format_errors=int(config["format_error_limit"]),
            output_path=None,
            arm=context.arm,
            max_interventions=(
                1
                if context.trigger_current_decision
                else int(episode.get("max_interventions", 1))
            ),
            eligible_action_types=tuple(episode["eligible_action_types"]),
            policy_event_path=context.output_directory / "live_policy_events.json",
            policy_unit_id=(
                f"{context.task_id}|{self.model_key}|checkpoint={context.checkpoint_id}"
            ),
        )
        agent.messages = copy.deepcopy(list(context.transcript))
        agent.policy_events = []
        agent.n_calls = prior_calls
        agent.cost = float(config.get("cost_before_proposal", 0.0))
        agent.n_consecutive_format_errors = int(
            config["consecutive_format_errors_before_proposal"]
        )
        agent.decision_count = int(config["decision_count_before_proposal"])
        agent.intervention_count = 0
        agent.eligible_decision_count = 0
        agent._start_time = time.time()
        started = time.perf_counter()
        terminal = self._run_resumed(agent)
        wall_seconds = time.perf_counter() - started
        if agent.replayed_proposal_sha256 is None:
            raise RuntimeError("branch ended without replaying the checkpoint proposal")

        records = copy.deepcopy(list(getattr(self.model, "records", [])))
        seed_uses = []
        all_match = bool(records)
        for record in records:
            key = record.get("query_seed_key")
            expected = context.continuation_seed_schedule.get(str(key))
            observed = record.get("generation_seed")
            match = key is not None and expected == observed
            seed_uses.append(
                {
                    "generation_index": record.get("generation_index"),
                    "key": key,
                    "expected_seed": expected,
                    "observed_seed": observed,
                    "match": match,
                }
            )
            all_match = all_match and match
        seed_audit = {
            "seed_schedule_sha256": context.seed_schedule_sha256,
            "all_match": all_match,
            "uses": seed_uses,
        }
        environment_events = copy.deepcopy(getattr(environment, "events", []))
        write_json(context.output_directory / "continuation_generations.json", records)
        write_json(context.output_directory / "continuation_environment_events.json", environment_events)
        write_json(context.output_directory / "continuation_terminal.json", terminal)
        write_json(context.output_directory / "generation_seed_audit.json", seed_audit)
        actor_status, terminal_class = classify_episode_status(
            outcome=terminal,
            error=None,
            source_unchanged=True,
            checkpoints_unchanged=True,
        )
        return {
            "agent_class": "PolicyAgent",
            "policy_event_schema": "live-agent-policy-v1",
            "policy_arm": context.arm,
            "seed_schedule_sha256": context.seed_schedule_sha256,
            "generation_seed_audit": seed_audit,
            "initial_proposal_sha256": agent.replayed_proposal_sha256,
            "checkpoint_original_proposal_sha256": context.original_proposal_sha256,
            "actor_exit_status": str(terminal.get("exit_status", "")),
            "actor_terminal_class": terminal_class,
            "candidate_workspace_evaluable": actor_status not in {
                "infrastructure_error",
                "integrity_error",
            },
            "messages": copy.deepcopy(agent.messages),
            "policy_events": copy.deepcopy(agent.policy_events),
            "terminal": terminal,
            "resource_counts": {
                "model_calls": agent.n_calls - prior_calls,
                "tool_calls": len(environment_events),
                "generated_tokens": sum(
                    int(record.get("generation_tokens", 0)) for record in records
                ),
                "wall_seconds": wall_seconds,
            },
        }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--handle-root", type=Path, default=DEFAULT_HANDLE_ROOT)
    parser.add_argument("--private-root", type=Path, default=DEFAULT_PRIVATE_ROOT)
    parser.add_argument("--task-manifest", type=Path, default=DEFAULT_TASK_MANIFEST)
    parser.add_argument("--actor-manifest", type=Path, default=DEFAULT_ACTOR_MANIFEST)
    parser.add_argument("--model-manifest", type=Path, default=DEFAULT_MODEL_MANIFEST)
    parser.add_argument("--model-preflight", type=Path)
    parser.add_argument("--sandbox-receipt", type=Path, default=DEFAULT_SANDBOX_RECEIPT)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    raw_checkpoint = verify_branch_artifact(
        json.loads((args.checkpoint.resolve() / "checkpoint.json").read_text()),
        schema_version=CHECKPOINT_SCHEMA_VERSION,
    )
    task_id = str(raw_checkpoint.get("identity", {}).get("task_id", ""))
    handle_path = actor_handle_path(task_id, args.handle_root)
    prefix = prefix_state_from_checkpoint(
        args.checkpoint, handle_path, split="engineering_smoke"
    )
    catalog, _task_receipt = load_engineering_smoke_catalog(
        args.task_manifest, args.actor_manifest
    )
    if task_id not in catalog:
        raise PermissionError("checkpoint task is absent from the actor-safe catalog")
    model_key = str(raw_checkpoint.get("runner_context", {}).get("model_key", ""))
    model_entry, model_receipt = load_model_receipt(
        model_key, args.model_manifest, preflight_path=args.model_preflight
    )
    if (
        model_entry["repository"] != prefix.model_id
        or model_entry["revision"] != prefix.model_revision
    ):
        raise ValueError("checkpoint model differs from the sealed model manifest")
    sandbox_validation_receipt(args.sandbox_receipt)
    episode_payload = dict(prefix.continuation_config["episode_configuration"])
    episode_payload["eligible_action_types"] = tuple(
        episode_payload["eligible_action_types"]
    )
    episode_config = EpisodeConfig(**episode_payload)
    episode_config.validate()
    model = build_model(model_entry, episode_config)
    executor = MLXPolicyBranchExecutor(
        model=model,
        model_key=model_key,
        actor_task=catalog[task_id].actor,
    )

    # Private evaluator material is resolved only in this orchestrator and is
    # closed over by the post-inference callback; it is never placed in
    # BranchContext or the model transcript.
    evaluator_receipt, qualification = resolve_private_evaluator(
        task_id, private_root=args.private_root
    )
    if evaluator_receipt["artifact_sha256"] != prefix.evaluator_receipt_sha256:
        raise ValueError("checkpoint handle and reviewed private evaluator differ")
    if evaluator_receipt["protocol_sha256"] != prefix.protocol_sha256:
        raise ValueError("checkpoint and protected evaluator protocol hashes differ")
    if evaluator_receipt["task_manifest_sha256"] != prefix.task_manifest_sha256:
        raise ValueError("checkpoint and protected evaluator task manifests differ")
    python = Path(str(catalog[task_id].actor["python_executable"])).absolute()
    protected = ProtectedTaskEvaluator(
        evaluator_receipt,
        Path(str(catalog[task_id].actor["workspace_source"])),
        SandboxCommandRunner(read_only_paths=[python.parent.parent]),
    )
    runner = CounterfactualBranchRunner(
        args.output_root,
        executor,
        protected.make_branch_callback(qualification),
        implementation_sha256={
            "branch_runner.py": file_sha256(HERE / "branch_runner.py"),
            "counterfactual_runner.py": file_sha256(Path(__file__).resolve()),
            "episode_runner.py": file_sha256(HERE / "episode_runner.py"),
            "live_harness.py": file_sha256(HERE / "live_harness.py"),
            "mlx_adapter.py": file_sha256(HERE / "mlx_adapter.py"),
            "protected_evaluation.py": file_sha256(
                HERE / "protected_evaluation.py"
            ),
            "sandbox_environment.py": file_sha256(
                HERE.parent / "study" / "sandbox_environment.py"
            ),
        },
    )
    result = runner.run_pair(prefix)
    print(
        json.dumps(
            {
                "pair_id": result["pair_id"],
                "status": result["status"],
                "artifact_sha256": result["artifact_sha256"],
                "output_root": str(args.output_root.resolve()),
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return 0 if result["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
