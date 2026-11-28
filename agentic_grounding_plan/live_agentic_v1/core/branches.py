"""Sealed counterfactual branch collection for the live-agent study.

Canonical module: ``core.branches``.

The policy hook in :mod:`live_harness` controls one trajectory.  This module
creates the *paired* experimental unit needed to estimate intervention value:
two independent filesystem clones from one pre-action prefix, one continuing
without a check and one applying the fixed evidence check at that decision.

There is deliberately no in-place rollback.  The source prefix is read-only to
the branch executor, and each branch receives its own copied workspace,
transcript, RNG metadata, and phase-keyed continuation seed schedule.  The
runner checks exact clone identity before execution and verifies that the
source prefix did not change afterwards.

The concrete mini-SWE/MLX continuation is supplied through ``BranchExecutor``.
That boundary is intentional: reconstructing an autoregressive cache by
copying Python objects is neither portable nor auditable.  Crucially, the
executor receives only an opaque evaluator ID and receipt hash--never private
test commands, labels, or patches, and it cannot self-report repair success.
After inference has ended, ``ProtectedBranchEvaluator`` scores the final
workspace across a separate evaluator-side boundary.
"""
from __future__ import annotations

from dataclasses import dataclass
import copy
import difflib
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import stat
from typing import Any, Callable, Literal, Mapping, Sequence


SCHEMA_VERSION = "live-agent-counterfactual-v1"
FREEZE_SCHEMA_VERSION = "live-agent-freeze-v1"
CHECKPOINT_SCHEMA_VERSION = "live-agent-prefix-checkpoint-v2"
ACTOR_HANDLE_SCHEMA_VERSION = "protected-evaluator-handle-v1"

BranchName = Literal["no_check", "check"]
PolicyArm = Literal["P0", "P_ALWAYS"]


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical_bytes(value)).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _assert_sha256(value: Any, name: str) -> str:
    result = str(value)
    if len(result) != 64 or any(character not in "0123456789abcdef" for character in result.lower()):
        raise ValueError(f"{name} must be a SHA256 hex digest")
    return result.lower()


def proposal_replay_fingerprint(message: Mapping[str, Any]) -> str:
    """Hash the deterministic, scientifically relevant proposal payload.

    Full model messages include timings and peak-memory values that naturally
    differ on replay.  This projection instead binds the raw text, extracted
    action, prompt, generation seed, emitted token IDs, and native-logit
    statistics used by the study.  It proves that a replay used the decision
    whose logits were checkpointed without depending on incidental runtime
    telemetry.
    """

    extra = message.get("extra", {})
    generation = extra.get("generation", {}) if isinstance(extra, Mapping) else {}
    tokens = generation.get("tokens", []) if isinstance(generation, Mapping) else []
    actions = extra.get("actions", []) if isinstance(extra, Mapping) else []
    metric_fields = (
        "full_vocab_entropy_nats",
        "selected_token_logprob",
        "selected_token_nll",
        "top1_logprob",
        "top2_logprob",
        "top1_probability",
        "top2_probability",
        "top1_top2_probability_margin",
        "top1_top2_logit_margin",
        "normalized_probability_mass",
        "top5_normalized_entropy_nats",
        "top5_observed_mass",
        "top20_normalized_entropy_nats",
        "top20_observed_mass",
        "stream_selected_token_logprob",
        "raw_stream_argmax_match",
        "stream_normalized_probability_mass",
    )
    token_rows = [token for token in tokens if isinstance(token, Mapping)]
    payload = {
        "role": message.get("role"),
        "content": str(message.get("content", "")),
        "commands": [
            str(action.get("command", ""))
            for action in actions
            if isinstance(action, Mapping)
        ],
        "prompt_sha256": generation.get("prompt_sha256") if isinstance(generation, Mapping) else None,
        "generation_seed": generation.get("generation_seed") if isinstance(generation, Mapping) else None,
        "token_ids": [token.get("token_id") for token in token_rows],
        "token_text": [token.get("token_text") for token in token_rows],
        "eos_flags": [bool(token.get("eos", False)) for token in token_rows],
        "native_logit_metrics": [
            {field: token[field] for field in metric_fields if field in token}
            for token in token_rows
        ],
    }
    return _digest(payload)


def _finite_nonnegative(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be numeric, not boolean")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric") from exc
    if not math.isfinite(result) or result < 0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return result


def _sealed(body: Mapping[str, Any]) -> dict[str, Any]:
    payload = dict(body)
    return payload | {"artifact_sha256": _digest(payload)}


def verify_sealed(payload: Mapping[str, Any], *, schema_version: str | None = None) -> dict[str, Any]:
    """Verify a branch, pair, or freeze artifact and return a plain copy."""

    body = dict(payload)
    seal = body.pop("artifact_sha256", None)
    if seal != _digest(body):
        raise ValueError("artifact seal mismatch")
    if schema_version is not None and body.get("schema_version") != schema_version:
        raise ValueError("artifact schema mismatch")
    return dict(payload)


def _write_json(path: Path, payload: Mapping[str, Any] | Sequence[Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def _write_sealed(path: Path, body: Mapping[str, Any]) -> dict[str, Any]:
    payload = _sealed(body)
    _write_json(path, payload)
    # Reopen immediately; a successful write is not itself a verification.
    verify_sealed(json.loads(path.read_text()), schema_version=str(body["schema_version"]))
    return payload


def _slug(value: str) -> str:
    safe = "".join(character if character.isalnum() or character in "._-" else "-" for character in value)
    safe = safe.strip(".-")[:80] or "unit"
    return f"{safe}-{hashlib.sha256(value.encode()).hexdigest()[:8]}"


def exact_tree_snapshot(root: Path) -> dict[str, Any]:
    """Hash every directory, regular file, mode, and symlink in ``root``.

    Unlike the evaluator-oriented workspace snapshot, this includes ``.git``
    and runtime directories.  It is used only to prove that the two branch
    directories began as exact copies of the same live prefix.
    """

    root = root.resolve()
    if not root.is_dir():
        raise ValueError(f"workspace does not exist or is not a directory: {root}")
    files: dict[str, dict[str, Any]] = {}
    directories: dict[str, int] = {".": stat.S_IMODE(root.lstat().st_mode)}
    for base, names, filenames in os.walk(root, topdown=True, followlinks=False):
        names.sort()
        filenames.sort()
        base_path = Path(base)
        kept: list[str] = []
        for name in names:
            path = base_path / name
            relative = path.relative_to(root).as_posix()
            metadata = path.lstat()
            if path.is_symlink():
                files[relative] = {
                    "kind": "symlink",
                    "target": os.readlink(path),
                    "mode": stat.S_IMODE(metadata.st_mode),
                }
            elif path.is_dir():
                directories[relative] = stat.S_IMODE(metadata.st_mode)
                kept.append(name)
            else:
                raise ValueError(f"unsupported non-directory entry in workspace: {relative}")
        names[:] = kept
        for name in filenames:
            path = base_path / name
            relative = path.relative_to(root).as_posix()
            metadata = path.lstat()
            if path.is_symlink():
                files[relative] = {
                    "kind": "symlink",
                    "target": os.readlink(path),
                    "mode": stat.S_IMODE(metadata.st_mode),
                }
            elif path.is_file():
                files[relative] = {
                    "kind": "file",
                    "sha256": _sha256_file(path),
                    "size": metadata.st_size,
                    "mode": stat.S_IMODE(metadata.st_mode),
                }
            else:
                raise ValueError(f"unsupported special file in workspace: {relative}")
    body = {"files": files, "directories": directories}
    return body | {"sha256": _digest(body)}


_SCIENTIFIC_SKIP = {
    ".git",
    ".tmp",
    ".home",
    ".evaluator",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
}


def scientific_tree_snapshot(root: Path) -> dict[str, Any]:
    """Hash the candidate source state, excluding runner-only directories."""

    root = root.resolve()
    files: dict[str, dict[str, Any]] = {}
    directories: dict[str, int] = {}
    for base, names, filenames in os.walk(root, topdown=True, followlinks=False):
        names[:] = sorted(name for name in names if name not in _SCIENTIFIC_SKIP)
        filenames.sort()
        base_path = Path(base)
        for name in names:
            path = base_path / name
            relative = path.relative_to(root).as_posix()
            if path.is_symlink():
                files[relative] = {
                    "kind": "symlink",
                    "target": os.readlink(path),
                    "mode": stat.S_IMODE(path.lstat().st_mode),
                }
            else:
                directories[relative] = stat.S_IMODE(path.lstat().st_mode)
        for name in filenames:
            path = base_path / name
            relative = path.relative_to(root).as_posix()
            if any(part in _SCIENTIFIC_SKIP for part in Path(relative).parts):
                continue
            if path.is_symlink():
                files[relative] = {
                    "kind": "symlink",
                    "target": os.readlink(path),
                    "mode": stat.S_IMODE(path.lstat().st_mode),
                }
            elif path.is_file():
                metadata = path.lstat()
                files[relative] = {
                    "kind": "file",
                    "sha256": _sha256_file(path),
                    "size": metadata.st_size,
                    "mode": stat.S_IMODE(metadata.st_mode),
                }
            else:
                raise ValueError(f"unsupported special file in scientific workspace: {relative}")
    body = {"files": files, "directories": directories, "excluded": sorted(_SCIENTIFIC_SKIP)}
    return body | {"sha256": _digest(body)}


def _read_text(path: Path) -> list[str] | None:
    if not path.exists() or path.is_symlink() or not path.is_file():
        return [] if not path.exists() else None
    try:
        return path.read_text().splitlines(keepends=True)
    except (UnicodeDecodeError, OSError):
        return None


def create_prefix_patch(prefix_workspace: Path, final_workspace: Path) -> tuple[str, list[dict[str, Any]]]:
    """Create a reviewable text patch plus a complete change manifest."""

    before = scientific_tree_snapshot(prefix_workspace)
    after = scientific_tree_snapshot(final_workspace)
    paths = sorted(set(before["files"]) | set(after["files"]))
    patch_lines: list[str] = []
    changes: list[dict[str, Any]] = []
    for relative in paths:
        old_meta = before["files"].get(relative)
        new_meta = after["files"].get(relative)
        if old_meta == new_meta:
            continue
        change = {"path": relative, "before": old_meta, "after": new_meta}
        old_path = prefix_workspace / relative
        new_path = final_workspace / relative
        old_text = _read_text(old_path)
        new_text = _read_text(new_path)
        if old_text is None or new_text is None:
            change["patch_representation"] = "binary, symlink, or unreadable; hashes retained"
        else:
            patch_lines.extend(difflib.unified_diff(
                old_text,
                new_text,
                fromfile=f"a/{relative}" if old_meta else "/dev/null",
                tofile=f"b/{relative}" if new_meta else "/dev/null",
            ))
        changes.append(change)
    for relative in sorted(set(before["directories"]) | set(after["directories"])):
        if before["directories"].get(relative) != after["directories"].get(relative):
            changes.append({
                "path": relative,
                "kind": "directory",
                "before_mode": before["directories"].get(relative),
                "after_mode": after["directories"].get(relative),
            })
    return "".join(patch_lines), changes


@dataclass(frozen=True)
class PrefixState:
    """Immutable inputs defining one pre-action counterfactual pair."""

    source_workspace: Path
    task_id: str
    model_id: str
    model_revision: str
    split: Literal["engineering_smoke", "fit", "dev", "test"]
    decision_step: int
    parent_run_id: str
    transcript: Sequence[Mapping[str, Any]]
    model_rng_metadata: Mapping[str, Any]
    continuation_seed_schedule: Mapping[str, int]
    continuation_config: Mapping[str, Any]
    protocol_sha256: str
    task_manifest_sha256: str
    evaluator_id: str
    evaluator_receipt_sha256: str
    original_proposal_sha256: str
    expected_proposal_sha256: str
    checkpoint_id: str
    checkpoint_artifact_sha256: str

    def validate(self) -> None:
        if not self.source_workspace.resolve().is_dir():
            raise ValueError("prefix source workspace is missing")
        for value, name in (
            (self.task_id, "task_id"),
            (self.model_id, "model_id"),
            (self.model_revision, "model_revision"),
            (self.parent_run_id, "parent_run_id"),
            (self.evaluator_id, "evaluator_id"),
        ):
            if not str(value).strip():
                raise ValueError(f"{name} must be nonempty")
        if self.split not in {"engineering_smoke", "fit", "dev", "test"}:
            raise ValueError("split must be engineering_smoke, fit, dev, or test")
        if isinstance(self.decision_step, bool) or not isinstance(self.decision_step, int) or self.decision_step < 0:
            raise ValueError("decision_step must be a nonnegative integer")
        _assert_sha256(self.protocol_sha256, "protocol_sha256")
        _assert_sha256(self.task_manifest_sha256, "task_manifest_sha256")
        _assert_sha256(self.evaluator_receipt_sha256, "evaluator_receipt_sha256")
        _assert_sha256(self.original_proposal_sha256, "original_proposal_sha256")
        _assert_sha256(self.expected_proposal_sha256, "expected_proposal_sha256")
        _assert_sha256(self.checkpoint_id, "checkpoint_id")
        _assert_sha256(self.checkpoint_artifact_sha256, "checkpoint_artifact_sha256")
        if not self.transcript:
            raise ValueError("prefix transcript must be nonempty")
        # Validate JSON serializability and reject non-integer or negative phase seeds.
        _canonical_bytes(list(self.transcript))
        _canonical_bytes(dict(self.model_rng_metadata))
        _canonical_bytes(dict(self.continuation_config))
        required_config = {
            "episode_configuration",
            "model_calls_before_proposal",
            "remaining_wall_seconds",
            "decision_count_before_proposal",
            "consecutive_format_errors_before_proposal",
        }
        missing_config = sorted(required_config - set(self.continuation_config))
        if missing_config:
            raise ValueError(f"continuation config lacks required fields: {missing_config}")
        if not self.continuation_seed_schedule:
            raise ValueError("phase-keyed continuation seed schedule is required")
        for phase, seed in self.continuation_seed_schedule.items():
            if not str(phase).strip() or isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
                raise ValueError("continuation seed schedule needs nonempty phases and nonnegative integer seeds")


def prefix_state_from_checkpoint(
    checkpoint_directory: Path,
    actor_handle_path: Path,
    *,
    split: Literal["engineering_smoke", "fit", "dev", "test"],
) -> PrefixState:
    """Verify and convert a sealed actor checkpoint into a branch prefix.

    Only the three-field actor-safe evaluator handle is read here.  Private
    evaluator commands, patches, labels, and qualification artifacts remain on
    the evaluator side of the later callback boundary.
    """

    directory = Path(checkpoint_directory).resolve()
    checkpoint_path = directory / "checkpoint.json"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"checkpoint receipt is missing: {checkpoint_path}")
    checkpoint = verify_sealed(
        json.loads(checkpoint_path.read_text()),
        schema_version=CHECKPOINT_SCHEMA_VERSION,
    )
    if checkpoint.get("status") != "sealed_no_overwrite":
        raise ValueError("checkpoint is not a sealed no-overwrite prefix")
    identity = checkpoint.get("identity", {})
    context = checkpoint.get("runner_context", {})
    if not isinstance(identity, Mapping) or not isinstance(context, Mapping):
        raise ValueError("checkpoint identity and runner context must be mappings")
    if _digest(identity) != checkpoint.get("checkpoint_id"):
        raise ValueError("checkpoint ID differs from its sealed identity")
    for field in ("run_id", "task_id", "model_id", "model_revision"):
        if identity.get(field) != context.get(field):
            raise ValueError(f"checkpoint identity/context mismatch for {field}")
    workspace = directory / str(checkpoint.get("workspace_relative_path", "workspace"))
    exact = exact_tree_snapshot(workspace)
    if exact != checkpoint.get("workspace_exact_snapshot"):
        raise ValueError("checkpoint workspace no longer matches its exact snapshot")
    if exact["sha256"] != identity.get("workspace_exact_sha256"):
        raise ValueError("checkpoint workspace hash differs from its identity")

    def load_bound(name: str, expected_field: str) -> Any:
        path = directory / name
        value = json.loads(path.read_text())
        if _digest(value) != checkpoint.get(expected_field):
            raise ValueError(f"checkpoint {name} differs from its sealed hash")
        return value

    transcript = load_bound("prefix_transcript.json", "prefix_transcript_sha256")
    proposal = load_bound("proposal.json", "proposal_sha256")
    original_proposal_sha = _digest(proposal)
    if (
        original_proposal_sha != checkpoint.get("proposal_sha256")
        or original_proposal_sha != identity.get("proposal_sha256")
    ):
        raise ValueError("checkpoint proposal hash is not bound into its identity")
    rng = load_bound("model_rng_metadata.json", "model_rng_metadata_sha256")
    schedule = load_bound(
        "continuation_seed_schedule.json", "continuation_seed_schedule_sha256"
    )
    continuation = load_bound(
        "continuation_config.json", "continuation_config_sha256"
    )
    if identity.get("prefix_transcript_sha256") != checkpoint.get(
        "prefix_transcript_sha256"
    ):
        raise ValueError("checkpoint prefix transcript is not bound into its identity")
    if identity.get("rng_metadata_sha256") != checkpoint.get(
        "model_rng_metadata_sha256"
    ):
        raise ValueError("checkpoint RNG metadata is not bound into its identity")
    if identity.get("continuation_config_sha256") != checkpoint.get(
        "continuation_config_sha256"
    ):
        raise ValueError("checkpoint continuation config is not bound into its identity")
    if continuation.get("episode_configuration") != context.get(
        "episode_configuration"
    ):
        raise ValueError("checkpoint continuation and runner configurations differ")
    if checkpoint.get("continuation_seed_schedule") != schedule:
        raise ValueError("checkpoint inline and file seed schedules differ")
    replay_sha = proposal_replay_fingerprint(proposal)
    if (
        replay_sha != checkpoint.get("proposal_replay_sha256")
        or replay_sha != identity.get("proposal_replay_sha256")
    ):
        raise ValueError("checkpoint proposal replay fingerprint mismatch")

    handle_path = Path(actor_handle_path).resolve()
    handle = json.loads(handle_path.read_text())
    expected_handle_fields = {
        "schema_version",
        "evaluator_id",
        "evaluator_receipt_sha256",
    }
    if set(handle) != expected_handle_fields:
        raise ValueError("actor evaluator handle contains non-opaque fields")
    if handle.get("schema_version") != ACTOR_HANDLE_SCHEMA_VERSION:
        raise ValueError("actor evaluator handle schema mismatch")
    evaluator_sha = _assert_sha256(
        handle.get("evaluator_receipt_sha256"), "evaluator_receipt_sha256"
    )
    if handle_path.stem != evaluator_sha:
        raise ValueError("actor evaluator handle filename differs from its receipt hash")
    task_id = str(identity.get("task_id", context.get("task_id", "")))
    if handle_path.parent.name != task_id:
        raise ValueError("actor evaluator handle task directory differs from checkpoint task")
    if context.get("split") != split:
        raise ValueError("requested split differs from the checkpoint split")
    prefix = PrefixState(
        source_workspace=workspace,
        task_id=task_id,
        model_id=str(identity.get("model_id", context.get("model_id", ""))),
        model_revision=str(identity.get("model_revision", context.get("model_revision", ""))),
        split=split,
        decision_step=int(identity["decision_index"]),
        parent_run_id=str(identity["run_id"]),
        transcript=tuple(copy.deepcopy(transcript)),
        model_rng_metadata=copy.deepcopy(rng),
        continuation_seed_schedule=copy.deepcopy(schedule),
        continuation_config=copy.deepcopy(continuation),
        protocol_sha256=str(context["protocol_sha256"]),
        task_manifest_sha256=str(context["task_manifest_sha256"]),
        evaluator_id=str(handle["evaluator_id"]),
        evaluator_receipt_sha256=evaluator_sha,
        original_proposal_sha256=original_proposal_sha,
        expected_proposal_sha256=replay_sha,
        checkpoint_id=str(checkpoint["checkpoint_id"]),
        checkpoint_artifact_sha256=str(checkpoint["artifact_sha256"]),
    )
    prefix.validate()
    return prefix


@dataclass(frozen=True)
class BranchContext:
    """Actor-safe inputs passed to a PolicyAgent continuation executor."""

    pair_id: str
    branch_name: BranchName
    arm: PolicyArm
    trigger_current_decision: bool
    workspace: Path
    output_directory: Path
    transcript: tuple[Mapping[str, Any], ...]
    model_rng_metadata: Mapping[str, Any]
    continuation_seed_schedule: Mapping[str, int]
    continuation_config: Mapping[str, Any]
    seed_schedule_sha256: str
    task_id: str
    model_id: str
    model_revision: str
    split: str
    decision_step: int
    parent_run_id: str
    protocol_sha256: str
    task_manifest_sha256: str
    evaluator_id: str
    evaluator_receipt_sha256: str
    prefix_exact_workspace_sha256: str
    prefix_scientific_workspace_sha256: str
    prefix_transcript_sha256: str
    prefix_rng_sha256: str
    original_proposal_sha256: str
    expected_proposal_sha256: str
    checkpoint_id: str
    checkpoint_artifact_sha256: str


BranchExecutor = Callable[[BranchContext], Mapping[str, Any]]


@dataclass(frozen=True)
class BranchEvaluationContext:
    """Post-inference input to the protected evaluator.

    This object is never passed to the model.  It still contains no evaluator
    command or expected case label; the protected evaluator owns those through
    its independently sealed receipt.
    """

    pair_id: str
    branch_name: BranchName
    workspace: Path
    output_directory: Path
    task_id: str
    split: str
    evaluator_id: str
    evaluator_receipt_sha256: str
    candidate_workspace_sha256: str
    evaluator_input_sha256: str


ProtectedBranchEvaluator = Callable[[BranchEvaluationContext], Mapping[str, Any]]


def _verify_freeze_receipt(path: Path, prefix: PrefixState) -> dict[str, Any]:
    if not path.is_file():
        raise PermissionError("TEST is locked: freeze receipt is missing")
    payload = json.loads(path.read_text())
    verify_sealed(payload, schema_version=FREEZE_SCHEMA_VERSION)
    if payload.get("status") != "frozen_for_test":
        raise PermissionError("TEST is locked: freeze receipt status is not frozen_for_test")
    if payload.get("protocol_sha256") != prefix.protocol_sha256:
        raise PermissionError("TEST is locked: protocol hash differs from freeze receipt")
    if payload.get("test_manifest_sha256") != prefix.task_manifest_sha256:
        raise PermissionError("TEST is locked: task manifest differs from freeze receipt")
    frozen_evaluators = payload.get("frozen_inputs", {}).get(
        "evaluator_receipts_sha256_by_task"
    )
    if not isinstance(frozen_evaluators, Mapping):
        raise PermissionError("TEST is locked: evaluator receipt map is absent from freeze receipt")
    if frozen_evaluators.get(prefix.task_id) != prefix.evaluator_receipt_sha256:
        raise PermissionError("TEST is locked: task evaluator receipt differs from freeze receipt")
    return payload


def make_freeze_receipt(*, protocol_sha256: str, test_manifest_sha256: str, frozen_inputs: Mapping[str, Any]) -> dict[str, Any]:
    """Create a sealable receipt; callers remain responsible for independent review."""

    body = {
        "schema_version": FREEZE_SCHEMA_VERSION,
        "status": "frozen_for_test",
        "protocol_sha256": _assert_sha256(protocol_sha256, "protocol_sha256"),
        "test_manifest_sha256": _assert_sha256(test_manifest_sha256, "test_manifest_sha256"),
        "frozen_inputs": dict(frozen_inputs),
        "frozen_inputs_sha256": _digest(dict(frozen_inputs)),
    }
    return _sealed(body)


def _validate_execution_result(result: Mapping[str, Any], context: BranchContext) -> dict[str, Any]:
    """Validate the concrete PolicyAgent executor's successful return contract."""

    required = {
        "agent_class",
        "policy_event_schema",
        "policy_arm",
        "seed_schedule_sha256",
        "generation_seed_audit",
        "initial_proposal_sha256",
        "checkpoint_original_proposal_sha256",
        "actor_exit_status",
        "actor_terminal_class",
        "candidate_workspace_evaluable",
        "messages",
        "policy_events",
        "resource_counts",
    }
    missing = sorted(required - set(result))
    if missing:
        raise ValueError(f"branch executor result lacks required fields: {missing}")
    forbidden = {
        "outcome",
        "actual_evaluator_input_sha256",
        "evaluator_spec",
        "protected_evaluation",
    }.intersection(result)
    if forbidden:
        raise ValueError(
            f"branch executor crossed the protected evaluator boundary: {sorted(forbidden)}"
        )
    if result["agent_class"] != "PolicyAgent":
        raise ValueError("branch executor must use live_harness.PolicyAgent")
    if result["policy_event_schema"] != "live-agent-policy-v1":
        raise ValueError("branch executor policy event schema mismatch")
    if result["policy_arm"] != context.arm:
        raise ValueError("branch executor returned a different policy arm")
    if result["seed_schedule_sha256"] != context.seed_schedule_sha256:
        raise ValueError("branch executor did not use the frozen continuation seed schedule")
    _assert_sha256(result["initial_proposal_sha256"], "initial_proposal_sha256")
    if result["initial_proposal_sha256"] != context.expected_proposal_sha256:
        raise ValueError("branch replay proposal differs from the checkpointed proposal")
    if result["checkpoint_original_proposal_sha256"] != context.original_proposal_sha256:
        raise ValueError("branch executor is not bound to the original proposal artifact")
    if not isinstance(result["actor_exit_status"], str) or not result["actor_exit_status"]:
        raise ValueError("branch executor actor_exit_status must be nonempty")
    if not isinstance(result["actor_terminal_class"], str) or not result["actor_terminal_class"]:
        raise ValueError("branch executor actor_terminal_class must be nonempty")
    if not isinstance(result["candidate_workspace_evaluable"], bool):
        raise ValueError("branch executor candidate_workspace_evaluable must be boolean")
    seed_audit = result["generation_seed_audit"]
    if not isinstance(seed_audit, Mapping):
        raise ValueError("generation_seed_audit must be a mapping")
    if seed_audit.get("seed_schedule_sha256") != context.seed_schedule_sha256:
        raise ValueError("generation seed audit is bound to a different schedule")
    if seed_audit.get("all_match") is not True:
        raise ValueError("one or more branch generations used an unfrozen seed")
    if not isinstance(result["messages"], Sequence) or isinstance(result["messages"], (str, bytes)):
        raise ValueError("branch executor messages must be a sequence")
    if not isinstance(result["policy_events"], Sequence) or isinstance(result["policy_events"], (str, bytes)):
        raise ValueError("branch executor policy_events must be a sequence")
    if not result["policy_events"]:
        raise ValueError("branch executor must return at least the target decision event")
    trigger_flags = [
        bool(event.get("trigger_decision", {}).get("trigger", False))
        for event in result["policy_events"]
        if isinstance(event, Mapping)
    ]
    triggered_count = sum(trigger_flags)
    if context.branch_name == "check":
        if triggered_count != 1 or not trigger_flags[0]:
            raise ValueError(
                "check branch must apply exactly one intervention at the target decision"
            )
    elif triggered_count != 0:
        raise ValueError("no-check branch must not apply an intervention")
    resources = result["resource_counts"]
    if not isinstance(resources, Mapping):
        raise ValueError("branch executor resource_counts must be a mapping")
    for name in ("model_calls", "tool_calls", "generated_tokens", "wall_seconds"):
        if name not in resources:
            raise ValueError(f"branch resource_counts lacks {name}")
        _finite_nonnegative(resources[name], f"resource_counts.{name}")
    normalized = copy.deepcopy(dict(result))
    normalized["validated_intervention_count"] = triggered_count
    _canonical_bytes(normalized)
    return normalized


def _validate_evaluation_result(
    result: Mapping[str, Any], context: BranchEvaluationContext
) -> dict[str, Any]:
    """Validate a sealed, post-inference protected evaluator artifact."""

    normalized = verify_sealed(result, schema_version="protected-repair-evaluation-v1")
    required = {
        "artifact_type",
        "task_id",
        "split",
        "evaluator_id",
        "evaluator_receipt_sha256",
        "candidate_workspace_sha256",
        "evaluator_input_sha256",
        "status",
        "scores",
        "evaluator_resource_counts",
    }
    missing = sorted(required - set(normalized))
    if missing:
        raise ValueError(f"protected evaluator result lacks required fields: {missing}")
    if normalized["artifact_type"] != "protected_repair_evaluation":
        raise ValueError("protected evaluator artifact type mismatch")
    expected = {
        "task_id": context.task_id,
        "split": context.split,
        "evaluator_id": context.evaluator_id,
        "evaluator_receipt_sha256": context.evaluator_receipt_sha256,
        "candidate_workspace_sha256": context.candidate_workspace_sha256,
        "evaluator_input_sha256": context.evaluator_input_sha256,
    }
    for field, value in expected.items():
        if normalized.get(field) != value:
            raise ValueError(f"protected evaluator {field} mismatch")
    if normalized["status"] not in {"evaluated", "evaluation_error"}:
        raise ValueError("protected evaluator status is invalid")
    if not isinstance(normalized["scores"], Mapping):
        raise ValueError("protected evaluator scores must be a mapping")
    exact = normalized["scores"].get("exact_protected_resolution")
    if not isinstance(exact, bool):
        raise ValueError("exact_protected_resolution must be boolean")
    resources = normalized["evaluator_resource_counts"]
    if not isinstance(resources, Mapping):
        raise ValueError("evaluator_resource_counts must be a mapping")
    for field in ("test_invocations", "wall_seconds", "collected_tests"):
        if field not in resources:
            raise ValueError(f"evaluator_resource_counts lacks {field}")
        _finite_nonnegative(resources[field], f"evaluator_resource_counts.{field}")
    _canonical_bytes(normalized)
    return normalized


class CounterfactualBranchRunner:
    """Create and seal one paired check/no-check counterfactual unit."""

    def __init__(
        self,
        output_root: Path,
        executor: BranchExecutor,
        protected_evaluator: ProtectedBranchEvaluator,
        *,
        freeze_receipt_path: Path | None = None,
        implementation_sha256: Mapping[str, str] | None = None,
    ) -> None:
        self.output_root = Path(output_root).resolve()
        self.executor = executor
        self.protected_evaluator = protected_evaluator
        self.freeze_receipt_path = Path(freeze_receipt_path).resolve() if freeze_receipt_path else None
        implementation = dict(
            implementation_sha256
            or {"core/branches.py": _sha256_file(Path(__file__).resolve())}
        )
        if not implementation or any(not str(name).strip() for name in implementation):
            raise ValueError("counterfactual implementation hash map must be nonempty")
        self.implementation_sha256 = {
            str(name): _assert_sha256(value, f"implementation_sha256.{name}")
            for name, value in sorted(implementation.items())
        }

    def _authorize_split(self, prefix: PrefixState) -> dict[str, Any] | None:
        if prefix.split != "test":
            return None
        if self.freeze_receipt_path is None:
            raise PermissionError("TEST is locked: no freeze receipt was configured")
        return _verify_freeze_receipt(self.freeze_receipt_path, prefix)

    def _branch_directory(self, prefix: PrefixState, pair_id: str) -> Path:
        return (
            self.output_root
            / _slug(prefix.task_id)
            / _slug(prefix.model_id)
            / f"step-{prefix.decision_step:03d}-{pair_id[:16]}"
        )

    def run_pair(self, prefix: PrefixState) -> dict[str, Any]:
        # For TEST, authorization precedes transcript validation, workspace
        # traversal, cloning, or executor use.  Only lock-safe IDs and hashes
        # are read by _authorize_split.
        freeze_receipt = self._authorize_split(prefix)
        prefix.validate()
        source = prefix.source_workspace.resolve()
        if self.output_root == source or self.output_root in source.parents or source in self.output_root.parents:
            raise ValueError("output_root and source workspace must not contain one another")

        exact_prefix = exact_tree_snapshot(source)
        scientific_prefix = scientific_tree_snapshot(source)
        transcript = copy.deepcopy(list(prefix.transcript))
        rng_metadata = copy.deepcopy(dict(prefix.model_rng_metadata))
        seed_schedule = dict(prefix.continuation_seed_schedule)
        continuation_config = copy.deepcopy(dict(prefix.continuation_config))
        transcript_sha = _digest(transcript)
        rng_sha = _digest(rng_metadata)
        seed_schedule_sha = _digest(seed_schedule)
        continuation_config_sha = _digest(continuation_config)
        prefix_identity = {
            "task_id": prefix.task_id,
            "model_id": prefix.model_id,
            "model_revision": prefix.model_revision,
            "split": prefix.split,
            "decision_step": prefix.decision_step,
            "parent_run_id": prefix.parent_run_id,
            "protocol_sha256": prefix.protocol_sha256,
            "task_manifest_sha256": prefix.task_manifest_sha256,
            "exact_workspace_sha256": exact_prefix["sha256"],
            "scientific_workspace_sha256": scientific_prefix["sha256"],
            "transcript_sha256": transcript_sha,
            "model_rng_metadata_sha256": rng_sha,
            "continuation_seed_schedule_sha256": seed_schedule_sha,
            "continuation_config_sha256": continuation_config_sha,
            "counterfactual_implementation_sha256": self.implementation_sha256,
            "evaluator_id": prefix.evaluator_id,
            "evaluator_receipt_sha256": prefix.evaluator_receipt_sha256,
            "original_proposal_sha256": prefix.original_proposal_sha256,
            "expected_proposal_sha256": prefix.expected_proposal_sha256,
            "checkpoint_id": prefix.checkpoint_id,
            "checkpoint_artifact_sha256": prefix.checkpoint_artifact_sha256,
        }
        pair_id = _digest({"schema_version": SCHEMA_VERSION, "prefix": prefix_identity})
        pair_directory = self._branch_directory(prefix, pair_id)
        if pair_directory.exists():
            raise FileExistsError(f"counterfactual pair directory already exists: {pair_directory}")
        pair_directory.mkdir(parents=True)
        _write_json(pair_directory / "prefix_transcript.json", transcript)
        _write_json(pair_directory / "prefix_rng_metadata.json", rng_metadata)
        _write_json(pair_directory / "continuation_seed_schedule.json", seed_schedule)
        _write_json(pair_directory / "continuation_config.json", continuation_config)
        _write_json(pair_directory / "prefix_exact_snapshot.json", exact_prefix)
        _write_json(pair_directory / "prefix_scientific_snapshot.json", scientific_prefix)

        branch_records: dict[str, dict[str, Any]] = {}
        branch_artifacts: dict[str, dict[str, Any]] = {}
        specifications: tuple[tuple[BranchName, PolicyArm, bool], ...] = (
            ("no_check", "P0", False),
            ("check", "P_ALWAYS", True),
        )
        for branch_name, arm, trigger_current in specifications:
            branch_directory = pair_directory / branch_name
            workspace = branch_directory / "workspace"
            branch_directory.mkdir()
            shutil.copytree(source, workspace, symlinks=True, copy_function=shutil.copy2)
            clone_snapshot = exact_tree_snapshot(workspace)
            if clone_snapshot != exact_prefix:
                raise RuntimeError(f"{branch_name} clone differs from the exact prefix")
            _write_json(branch_directory / "prefix_transcript.json", transcript)
            _write_json(branch_directory / "prefix_rng_metadata.json", rng_metadata)
            _write_json(branch_directory / "continuation_seed_schedule.json", seed_schedule)
            _write_json(branch_directory / "continuation_config.json", continuation_config)
            context = BranchContext(
                pair_id=pair_id,
                branch_name=branch_name,
                arm=arm,
                trigger_current_decision=trigger_current,
                workspace=workspace,
                output_directory=branch_directory,
                transcript=tuple(copy.deepcopy(transcript)),
                model_rng_metadata=copy.deepcopy(rng_metadata),
                continuation_seed_schedule=copy.deepcopy(seed_schedule),
                continuation_config=copy.deepcopy(continuation_config),
                seed_schedule_sha256=seed_schedule_sha,
                task_id=prefix.task_id,
                model_id=prefix.model_id,
                model_revision=prefix.model_revision,
                split=prefix.split,
                decision_step=prefix.decision_step,
                parent_run_id=prefix.parent_run_id,
                protocol_sha256=prefix.protocol_sha256,
                task_manifest_sha256=prefix.task_manifest_sha256,
                evaluator_id=prefix.evaluator_id,
                evaluator_receipt_sha256=prefix.evaluator_receipt_sha256,
                prefix_exact_workspace_sha256=exact_prefix["sha256"],
                prefix_scientific_workspace_sha256=scientific_prefix["sha256"],
                prefix_transcript_sha256=transcript_sha,
                prefix_rng_sha256=rng_sha,
                original_proposal_sha256=prefix.original_proposal_sha256,
                expected_proposal_sha256=prefix.expected_proposal_sha256,
                checkpoint_id=prefix.checkpoint_id,
                checkpoint_artifact_sha256=prefix.checkpoint_artifact_sha256,
            )
            execution: dict[str, Any] | None = None
            evaluation: dict[str, Any] | None = None
            error: dict[str, str] | None = None
            try:
                execution = _validate_execution_result(self.executor(context), context)
            except Exception as exc:  # Failure is an outcome; preserve the other branch.
                error = {"stage": "continuation", "type": type(exc).__name__, "message": str(exc)}

            final_exact = exact_tree_snapshot(workspace)
            final_scientific = scientific_tree_snapshot(workspace)
            patch_text, changes = create_prefix_patch(source, workspace)
            (branch_directory / "model.patch").write_text(patch_text)
            _write_json(branch_directory / "changes.json", changes)
            if execution is not None:
                _write_json(branch_directory / "final_messages.json", execution["messages"])
                _write_json(branch_directory / "policy_events.json", execution["policy_events"])

            candidate_evaluator_input = {
                "candidate_workspace_sha256": final_scientific["sha256"],
                "evaluator_receipt_sha256": prefix.evaluator_receipt_sha256,
            }
            evaluator_input_sha = _digest(candidate_evaluator_input)
            if execution is not None:
                evaluation_context = BranchEvaluationContext(
                    pair_id=pair_id,
                    branch_name=branch_name,
                    workspace=workspace,
                    output_directory=branch_directory / "protected_evaluation",
                    task_id=prefix.task_id,
                    split=prefix.split,
                    evaluator_id=prefix.evaluator_id,
                    evaluator_receipt_sha256=prefix.evaluator_receipt_sha256,
                    candidate_workspace_sha256=final_scientific["sha256"],
                    evaluator_input_sha256=evaluator_input_sha,
                )
                try:
                    raw_evaluation = self.protected_evaluator(evaluation_context)
                    evaluation = _validate_evaluation_result(
                        raw_evaluation, evaluation_context
                    )
                    # The full evaluator artifact (including protected case
                    # identities) remains inside protected_evaluation/.  Only
                    # an outcome-safe summary crosses into the branch tree.
                    _write_json(
                        branch_directory / "protected_evaluation_summary.json",
                        {
                            "schema_version": "protected-evaluation-summary-v1",
                            "artifact_sha256": evaluation["artifact_sha256"],
                            "status": evaluation["status"],
                            "scores": evaluation["scores"],
                            "evaluator_resource_counts": evaluation[
                                "evaluator_resource_counts"
                            ],
                            "evaluator_input_sha256": evaluation[
                                "evaluator_input_sha256"
                            ],
                        },
                    )
                    if evaluation["status"] != "evaluated":
                        error = {
                            "stage": "protected_evaluation",
                            "type": "ProtectedEvaluationError",
                            "message": "protected evaluator returned evaluation_error; private detail retained in protected_evaluation/",
                        }
                except Exception as exc:
                    private_error = {
                        "stage": "protected_evaluation",
                        "type": type(exc).__name__,
                        "message": str(exc),
                    }
                    protected_error_path = (
                        branch_directory / "protected_evaluation" / "private_error.json"
                    )
                    _write_json(protected_error_path, private_error)
                    protected_error_path.parent.chmod(0o700)
                    protected_error_path.chmod(0o600)
                    error = {
                        "stage": "protected_evaluation",
                        "type": "ProtectedEvaluatorException",
                        "message": "protected evaluator failed; private detail retained under protected_evaluation/",
                        "private_error_sha256": _digest(private_error),
                    }
            post_evaluation_scientific = scientific_tree_snapshot(workspace)
            evaluation_workspace_unchanged = (
                post_evaluation_scientific["sha256"] == final_scientific["sha256"]
            )
            if not evaluation_workspace_unchanged:
                error = {
                    "stage": "protected_evaluation",
                    "type": "EvaluatorMutationError",
                    "message": "protected evaluator changed the candidate workspace",
                }
            branch_status = (
                "completed"
                if execution is not None
                and evaluation is not None
                and evaluation["status"] == "evaluated"
                and evaluation_workspace_unchanged
                else "evaluation_error"
                if execution is not None
                else "error"
            )
            branch_body = {
                "schema_version": SCHEMA_VERSION,
                "artifact_type": "counterfactual_branch",
                "pair_id": pair_id,
                "branch_name": branch_name,
                "policy_arm": arm,
                "trigger_current_decision": trigger_current,
                "status": branch_status,
                "error": error,
                "prefix_identity": prefix_identity,
                "clone_exact_workspace_sha256": clone_snapshot["sha256"],
                "final_exact_workspace_sha256": final_exact["sha256"],
                "final_scientific_workspace_sha256": final_scientific["sha256"],
                "post_evaluation_scientific_workspace_sha256": post_evaluation_scientific[
                    "sha256"
                ],
                "evaluation_workspace_unchanged": evaluation_workspace_unchanged,
                "final_transcript_sha256": _digest(execution["messages"]) if execution else None,
                "initial_proposal_sha256": execution["initial_proposal_sha256"] if execution else None,
                "original_checkpoint_proposal_sha256": prefix.original_proposal_sha256,
                "actor_exit_status": execution["actor_exit_status"] if execution else None,
                "actor_terminal_class": execution["actor_terminal_class"] if execution else None,
                "candidate_workspace_evaluable": (
                    execution["candidate_workspace_evaluable"] if execution else False
                ),
                "seed_schedule_sha256": execution["seed_schedule_sha256"] if execution else seed_schedule_sha,
                "candidate_evaluator_input_sha256": evaluator_input_sha,
                "actual_evaluator_input_sha256": (
                    evaluation["evaluator_input_sha256"] if evaluation else None
                ),
                "protected_evaluation_artifact_sha256": (
                    evaluation["artifact_sha256"] if evaluation else None
                ),
                "model_patch_sha256": _sha256_file(branch_directory / "model.patch"),
                "changes_sha256": _digest(changes),
                "resource_counts": execution["resource_counts"] if execution else None,
                "evaluator_resource_counts": (
                    evaluation["evaluator_resource_counts"] if evaluation else None
                ),
                "outcome": evaluation["scores"] if evaluation else None,
                "executor_result_sha256": _digest(execution) if execution else None,
            }
            branch_payload = _write_sealed(branch_directory / "branch_result.json", branch_body)
            branch_records[branch_name] = branch_body
            branch_artifacts[branch_name] = branch_payload

        source_after = exact_tree_snapshot(source)
        source_unchanged = source_after == exact_prefix
        completed = all(record["status"] == "completed" for record in branch_records.values())
        proposal_hashes = {
            record["initial_proposal_sha256"] for record in branch_records.values()
            if record["initial_proposal_sha256"] is not None
        }
        proposal_equivalent = (
            completed
            and proposal_hashes == {prefix.expected_proposal_sha256}
        )
        branch_prefix_equivalent = all(
            record["clone_exact_workspace_sha256"] == exact_prefix["sha256"]
            and record["seed_schedule_sha256"] == seed_schedule_sha
            for record in branch_records.values()
        )
        status_value = (
            "completed"
            if completed and proposal_equivalent and branch_prefix_equivalent and source_unchanged
            else "invalid_pair"
        )
        pair_body = {
            "schema_version": SCHEMA_VERSION,
            "artifact_type": "counterfactual_pair",
            "pair_id": pair_id,
            "status": status_value,
            "prefix_identity": prefix_identity,
            "freeze_receipt_sha256": freeze_receipt.get("artifact_sha256") if freeze_receipt else None,
            "branch_artifact_sha256": {
                name: artifact["artifact_sha256"] for name, artifact in branch_artifacts.items()
            },
            "branch_status": {name: record["status"] for name, record in branch_records.items()},
            "prefix_checks": {
                "source_workspace_unchanged": source_unchanged,
                "branch_clone_and_seed_equivalent": branch_prefix_equivalent,
                "initial_proposal_equivalent": proposal_equivalent,
            },
            "initial_proposal_sha256": next(iter(proposal_hashes)) if proposal_equivalent else None,
            "expected_checkpoint_proposal_sha256": prefix.expected_proposal_sha256,
            "original_checkpoint_proposal_sha256": prefix.original_proposal_sha256,
            "paired_actor_terminal": {
                name: {
                    "exit_status": record["actor_exit_status"],
                    "terminal_class": record["actor_terminal_class"],
                    "candidate_workspace_evaluable": record[
                        "candidate_workspace_evaluable"
                    ],
                }
                for name, record in branch_records.items()
            },
            "paired_outcomes": {
                name: record["outcome"] for name, record in branch_records.items()
            },
            "paired_resource_counts": {
                name: record["resource_counts"] for name, record in branch_records.items()
            },
            "paired_evaluator_resource_counts": {
                name: record["evaluator_resource_counts"] for name, record in branch_records.items()
            },
            "paired_evaluator_input_sha256": {
                name: record["candidate_evaluator_input_sha256"]
                for name, record in branch_records.items()
            },
            "interpretation": (
                "The pair estimates the effect of the fixed evidence-check intervention at one "
                "pre-action state. It is usable only when status=completed."
            ),
        }
        return _write_sealed(pair_directory / "pair_result.json", pair_body)
