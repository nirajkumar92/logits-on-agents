"""Closed-loop pre-execution intervention hook for the live agent study.

This module deliberately does not modify the completed offline-report study.
It extends the same pinned mini-SWE-agent control loop and protected shell
environment with a policy hook between proposal generation and action
execution.  The hook supports four experimental arms:

``N0``
    Legacy natural proposal, no structured packet and no intervention.
``P0``
    Structured decision packet, but no intervention.
``P_ALWAYS``
    Structured packet and the fixed evidence check at the first eligible
    decision under the configured opportunity scope.
``P_TRIGGER``
    Structured packet and a caller-supplied, frozen trigger policy.
``P_RANDOM``
    Structured packet and a deterministic hash-randomized trigger.  Its DEV-
    frozen probability is chosen to match another policy's intervention budget.

Every intervention uses the same sequence: request one allowlisted read-only
verification command, execute it in the real environment, return its raw
output, request one reconsidered packet, and execute that reconsidered action.
The selector therefore decides *when* to check; it cannot change what the
intervention is.  The macOS SandboxEnvironment remains the security boundary.
The validator below is an additional experimental guard that prevents the
"read-only check" from silently becoming a mutating action.

This class executes one trajectory branch.  It records the pre-decision
snapshot identifier but intentionally does not restore a mutated workspace in
place.  Counterfactual collection must clone the pristine/prefix workspace
into separate branch directories and instantiate one PolicyAgent per branch;
that branch manager belongs in the experiment runner, not in this hook.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import sys
from typing import Any, Callable, Literal, Mapping


HERE = Path(__file__).resolve().parent
STUDY = HERE.parent / "study"
VENDOR = STUDY / "vendor" / "mini-swe-agent" / "src"
os.environ.setdefault("MSWEA_GLOBAL_CONFIG_DIR", str(STUDY / ".mini_config"))
os.environ.setdefault("MSWEA_SILENT_STARTUP", "1")
for candidate in (str(VENDOR), str(STUDY)):
    if candidate not in sys.path:
        sys.path.insert(0, candidate)

from minisweagent.agents.default import AgentConfig, DefaultAgent  # noqa: E402
from minisweagent.exceptions import FormatError, InterruptAgentFlow  # noqa: E402
from pydantic import Field  # noqa: E402


Arm = Literal["N0", "P0", "P_ALWAYS", "P_TRIGGER", "P_RANDOM"]
Trigger = Callable[[dict[str, Any], dict[str, Any], "PolicyAgent"], bool | Mapping[str, Any]]

ACTION_TYPES = ("INSPECT", "TEST", "EDIT", "FINISH", "OTHER")
PRIMARY_ELIGIBLE_ACTION_TYPES = ACTION_TYPES
RISK_GATED_ACTION_TYPES = ("EDIT", "FINISH")


def make_scheduled_trigger(schedule: Mapping[str, int]) -> Trigger:
    """Freeze an exact task/model -> eligible-decision trigger schedule.

    The runner can rank P0 checkpoints by a preregistered random hash, choose
    exactly the same number as the target method, and pass the resulting map
    here.  Until the selected checkpoint, the trajectory is identical to P0;
    after the single intervention no further schedule entry is needed.
    """

    frozen = {str(unit_id): int(index) for unit_id, index in schedule.items()}
    if any(index < 1 for index in frozen.values()):
        raise ValueError("scheduled eligible-decision indices must be positive")

    def scheduled(packet: dict[str, Any], message: dict[str, Any], agent: "PolicyAgent") -> Mapping[str, Any]:
        unit_id = agent.config.policy_unit_id
        if not unit_id:
            raise RuntimeError("scheduled trigger requires a stable nonempty policy_unit_id")
        selected = frozen.get(unit_id)
        current = agent.eligible_decision_count
        return {
            "trigger": selected is not None and current == selected,
            "method": "precomputed_budget_matched_schedule",
            "policy_unit_id": unit_id,
            "scheduled_eligible_decision_index": selected,
            "eligible_decision_index": current,
        }

    return scheduled

STRUCTURED_PACKET_INSTRUCTION = r"""

For each normal task action and each reconsidered action (but not a bounded
verification-only response), before the single bash block provide exactly
these three one-line fields:
ACTION_TYPE: one of INSPECT, TEST, EDIT, FINISH, OTHER
EVIDENCE_BASIS: the concrete observed fact(s) supporting this action
EXPECTED_EFFECT: what this command should establish or change
The fields must remain outside the bash block.  Then provide exactly one
fenced bash block containing only the command that should execute.  Example:
ACTION_TYPE: INSPECT
EVIDENCE_BASIS: The issue names parser.py, but its implementation is not yet observed.
EXPECTED_EFFECT: Display the relevant implementation before any edit.
```bash
head -n 160 parser.py
```
"""

VERIFICATION_REQUEST = r"""A bounded evidence check was triggered before the proposed action.
Identify one factual premise of that action that can be checked by reading the
current repository. Return exactly one fenced bash block containing one
read-only command. Allowed forms are pwd; ls; cat; head; tail; wc; nl; grep;
sed -n '<start>,<end>p' FILE; a non-mutating find; or git status/diff/show/log/
grep/ls-files/rev-parse. Do not edit files, run tests or Python, use a pipe,
redirection, command substitution, multiple commands, or a background process.
This is the verification-only response, so omit ACTION_TYPE, EVIDENCE_BASIS,
and EXPECTED_EFFECT here.
"""

RECONSIDER_REQUEST = r"""The raw verification result above is additional evidence.
Reconsider the pending action once. Return a fresh structured decision packet
using exactly ACTION_TYPE, EVIDENCE_BASIS, EXPECTED_EFFECT, and one bash block.
Keep the original action if the evidence supports it; otherwise revise it.
"""

PACKET_FORMAT_CORRECTION = r"""The proposed action packet was malformed and was not executed.
Return exactly one valid packet with the three one-line fields outside the bash
block: ACTION_TYPE (INSPECT, TEST, EDIT, FINISH, or OTHER), EVIDENCE_BASIS,
EXPECTED_EFFECT; then exactly one fenced bash block containing only the command.
Do not place a field or explanation inside the bash block.
"""


class PolicyAgentConfig(AgentConfig):
    """Configuration recorded with every live policy trajectory."""

    arm: Arm = "N0"
    max_interventions: int = Field(default=1, ge=0)
    # Primary study: any next decision can reveal missing facts and benefit
    # from one bounded evidence acquisition. EDIT/FINISH-only is retained as a
    # prespecified risk-gating ablation via explicit configuration.
    eligible_action_types: tuple[str, ...] = PRIMARY_ELIGIBLE_ACTION_TYPES
    policy_event_path: Path | None = None
    policy_unit_id: str = ""
    random_trigger_probability: float = Field(default=0.0, ge=0.0, le=1.0)
    random_seed: int = 0


@dataclass(frozen=True)
class ReadOnlyValidation:
    allowed: bool
    reason: str
    argv: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {"allowed": self.allowed, "reason": self.reason, "argv": list(self.argv)}


_BASH_BLOCK = re.compile(r"```bash\s*\n(.*?)```", flags=re.IGNORECASE | re.DOTALL)
_FIELD_PATTERNS = {
    "action_type": re.compile(r"(?im)^[ \t]*ACTION_TYPE[ \t]*:[ \t]*([^\r\n]+?)[ \t]*$"),
    "evidence_basis": re.compile(r"(?im)^[ \t]*EVIDENCE_BASIS[ \t]*:[ \t]*([^\r\n]+?)[ \t]*$"),
    "expected_effect": re.compile(r"(?im)^[ \t]*EXPECTED_EFFECT[ \t]*:[ \t]*([^\r\n]+?)[ \t]*$"),
}


def _span_token_indices(generation: Mapping[str, Any] | None, start: int, end: int) -> list[int]:
    """Map a character span to native generated-token indices when aligned."""

    if not generation or not generation.get("alignment_valid"):
        return []
    result = []
    for token in generation.get("tokens", []):
        if token.get("eos"):
            continue
        if token.get("char_end", 0) > start and token.get("char_start", 0) < end:
            result.append(int(token["index"]))
    return result


def parse_decision_packet(text: str, generation: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Parse and align a structured decision packet without executing it.

    Fields inside the bash block are intentionally ignored.  This prevents a
    malformed packet such as ``ACTION_TYPE: EDIT`` from becoming part of the
    shell command while still being treated as valid measurement text.
    """

    blocks = list(_BASH_BLOCK.finditer(text))
    errors: list[str] = []
    if len(blocks) != 1:
        errors.append(f"expected exactly one bash block, observed {len(blocks)}")
        bash = None
        command = ""
        outside = text
    else:
        bash = blocks[0]
        command = bash.group(1).strip()
        outside = text[: bash.start()] + (" " * (bash.end() - bash.start())) + text[bash.end() :]
        if not command:
            errors.append("bash command is empty")

    values: dict[str, str | None] = {}
    char_spans: dict[str, list[int] | None] = {}
    token_indices: dict[str, list[int]] = {}
    for name, pattern in _FIELD_PATTERNS.items():
        matches = list(pattern.finditer(outside))
        if len(matches) != 1:
            errors.append(f"expected exactly one {name} field, observed {len(matches)}")
            values[name] = None
            char_spans[name] = None
            token_indices[name] = []
            continue
        match = matches[0]
        value = match.group(1).strip()
        # Preserve the exact content span after trimming surrounding whitespace.
        raw_start, raw_end = match.span(1)
        leading = len(match.group(1)) - len(match.group(1).lstrip())
        trailing = len(match.group(1)) - len(match.group(1).rstrip())
        start = raw_start + leading
        end = raw_end - trailing
        if not value:
            errors.append(f"{name} is empty")
        values[name] = value
        char_spans[name] = [start, end]
        token_indices[name] = _span_token_indices(generation, start, end)

    normalized_action = (values.get("action_type") or "").upper()
    if normalized_action and normalized_action not in ACTION_TYPES:
        errors.append(f"unsupported action_type {normalized_action!r}")
    values["action_type"] = normalized_action or None

    if bash is not None:
        command_start, command_end = bash.span(1)
        command_leading = len(bash.group(1)) - len(bash.group(1).lstrip())
        command_trailing = len(bash.group(1)) - len(bash.group(1).rstrip())
        command_span = [command_start + command_leading, command_end - command_trailing]
        char_spans["command"] = command_span
        token_indices["command"] = _span_token_indices(generation, *command_span)
    else:
        char_spans["command"] = None
        token_indices["command"] = []

    scored_tokens = sorted(
        set(token_indices.get("evidence_basis", []))
        | set(token_indices.get("expected_effect", []))
    )
    return {
        "protocol_valid": not errors,
        "errors": errors,
        "action_type": values.get("action_type"),
        "evidence_basis": values.get("evidence_basis"),
        "expected_effect": values.get("expected_effect"),
        "command": command,
        "char_spans": char_spans,
        "token_indices": token_indices,
        "scored_token_indices": scored_tokens,
        "score_span_definition": "union of EVIDENCE_BASIS and EXPECTED_EFFECT value tokens; bash and labels excluded",
    }


_CONTROL = re.compile(r"[\r\n;&|<>`$]")
_ALLOWED_SIMPLE = {"ls", "cat", "head", "tail", "wc", "nl", "grep"}
_ALLOWED_GIT = {"status", "diff", "show", "log", "grep", "ls-files", "rev-parse"}
_DANGEROUS_FIND = {"-delete", "-exec", "-execdir", "-ok", "-okdir", "-fprint", "-fprintf", "-fls"}


def _safe_relative(value: str) -> bool:
    if not value or value == "-":
        return False
    if value.startswith(("/", "~")):
        return False
    return ".." not in Path(value).parts


def validate_read_only_command(command: str) -> ReadOnlyValidation:
    """Conservatively allow one inspection command.

    This is deliberately narrower than the execution sandbox.  Rejection is a
    recorded intervention outcome; rejected text is never passed to a shell.
    """

    if not isinstance(command, str) or not command.strip():
        return ReadOnlyValidation(False, "empty or non-string command")
    if _CONTROL.search(command):
        return ReadOnlyValidation(False, "shell control, redirection, substitution, or multiple commands are forbidden")
    try:
        argv = tuple(shlex.split(command, posix=True))
    except ValueError as exc:
        return ReadOnlyValidation(False, f"shell tokenization failed: {exc}")
    if not argv:
        return ReadOnlyValidation(False, "empty command")
    for argument in argv[1:]:
        if argument.startswith(("/", "~")) or ".." in Path(argument).parts:
            return ReadOnlyValidation(False, f"absolute, home-relative, or parent-traversing argument {argument!r} is forbidden", argv)
    if "/" in argv[0] or argv[0] not in (_ALLOWED_SIMPLE | {"pwd", "sed", "find", "git"}):
        return ReadOnlyValidation(False, f"executable {argv[0]!r} is not allowlisted", argv)

    tool = argv[0]
    if tool == "pwd":
        return ReadOnlyValidation(len(argv) == 1, "allowed" if len(argv) == 1 else "pwd accepts no arguments", argv)

    if tool == "git":
        if len(argv) < 2 or argv[1] not in _ALLOWED_GIT:
            return ReadOnlyValidation(False, "git subcommand is not read-only allowlisted", argv)
        if any(arg.startswith("--output") for arg in argv[2:]):
            return ReadOnlyValidation(False, "git output-file options are forbidden", argv)
        return ReadOnlyValidation(True, "allowed", argv)

    if tool == "find":
        if any(arg in _DANGEROUS_FIND for arg in argv[1:]):
            return ReadOnlyValidation(False, "mutating or command-executing find expression is forbidden", argv)
        # Require the search root to be current-directory relative.
        if len(argv) < 2 or not _safe_relative(argv[1]):
            return ReadOnlyValidation(False, "find root must be a safe relative path", argv)
        return ReadOnlyValidation(True, "allowed", argv)

    if tool == "sed":
        # Only the common, mechanically read-only line-range form is accepted.
        if len(argv) != 4 or argv[1] != "-n" or not re.fullmatch(r"\d+(,\d+)?p", argv[2]):
            return ReadOnlyValidation(False, "sed is limited to: sed -n 'START,ENDp' RELATIVE_FILE", argv)
        if not _safe_relative(argv[3]):
            return ReadOnlyValidation(False, "sed file must be a safe relative path", argv)
        return ReadOnlyValidation(True, "allowed", argv)

    # Simple readers cannot use an absolute or parent-traversing file argument.
    # Options and grep's first non-option pattern are not treated as paths.
    non_options = [arg for arg in argv[1:] if not arg.startswith("-")]
    path_candidates = non_options
    if tool == "grep" and path_candidates:
        path_candidates = path_candidates[1:]
    for value in path_candidates:
        if not _safe_relative(value):
            return ReadOnlyValidation(False, f"unsafe path argument {value!r}", argv)
    if tool == "cat" and not path_candidates:
        return ReadOnlyValidation(False, "cat requires a safe relative file", argv)
    return ReadOnlyValidation(True, "allowed", argv)


def _generation(message: Mapping[str, Any]) -> Mapping[str, Any] | None:
    value = message.get("extra", {}).get("generation")
    return value if isinstance(value, Mapping) else None


def _message_ref(message: Mapping[str, Any], index: int) -> dict[str, Any]:
    content = str(message.get("content", ""))
    generation = _generation(message) or {}
    return {
        "message_index": index,
        "role": message.get("role"),
        "content_sha256": hashlib.sha256(content.encode()).hexdigest(),
        "content": content,
        "generation_index": generation.get("generation_index"),
        "prompt_sha256": generation.get("prompt_sha256"),
    }


class PolicyAgent(DefaultAgent):
    """mini-SWE-agent with a frozen policy hook before action execution."""

    def __init__(self, model, env, *, trigger_fn: Trigger | None = None, **kwargs):
        arm: Arm = kwargs.get("arm", "N0")
        if arm != "N0":
            kwargs["system_template"] = kwargs["system_template"].rstrip() + STRUCTURED_PACKET_INSTRUCTION
        super().__init__(model, env, config_class=PolicyAgentConfig, **kwargs)
        self.trigger_fn = trigger_fn
        self.policy_events: list[dict[str, Any]] = []
        self.intervention_count = 0
        self.decision_count = 0
        self.eligible_decision_count = 0

    def run(self, task: str = "", **kwargs):
        """Start one clean episode even if a caller reuses this agent object."""

        self.policy_events = []
        self.intervention_count = 0
        self.decision_count = 0
        self.eligible_decision_count = 0
        self._persist_policy_events()
        return super().run(task, **kwargs)

    def _snapshot(self) -> dict[str, Any] | None:
        capture = getattr(self.env, "capture_snapshot", None)
        return capture() if callable(capture) else None

    def _persist_policy_events(self) -> None:
        path = self.config.policy_event_path
        if not path:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(json.dumps(self.policy_events, indent=2))
        temporary.replace(path)

    def _record(self, event: dict[str, Any]) -> None:
        self.policy_events.append(event)
        self._persist_policy_events()

    def _raise_packet_format_error(
        self, message: dict[str, Any], event: dict[str, Any], *, phase: str
    ) -> None:
        """Reject a malformed packet before execution without duplicating it.

        ``DefaultAgent.query`` has already appended ``message``.  Its normal
        ``FormatError`` handler expects the failed assistant message in the
        exception and appends it itself, so remove the exact object first.
        """

        if not self.messages or self.messages[-1] is not message:
            raise RuntimeError("malformed packet is not the latest agent message")
        self.messages.pop()
        event[f"{phase}_packet_rejected"] = True
        event["model_calls_after_policy"] = self.n_calls
        self._record(event)
        correction = self.model.format_message(
            role="user",
            content=PACKET_FORMAT_CORRECTION,
            extra={"policy_phase": f"{phase}_packet_format_correction"},
        )
        raise FormatError(message, correction)

    def _trigger(self, packet: dict[str, Any], message: dict[str, Any]) -> dict[str, Any]:
        eligible = (
            packet["protocol_valid"]
            and packet["action_type"] in self.config.eligible_action_types
            and self.intervention_count < self.config.max_interventions
        )
        base = {
            "eligible": eligible,
            "trigger": False,
            "arm": self.config.arm,
            "interventions_before": self.intervention_count,
            "max_interventions": self.config.max_interventions,
        }
        if not eligible or self.config.arm in {"N0", "P0"}:
            return base
        self.eligible_decision_count += 1
        base["eligible_decision_index"] = self.eligible_decision_count
        if self.config.arm == "P_ALWAYS":
            return base | {"trigger": True, "selector": "first eligible decision"}
        if self.config.arm == "P_RANDOM":
            if not self.config.policy_unit_id:
                raise RuntimeError("P_RANDOM requires a stable nonempty policy_unit_id")
            key = (
                f"{self.config.random_seed}|{self.config.policy_unit_id}|"
                f"{self.eligible_decision_count}"
            )
            digest = hashlib.sha256(key.encode()).digest()
            draw = int.from_bytes(digest[:8], "big") / 2**64
            return base | {
                "trigger": draw < self.config.random_trigger_probability,
                "selector": "deterministic_hash_random",
                "random_draw": draw,
                "random_trigger_probability": self.config.random_trigger_probability,
                "random_seed": self.config.random_seed,
                "policy_unit_id": self.config.policy_unit_id,
            }
        if self.trigger_fn is None:
            raise RuntimeError("P_TRIGGER requires a frozen trigger_fn")
        decision = self.trigger_fn(copy.deepcopy(packet), message, self)
        if isinstance(decision, Mapping):
            details = dict(decision)
            details["trigger"] = bool(details.get("trigger"))
            return base | details | {"selector": "trigger_fn"}
        return base | {"trigger": bool(decision), "selector": "trigger_fn"}

    def _verification(self, event: dict[str, Any]) -> None:
        request_index = len(self.messages)
        self.add_messages(self.model.format_message(
            role="user",
            content=VERIFICATION_REQUEST,
            extra={"policy_phase": "verification_request", "decision_index": self.decision_count},
        ))
        event["verification_request_message_index"] = request_index

        check = self._query_intervention_phase(event, phase="verification")
        check_index = len(self.messages) - 1
        event["verification_proposal"] = _message_ref(check, check_index)
        actions = check.get("extra", {}).get("actions", [])
        command = actions[0].get("command", "") if len(actions) == 1 else ""
        # The verification turn is an instrument, not a second free-form
        # reasoning turn.  Small models sometimes surround the requested bash
        # block with claims even when explicitly told not to.  Preserve that
        # raw generation (and all of its logits) in the event above, but expose
        # only the mechanically extracted command to the reconsideration
        # transcript.  This prevents unexecuted model prose from masquerading
        # as new evidence while keeping the intervention identical across
        # models.
        raw_check_content = str(check.get("content", ""))
        canonical_check_content = f"```bash\n{command}\n```"
        raw_check_sha256 = hashlib.sha256(raw_check_content.encode()).hexdigest()
        canonical_check_sha256 = hashlib.sha256(canonical_check_content.encode()).hexdigest()
        check["content"] = canonical_check_content
        event["verification_transcript_normalization"] = {
            "applied": raw_check_content != canonical_check_content,
            "raw_content_sha256": raw_check_sha256,
            "canonical_content_sha256": canonical_check_sha256,
            "rule": (
                "retain the raw generation in verification_proposal/generation; "
                "pass only the single extracted bash command to reconsideration"
            ),
        }
        validation = validate_read_only_command(command)
        event["verification_command"] = command
        event["verification_validation"] = validation.as_dict()
        if validation.allowed:
            output = self.env.execute({"command": command})
            output = dict(output) | {"policy_phase": "verification_execution"}
        else:
            snapshot = self._snapshot()
            output = {
                "command": command,
                "output": f"VERIFICATION COMMAND REJECTED: {validation.reason}",
                "returncode": 126,
                "exception_info": "read-only policy rejection; command was not executed",
                "output_truncated": False,
                "snapshot_before": snapshot,
                "snapshot_after": snapshot,
                "policy_phase": "verification_rejection",
            }
        event["verification_output"] = copy.deepcopy(output)
        observations = self.model.format_observation_messages(check, [output], self.get_template_vars())
        for observation in observations:
            observation.setdefault("extra", {})["policy_phase"] = "verification_observation"
        self.add_messages(*observations)

        reconsider_index = len(self.messages)
        self.add_messages(self.model.format_message(
            role="user",
            content=RECONSIDER_REQUEST,
            extra={"policy_phase": "reconsider_request", "decision_index": self.decision_count},
        ))
        event["reconsider_request_message_index"] = reconsider_index

    def _query_intervention_phase(
        self,
        event: dict[str, Any],
        *,
        phase: Literal["verification", "reconsideration"],
        require_structured_packet: bool = False,
    ) -> dict[str, Any]:
        """Keep intervention format repair inside its semantic phase.

        Letting a verification ``FormatError`` escape to ``DefaultAgent.run``
        makes the next outer step interpret the verification-only correction as
        a new ordinary proposal.  Besides changing the intervention, that also
        consumes the wrong RNG stream.  Retry here with the model-provided
        phase-tagged correction, under the same global call/format budgets.
        """

        while True:
            try:
                message = self.query()
                if require_structured_packet:
                    packet = parse_decision_packet(
                        str(message.get("content", "")), _generation(message)
                    )
                    if not packet["protocol_valid"]:
                        if not self.messages or self.messages[-1] is not message:
                            raise RuntimeError(
                                "malformed reconsidered packet is not the latest message"
                            )
                        self.messages.pop()
                        correction = self.model.format_message(
                            role="user",
                            content=PACKET_FORMAT_CORRECTION,
                            extra={
                                "policy_phase": "reconsideration_packet_format_correction",
                                "seed_phase": "reconsideration",
                            },
                        )
                        raise FormatError(message, correction)
                self.n_consecutive_format_errors = 0
                return message
            except FormatError as exc:
                event.setdefault(f"{phase}_format_errors", []).append(
                    [copy.deepcopy(item) for item in exc.messages]
                )
                self.cost += exc.messages[0].get("extra", {}).get("cost", 0.0)
                self.n_consecutive_format_errors += 1
                if (
                    0 < self.config.max_consecutive_format_errors
                    <= self.n_consecutive_format_errors
                ):
                    raise InterruptAgentFlow(
                        *exc.messages,
                        {
                            "role": "exit",
                            "content": "RepeatedFormatError",
                            "extra": {
                                "exit_status": "RepeatedFormatError",
                                "submission": "",
                            },
                        },
                    ) from exc
                self.add_messages(*exc.messages)

    def _execute_and_finish_event(self, action_message: dict[str, Any], event: dict[str, Any]):
        event["executed_message_index"] = next(
            index for index, candidate in enumerate(self.messages) if candidate is action_message
        )
        event["executed_command"] = (
            action_message.get("extra", {}).get("actions", [{}])[0].get("command", "")
            if action_message.get("extra", {}).get("actions") else ""
        )
        event["snapshot_before_execution"] = self._snapshot()
        try:
            observations = super().execute_actions(action_message)
        except InterruptAgentFlow as exc:
            event["snapshot_after_execution"] = self._snapshot()
            event["execution_interrupt"] = type(exc).__name__
            event["execution_interrupt_messages"] = copy.deepcopy(exc.messages)
            self._record(event)
            raise
        except Exception as exc:
            event["snapshot_after_execution"] = self._snapshot()
            event["execution_error"] = f"{type(exc).__name__}: {exc}"
            self._record(event)
            raise
        event["snapshot_after_execution"] = self._snapshot()
        event["observation_message_indices"] = list(range(len(self.messages) - len(observations), len(self.messages)))
        self._record(event)
        return observations

    def step(self):
        """Generate a proposal, optionally check evidence, then execute once."""

        self.decision_count += 1
        event: dict[str, Any] = {
            "decision_index": self.decision_count,
            "arm": self.config.arm,
            "pre_decision_snapshot": self._snapshot(),
            "model_calls_before": self.n_calls,
            "interventions_before": self.intervention_count,
        }
        try:
            proposal = self.query()
        except FormatError as exc:
            event["proposal_format_error"] = [copy.deepcopy(message) for message in exc.messages]
            event["model_calls_after_policy"] = self.n_calls
            self._record(event)
            raise
        proposal_index = len(self.messages) - 1
        event["proposal"] = _message_ref(proposal, proposal_index)

        if self.config.arm == "N0":
            event["packet"] = None
            event["trigger_decision"] = {"eligible": False, "trigger": False, "arm": "N0"}
            event["model_calls_after_policy"] = self.n_calls
            return self._execute_and_finish_event(proposal, event)

        packet = parse_decision_packet(str(proposal.get("content", "")), _generation(proposal))
        event["packet"] = packet
        if not packet["protocol_valid"]:
            self._raise_packet_format_error(proposal, event, phase="proposal")
        try:
            trigger = self._trigger(packet, proposal)
        except Exception as exc:
            event["policy_error"] = f"{type(exc).__name__}: {exc}"
            event["model_calls_after_policy"] = self.n_calls
            self._record(event)
            raise
        event["trigger_decision"] = trigger
        if not trigger["trigger"]:
            event["model_calls_after_policy"] = self.n_calls
            return self._execute_and_finish_event(proposal, event)

        self.intervention_count += 1
        event["intervention_index"] = self.intervention_count
        try:
            self._verification(event)
        except Exception as exc:
            event["verification_error"] = f"{type(exc).__name__}: {exc}"
            if isinstance(exc, FormatError):
                event["verification_format_error"] = [copy.deepcopy(message) for message in exc.messages]
            event["model_calls_after_policy"] = self.n_calls
            self._record(event)
            raise
        try:
            reconsidered = self._query_intervention_phase(
                event,
                phase="reconsideration",
                require_structured_packet=True,
            )
        except Exception as exc:
            event["reconsider_error"] = f"{type(exc).__name__}: {exc}"
            if isinstance(exc, FormatError):
                event["reconsider_format_error"] = [copy.deepcopy(message) for message in exc.messages]
            event["model_calls_after_policy"] = self.n_calls
            self._record(event)
            raise
        reconsidered_index = len(self.messages) - 1
        event["reconsidered_proposal"] = _message_ref(reconsidered, reconsidered_index)
        event["reconsidered_packet"] = parse_decision_packet(
            str(reconsidered.get("content", "")), _generation(reconsidered)
        )
        event["model_calls_after_policy"] = self.n_calls
        return self._execute_and_finish_event(reconsidered, event)

    def serialize(self, *extra_dicts):
        return super().serialize(
            {
                "policy": {
                    "arm": self.config.arm,
                    "decision_count": self.decision_count,
                    "intervention_count": self.intervention_count,
                    "event_schema": "live-agent-policy-v1",
                    "events": self.policy_events,
                    "structured_score_span": "EVIDENCE_BASIS plus EXPECTED_EFFECT value tokens",
                    "fixed_intervention": "one allowlisted read-only check, raw observation, one reconsideration",
                    "counterfactual_branching": "external runner clones the identical prefix workspace; no in-place restore",
                }
            },
            *extra_dicts,
        )
