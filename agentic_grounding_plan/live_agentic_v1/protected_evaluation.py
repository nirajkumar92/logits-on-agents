"""Protected qualification and repair evaluation for live-agent experiments.

This module is the evaluator-side boundary.  It deliberately has no model or
prompt API.  Private test selectors, official test/gold patches, and expected
case labels live only in a sealed evaluator receipt.  The actor-facing side is
limited to :func:`actor_safe_handle`, which contains an opaque evaluator ID and
the receipt hash.

Qualification and repair outcome are different artifacts:

* qualification proves that the public runtime works, the protected failure is
  reproducible on the base revision, and the official repair resolves it;
* evaluation scores a completed candidate without returning protected material
  to the actor loop.

The production command adapter reuses ``study.sandbox_environment``.  Tests
use the same strict command-runner contract with an in-memory fake, so this
module can be validated without running a repository-specific SWE image.
"""
from __future__ import annotations

from dataclasses import dataclass
import copy
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
import shutil
import string
import subprocess
import time
from typing import Any, Callable, Literal, Mapping, Sequence
import xml.etree.ElementTree as ET

from .branch_runner import create_prefix_patch, scientific_tree_snapshot


EVALUATOR_RECEIPT_SCHEMA = "protected-evaluator-freeze-v1"
ACTOR_HANDLE_SCHEMA = "protected-evaluator-handle-v1"
QUALIFICATION_SCHEMA = "protected-repair-qualification-v1"
EVALUATION_SCHEMA = "protected-repair-evaluation-v1"

Split = Literal["fit", "dev", "test", "engineering_smoke"]
ReportFormat = Literal["json", "junit"]
CaseStatus = Literal["passed", "failed", "error", "skipped"]


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def object_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _sha(value: Any, name: str) -> str:
    text = str(value).lower()
    if len(text) != 64 or any(character not in "0123456789abcdef" for character in text):
        raise ValueError(f"{name} must be a SHA256 hex digest")
    return text


def seal_artifact(body: Mapping[str, Any]) -> dict[str, Any]:
    plain = copy.deepcopy(dict(body))
    return plain | {"artifact_sha256": object_sha256(plain)}


def verify_artifact(payload: Mapping[str, Any], schema: str) -> dict[str, Any]:
    body = copy.deepcopy(dict(payload))
    seal = body.pop("artifact_sha256", None)
    if seal != object_sha256(body):
        raise ValueError("artifact seal mismatch")
    if body.get("schema_version") != schema:
        raise ValueError("artifact schema mismatch")
    return copy.deepcopy(dict(payload))


def _write_json(path: Path, value: Mapping[str, Any] | Sequence[Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def _write_sealed(path: Path, body: Mapping[str, Any], schema: str) -> dict[str, Any]:
    payload = seal_artifact(body)
    _write_json(path, payload)
    verify_artifact(json.loads(path.read_text()), schema)
    return payload


def _safe_relative(value: str, name: str) -> str:
    pure = PurePosixPath(value)
    if not value or pure.is_absolute() or ".." in pure.parts or any(
        character in value for character in "\x00\r\n"
    ):
        raise ValueError(f"{name} must be a safe relative path")
    return pure.as_posix()


@dataclass(frozen=True)
class FrozenCommand:
    """One immutable, machine-readable test invocation template.

    ``argv_template`` is rendered without a shell.  Only ``{workspace}``,
    ``{report}``, and ``{stage}`` placeholders are supported.  A report path is
    mandatory so an exit code cannot be mistaken for test semantics.
    """

    argv_template: tuple[str, ...]
    report_relative_path: str
    report_format: ReportFormat
    timeout_seconds: int = 180
    minimum_collected: int = 1

    def validate(self) -> None:
        if not self.argv_template or any(not isinstance(item, str) or not item for item in self.argv_template):
            raise ValueError("argv_template must contain nonempty strings")
        fields: set[str] = set()
        formatter = string.Formatter()
        for item in self.argv_template:
            for _, field, _, _ in formatter.parse(item):
                if field:
                    fields.add(field)
        if fields - {"workspace", "report", "stage"}:
            raise ValueError(f"unsupported command placeholders: {sorted(fields)}")
        if "report" not in fields:
            raise ValueError("frozen commands must write a machine-readable {report}")
        _safe_relative(self.report_relative_path, "report_relative_path")
        if self.report_format not in {"json", "junit"}:
            raise ValueError("report_format must be json or junit")
        for value, name in (
            (self.timeout_seconds, "timeout_seconds"),
            (self.minimum_collected, "minimum_collected"),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "argv_template": list(self.argv_template),
            "report_relative_path": self.report_relative_path,
            "report_format": self.report_format,
            "timeout_seconds": self.timeout_seconds,
            "minimum_collected": self.minimum_collected,
        }

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "FrozenCommand":
        command = cls(
            argv_template=tuple(value["argv_template"]),
            report_relative_path=str(value["report_relative_path"]),
            report_format=str(value["report_format"]),  # type: ignore[arg-type]
            timeout_seconds=int(value["timeout_seconds"]),
            minimum_collected=int(value["minimum_collected"]),
        )
        command.validate()
        return command


@dataclass(frozen=True)
class ProtectedTaskDefinition:
    """Evaluator-private task material.  Issue text is intentionally absent."""

    task_id: str
    split: Split
    base_commit: str
    source_archive_sha256: str
    environment_receipt_sha256: str
    public_preflight_command: FrozenCommand
    protected_command: FrozenCommand
    test_patch: str
    gold_patch: str
    fail_to_pass: tuple[str, ...]
    pass_to_pass: tuple[str, ...] = ()

    def validate(self) -> None:
        for value, name in (
            (self.task_id, "task_id"),
            (self.base_commit, "base_commit"),
        ):
            if not str(value).strip():
                raise ValueError(f"{name} must be nonempty")
        if self.split not in {"fit", "dev", "test", "engineering_smoke"}:
            raise ValueError("invalid split")
        _sha(self.source_archive_sha256, "source_archive_sha256")
        _sha(self.environment_receipt_sha256, "environment_receipt_sha256")
        self.public_preflight_command.validate()
        self.protected_command.validate()
        if not self.test_patch.strip() or not self.gold_patch.strip():
            raise ValueError("official test and gold patches must be nonempty")
        if not self.fail_to_pass:
            raise ValueError("at least one FAIL_TO_PASS label is required")
        all_labels = [*self.fail_to_pass, *self.pass_to_pass]
        if any(not isinstance(label, str) or not label.strip() for label in all_labels):
            raise ValueError("protected case labels must be nonempty strings")
        if len(set(all_labels)) != len(all_labels):
            raise ValueError("protected case labels must be unique")


def _module_sha256() -> str:
    return file_sha256(Path(__file__).resolve())


def make_evaluator_receipt(
    definition: ProtectedTaskDefinition,
    base_workspace: Path,
    *,
    protocol_sha256: str,
    task_manifest_sha256: str,
) -> dict[str, Any]:
    """Freeze private evaluator material and the exact trusted base tree."""

    definition.validate()
    base = Path(base_workspace).resolve()
    snapshot = scientific_tree_snapshot(base)
    public_command = definition.public_preflight_command.to_dict()
    protected_command = definition.protected_command.to_dict()
    material = {
        "test_patch": definition.test_patch,
        "gold_patch": definition.gold_patch,
        "fail_to_pass": list(definition.fail_to_pass),
        "pass_to_pass": list(definition.pass_to_pass),
    }
    evaluator_id = "peval-" + object_sha256(
        {
            "task_id": definition.task_id,
            "base_commit": definition.base_commit,
            "public_preflight_command_sha256": object_sha256(public_command),
            "protected_command_sha256": object_sha256(protected_command),
            "protected_material_sha256": object_sha256(material),
        }
    )[:24]
    body = {
        "schema_version": EVALUATOR_RECEIPT_SCHEMA,
        "artifact_type": "protected_evaluator_receipt",
        "status": "evaluator_frozen",
        "actor_exposure_permitted": False,
        "evaluator_id": evaluator_id,
        "task_id": definition.task_id,
        "split": definition.split,
        "base_commit": definition.base_commit,
        "source_archive_sha256": _sha(definition.source_archive_sha256, "source_archive_sha256"),
        "environment_receipt_sha256": _sha(
            definition.environment_receipt_sha256, "environment_receipt_sha256"
        ),
        "protocol_sha256": _sha(protocol_sha256, "protocol_sha256"),
        "task_manifest_sha256": _sha(task_manifest_sha256, "task_manifest_sha256"),
        "base_workspace_sha256": snapshot["sha256"],
        "public_preflight_command": public_command,
        "public_preflight_command_sha256": object_sha256(public_command),
        "protected_command": protected_command,
        "protected_command_sha256": object_sha256(protected_command),
        "protected_material": material,
        "protected_material_sha256": object_sha256(material),
        "evaluator_module_sha256": _module_sha256(),
        "privacy_boundary": (
            "This receipt is evaluator-private. The actor may receive only the opaque handle."
        ),
    }
    return seal_artifact(body)


def validate_evaluator_receipt(receipt: Mapping[str, Any]) -> dict[str, Any]:
    value = verify_artifact(receipt, EVALUATOR_RECEIPT_SCHEMA)
    if value.get("status") != "evaluator_frozen" or value.get("actor_exposure_permitted") is not False:
        raise ValueError("evaluator receipt is not a frozen private receipt")
    for field in ("evaluator_id", "task_id", "base_commit"):
        if not str(value.get(field, "")).strip():
            raise ValueError(f"evaluator receipt {field} is empty")
    if value.get("split") not in {"fit", "dev", "test", "engineering_smoke"}:
        raise ValueError("evaluator receipt split is invalid")
    for field in (
        "source_archive_sha256",
        "environment_receipt_sha256",
        "protocol_sha256",
        "task_manifest_sha256",
        "base_workspace_sha256",
        "evaluator_module_sha256",
    ):
        _sha(value.get(field), field)
    if value["evaluator_module_sha256"] != _module_sha256():
        raise ValueError("evaluator module differs from the frozen receipt")
    public = FrozenCommand.from_mapping(value["public_preflight_command"])
    protected = FrozenCommand.from_mapping(value["protected_command"])
    if object_sha256(public.to_dict()) != value.get("public_preflight_command_sha256"):
        raise ValueError("public preflight command hash mismatch")
    if object_sha256(protected.to_dict()) != value.get("protected_command_sha256"):
        raise ValueError("protected evaluator command hash mismatch")
    if object_sha256(value.get("protected_material")) != value.get("protected_material_sha256"):
        raise ValueError("protected evaluator material hash mismatch")
    material = value["protected_material"]
    if not material.get("test_patch") or not material.get("gold_patch") or not material.get("fail_to_pass"):
        raise ValueError("protected evaluator material is incomplete")
    labels = [*material["fail_to_pass"], *material.get("pass_to_pass", [])]
    if any(not isinstance(label, str) or not label.strip() for label in labels):
        raise ValueError("protected evaluator labels are invalid")
    if len(labels) != len(set(labels)):
        raise ValueError("protected evaluator labels are not unique")
    return value


def write_evaluator_receipt(path: Path, receipt: Mapping[str, Any]) -> Path:
    """Persist a private receipt once; existing evidence is never overwritten."""

    destination = Path(path).resolve()
    if destination.exists():
        raise FileExistsError(f"evaluator receipt already exists: {destination}")
    validated = validate_evaluator_receipt(receipt)
    _write_json(destination, validated)
    validate_evaluator_receipt(json.loads(destination.read_text()))
    return destination


def load_evaluator_receipt(path: Path) -> dict[str, Any]:
    return validate_evaluator_receipt(json.loads(Path(path).read_text()))


def actor_safe_handle(receipt: Mapping[str, Any]) -> dict[str, str]:
    """Return the only evaluator metadata allowed across the actor boundary."""

    private = validate_evaluator_receipt(receipt)
    return {
        "schema_version": ACTOR_HANDLE_SCHEMA,
        "evaluator_id": str(private["evaluator_id"]),
        "evaluator_receipt_sha256": str(private["artifact_sha256"]),
    }


@dataclass(frozen=True)
class CommandInvocation:
    stage: str
    argv: tuple[str, ...]
    report_path: Path
    report_format: ReportFormat
    timeout_seconds: int
    minimum_collected: int
    frozen_command_sha256: str


CommandRunner = Callable[[Path, CommandInvocation], Mapping[str, Any]]


def _parse_json_report(path: Path) -> dict[str, str]:
    payload = json.loads(path.read_text())
    rows = payload.get("tests") if isinstance(payload, Mapping) else None
    if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)):
        raise ValueError("JSON report must contain a tests sequence")
    cases: dict[str, str] = {}
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError("JSON report test entries must be mappings")
        identifier = str(row.get("id") or row.get("name") or "")
        status = str(row.get("status") or "")
        if not identifier or identifier in cases or status not in {"passed", "failed", "error", "skipped"}:
            raise ValueError("JSON report contains an invalid or duplicate test entry")
        cases[identifier] = status
    return cases


def _parse_junit_report(path: Path) -> dict[str, str]:
    root = ET.parse(path).getroot()
    cases: dict[str, str] = {}
    for element in root.iter("testcase"):
        identifier = ".".join(
            part for part in (element.attrib.get("classname", ""), element.attrib.get("name", "")) if part
        )
        status = "passed"
        for tag, candidate in (("failure", "failed"), ("error", "error"), ("skipped", "skipped")):
            if element.find(tag) is not None:
                status = candidate
                break
        if not identifier or identifier in cases:
            raise ValueError("JUnit report contains an invalid or duplicate test entry")
        cases[identifier] = status
    return cases


class SandboxCommandRunner:
    """Production adapter to the existing deny-default macOS actor sandbox."""

    def __init__(self, *, read_only_paths: Sequence[Path] = (), pytest_plugins: Sequence[str] = ()):
        self.read_only_paths = tuple(Path(path).resolve() for path in read_only_paths)
        self.pytest_plugins = tuple(pytest_plugins)

    def __call__(self, workspace: Path, invocation: CommandInvocation) -> Mapping[str, Any]:
        # Lazy import keeps fake-runner unit tests independent of macOS sandbox-exec.
        from agentic_grounding_plan.study.sandbox_environment import SandboxEnvironment

        executable = Path(invocation.argv[0])
        runtime_paths = [*self.read_only_paths]
        if executable.is_absolute():
            runtime_paths.append(executable.resolve().parent.parent)
        environment = SandboxEnvironment(
            workspace,
            python_executable=executable,
            read_only_paths=runtime_paths,
            timeout=invocation.timeout_seconds,
            max_output_chars=400_000,
            allow_submit=False,
            pytest_plugins=list(self.pytest_plugins),
        )
        import shlex

        event = environment.execute(
            {"command": shlex.join(invocation.argv)}, timeout=invocation.timeout_seconds
        )
        try:
            cases = (
                _parse_json_report(invocation.report_path)
                if invocation.report_format == "json"
                else _parse_junit_report(invocation.report_path)
            )
            report_error = None
        except Exception as exc:
            cases = {}
            report_error = f"{type(exc).__name__}: {exc}"
        return {
            "returncode": event["returncode"],
            "timed_out": bool(event.get("exception_info")),
            "duration_seconds": event["seconds"],
            "stdout": event["output"],
            "stderr": "",
            "cases": cases,
            "infrastructure_error": report_error or event.get("exception_info") or None,
            "runtime_metadata": {
                "sandbox_profile_sha256": event["profile_sha256"],
                "process_group_cleanup_confirmed": event["process_group_cleanup_confirmed"],
                "output_truncated": event["output_truncated"],
            },
        }


def _normalize_execution(value: Mapping[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(dict(value))
    required = {"returncode", "timed_out", "duration_seconds", "stdout", "stderr", "cases"}
    missing = sorted(required - set(result))
    if missing:
        raise ValueError(f"command runner result lacks required fields: {missing}")
    if result["returncode"] is not None and (
        isinstance(result["returncode"], bool) or not isinstance(result["returncode"], int)
    ):
        raise ValueError("returncode must be an integer or null")
    if not isinstance(result["timed_out"], bool):
        raise ValueError("timed_out must be boolean")
    duration = float(result["duration_seconds"])
    if not math.isfinite(duration) or duration < 0:
        raise ValueError("duration_seconds must be finite and nonnegative")
    if not isinstance(result["stdout"], str) or not isinstance(result["stderr"], str):
        raise ValueError("stdout and stderr must be strings")
    if not isinstance(result["cases"], Mapping):
        raise ValueError("cases must be a mapping")
    cases: dict[str, str] = {}
    for identifier, status in result["cases"].items():
        if not str(identifier) or str(status) not in {"passed", "failed", "error", "skipped"}:
            raise ValueError("invalid protected test case status")
        cases[str(identifier)] = str(status)
    result["cases"] = cases
    result["duration_seconds"] = duration
    error = result.get("infrastructure_error")
    if error is not None and not isinstance(error, str):
        raise ValueError("infrastructure_error must be a string or null")
    result.setdefault("infrastructure_error", None)
    result.setdefault("runtime_metadata", {})
    canonical_bytes(result["runtime_metadata"])
    return result


def _protected_path(path: str) -> bool:
    pure = PurePosixPath(path)
    parts = pure.parts
    return (
        any(part in {"tests", "testing", "test", ".git", ".evaluator", ".home", ".tmp"} for part in parts)
        or any(part.startswith("test_") or part == "conftest.py" for part in parts)
        or pure.name
        in {
            "pytest.ini",
            "tox.ini",
            "setup.cfg",
            "pyproject.toml",
            "setup.py",
            "sitecustomize.py",
            "usercustomize.py",
            ".coveragerc",
        }
        or path == "src/_pytest/_version.py"
    )


def _patch_sections(patch: str) -> list[tuple[str, str]]:
    """Parse the text diffs emitted by ``create_prefix_patch``."""

    lines = patch.splitlines(keepends=True)
    position = 0
    result: list[tuple[str, str]] = []
    header = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(?:[^\r\n]*)\n?$")
    while position < len(lines):
        start = position
        if not lines[position].startswith("--- ") or position + 1 >= len(lines) or not lines[position + 1].startswith("+++ "):
            raise ValueError("candidate patch is not a supported unified text diff")
        paths: list[str] = []
        for line, prefix in ((lines[position][4:].rstrip("\n"), "a/"), (lines[position + 1][4:].rstrip("\n"), "b/")):
            if line == "/dev/null":
                continue
            if not line.startswith(prefix):
                raise ValueError("candidate patch contains a nonstandard path")
            paths.append(_safe_relative(line[len(prefix):], "candidate patch path"))
        if not paths or len(set(paths)) != 1:
            raise ValueError("candidate patch renames are unsupported")
        position += 2
        hunks = 0
        while position < len(lines) and lines[position].startswith("@@ "):
            match = header.fullmatch(lines[position])
            if match is None:
                raise ValueError("malformed candidate patch hunk")
            old_left = int(match.group(2)) if match.group(2) is not None else 1
            new_left = int(match.group(4)) if match.group(4) is not None else 1
            position += 1
            hunks += 1
            while old_left or new_left:
                if position >= len(lines):
                    raise ValueError("truncated candidate patch hunk")
                line = lines[position]
                if line.startswith(" "):
                    old_left -= 1
                    new_left -= 1
                elif line.startswith("-"):
                    old_left -= 1
                elif line.startswith("+"):
                    new_left -= 1
                else:
                    raise ValueError("invalid candidate patch hunk body")
                if old_left < 0 or new_left < 0:
                    raise ValueError("candidate patch hunk count mismatch")
                position += 1
                if position < len(lines) and lines[position].rstrip("\n") == "\\ No newline at end of file":
                    position += 1
        if not hunks:
            raise ValueError("candidate patch section has no hunk")
        result.append((paths[0], "".join(lines[start:position])))
    return result


def _apply_patch(workspace: Path, patch: str, label: str) -> dict[str, Any]:
    for match in re.finditer(r"^(?:---|\+\+\+) (.+)$", patch, re.MULTILINE):
        raw = match.group(1)
        if raw == "/dev/null":
            continue
        if not (raw.startswith("a/") or raw.startswith("b/")):
            raise ValueError(f"{label} has a nonstandard patch path")
        _safe_relative(raw[2:], f"{label} patch path")
    started = time.perf_counter()
    completed = subprocess.run(
        ["git", "apply", "--whitespace=nowarn", "-"],
        input=patch,
        text=True,
        capture_output=True,
        cwd=workspace,
    )
    record = {
        "label": label,
        "patch_sha256": hashlib.sha256(patch.encode()).hexdigest(),
        "returncode": completed.returncode,
        "stdout_sha256": hashlib.sha256(completed.stdout.encode()).hexdigest(),
        "stderr_sha256": hashlib.sha256(completed.stderr.encode()).hexdigest(),
        "duration_seconds": time.perf_counter() - started,
    }
    if completed.returncode:
        raise RuntimeError(f"{label} could not be applied: {completed.stderr.strip()}")
    return record


def _match_cases(labels: Sequence[str], cases: Mapping[str, str]) -> dict[str, list[dict[str, str]]]:
    result: dict[str, list[dict[str, str]]] = {}
    for label in labels:
        enclosed = re.search(r"\(([^()]+)\)$", label)
        target = enclosed.group(1) if enclosed else label.replace(".py::", "::").replace("/", ".").replace("::", ".")
        matches = [
            {"id": identifier, "status": status}
            for identifier, status in cases.items()
            if identifier == target
            or identifier.endswith("." + target)
            or identifier.split(".")[-1] == target
            or identifier.split(".")[-1].startswith(target + "[")
        ]
        result[label] = matches
    return result


def _all_status(mapping: Mapping[str, Sequence[Mapping[str, str]]], status: str) -> bool:
    return all(matches and all(item["status"] == status for item in matches) for matches in mapping.values())


def _any_failed(mapping: Mapping[str, Sequence[Mapping[str, str]]]) -> bool:
    return all(matches and any(item["status"] == "failed" for item in matches) for matches in mapping.values())


class ProtectedTaskEvaluator:
    """Own evaluator-private state and emit sealed qualification/evaluation artifacts."""

    def __init__(
        self,
        evaluator_receipt: Mapping[str, Any],
        trusted_base_workspace: Path,
        command_runner: CommandRunner,
    ) -> None:
        self.receipt = validate_evaluator_receipt(evaluator_receipt)
        self.base_workspace = Path(trusted_base_workspace).resolve()
        if scientific_tree_snapshot(self.base_workspace)["sha256"] != self.receipt["base_workspace_sha256"]:
            raise ValueError("trusted base workspace differs from evaluator receipt")
        self.command_runner = command_runner

    @property
    def handle(self) -> dict[str, str]:
        return actor_safe_handle(self.receipt)

    def make_branch_callback(
        self, qualification_receipt: Mapping[str, Any]
    ) -> Callable[[Any], Mapping[str, Any]]:
        """Bind a qualification receipt to the branch runner's safe callback.

        ``context`` is intentionally duck-typed to avoid coupling this private
        evaluator to actor internals.  Only the opaque identifiers and final
        workspace are read, after the continuation has finished.
        """

        qualification = verify_artifact(qualification_receipt, QUALIFICATION_SCHEMA)
        if not qualification.get("qualified"):
            raise PermissionError("cannot bind an unqualified protected evaluator")

        def callback(context: Any) -> Mapping[str, Any]:
            if getattr(context, "task_id", None) != self.receipt["task_id"]:
                raise ValueError("branch task and protected evaluator differ")
            if getattr(context, "evaluator_id", None) != self.receipt["evaluator_id"]:
                raise ValueError("branch evaluator ID and protected evaluator differ")
            if (
                getattr(context, "evaluator_receipt_sha256", None)
                != self.receipt["artifact_sha256"]
            ):
                raise ValueError("branch evaluator receipt and protected evaluator differ")
            return self.evaluate(
                Path(context.workspace), qualification, Path(context.output_directory)
            )

        return callback

    def _prepare_output(self, output_directory: Path, source: Path) -> Path:
        output = Path(output_directory).resolve()
        source = source.resolve()
        if output.exists():
            raise FileExistsError(f"protected evaluator output already exists: {output}")
        if output == source or output in source.parents or source in output.parents:
            raise ValueError("protected evaluator output and source must be separate trees")
        output.mkdir(parents=True)
        return output

    def _run_stage(
        self,
        workspace: Path,
        output: Path,
        stage: str,
        command: FrozenCommand,
    ) -> dict[str, Any]:
        report_relative = _safe_relative(command.report_relative_path, "report_relative_path")
        report = workspace / report_relative
        cursor = workspace
        for part in PurePosixPath(report_relative).parts[:-1]:
            cursor = cursor / part
            if cursor.is_symlink():
                raise ValueError("report path traverses a symlink")
            cursor.mkdir(exist_ok=True)
        resolved_report = report.resolve(strict=False)
        if workspace.resolve() not in resolved_report.parents:
            raise ValueError("report path escapes the protected workspace")
        report.unlink(missing_ok=True)
        values = {"workspace": str(workspace), "report": str(report), "stage": stage}
        argv = tuple(item.format(**values) for item in command.argv_template)
        invocation = CommandInvocation(
            stage=stage,
            argv=argv,
            report_path=report,
            report_format=command.report_format,
            timeout_seconds=command.timeout_seconds,
            minimum_collected=command.minimum_collected,
            frozen_command_sha256=object_sha256(command.to_dict()),
        )
        workspace_before = scientific_tree_snapshot(workspace)["sha256"]
        normalized = _normalize_execution(self.command_runner(workspace, invocation))
        workspace_after = scientific_tree_snapshot(workspace)["sha256"]
        stage_dir = output / "stages" / stage
        stage_dir.mkdir(parents=True)
        (stage_dir / "stdout.log").write_text(normalized.pop("stdout"))
        (stage_dir / "stderr.log").write_text(normalized.pop("stderr"))
        _write_json(stage_dir / "parsed_cases.json", normalized["cases"])
        raw_report_sha = None
        if report.is_file():
            raw_report_sha = file_sha256(report)
            shutil.copy2(report, stage_dir / ("raw_report" + report.suffix))
        record = {
            "stage": stage,
            "frozen_command_sha256": invocation.frozen_command_sha256,
            "rendered_argv_sha256": object_sha256(list(argv)),
            "returncode": normalized["returncode"],
            "timed_out": normalized["timed_out"],
            "duration_seconds": normalized["duration_seconds"],
            "infrastructure_error": normalized["infrastructure_error"],
            "runtime_metadata": normalized["runtime_metadata"],
            "collected": len(normalized["cases"]),
            "minimum_collected": command.minimum_collected,
            "cases": normalized["cases"],
            "stdout_sha256": file_sha256(stage_dir / "stdout.log"),
            "stderr_sha256": file_sha256(stage_dir / "stderr.log"),
            "parsed_cases_sha256": file_sha256(stage_dir / "parsed_cases.json"),
            "raw_report_sha256": raw_report_sha,
            "workspace_before_sha256": workspace_before,
            "workspace_after_sha256": workspace_after,
            "workspace_unchanged_by_test_command": workspace_before == workspace_after,
        }
        _write_json(stage_dir / "execution.json", record)
        return record

    @staticmethod
    def _execution_valid(stage: Mapping[str, Any]) -> bool:
        return bool(
            not stage["timed_out"]
            and not stage["infrastructure_error"]
            and stage["collected"] >= stage["minimum_collected"]
            and not any(status == "error" for status in stage["cases"].values())
            and stage["workspace_unchanged_by_test_command"]
        )

    def qualify(self, output_directory: Path) -> dict[str, Any]:
        """Run public/base/gold preflight; never classify this as model repair."""

        output = self._prepare_output(output_directory, self.base_workspace)
        material = self.receipt["protected_material"]
        public_command = FrozenCommand.from_mapping(self.receipt["public_preflight_command"])
        protected_command = FrozenCommand.from_mapping(self.receipt["protected_command"])
        workspaces: dict[str, Path] = {}
        stages: dict[str, dict[str, Any]] = {}
        patch_records: list[dict[str, Any]] = []
        error: dict[str, str] | None = None
        try:
            for name in ("public_base", "protected_base", "protected_gold"):
                workspace = output / "workspaces" / name
                shutil.copytree(self.base_workspace, workspace, symlinks=True, copy_function=shutil.copy2)
                workspaces[name] = workspace

            stages["public_base"] = self._run_stage(
                workspaces["public_base"], output, "public_base", public_command
            )
            for name in ("protected_base", "protected_gold"):
                patch_records.append(
                    _apply_patch(workspaces[name], material["test_patch"], f"{name}:official_test")
                )
            stages["protected_base"] = self._run_stage(
                workspaces["protected_base"], output, "protected_base", protected_command
            )
            patch_records.append(
                _apply_patch(workspaces["protected_gold"], material["gold_patch"], "protected_gold:official_fix")
            )
            stages["protected_gold"] = self._run_stage(
                workspaces["protected_gold"], output, "protected_gold", protected_command
            )
        except Exception as exc:
            error = {"type": type(exc).__name__, "message": str(exc)}

        f2p = tuple(material["fail_to_pass"])
        p2p = tuple(material["pass_to_pass"])
        public = stages.get("public_base")
        base = stages.get("protected_base")
        gold = stages.get("protected_gold")
        base_f2p = _match_cases(f2p, base["cases"]) if base else {}
        gold_f2p = _match_cases(f2p, gold["cases"]) if gold else {}
        base_p2p = _match_cases(p2p, base["cases"]) if base else {}
        gold_p2p = _match_cases(p2p, gold["cases"]) if gold else {}
        public_ok = bool(
            public
            and self._execution_valid(public)
            and public["returncode"] == 0
            and all(status == "passed" for status in public["cases"].values())
        )
        protected_operational = bool(
            base
            and gold
            and self._execution_valid(base)
            and self._execution_valid(gold)
            and set(base["cases"]) == set(gold["cases"])
            and base_f2p
            and gold_f2p
            and _all_status(base_p2p, "passed")
            and _all_status(gold_p2p, "passed")
        )
        oracle_verified = bool(
            protected_operational
            and _any_failed(base_f2p)
            and base["returncode"] not in {None, 0}
            and _all_status(gold_f2p, "passed")
            and gold["returncode"] == 0
        )
        qualified = bool(error is None and public_ok and protected_operational and oracle_verified)
        if error is not None or not public_ok or not protected_operational:
            status = "infrastructure_failed"
        elif not oracle_verified:
            status = "oracle_failed"
        else:
            status = "qualified"
        body = {
            "schema_version": QUALIFICATION_SCHEMA,
            "artifact_type": "protected_task_qualification",
            "task_id": self.receipt["task_id"],
            "split": self.receipt["split"],
            "evaluator_id": self.receipt["evaluator_id"],
            "evaluator_receipt_sha256": self.receipt["artifact_sha256"],
            "status": status,
            "qualified": qualified,
            "error": error,
            "infrastructure_preflight": {
                "public_environment_ok": public_ok,
                "protected_evaluator_operational": protected_operational,
            },
            "repair_oracle_verification": {
                "base_failure_reproduced": bool(base_f2p and _any_failed(base_f2p)),
                "gold_repair_resolved": bool(gold_f2p and _all_status(gold_f2p, "passed")),
                "verified": oracle_verified,
                "not_a_model_outcome": True,
            },
            "case_mappings": {
                "base_fail_to_pass": base_f2p,
                "gold_fail_to_pass": gold_f2p,
                "base_pass_to_pass": base_p2p,
                "gold_pass_to_pass": gold_p2p,
            },
            "stage_execution_sha256": {
                name: object_sha256(stage_value) for name, stage_value in stages.items()
            },
            "patch_application_records": patch_records,
            "trusted_base_workspace_sha256": self.receipt["base_workspace_sha256"],
        }
        return _write_sealed(output / "qualification.json", body, QUALIFICATION_SCHEMA)

    def evaluate(
        self,
        candidate_workspace: Path,
        qualification_receipt: Mapping[str, Any],
        output_directory: Path,
    ) -> dict[str, Any]:
        """Evaluate one completed candidate in a protected clone of trusted base."""

        qualification = verify_artifact(qualification_receipt, QUALIFICATION_SCHEMA)
        if not qualification.get("qualified") or qualification.get("status") != "qualified":
            raise PermissionError("task lacks a successful protected qualification receipt")
        if qualification.get("evaluator_receipt_sha256") != self.receipt["artifact_sha256"]:
            raise ValueError("qualification and evaluator receipts differ")
        candidate = Path(candidate_workspace).resolve()
        candidate_before = scientific_tree_snapshot(candidate)
        output = self._prepare_output(output_directory, candidate)
        evaluation_input_sha = object_sha256(
            {
                "candidate_workspace_sha256": candidate_before["sha256"],
                "evaluator_receipt_sha256": self.receipt["artifact_sha256"],
            }
        )
        material = self.receipt["protected_material"]
        command = FrozenCommand.from_mapping(self.receipt["protected_command"])
        stage: dict[str, Any] | None = None
        error: dict[str, str] | None = None
        protected_edit_paths: list[str] = []
        source_patch_paths: list[str] = []
        patch_records: list[dict[str, Any]] = []
        try:
            workspace = output / "workspace"
            shutil.copytree(self.base_workspace, workspace, symlinks=True, copy_function=shutil.copy2)
            patch, changes = create_prefix_patch(self.base_workspace, candidate)
            sections = _patch_sections(patch) if patch else []
            represented = {path for path, _ in sections}
            unsupported = [
                change
                for change in changes
                if change["path"] not in represented
                and change.get("kind") != "directory"
                and not _protected_path(change["path"])
            ]
            if unsupported:
                raise ValueError("candidate contains binary, symlink, directory, or mode-only changes")
            protected_edit_paths = [path for path, _ in sections if _protected_path(path)]
            kept = [(path, section) for path, section in sections if not _protected_path(path)]
            source_patch_paths = [path for path, _ in kept]
            if kept:
                patch_records.append(_apply_patch(workspace, "".join(section for _, section in kept), "candidate_source"))
            patch_records.append(_apply_patch(workspace, material["test_patch"], "official_test"))
            stage = self._run_stage(workspace, output, "candidate", command)
        except Exception as exc:
            error = {"type": type(exc).__name__, "message": str(exc)}

        f2p_labels = tuple(material["fail_to_pass"])
        p2p_labels = tuple(material["pass_to_pass"])
        f2p_mapping = _match_cases(f2p_labels, stage["cases"]) if stage else {}
        p2p_mapping = _match_cases(p2p_labels, stage["cases"]) if stage else {}
        f2p_pass_flags = {
            label: bool(matches and all(item["status"] == "passed" for item in matches))
            for label, matches in f2p_mapping.items()
        }
        p2p_pass_flags = {
            label: bool(matches and all(item["status"] == "passed" for item in matches))
            for label, matches in p2p_mapping.items()
        }
        execution_valid = bool(stage and self._execution_valid(stage))
        f2p_passed = sum(f2p_pass_flags.values())
        p2p_passed = sum(p2p_pass_flags.values())
        all_required_matched = bool(
            f2p_mapping
            and all(f2p_mapping.values())
            and all(p2p_mapping.values())
        )
        exact_resolution = bool(
            error is None
            and execution_valid
            and all_required_matched
            and stage["returncode"] == 0
            and f2p_passed == len(f2p_labels)
            and p2p_passed == len(p2p_labels)
        )
        status = "evaluated" if error is None and execution_valid and all_required_matched else "evaluation_error"
        scores = {
            "exact_protected_resolution": exact_resolution,
            "fail_to_pass": {
                "available": True,
                "total": len(f2p_labels),
                "passed": f2p_passed,
                "progress_fraction": f2p_passed / len(f2p_labels),
                "unmatched": [label for label, matches in f2p_mapping.items() if not matches],
            },
            "pass_to_pass": {
                "available": bool(p2p_labels),
                "total": len(p2p_labels),
                "passed": p2p_passed,
                "regressions": len(p2p_labels) - p2p_passed,
                "regression_fraction": (
                    (len(p2p_labels) - p2p_passed) / len(p2p_labels) if p2p_labels else None
                ),
                "unmatched": [label for label, matches in p2p_mapping.items() if not matches],
            },
        }
        candidate_after = scientific_tree_snapshot(candidate)
        source_unchanged = candidate_after == candidate_before
        if not source_unchanged:
            status = "evaluation_error"
            exact_resolution = False
            scores["exact_protected_resolution"] = False
            error = error or {"type": "SourceMutationError", "message": "candidate workspace changed during evaluation"}
        body = {
            "schema_version": EVALUATION_SCHEMA,
            "artifact_type": "protected_repair_evaluation",
            "task_id": self.receipt["task_id"],
            "split": self.receipt["split"],
            "evaluator_id": self.receipt["evaluator_id"],
            "evaluator_receipt_sha256": self.receipt["artifact_sha256"],
            "qualification_receipt_sha256": qualification["artifact_sha256"],
            "candidate_workspace_sha256": candidate_before["sha256"],
            "evaluator_input_sha256": evaluation_input_sha,
            "candidate_workspace_unchanged": source_unchanged,
            "status": status,
            "error": error,
            "scores": scores,
            "protected_edit_paths_discarded": protected_edit_paths,
            "source_patch_paths_evaluated": source_patch_paths,
            "patch_application_records": patch_records,
            "stage_execution_sha256": object_sha256(stage) if stage else None,
            "evaluator_resource_counts": {
                "test_invocations": 1 if stage else 0,
                "wall_seconds": stage["duration_seconds"] if stage else 0.0,
                "collected_tests": stage["collected"] if stage else 0,
            },
            "protected_case_mappings": {
                "fail_to_pass": f2p_mapping,
                "pass_to_pass": p2p_mapping,
            },
        }
        return _write_sealed(output / "evaluation.json", body, EVALUATION_SCHEMA)
