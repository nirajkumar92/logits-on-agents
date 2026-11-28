#!/usr/bin/env python3
"""Freeze and qualify native protected SWE repair evaluators.

Run this as a module from the project root, for example::

    python -m agentic_grounding_plan.live_agentic_v1.qualify_protected_tasks \
      --partition engineering_smoke \
      --task-id django__django-16408 --task-id sympy__sympy-22714

Private commands, official patches, labels, logs, and parsed case identities are
written only below ``protected_evaluator/``.  The separate actor handle tree
contains exactly an opaque evaluator ID and receipt hash.  TEST is deliberately
unsupported here; its materialization requires the later protocol freeze.

FIT/DEV support is present but guarded by an explicit post-review flag.  This
CLI is sequential by design because repository test runners and macOS
``sandbox-exec`` are resource-heavy and their failure evidence must remain easy
to attribute to one task.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any, Iterable, Mapping, Sequence

from .protected_evaluation import (
    ACTOR_HANDLE_SCHEMA,
    QUALIFICATION_SCHEMA,
    FrozenCommand,
    ProtectedTaskDefinition,
    ProtectedTaskEvaluator,
    SandboxCommandRunner,
    actor_safe_handle,
    canonical_bytes,
    file_sha256,
    load_evaluator_receipt,
    make_evaluator_receipt,
    object_sha256,
    seal_artifact,
    verify_artifact,
    write_evaluator_receipt,
)


HERE = Path(__file__).resolve().parent
PLAN_ROOT = HERE.parent
STUDY_ROOT = PLAN_ROOT / "study"
LIVE_MANIFEST = HERE / "manifests" / "task_manifest.json"
PRIVATE_METADATA = STUDY_ROOT / "benchmark_data" / "swe_bench_lite_test.json"
PROTOCOL = HERE / "PROTOCOL.md"
DEFAULT_PRIVATE_ROOT = HERE / "protected_evaluator"
DEFAULT_HANDLE_ROOT = HERE / "manifests" / "evaluator_handles"

ENVIRONMENT_SCHEMA = "protected-runtime-receipt-v1"
BATCH_SCHEMA = "protected-qualification-batch-v1"

SUPPORTED_REPOSITORIES = {"django/django", "sympy/sympy"}
PRIVATE_FIELD_NAMES = {
    "patch",
    "test_patch",
    "FAIL_TO_PASS",
    "PASS_TO_PASS",
    "hints_text",
    "problem_statement",
    "command",
    "argv_template",
}


def _write_json(path: Path, value: Mapping[str, Any] | Sequence[Any], *, private: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if private:
        path.parent.chmod(0o700)
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    if private:
        temporary.chmod(0o600)
    temporary.replace(path)


def _write_once(path: Path, value: Mapping[str, Any], *, private: bool) -> Path:
    if path.exists():
        existing = json.loads(path.read_text())
        if existing != value:
            raise FileExistsError(f"existing artifact differs and will not be overwritten: {path}")
        return path
    _write_json(path, value, private=private)
    return path


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text())


def _escape_template_literal(value: str) -> str:
    """Escape braces so FrozenCommand renders source text byte-for-byte."""

    return value.replace("{", "{{").replace("}", "}}")


def _changed_python_files(test_patch: str) -> list[str]:
    return list(dict.fromkeys(re.findall(r"^\+\+\+ b/(.*\.py)$", test_patch, re.MULTILINE)))


def _django_modules(files: Iterable[str], source: Path, *, require_existing: bool) -> list[str]:
    modules: list[str] = []
    for relative in files:
        if not relative.startswith("tests/"):
            continue
        if require_existing and not (source / relative).is_file():
            continue
        modules.append(relative[len("tests/") : -3].replace("/", "."))
    return list(dict.fromkeys(modules))


def build_commands(
    row: Mapping[str, Any], source: Path, python: Path, *, timeout_seconds: int
) -> tuple[FrozenCommand, FrozenCommand]:
    """Build task-private public and protected command templates."""

    changed_files = _changed_python_files(str(row["test_patch"]))
    if not changed_files:
        raise ValueError("official test patch contains no Python test file")
    report = ".evaluator/protected_report.json"
    if row["repo"] == "django/django":
        runner_source = (STUDY_ROOT / "django_test_runner.py").read_text()
        inline_runner = _escape_template_literal(runner_source)
        public_modules = _django_modules(changed_files, source, require_existing=True)
        protected_modules = _django_modules(changed_files, source, require_existing=False)
        if not public_modules:
            raise ValueError("Django task has no changed test module present on pristine base")
        if not protected_modules:
            raise ValueError("Django task has no runnable protected test module")
        public_argv = (
            str(python),
            "-c",
            inline_runner,
            "{report}",
            *public_modules,
        )
        protected_argv = (
            str(python),
            "-c",
            inline_runner,
            "{report}",
            *protected_modules,
        )
        report_format = "json"
    elif row["repo"] == "sympy/sympy":
        public_files = [relative for relative in changed_files if (source / relative).is_file()]
        if not public_files:
            raise ValueError("SymPy task has no changed test file present on pristine base")
        common = (
            str(python),
            "-m",
            "pytest",
            "-q",
            "-o",
            "addopts=",
            "-o",
            "filterwarnings=default",
            "--rootdir={workspace}",
            "--confcutdir={workspace}",
            "--junitxml={report}",
        )
        public_argv = (*common, *public_files)
        protected_argv = (*common, *changed_files)
        report_format = "junit"
    else:
        raise ValueError(f"no protected evaluator adapter for repository {row['repo']}")

    return (
        FrozenCommand(
            argv_template=tuple(public_argv),
            report_relative_path=report,
            report_format=report_format,  # type: ignore[arg-type]
            timeout_seconds=timeout_seconds,
            minimum_collected=1,
        ),
        FrozenCommand(
            argv_template=tuple(protected_argv),
            report_relative_path=report,
            report_format=report_format,  # type: ignore[arg-type]
            timeout_seconds=timeout_seconds,
            minimum_collected=1,
        ),
    )


def _runtime_for(partition: str, row: Mapping[str, Any]) -> tuple[Path, Path]:
    if partition == "engineering_smoke":
        key = "django-5.0" if row["repo"] == "django/django" else "sympy-1.10plus"
        root = STUDY_ROOT / "envs" / key
    else:
        root = STUDY_ROOT / "recalibration_v2" / "envs" / "python39"
    python = root / "bin" / "python"
    requirements = root / "requirements-actual.txt"
    if not python.exists() or not requirements.is_file():
        raise FileNotFoundError(f"task runtime is incomplete: {root}")
    return python.absolute(), requirements.resolve()


def _source_archive_sha256(partition: str, task_id: str) -> str:
    if partition == "engineering_smoke":
        archive = STUDY_ROOT / "benchmark_data" / "archives" / f"{task_id}.tar.gz"
        if not archive.is_file():
            raise FileNotFoundError(f"source archive is missing: {archive}")
        return file_sha256(archive)
    receipt_path = STUDY_ROOT / "recalibration_v2" / "source_receipts" / f"{task_id}.json"
    receipt = _load_json(receipt_path)
    value = str(receipt["archive_sha256"])
    if len(value) != 64:
        raise ValueError(f"source archive receipt is malformed: {receipt_path}")
    return value


def make_environment_receipt(
    task_id: str,
    python: Path,
    requirements: Path,
) -> dict[str, Any]:
    completed = subprocess.run(
        [str(python), "--version"], capture_output=True, text=True, timeout=20
    )
    version_output = (completed.stdout + completed.stderr).strip()
    if completed.returncode:
        raise RuntimeError(f"task Python did not start: {version_output}")
    body = {
        "schema_version": ENVIRONMENT_SCHEMA,
        "artifact_type": "protected_runtime_receipt",
        "task_id": task_id,
        "python_path": str(python),
        "python_resolved_path": str(python.resolve()),
        "python_binary_sha256": file_sha256(python.resolve()),
        "python_version": version_output,
        "requirements_path": str(requirements),
        "requirements_sha256": file_sha256(requirements),
        "sandbox_environment_sha256": file_sha256(STUDY_ROOT / "sandbox_environment.py"),
        "django_runner_sha256": file_sha256(STUDY_ROOT / "django_test_runner.py"),
    }
    return seal_artifact(body)


def _validate_environment_receipt(value: Mapping[str, Any]) -> dict[str, Any]:
    receipt = verify_artifact(value, ENVIRONMENT_SCHEMA)
    if receipt.get("artifact_type") != "protected_runtime_receipt":
        raise ValueError("runtime receipt type mismatch")
    return receipt


def _task_selection(
    manifest: Mapping[str, Any], partition: str, requested: Sequence[str], limit: int | None
) -> list[dict[str, Any]]:
    rows = [dict(row) for row in manifest["partitions"][partition]]
    if requested:
        wanted = set(requested)
        rows = [row for row in rows if row["task_id"] in wanted]
        missing = wanted - {row["task_id"] for row in rows}
        if missing:
            raise ValueError(f"requested tasks are not in {partition}: {sorted(missing)}")
    rows = [row for row in rows if row["repo"] in SUPPORTED_REPOSITORIES]
    if limit is not None:
        rows = rows[:limit]
    if not rows:
        raise ValueError("task selection is empty")
    return rows


def _find_qualification(task_directory: Path, evaluator_sha: str) -> dict[str, Any] | None:
    for path in sorted(task_directory.glob("qualification_attempts/*/qualification.json"), reverse=True):
        qualification = verify_artifact(_load_json(path), QUALIFICATION_SCHEMA)
        if qualification.get("evaluator_receipt_sha256") != evaluator_sha:
            raise ValueError(f"qualification receipt does not match evaluator: {path}")
        return qualification
    return None


def _write_actor_handle(path: Path, receipt: Mapping[str, Any]) -> dict[str, str]:
    handle = actor_safe_handle(receipt)
    if set(handle) != {"schema_version", "evaluator_id", "evaluator_receipt_sha256"}:
        raise AssertionError("actor handle contains an unexpected field")
    if handle["schema_version"] != ACTOR_HANDLE_SCHEMA:
        raise AssertionError("actor handle schema mismatch")
    _write_once(path, handle, private=False)
    return handle


def _next_attempt(task_directory: Path) -> Path:
    parent = task_directory / "qualification_attempts"
    existing = list(parent.glob("attempt-*")) if parent.exists() else []
    return parent / f"attempt-{len(existing) + 1:03d}"


def qualify_task(
    task_record: Mapping[str, Any],
    row: Mapping[str, Any],
    *,
    partition: str,
    private_root: Path,
    handle_root: Path,
    protocol_sha256: str,
    task_manifest_sha256: str,
    private_metadata_sha256: str,
    timeout_seconds: int,
    resume: bool,
    retry_failed: bool,
    new_freeze_generation: bool,
) -> dict[str, Any]:
    task_id = str(task_record["task_id"])
    source = Path(str(task_record["source_path"])).resolve()
    if not source.is_dir():
        raise FileNotFoundError(f"source workspace is unavailable: {source}")
    task_root = (private_root / partition / task_id).resolve()
    python, requirements = _runtime_for(partition, row)
    environment = make_environment_receipt(task_id, python, requirements)
    public_command, protected_command = build_commands(
        row, source, python, timeout_seconds=timeout_seconds
    )
    definition = ProtectedTaskDefinition(
        task_id=task_id,
        split=partition,
        base_commit=str(row["base_commit"]),
        source_archive_sha256=_source_archive_sha256(partition, task_id),
        environment_receipt_sha256=environment["artifact_sha256"],
        public_preflight_command=public_command,
        protected_command=protected_command,
        test_patch=str(row["test_patch"]),
        gold_patch=str(row["patch"]),
        fail_to_pass=tuple(json.loads(row["FAIL_TO_PASS"])),
        pass_to_pass=tuple(json.loads(row["PASS_TO_PASS"])),
    )
    expected_receipt = make_evaluator_receipt(
        definition,
        source,
        protocol_sha256=protocol_sha256,
        task_manifest_sha256=task_manifest_sha256,
    )
    task_directory = task_root
    legacy_evaluator_path = task_root / "evaluator_receipt.json"
    if legacy_evaluator_path.exists():
        legacy_receipt = load_evaluator_receipt(legacy_evaluator_path)
        if legacy_receipt != expected_receipt:
            if not new_freeze_generation:
                raise ValueError(
                    "evaluator inputs changed since the task was frozen; use "
                    "--new-freeze-generation to preserve the prior receipt and create a new one"
                )
            task_directory = (
                task_root / "generations" / expected_receipt["artifact_sha256"][:24]
            )
    if task_directory.exists() and not resume:
        raise FileExistsError(
            f"protected task directory already exists; pass --resume to verify it: {task_directory}"
        )
    task_directory.mkdir(parents=True, exist_ok=True)
    task_directory.chmod(0o700)

    environment_path = task_directory / "environment_receipt.json"
    if environment_path.exists():
        existing_environment = _validate_environment_receipt(_load_json(environment_path))
        if existing_environment != environment:
            raise ValueError("runtime changed since this protected freeze generation")
    else:
        _write_json(environment_path, environment, private=True)

    evaluator_path = task_directory / "evaluator_receipt.json"
    if evaluator_path.exists():
        evaluator_receipt = load_evaluator_receipt(evaluator_path)
        if evaluator_receipt != expected_receipt:
            raise ValueError("evaluator inputs changed since the task was frozen")
    else:
        write_evaluator_receipt(evaluator_path, expected_receipt)
        evaluator_receipt = expected_receipt

    evaluator = ProtectedTaskEvaluator(
        evaluator_receipt,
        source,
        SandboxCommandRunner(read_only_paths=[python.parent.parent]),
    )
    qualification = _find_qualification(task_directory, evaluator_receipt["artifact_sha256"])
    if qualification is None or (retry_failed and not qualification["qualified"]):
        qualification = evaluator.qualify(_next_attempt(task_directory))

    handle_path: Path | None = None
    if qualification["qualified"]:
        handle_path = (
            handle_root
            / partition
            / task_id
            / f"{evaluator_receipt['artifact_sha256']}.json"
        )
        _write_actor_handle(handle_path, evaluator_receipt)

    private_provenance = {
        "private_metadata_file_sha256": private_metadata_sha256,
        "private_metadata_row_sha256": object_sha256(dict(row)),
        "evaluator_receipt_sha256": evaluator_receipt["artifact_sha256"],
        "environment_receipt_sha256": environment["artifact_sha256"],
        "qualification_receipt_sha256": qualification["artifact_sha256"],
    }
    _write_once(
        task_directory
        / "provenance"
        / f"{qualification['artifact_sha256']}.json",
        seal_artifact(
            {
                "schema_version": "protected-task-provenance-v1",
                "artifact_type": "protected_task_provenance",
                "task_id": task_id,
                **private_provenance,
            }
        ),
        private=True,
    )
    return {
        "task_id": task_id,
        "repo": row["repo"],
        "partition": partition,
        "status": qualification["status"],
        "qualified": qualification["qualified"],
        "infrastructure_preflight": qualification["infrastructure_preflight"],
        "repair_oracle_verification": qualification["repair_oracle_verification"],
        "error": qualification.get("error"),
        "evaluator_receipt_sha256": evaluator_receipt["artifact_sha256"],
        "qualification_receipt_sha256": qualification["artifact_sha256"],
        "actor_handle_path": str(handle_path) if handle_path else None,
        "protected_task_directory": str(task_directory),
    }


def run(args: argparse.Namespace) -> tuple[dict[str, Any], int]:
    if args.partition in {"fit", "dev"} and not args.allow_fit_dev_after_review:
        raise PermissionError(
            "FIT/DEV qualification is guarded until root review; pass --allow-fit-dev-after-review"
        )
    manifest = _load_json(args.task_manifest)
    metadata_rows = _load_json(args.private_metadata)
    metadata = {str(row["instance_id"]): row for row in metadata_rows}
    selection = _task_selection(manifest, args.partition, args.task_id or [], args.limit)
    private_root = args.private_root.resolve()
    private_root.mkdir(parents=True, exist_ok=True)
    private_root.chmod(0o700)
    (private_root / args.partition).mkdir(exist_ok=True)
    (private_root / args.partition).chmod(0o700)
    handle_root = args.handle_root.resolve()
    protocol_sha256 = file_sha256(args.protocol)
    task_manifest_file_sha256 = file_sha256(args.task_manifest)
    task_manifest_sha256 = str(manifest["artifact_sha256"])
    private_metadata_sha256 = file_sha256(args.private_metadata)
    driver_sha256 = file_sha256(Path(__file__))
    summaries: list[dict[str, Any]] = []
    for task_record in selection:
        task_id = str(task_record["task_id"])
        row = metadata.get(task_id)
        if row is None:
            summaries.append(
                {
                    "task_id": task_id,
                    "qualified": False,
                    "status": "private_metadata_missing",
                    "error": "task ID is absent from the protected metadata source",
                }
            )
            continue
        try:
            summary = qualify_task(
                task_record,
                row,
                partition=args.partition,
                private_root=private_root,
                handle_root=handle_root,
                protocol_sha256=protocol_sha256,
                task_manifest_sha256=task_manifest_sha256,
                private_metadata_sha256=private_metadata_sha256,
                timeout_seconds=args.timeout,
                resume=args.resume,
                retry_failed=args.retry_failed,
                new_freeze_generation=args.new_freeze_generation,
            )
        except Exception as exc:
            summary = {
                "task_id": task_id,
                "repo": task_record["repo"],
                "partition": args.partition,
                "qualified": False,
                "status": "qualification_driver_error",
                "error": f"{type(exc).__name__}: {exc}",
            }
        summaries.append(summary)
        print(
            json.dumps(
                {
                    "task_id": task_id,
                    "qualified": summary["qualified"],
                    "status": summary["status"],
                    "error": summary.get("error"),
                },
                sort_keys=True,
            ),
            flush=True,
        )

    batch_identity = {
        "partition": args.partition,
        "task_ids": [row["task_id"] for row in selection],
        "protocol_sha256": protocol_sha256,
        "task_manifest_sha256": task_manifest_sha256,
        "task_manifest_file_sha256": task_manifest_file_sha256,
        "private_metadata_sha256": private_metadata_sha256,
        "driver_sha256": driver_sha256,
        "timeout_seconds": args.timeout,
    }
    inputs_unchanged_at_completion = bool(
        file_sha256(args.protocol) == protocol_sha256
        and file_sha256(args.task_manifest) == task_manifest_file_sha256
        and file_sha256(args.private_metadata) == private_metadata_sha256
        and file_sha256(Path(__file__)) == driver_sha256
    )
    batch_id = object_sha256(batch_identity)
    body = {
        "schema_version": BATCH_SCHEMA,
        "artifact_type": "protected_qualification_batch",
        "batch_id": batch_id,
        "identity": batch_identity,
        "qualified_count": sum(bool(row["qualified"]) for row in summaries),
        "task_count": len(summaries),
        "inputs_unchanged_at_completion": inputs_unchanged_at_completion,
        "tasks": summaries,
    }
    batch = seal_artifact(body)
    _write_once(
        private_root / args.partition / "batches" / f"{batch_id}.json",
        batch,
        private=True,
    )
    return batch, 0 if inputs_unchanged_at_completion and all(row["qualified"] for row in summaries) else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--partition", choices=("engineering_smoke", "fit", "dev"), required=True
    )
    parser.add_argument("--task-id", action="append")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--retry-failed",
        action="store_true",
        help="retain prior failed attempts and run a new numbered qualification attempt",
    )
    parser.add_argument(
        "--new-freeze-generation",
        action="store_true",
        help="preserve an older receipt and create a content-addressed generation for changed frozen inputs",
    )
    parser.add_argument("--allow-fit-dev-after-review", action="store_true")
    parser.add_argument("--task-manifest", type=Path, default=LIVE_MANIFEST)
    parser.add_argument("--private-metadata", type=Path, default=PRIVATE_METADATA)
    parser.add_argument("--protocol", type=Path, default=PROTOCOL)
    parser.add_argument("--private-root", type=Path, default=DEFAULT_PRIVATE_ROOT)
    parser.add_argument("--handle-root", type=Path, default=DEFAULT_HANDLE_ROOT)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    try:
        _, status = run(args)
    except Exception as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    return status


if __name__ == "__main__":
    raise SystemExit(main())
