#!/usr/bin/env python3
"""Complete the Gemma 3 1B placebo diagnostic without discarding receipts.

The interrupted v1 run already contains valid, sealed artifacts.  This driver
reuses them, sends donor-eligible remaining issues through the unchanged main
runner, sends structurally singleton repositories through the explicit
reduced-control runner, verifies complete control-specific coverage, and only
then opens protected DEV labels for diagnostic scoring and reporting.
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
from typing import Any, Mapping

from ..controls.placebo import DEFAULT_CONTROL_SPECS
from ..core.artifacts import (
    file_sha256,
    object_sha256,
    verify_sealed,
    write_sealed,
)
from ..runtime import placebo_ablation_runner as base
from ..runtime.placebo_singleton_runner import (
    SAME_REPOSITORY_SCOPE,
    _same_repository_donor_ids,
)


PACKAGE_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = PACKAGE_ROOT.parents[1]
MODEL_KEY = "gemma3-1b"
SPLIT = "dev"
OUTPUT_ROOT = PACKAGE_ROOT / "runs" / "lcpl_placebo_ablation_v1"
REPAIR_RECEIPT = OUTPUT_ROOT / "repair_receipt.json"
REPAIR_SCHEMA = "lcpl-placebo-ablation-repair-v1"
EVALUATION_ROOT = (
    PACKAGE_ROOT
    / "protected_evaluator"
    / "lcpl_placebo_ablation_v1"
    / "evaluations"
)


def _run(module: str, *arguments: str) -> None:
    command = [sys.executable, "-m", module, *arguments]
    print(json.dumps({"command": command}, sort_keys=True), flush=True)
    subprocess.run(command, cwd=WORKSPACE_ROOT, check=True)


def _completed_artifacts(root: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    for path in sorted(Path(root).rglob("placebo_controls.json")):
        raw = json.loads(path.read_text())
        if raw.get("model_key") != MODEL_KEY or raw.get("split") != SPLIT:
            continue
        payload = verify_sealed(raw, schema=base.SCHEMA_VERSION)
        task_id = str(payload["task_id"])
        if task_id in rows:
            raise ValueError(f"duplicate placebo artifact for {task_id}")
        rows[task_id] = {
            "artifact": payload,
            "path": str(path.resolve()),
            "file_sha256": file_sha256(path),
        }
    return rows


def _partition_remaining(
    split_actors: Mapping[str, Mapping[str, Any]],
    donor_actors: Mapping[str, Mapping[str, Any]],
    completed: set[str],
) -> tuple[list[str], list[str]]:
    eligible: list[str] = []
    singleton: list[str] = []
    for task_id in sorted(set(split_actors) - completed):
        donors = _same_repository_donor_ids(
            split_actors[task_id]["artifact"], donor_actors
        )
        (eligible if donors else singleton).append(task_id)
    return eligible, singleton


def _task_arguments(task_ids: list[str]) -> list[str]:
    return [value for task_id in task_ids for value in ("--task-id", task_id)]


def _coverage_receipt(
    *,
    split_actors: Mapping[str, Mapping[str, Any]],
    donor_actors: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    completed = _completed_artifacts(OUTPUT_ROOT)
    expected_tasks = set(split_actors)
    if set(completed) != expected_tasks:
        raise RuntimeError(
            f"placebo generation incomplete: "
            f"missing={sorted(expected_tasks-set(completed))}, "
            f"unexpected={sorted(set(completed)-expected_tasks)}"
        )
    full_control_ids = {spec.control_id for spec in DEFAULT_CONTROL_SPECS}
    same_repository_ids = {
        spec.control_id
        for spec in DEFAULT_CONTROL_SPECS
        if spec.donor_scope == SAME_REPOSITORY_SCOPE
    }
    if len(same_repository_ids) != 1:
        raise RuntimeError("expected one same-repository control")
    singleton_tasks = sorted(
        task_id
        for task_id, record in split_actors.items()
        if not _same_repository_donor_ids(record["artifact"], donor_actors)
    )
    coverage = {control_id: [] for control_id in sorted(full_control_ids)}
    artifacts: list[dict[str, Any]] = []
    for task_id in sorted(completed):
        record = completed[task_id]
        artifact = record["artifact"]
        observed = set(artifact["control_decisions"])
        expected = (
            full_control_ids - same_repository_ids
            if task_id in singleton_tasks
            else full_control_ids
        )
        if observed != expected:
            raise RuntimeError(
                f"unexpected control set for {task_id}: "
                f"missing={sorted(expected-observed)}, extra={sorted(observed-expected)}"
            )
        if (
            artifact.get("formal_fit_dev_artifacts_modified") is not False
            or artifact.get("test_accessed") is not False
            or not all(
                row.get("all_total_token_counts_match_real") is True
                for row in artifact["control_decisions"].values()
            )
        ):
            raise RuntimeError(f"invalid placebo safety receipt for {task_id}")
        for control_id in observed:
            coverage[control_id].append(task_id)
        artifacts.append(
            {
                "task_id": task_id,
                "artifact_sha256": artifact["artifact_sha256"],
                "file_sha256": record["file_sha256"],
            }
        )
    return {
        "schema_version": REPAIR_SCHEMA,
        "artifact_type": "placebo_ablation_interrupted_run_repair_receipt",
        "status": "complete",
        "diagnostic_only": True,
        "model_key": MODEL_KEY,
        "split": SPLIT,
        "issue_count": len(expected_tasks),
        "singleton_repository_task_ids": singleton_tasks,
        "singleton_repository_task_ids_sha256": object_sha256(singleton_tasks),
        "control_coverage": {
            control_id: {
                "eligible_issue_count": len(task_ids),
                "eligible_task_ids_sha256": object_sha256(sorted(task_ids)),
                "missing_task_ids": sorted(expected_tasks - set(task_ids)),
            }
            for control_id, task_ids in coverage.items()
        },
        "generation_artifacts_sha256": object_sha256(artifacts),
        "repair_source_sha256": file_sha256(Path(__file__).resolve()),
        "completed_v1_artifacts_reused_without_mutation": True,
        "same_repository_control_imputed_for_singletons": False,
        "all_available_controls_exact_token_count_matched": True,
        "formal_fit_dev_artifacts_modified": False,
        "test_accessed": False,
        "may_authorize_test": False,
    }


def _write_or_verify_repair_receipt(body: Mapping[str, Any]) -> dict[str, Any]:
    if not REPAIR_RECEIPT.exists():
        return write_sealed(REPAIR_RECEIPT, dict(body))
    existing = verify_sealed(
        json.loads(REPAIR_RECEIPT.read_text()), schema=REPAIR_SCHEMA
    )
    projection = {key: value for key, value in existing.items() if key != "artifact_sha256"}
    if object_sha256(projection) != object_sha256(dict(body)):
        raise RuntimeError("existing placebo repair receipt differs from current coverage")
    return existing


def main() -> None:
    split_actors = base._load_actor_pairs(
        base.DEFAULT_ACTOR_ROOT, model_key=MODEL_KEY, split=SPLIT
    )
    donor_actors = base._load_actor_pairs(base.DEFAULT_ACTOR_ROOT, model_key=MODEL_KEY)
    completed_before = _completed_artifacts(OUTPUT_ROOT)
    if set(completed_before) - set(split_actors):
        raise RuntimeError("placebo output contains tasks outside the frozen DEV split")
    eligible, singleton = _partition_remaining(
        split_actors, donor_actors, set(completed_before)
    )
    print(
        json.dumps(
            {
                "status": "repair_plan",
                "reused_completed_issue_count": len(completed_before),
                "remaining_full_control_issue_count": len(eligible),
                "remaining_singleton_issue_count": len(singleton),
                "singleton_task_ids": singleton,
            },
            sort_keys=True,
        ),
        flush=True,
    )
    if eligible:
        _run(
            "agentic_grounding_plan.live_agentic_v1.runtime.placebo_ablation_runner",
            "--model",
            MODEL_KEY,
            "--split",
            SPLIT,
            "--resume",
            *_task_arguments(eligible),
        )
    if singleton:
        _run(
            "agentic_grounding_plan.live_agentic_v1.runtime.placebo_singleton_runner",
            "--model",
            MODEL_KEY,
            "--split",
            SPLIT,
            "--resume",
            *_task_arguments(singleton),
        )
    receipt = _write_or_verify_repair_receipt(
        _coverage_receipt(split_actors=split_actors, donor_actors=donor_actors)
    )
    print(
        json.dumps(
            {
                "status": "generation_complete",
                "repair_receipt": str(REPAIR_RECEIPT.resolve()),
                "artifact_sha256": receipt["artifact_sha256"],
            },
            sort_keys=True,
        ),
        flush=True,
    )
    _run(
        "agentic_grounding_plan.live_agentic_v1.evaluation.placebo_ablation",
        "--model",
        MODEL_KEY,
        "--split",
        SPLIT,
        "--resume",
    )
    _run("agentic_grounding_plan.live_agentic_v1.analysis.placebo_ablation")
    _run("agentic_grounding_plan.live_agentic_v1.analysis.placebo_ablation_reporting")


if __name__ == "__main__":
    main()
