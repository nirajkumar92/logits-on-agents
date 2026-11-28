#!/usr/bin/env python3
"""Run the frozen five-model expanded DEV campaign sequentially.

The queue refuses to start unless the five-model FIT analysis and method freeze
are sealed and still match every hashed source/protocol file. It collects DEV
actors without labels, evaluates them only after each actor set is complete,
and never opens TEST.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback
from typing import Any, Mapping, Sequence

from ..action_aware.evaluation import (
    _load_evaluations,
    evaluate_actor,
    summarize,
)
from ..analysis.logit_agent_fit.study import FREEZE_SCHEMA, MODEL_SCHEMA
from ..core.artifacts import (
    file_sha256,
    slug,
    verify_sealed,
    write_json,
    write_sealed,
)
from ..runtime.formal_runner import verify_catalog
from .audit_fit_sufficiency import AUDIT_SCHEMA


PACKAGE_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = PACKAGE_ROOT.parents[1]
MODELS = (
    "gemma3-1b",
    "gemma2-2b",
    "gemma3-4b",
    "ministral3-3b",
    "mistral7b",
)
EXPECTED_DEV_TASKS = 58
GENERATION = "lcpl_action_aware_v2_multiwindow"
DEFAULT_FREEZE = PACKAGE_ROOT / "analysis_outputs/logit_agent_fit_v1/dev_method_freeze.json"
DEFAULT_STATE = PACKAGE_ROOT / "runs/logs/action_aware_dev_queue_state.json"
DEFAULT_CATALOG = PACKAGE_ROOT / "manifests/lcpl_fit_dev_rank_matched_catalog_v1.json"


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_state(path: Path, **values: Any) -> None:
    write_json(
        path,
        {
            "updated_at": _timestamp(),
            "queue_pid": os.getpid(),
            "test_accessed": False,
            **values,
        },
    )


def _event(name: str, **values: Any) -> None:
    print(
        json.dumps({"event": name, "at": _timestamp(), **values}, sort_keys=True),
        flush=True,
    )


def _run(command: Sequence[str]) -> None:
    _event("command_started", command=list(command))
    subprocess.run(list(command), cwd=WORKSPACE_ROOT, check=True)
    _event("command_completed", command=list(command))


def _verify_fit_freeze(path: Path) -> dict[str, Any]:
    freeze_path = Path(path).resolve()
    freeze = verify_sealed(json.loads(freeze_path.read_text()), schema=FREEZE_SCHEMA)
    if (
        freeze.get("status") != "frozen_before_expanded_dev"
        or freeze.get("models") != list(MODELS)
        or freeze.get("dev_accessed") is not False
        or freeze.get("test_accessed") is not False
        or freeze.get("test_use") != "not authorized by this artifact"
    ):
        raise ValueError("FIT method freeze does not authorize this DEV queue")
    for relative, expected in {
        **freeze["source_receipts"],
        **freeze["protocol_receipts"],
    }.items():
        current = PACKAGE_ROOT / relative
        if file_sha256(current) != expected:
            raise ValueError(f"frozen source or protocol changed: {relative}")
    output_root = freeze_path.parent
    for receipt in freeze["model_artifact_receipts"]:
        model = str(receipt["model_key"])
        model_path = output_root / model / "fit_analysis.json"
        if file_sha256(model_path) != receipt["file_sha256"]:
            raise ValueError(f"FIT analysis file changed for {model}")
        artifact = verify_sealed(
            json.loads(model_path.read_text()), schema=MODEL_SCHEMA
        )
        if artifact["artifact_sha256"] != receipt["artifact_sha256"]:
            raise ValueError(f"FIT analysis artifact changed for {model}")
        if artifact.get("dev_accessed") is not False or artifact.get("test_accessed") is not False:
            raise ValueError(f"FIT analysis is not pre-DEV for {model}")
    return freeze


def _source_actor_count(model: str, split: str) -> int:
    count = 0
    root = PACKAGE_ROOT / "runs/lcpl_rank_matched_v4_modular"
    for path in root.rglob("actor_pair.json"):
        try:
            raw = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if raw.get("model_key") == model and raw.get("split") == split:
            count += 1
    return count


def _action_actor_paths(model: str, split: str) -> list[Path]:
    root = PACKAGE_ROOT / "runs" / GENERATION / slug(model)
    paths: list[Path] = []
    for path in sorted(root.rglob("actor_action_branches.json")):
        raw = json.loads(path.read_text())
        if raw.get("model_key") == model and raw.get("split") == split:
            paths.append(path.resolve())
    return paths


def _validate_plan(freeze: Mapping[str, Any]) -> dict[str, Any]:
    catalog = verify_catalog(DEFAULT_CATALOG)
    dev_items = sorted(
        str(item["task_id"])
        for item in catalog["items"]
        if item.get("split") == "dev"
    )
    if len(dev_items) != EXPECTED_DEV_TASKS:
        raise ValueError(
            f"expected {EXPECTED_DEV_TASKS} catalog DEV tasks, found {len(dev_items)}"
        )
    source_counts = {
        model: _source_actor_count(model, "dev") for model in MODELS[:-1]
    }
    missing = {
        model: count
        for model, count in source_counts.items()
        if count != EXPECTED_DEV_TASKS
    }
    if missing:
        raise ValueError(f"legacy DEV source actors are incomplete: {missing}")
    existing = {
        model: len(_action_actor_paths(model, "dev")) for model in MODELS
    }
    return {
        "freeze_artifact_sha256": freeze["artifact_sha256"],
        "catalog_artifact_sha256": catalog["artifact_sha256"],
        "dev_task_count_per_model": EXPECTED_DEV_TASKS,
        "total_model_issue_runs": EXPECTED_DEV_TASKS * len(MODELS),
        "total_candidate_branches": EXPECTED_DEV_TASKS * len(MODELS) * 5,
        "legacy_source_actor_counts": source_counts,
        "existing_resumable_dev_actor_counts": existing,
        "model_order": list(MODELS),
        "test_accessed": False,
    }


def _actor_command(model: str, python: str) -> list[str]:
    if model == "mistral7b":
        return [
            python,
            "-m",
            "agentic_grounding_plan.live_agentic_v1.action_aware.unified_fit",
            "--model",
            model,
            "--split",
            "dev",
            "--catalog",
            str(DEFAULT_CATALOG),
            "--initial-root",
            str(PACKAGE_ROOT / "runs/lcpl_unified_initial_v1"),
            "--action-root",
            str(PACKAGE_ROOT / "runs" / GENERATION),
            "--model-manifest",
            str(PACKAGE_ROOT / "model_manifest.json"),
            "--model-preflight",
            str(PACKAGE_ROOT / "preflights" / f"{model}.json"),
            "--evidence-windows",
            "3",
            "--evidence-radius",
            "40",
            "--resume",
        ]
    return [
        python,
        "-m",
        "agentic_grounding_plan.live_agentic_v1.action_aware.runner",
        "--model",
        model,
        "--split",
        "dev",
        "--actor-root",
        str(PACKAGE_ROOT / "runs/lcpl_rank_matched_v4_modular"),
        "--catalog",
        str(DEFAULT_CATALOG),
        "--output-root",
        str(PACKAGE_ROOT / "runs" / GENERATION),
        "--model-manifest",
        str(PACKAGE_ROOT / "model_manifest.json"),
        "--model-preflight",
        str(PACKAGE_ROOT / "preflights" / f"{model}.json"),
        "--evidence-windows",
        "3",
        "--evidence-radius",
        "40",
        "--resume",
    ]


def _evaluate_and_audit(model: str, *, python: str) -> tuple[Path, Path]:
    actor_paths = _action_actor_paths(model, "dev")
    if len(actor_paths) != EXPECTED_DEV_TASKS:
        raise RuntimeError(
            f"{model}: expected {EXPECTED_DEV_TASKS} completed DEV actors, "
            f"found {len(actor_paths)}"
        )
    evaluation_root = PACKAGE_ROOT / "protected_evaluator" / GENERATION / "evaluations"
    private_root = PACKAGE_ROOT / "protected_evaluator/lcpl_fit_dev_rank_matched_v1"
    for path in actor_paths:
        evaluate_actor(
            path,
            private_root=private_root,
            output_root=evaluation_root,
            resume=True,
        )
    evaluations = _load_evaluations(
        evaluation_root,
        model=model,
        split="dev",
    )
    if len(evaluations) != EXPECTED_DEV_TASKS:
        raise RuntimeError(
            f"{model}: expected {EXPECTED_DEV_TASKS} DEV evaluations, "
            f"found {len(evaluations)}"
        )
    summary_path = (
        PACKAGE_ROOT
        / "analysis_outputs"
        / GENERATION
        / f"{model}_dev_summary.json"
    )
    write_sealed(summary_path, summarize(evaluations))
    audit_path = (
        PACKAGE_ROOT
        / "analysis_outputs"
        / GENERATION
        / f"{model}_dev_sufficiency_audit.json"
    )
    _run(
        [
            python,
            "-m",
            "agentic_grounding_plan.live_agentic_v1.scripts.audit_fit_sufficiency",
            "--actor-root",
            str(PACKAGE_ROOT / "runs" / GENERATION / slug(model)),
            "--context-root",
            str(private_root),
            "--model",
            model,
            "--split",
            "dev",
            "--expected-count",
            str(EXPECTED_DEV_TASKS),
            "--output",
            str(audit_path),
        ]
    )
    audit = verify_sealed(json.loads(audit_path.read_text()), schema=AUDIT_SCHEMA)
    if (
        audit.get("complete_expected_denominator") is not True
        or audit.get("records_with_structural_errors") != 0
        or audit.get("duplicate_task_count") != 0
        or audit.get("test_accessed") is not False
    ):
        raise RuntimeError(f"{model}: DEV sufficiency audit failed")
    return summary_path, audit_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--freeze", type=Path, default=DEFAULT_FREEZE)
    parser.add_argument("--state", type=Path, default=DEFAULT_STATE)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()

    freeze = _verify_fit_freeze(args.freeze)
    plan = _validate_plan(freeze)
    _event("validated_dev_plan", **plan)
    if args.plan_only:
        return

    completed: list[str] = []
    outputs: dict[str, Any] = {}
    _write_state(
        args.state,
        status="queued",
        freeze_artifact_sha256=freeze["artifact_sha256"],
        plan=plan,
        completed_models=completed,
        current_model=None,
        dev_accessed=False,
    )
    try:
        for model in MODELS:
            _write_state(
                args.state,
                status="collecting_dev_actors",
                freeze_artifact_sha256=freeze["artifact_sha256"],
                plan=plan,
                completed_models=completed,
                current_model=model,
                outputs=outputs,
                dev_accessed=bool(completed),
            )
            _run(_actor_command(model, args.python))
            _write_state(
                args.state,
                status="evaluating_and_auditing_dev",
                freeze_artifact_sha256=freeze["artifact_sha256"],
                plan=plan,
                completed_models=completed,
                current_model=model,
                outputs=outputs,
                dev_accessed=True,
            )
            summary, audit = _evaluate_and_audit(model, python=args.python)
            outputs[model] = {
                "summary": str(summary),
                "audit": str(audit),
            }
            completed.append(model)
            _event(
                "model_dev_complete",
                model=model,
                completed_models=completed,
                summary=str(summary),
                audit=str(audit),
            )
        _write_state(
            args.state,
            status="dev_collection_complete_waiting_for_frozen_analysis",
            freeze_artifact_sha256=freeze["artifact_sha256"],
            plan=plan,
            completed_models=completed,
            current_model=None,
            outputs=outputs,
            dev_accessed=True,
        )
        _event("five_model_dev_collection_complete", models=completed)
    except BaseException as exc:
        _write_state(
            args.state,
            status="failed",
            freeze_artifact_sha256=freeze["artifact_sha256"],
            plan=plan,
            completed_models=completed,
            current_model=(MODELS[len(completed)] if len(completed) < len(MODELS) else None),
            outputs=outputs,
            dev_accessed=bool(completed) or bool(outputs),
            error_type=type(exc).__name__,
            error=str(exc),
            traceback=traceback.format_exc(),
        )
        raise


if __name__ == "__main__":
    main()
