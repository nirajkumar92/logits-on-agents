#!/usr/bin/env python3
"""Run and evaluate one frozen action-aware FIT stage sample."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

from ..core.artifacts import verify_sealed
from .build_action_stage_sample import SCHEMA


PACKAGE_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = PACKAGE_ROOT.parents[1]


def _run(command: list[str]) -> None:
    print(json.dumps({"command": command}, sort_keys=True), flush=True)
    subprocess.run(command, cwd=WORKSPACE_ROOT, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", type=Path, required=True)
    parser.add_argument("--actor-root", type=Path, required=True)
    parser.add_argument("--evaluation-root", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    args = parser.parse_args()
    sample = verify_sealed(json.loads(args.sample.read_text()), schema=SCHEMA)
    if sample.get("status") != "frozen_before_additional_stage_runs":
        raise ValueError("stage sample is not frozen")
    model = str(sample["model_key"])
    task_ids = [str(row["task_id"]) for row in sample["tasks"]]
    if len(task_ids) != sample["task_count"] or len(set(task_ids)) != len(task_ids):
        raise ValueError("stage sample task list is malformed")
    runner = [
        sys.executable,
        "-m",
        "agentic_grounding_plan.live_agentic_v1.action_aware.runner",
        "--model",
        model,
        "--split",
        "fit",
        "--actor-root",
        str(PACKAGE_ROOT / "runs" / "lcpl_rank_matched_v4_modular"),
        "--catalog",
        str(PACKAGE_ROOT / "manifests" / "lcpl_fit_dev_rank_matched_catalog_v1.json"),
        "--output-root",
        str(args.actor_root),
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
    for task_id in task_ids:
        runner.extend(("--task-id", task_id))
    _run(runner)
    _run(
        [
            sys.executable,
            "-m",
            "agentic_grounding_plan.live_agentic_v1.action_aware.evaluation",
            "evaluate",
            "--actor-root",
            str(args.actor_root),
            "--private-root",
            str(PACKAGE_ROOT / "protected_evaluator" / "lcpl_fit_dev_rank_matched_v1"),
            "--output-root",
            str(args.evaluation_root),
            "--resume",
        ]
    )
    summary = [
        sys.executable,
        "-m",
        "agentic_grounding_plan.live_agentic_v1.action_aware.evaluation",
        "summarize",
        "--evaluation-root",
        str(args.evaluation_root),
        "--model",
        model,
        "--split",
        "fit",
        "--output",
        str(args.summary),
    ]
    for task_id in task_ids:
        summary.extend(("--task-id", task_id))
    _run(summary)


if __name__ == "__main__":
    main()
