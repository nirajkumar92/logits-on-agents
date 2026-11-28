#!/usr/bin/env python3
"""Pause an action-aware runner at a sealed-count gate and evaluate that subset."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from ..action_aware.runner import SCHEMA as ACTOR_SCHEMA
from ..core.artifacts import file_sha256, slug, verify_sealed, write_sealed


PACKAGE_ROOT = Path(__file__).resolve().parent.parent
RECEIPT_SCHEMA = "lcpl-action-aware-stage-gate-v1"


def _command(pid: int) -> str:
    result = subprocess.run(
        ["ps", "-p", str(pid), "-o", "command="],
        check=False,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _state(pid: int) -> str:
    result = subprocess.run(
        ["ps", "-p", str(pid), "-o", "state="],
        check=False,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _completed(model_root: Path) -> list[Path]:
    return sorted(model_root.rglob("actor_action_branches.json"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pid", type=int, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--split", default="fit", choices=("fit", "dev"))
    parser.add_argument("--target", type=int, required=True)
    parser.add_argument("--actor-root", type=Path, required=True)
    parser.add_argument("--private-root", type=Path, required=True)
    parser.add_argument("--evaluation-root", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--poll-seconds", type=float, default=2.0)
    parser.add_argument(
        "--expected-command-fragment", default="action_aware.runner"
    )
    args = parser.parse_args()
    if args.pid <= 0 or args.target <= 0 or args.poll_seconds <= 0:
        raise ValueError("PID, target, and poll interval must be positive")
    model_root = args.actor_root / slug(args.model)
    while True:
        command = _command(args.pid)
        if not command:
            raise RuntimeError("watched action-aware runner exited before the gate")
        if args.expected_command_fragment not in command:
            raise RuntimeError("watched PID no longer belongs to the expected runner")
        completed = _completed(model_root)
        if len(completed) >= args.target:
            break
        time.sleep(args.poll_seconds)

    os.kill(args.pid, signal.SIGSTOP)
    time.sleep(0.5)
    state = _state(args.pid)
    if "T" not in state:
        raise RuntimeError(f"runner did not enter a stopped state: {state!r}")
    completed = _completed(model_root)
    verified: list[dict[str, str]] = []
    for path in completed:
        payload = verify_sealed(json.loads(path.read_text()), schema=ACTOR_SCHEMA)
        if payload.get("model_key") != args.model or payload.get("split") != args.split:
            raise ValueError("stage-gate actor has the wrong model or split")
        verified.append(
            {
                "task_id": str(payload["task_id"]),
                "artifact_sha256": str(payload["artifact_sha256"]),
                "file_sha256": file_sha256(path),
            }
        )
    if len(verified) < args.target:
        raise RuntimeError("sealed artifact count fell below the requested gate")

    subprocess.run(
        [
            sys.executable,
            "-m",
            "agentic_grounding_plan.live_agentic_v1.action_aware.evaluation",
            "evaluate",
            "--actor-root",
            str(args.actor_root),
            "--private-root",
            str(args.private_root),
            "--output-root",
            str(args.evaluation_root),
            "--resume",
        ],
        cwd=PACKAGE_ROOT.parents[1],
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            "-m",
            "agentic_grounding_plan.live_agentic_v1.action_aware.evaluation",
            "summarize",
            "--evaluation-root",
            str(args.evaluation_root),
            "--model",
            args.model,
            "--split",
            args.split,
            "--output",
            str(args.summary),
        ],
        cwd=PACKAGE_ROOT.parents[1],
        check=True,
    )
    body = {
        "schema_version": RECEIPT_SCHEMA,
        "artifact_type": "paused_action_aware_fit_stage_gate",
        "status": "paused_for_method_review",
        "model_key": args.model,
        "split": args.split,
        "target_completed_tasks": args.target,
        "observed_completed_tasks": len(verified),
        "runner_pid": args.pid,
        "runner_state_after_signal": state,
        "runner_command": _command(args.pid),
        "completed_actor_receipts": verified,
        "evaluation_root": str(args.evaluation_root.resolve()),
        "summary_path": str(args.summary.resolve()),
        "summary_file_sha256": file_sha256(args.summary),
        "test_accessed": False,
        "next_step": "review FIT mechanism and method comparison before SIGCONT",
    }
    result = write_sealed(args.receipt, body)
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
