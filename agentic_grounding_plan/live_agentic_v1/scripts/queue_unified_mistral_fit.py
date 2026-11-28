#!/usr/bin/env python3
"""Wait for the first-four queue, then run one unified Mistral-7B FIT pass.

The queue intentionally stops after FIT evaluation and the sufficiency gate.
It never opens DEV or TEST.  DEV is run once only after FIT-only calibration
and controller construction have been frozen.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Sequence

from ..core.artifacts import slug, write_json


PACKAGE_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = PACKAGE_ROOT.parents[1]
MODEL = "mistral7b"
GENERATION = "lcpl_action_aware_v2_multiwindow"


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _state(path: Path, **values: Any) -> None:
    write_json(path, {"updated_at": _timestamp(), **values})


def _run(command: Sequence[str]) -> None:
    print(
        json.dumps(
            {"event": "command_started", "at": _timestamp(), "command": list(command)},
            sort_keys=True,
        ),
        flush=True,
    )
    subprocess.run(list(command), cwd=WORKSPACE_ROOT, check=True)
    print(
        json.dumps(
            {"event": "command_completed", "at": _timestamp(), "command": list(command)},
            sort_keys=True,
        ),
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait-pid", type=int, required=True)
    parser.add_argument("--poll-seconds", type=int, default=30)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument(
        "--state",
        type=Path,
        default=PACKAGE_ROOT / "runs" / "logs" / "unified_mistral7b_fit_queue_state.json",
    )
    args = parser.parse_args()
    if args.wait_pid <= 0 or args.poll_seconds <= 0:
        raise ValueError("wait PID and poll interval must be positive")
    common = {
        "model": MODEL,
        "split": "fit",
        "expected_count": 90,
        "legacy_fit_scheduled": False,
        "unified_initial_plus_all_candidates": True,
        "typed_need_source_combined_probabilities": True,
        "dev_accessed": False,
        "test_accessed": False,
    }
    _state(args.state, status="queued", wait_pid=args.wait_pid, **common)
    print(
        json.dumps(
            {"event": "waiting_for_first_four_fit", "at": _timestamp(), "pid": args.wait_pid},
            sort_keys=True,
        ),
        flush=True,
    )
    next_heartbeat = time.monotonic()
    while _alive(args.wait_pid):
        now = time.monotonic()
        if now >= next_heartbeat:
            print(
                json.dumps(
                    {"event": "first_four_fit_still_running", "at": _timestamp(), "pid": args.wait_pid},
                    sort_keys=True,
                ),
                flush=True,
            )
            next_heartbeat = now + 600
        time.sleep(args.poll_seconds)

    _state(args.state, status="running_unified_fit", wait_pid=None, **common)
    initial_root = PACKAGE_ROOT / "runs" / "lcpl_unified_initial_v1"
    action_root = PACKAGE_ROOT / "runs" / GENERATION
    evaluation_root = (
        PACKAGE_ROOT / "protected_evaluator" / GENERATION / "evaluations"
    )
    summary = (
        PACKAGE_ROOT / "analysis_outputs" / GENERATION / f"{MODEL}_fit_summary.json"
    )
    audit = (
        PACKAGE_ROOT
        / "analysis_outputs"
        / GENERATION
        / f"{MODEL}_fit_sufficiency_audit.json"
    )
    _run(
        [
            args.python,
            "-m",
            "agentic_grounding_plan.live_agentic_v1.action_aware.unified_fit",
            "--model",
            MODEL,
            "--split",
            "fit",
            "--initial-root",
            str(initial_root),
            "--action-root",
            str(action_root),
            "--resume",
        ]
    )
    _state(args.state, status="evaluating_fit", wait_pid=None, **common)
    _run(
        [
            args.python,
            "-m",
            "agentic_grounding_plan.live_agentic_v1.action_aware.evaluation",
            "evaluate",
            "--actor-root",
            str(action_root),
            "--private-root",
            str(PACKAGE_ROOT / "protected_evaluator" / "lcpl_fit_dev_rank_matched_v1"),
            "--output-root",
            str(evaluation_root),
            "--resume",
        ]
    )
    _run(
        [
            args.python,
            "-m",
            "agentic_grounding_plan.live_agentic_v1.action_aware.evaluation",
            "summarize",
            "--evaluation-root",
            str(evaluation_root),
            "--model",
            MODEL,
            "--split",
            "fit",
            "--output",
            str(summary),
        ]
    )
    _run(
        [
            args.python,
            "-m",
            "agentic_grounding_plan.live_agentic_v1.scripts.audit_fit_sufficiency",
            "--actor-root",
            str(action_root / slug(MODEL)),
            "--context-root",
            str(PACKAGE_ROOT / "protected_evaluator" / "lcpl_fit_dev_rank_matched_v1"),
            "--model",
            MODEL,
            "--split",
            "fit",
            "--expected-count",
            "90",
            "--output",
            str(audit),
        ]
    )
    _state(
        args.state,
        status="fit_complete_waiting_for_fit_only_calibration",
        wait_pid=None,
        summary=str(summary),
        sufficiency_audit=str(audit),
        **common,
    )
    print(
        json.dumps(
            {
                "event": "unified_mistral7b_fit_completed",
                "at": _timestamp(),
                "summary": str(summary),
                "sufficiency_audit": str(audit),
                "dev_accessed": False,
                "test_accessed": False,
            },
            sort_keys=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
