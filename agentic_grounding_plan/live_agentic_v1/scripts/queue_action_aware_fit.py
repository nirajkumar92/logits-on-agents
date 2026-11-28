#!/usr/bin/env python3
"""Run the audited action-aware FIT queue without opening DEV or TEST.

The queue can wait for an already-running actor process, resumes each model's
FIT run, evaluates and summarizes it, and advances only after the saved FIT
artifacts pass the frozen-policy sufficiency gate.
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
from typing import Any, Mapping, Sequence

from ..core.artifacts import slug, verify_sealed, write_json
from .audit_fit_sufficiency import AUDIT_SCHEMA
from .run_action_aware_fit import GENERATION, MODELS, PACKAGE_ROOT, WORKSPACE_ROOT


DEFAULT_MODELS = (
    "gemma3-1b",
    "gemma2-2b",
    "gemma3-4b",
    "ministral3-3b",
)


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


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


def _process_exists(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _wait_for_process(pid: int, poll_seconds: int) -> None:
    print(
        json.dumps(
            {"event": "waiting_for_existing_fit", "at": _timestamp(), "pid": pid},
            sort_keys=True,
        ),
        flush=True,
    )
    next_heartbeat = time.monotonic()
    while _process_exists(pid):
        now = time.monotonic()
        if now >= next_heartbeat:
            print(
                json.dumps(
                    {"event": "existing_fit_still_running", "at": _timestamp(), "pid": pid},
                    sort_keys=True,
                ),
                flush=True,
            )
            next_heartbeat = now + 600
        time.sleep(poll_seconds)
    print(
        json.dumps(
            {"event": "existing_fit_finished", "at": _timestamp(), "pid": pid},
            sort_keys=True,
        ),
        flush=True,
    )


def _load_audit(path: Path) -> Mapping[str, Any]:
    return verify_sealed(json.loads(path.read_text()), schema=AUDIT_SCHEMA)


def _audit_model(
    model: str,
    *,
    python: str,
    generation: str,
    expected_count: int,
) -> Path:
    actor_root = PACKAGE_ROOT / "runs" / generation / slug(model)
    output = (
        PACKAGE_ROOT
        / "analysis_outputs"
        / generation
        / f"{model}_fit_sufficiency_audit.json"
    )
    _run(
        [
            python,
            "-m",
            "agentic_grounding_plan.live_agentic_v1.scripts.audit_fit_sufficiency",
            "--actor-root",
            str(actor_root),
            "--context-root",
            str(PACKAGE_ROOT / "protected_evaluator" / "lcpl_fit_dev_rank_matched_v1"),
            "--model",
            model,
            "--split",
            "fit",
            "--expected-count",
            str(expected_count),
            "--output",
            str(output),
        ]
    )
    audit = _load_audit(output)
    profiles = audit["profiles"]
    required = {
        "complete_expected_denominator": audit["complete_expected_denominator"],
        "no_duplicates": audit["duplicate_task_count"] == 0,
        "no_structural_errors": audit["records_with_structural_errors"] == 0,
        "decision_reliability": profiles["decision_reliability"][
            "saved_features_sufficient"
        ],
        "one_step_information_value": profiles[
            "one_step_information_value_and_candidate_selection"
        ]["saved_features_sufficient"],
        "frozen_sequential_transfer": profiles[
            "live_sequential_frozen_policy_transfer"
        ]["fit_data_sufficient"],
        "test_untouched": not audit["test_accessed"],
    }
    failed = [name for name, passed in required.items() if not passed]
    if failed:
        raise RuntimeError(
            f"FIT sufficiency gate failed for {model}: {', '.join(failed)}"
        )
    print(
        json.dumps(
            {
                "event": "fit_sufficiency_gate_passed",
                "at": _timestamp(),
                "model": model,
                "observed_issue_count": audit["observed_issue_count"],
                "audit": str(output),
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return output


def _write_state(path: Path, **values: Any) -> None:
    body = {"updated_at": _timestamp(), **values}
    write_json(path, body)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait-pid", type=int)
    parser.add_argument("--poll-seconds", type=int, default=30)
    parser.add_argument("--model", action="append", choices=MODELS)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--generation", default=GENERATION)
    parser.add_argument("--expected-count", type=int, default=90)
    parser.add_argument(
        "--state",
        type=Path,
        default=PACKAGE_ROOT / "runs" / "logs" / "action_aware_fit_queue_state.json",
    )
    args = parser.parse_args()
    if args.poll_seconds <= 0 or args.expected_count <= 0:
        raise ValueError("poll seconds and expected count must be positive")
    models = tuple(args.model) if args.model else DEFAULT_MODELS
    _write_state(
        args.state,
        status="queued",
        models=list(models),
        completed_models=[],
        current_model=None,
        wait_pid=args.wait_pid,
        test_accessed=False,
    )
    if args.wait_pid is not None:
        _wait_for_process(args.wait_pid, args.poll_seconds)

    completed: list[str] = []
    for model in models:
        _write_state(
            args.state,
            status="running",
            models=list(models),
            completed_models=completed,
            current_model=model,
            wait_pid=None,
            test_accessed=False,
        )
        _run(
            [
                args.python,
                "-m",
                "agentic_grounding_plan.live_agentic_v1.scripts.run_action_aware_fit",
                "--model",
                model,
                "--python",
                args.python,
                "--generation",
                args.generation,
            ]
        )
        _audit_model(
            model,
            python=args.python,
            generation=args.generation,
            expected_count=args.expected_count,
        )
        completed.append(model)

    _write_state(
        args.state,
        status="completed",
        models=list(models),
        completed_models=completed,
        current_model=None,
        wait_pid=None,
        test_accessed=False,
    )
    print(
        json.dumps(
            {"event": "fit_queue_completed", "at": _timestamp(), "models": completed},
            sort_keys=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
