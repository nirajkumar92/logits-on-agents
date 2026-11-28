#!/usr/bin/env python3
"""Run, protectively score, analyze, and report the Gemma 3 1B placebo ablation."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys


PACKAGE_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = PACKAGE_ROOT.parents[1]


def run(module: str, *arguments: str) -> None:
    command = [sys.executable, "-m", module, *arguments]
    print(json.dumps({"command": command}, sort_keys=True), flush=True)
    subprocess.run(command, cwd=WORKSPACE_ROOT, check=True)


def main() -> None:
    run(
        "agentic_grounding_plan.live_agentic_v1.runtime.placebo_ablation_runner",
        "--model",
        "gemma3-1b",
        "--split",
        "dev",
        "--resume",
    )
    run(
        "agentic_grounding_plan.live_agentic_v1.evaluation.placebo_ablation",
        "--model",
        "gemma3-1b",
        "--split",
        "dev",
        "--resume",
    )
    run("agentic_grounding_plan.live_agentic_v1.analysis.placebo_ablation")
    run("agentic_grounding_plan.live_agentic_v1.analysis.placebo_ablation_reporting")


if __name__ == "__main__":
    main()
