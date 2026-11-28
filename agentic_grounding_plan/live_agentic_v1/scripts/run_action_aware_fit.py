#!/usr/bin/env python3
"""Resume the all-model action-aware FIT expansion; never opens DEV or TEST."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
from typing import Sequence


PACKAGE_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = PACKAGE_ROOT.parents[1]
MODELS = (
    "gemma3-1b",
    "gemma2-2b",
    "gemma3-4b",
    "ministral3-3b",
    "mistral7b",
)
GENERATION = "lcpl_action_aware_v2_multiwindow"


def _run(command: Sequence[str]) -> None:
    print(json.dumps({"command": list(command)}, sort_keys=True), flush=True)
    subprocess.run(list(command), cwd=WORKSPACE_ROOT, check=True)


def run_model(model: str, *, python: str, generation: str) -> None:
    actor_root = PACKAGE_ROOT / "runs" / generation
    evaluation_root = (
        PACKAGE_ROOT / "protected_evaluator" / generation / "evaluations"
    )
    summary_path = (
        PACKAGE_ROOT
        / "analysis_outputs"
        / generation
        / f"{model}_fit_summary.json"
    )
    _run(
        [
            python,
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
            str(actor_root),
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
    )
    _run(
        [
            python,
            "-m",
            "agentic_grounding_plan.live_agentic_v1.action_aware.evaluation",
            "evaluate",
            "--actor-root",
            str(actor_root),
            "--private-root",
            str(
                PACKAGE_ROOT
                / "protected_evaluator"
                / "lcpl_fit_dev_rank_matched_v1"
            ),
            "--output-root",
            str(evaluation_root),
            "--resume",
        ]
    )
    _run(
        [
            python,
            "-m",
            "agentic_grounding_plan.live_agentic_v1.action_aware.evaluation",
            "summarize",
            "--evaluation-root",
            str(evaluation_root),
            "--model",
            model,
            "--split",
            "fit",
            "--output",
            str(summary_path),
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", action="append", choices=MODELS)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--generation", default=GENERATION)
    args = parser.parse_args()
    models = tuple(args.model) if args.model else MODELS
    for model in models:
        run_model(model, python=args.python, generation=args.generation)


if __name__ == "__main__":
    main()
