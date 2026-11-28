#!/usr/bin/env python3
"""Resume the leakage-safe per-model FIT -> calibration -> DEV pipeline.

This orchestrator has deliberately no TEST command.  It runs each model
sequentially so Apple unified memory is released between model processes.  A
failed FIT gate writes the protocol's stop receipt without opening DEV.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
from typing import Sequence


PACKAGE_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = PACKAGE_ROOT.parents[1]
MODEL_KEYS = (
    "gemma3-1b",
    "gemma2-2b",
    "gemma3-4b",
    "ministral3-3b",
    "mistral7b",
)
STRATUM = "private_gold_conditioned_strict_production_rank_type_matched_v1"
GENERATION = "lcpl_rank_matched_v4_modular"


def _run(command: Sequence[str]) -> None:
    print(json.dumps({"command": list(command)}, sort_keys=True), flush=True)
    subprocess.run(list(command), cwd=WORKSPACE_ROOT, check=True)


def _common_paths(generation: str) -> dict[str, Path]:
    return {
        "catalog": PACKAGE_ROOT
        / "manifests"
        / "lcpl_fit_dev_rank_matched_catalog_v1.json",
        "actor_root": PACKAGE_ROOT / "runs" / generation,
        "private_root": PACKAGE_ROOT
        / "protected_evaluator"
        / "lcpl_fit_dev_rank_matched_v1",
        "evaluation_root": PACKAGE_ROOT
        / "protected_evaluator"
        / generation
        / "evaluations",
        "calibration_root": PACKAGE_ROOT / "calibration_outputs" / generation,
        "manifest": PACKAGE_ROOT / "model_manifest.json",
    }


def run_model(model_key: str, *, generation: str, python: str) -> None:
    paths = _common_paths(generation)
    preflight = PACKAGE_ROOT / "preflights" / f"{model_key}.json"
    actor_base = [
        python,
        "-m",
        "agentic_grounding_plan.live_agentic_v1.runtime.formal_runner",
        "--model",
        model_key,
        "--catalog",
        str(paths["catalog"]),
        "--output-root",
        str(paths["actor_root"]),
        "--model-manifest",
        str(paths["manifest"]),
        "--model-preflight",
        str(preflight),
        "--resume",
    ]
    _run(actor_base + ["--split", "fit"])
    evaluator = [
        python,
        "-m",
        "agentic_grounding_plan.live_agentic_v1.evaluation.formal",
        "--batch-actor-root",
        str(paths["actor_root"]),
        "--private-root",
        str(paths["private_root"]),
        "--batch-output-root",
        str(paths["evaluation_root"]),
        "--resume",
    ]
    _run(evaluator)
    fit_dir = paths["calibration_root"] / model_key / "fit"
    calibration_inputs = [
        "--catalog",
        str(paths["catalog"]),
        "--actor-root",
        str(paths["actor_root"]),
        "--evaluation-root",
        str(paths["evaluation_root"]),
        "--diagnostics-root",
        str(paths["private_root"]),
    ]
    _run(
        [
            python,
            "-m",
            "agentic_grounding_plan.live_agentic_v1.calibration.pipeline",
            "fit",
            *calibration_inputs,
            "--model",
            model_key,
            "--stratum",
            STRATUM,
            "--output-dir",
            str(fit_dir),
        ]
    )
    _run(
        [
            python,
            "-m",
            "agentic_grounding_plan.live_agentic_v1.calibration.stability",
            *calibration_inputs,
            "--model",
            model_key,
            "--stratum",
            STRATUM,
            "--fit-dir",
            str(fit_dir),
            "--output",
            str(paths["calibration_root"] / model_key / "fit_stability.json"),
        ]
    )
    grids = json.loads((fit_dir / "threshold_grids.json").read_text())
    if grids.get("status") == "available":
        _run(actor_base + ["--split", "dev"])
        _run(evaluator)
    _run(
        [
            python,
            "-m",
            "agentic_grounding_plan.live_agentic_v1.calibration.pipeline",
            "dev",
            *calibration_inputs,
            "--fit-dir",
            str(fit_dir),
            "--output-dir",
            str(paths["calibration_root"] / model_key / "dev"),
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", action="append", choices=MODEL_KEYS)
    parser.add_argument("--generation", default=GENERATION)
    parser.add_argument("--python", default=sys.executable)
    args = parser.parse_args()
    models = tuple(args.model) if args.model else MODEL_KEYS
    for model_key in models:
        run_model(model_key, generation=args.generation, python=args.python)


if __name__ == "__main__":
    main()
