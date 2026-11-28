#!/usr/bin/env python3
"""Execute the all-model locked TEST study after the one-way FIT/DEV freeze.

The script has no fitting or selection path.  It refuses to do anything
without explicit TEST authorization, constructs the one-way study freeze from
all five completed per-model FIT/DEV bundles, then materializes the actor-safe
TEST catalog before launching model processes sequentially.  Each process
exits before the next model is loaded so Apple unified memory is released.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
from typing import Any, Mapping, Sequence

try:
    from ..harness.decision_menu import RANK_MATCHED_MENU_CONSTRUCTION
    from ..test_protocol.catalog import build_locked_test_catalog
    from ..test_protocol.freeze import create_study_freeze, verify_study_freeze
except ImportError:  # pragma: no cover - direct package-root discovery
    from agentic_grounding_plan.live_agentic_v1.harness.decision_menu import (
        RANK_MATCHED_MENU_CONSTRUCTION,
    )
    from agentic_grounding_plan.live_agentic_v1.test_protocol.catalog import (
        build_locked_test_catalog,
    )
    from agentic_grounding_plan.live_agentic_v1.test_protocol.freeze import (
        create_study_freeze,
        verify_study_freeze,
    )


PACKAGE_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = PACKAGE_ROOT.parents[1]
MODEL_KEYS = (
    "gemma3-1b",
    "gemma2-2b",
    "gemma3-4b",
    "ministral3-3b",
    "mistral7b",
)


def _run(command: Sequence[str]) -> None:
    print(json.dumps({"command": list(command)}, sort_keys=True), flush=True)
    subprocess.run(list(command), cwd=WORKSPACE_ROOT, check=True)


def controller_inputs(calibration_root: Path) -> dict[str, dict[str, Path]]:
    """Return the exact all-model FIT/DEV paths consumed by the freeze."""

    root = Path(calibration_root).resolve()
    return {
        model_key: {
            "fit_dir": root / model_key / "fit",
            "dev_selection_path": (
                root / model_key / "dev" / "dev_controller_selection.json"
            ),
        }
        for model_key in MODEL_KEYS
    }


def run_study(
    *,
    python: str,
    model_manifest: Path,
    calibration_root: Path,
    locked_test_plan: Path,
    private_metadata: Path,
    public_menu_root: Path,
    diagnostics_root: Path,
    private_root: Path,
    study_freeze: Path,
    catalog: Path,
    run_root: Path,
    evaluation_root: Path,
    analysis_output: Path,
    reporting_dir: Path,
    resume: bool,
) -> Mapping[str, Any]:
    inputs = controller_inputs(calibration_root)
    freeze = create_study_freeze(
        model_manifest_path=model_manifest,
        locked_test_plan_path=locked_test_plan,
        controller_inputs=inputs,
        stratum=RANK_MATCHED_MENU_CONSTRUCTION,
        output_path=study_freeze,
    )
    verified = verify_study_freeze(
        study_freeze,
        locked_test_plan_path=locked_test_plan,
        require_current_code=True,
    )
    if verified["artifact_sha256"] != freeze["artifact_sha256"]:
        raise RuntimeError("newly created TEST freeze cannot be reproduced")
    built_catalog, _ = build_locked_test_catalog(
        study_freeze_path=study_freeze,
        locked_test_plan_path=locked_test_plan,
        private_metadata_path=private_metadata,
        public_menu_root=public_menu_root,
        private_root=private_root,
        catalog_path=catalog,
    )

    resume_flag = ["--resume"] if resume else []
    for model_key in MODEL_KEYS:
        _run(
            [
                python,
                "-m",
                "agentic_grounding_plan.live_agentic_v1.runtime.locked_test_runner",
                "--allow-locked-test-execution",
                "--model",
                model_key,
                "--study-freeze",
                str(Path(study_freeze).resolve()),
                "--catalog",
                str(Path(catalog).resolve()),
                "--locked-test-plan",
                str(Path(locked_test_plan).resolve()),
                "--diagnostics-root",
                str(Path(diagnostics_root).resolve()),
                "--output-root",
                str(Path(run_root).resolve()),
                "--model-manifest",
                str(Path(model_manifest).resolve()),
                "--model-preflight",
                str((PACKAGE_ROOT / "preflights" / f"{model_key}.json").resolve()),
                *resume_flag,
            ]
        )
        _run(
            [
                python,
                "-m",
                "agentic_grounding_plan.live_agentic_v1.evaluation.locked_test",
                "--batch-run-root",
                str(Path(run_root).resolve()),
                "--private-root",
                str(Path(private_root).resolve()),
                "--study-freeze",
                str(Path(study_freeze).resolve()),
                "--catalog",
                str(Path(catalog).resolve()),
                "--locked-test-plan",
                str(Path(locked_test_plan).resolve()),
                "--output-root",
                str(Path(evaluation_root).resolve()),
                "--model",
                model_key,
                *resume_flag,
            ]
        )

    _run(
        [
            python,
            "-m",
            "agentic_grounding_plan.live_agentic_v1.analysis.locked_test",
            "--evaluation-root",
            str(Path(evaluation_root).resolve()),
            "--study-freeze",
            str(Path(study_freeze).resolve()),
            "--catalog",
            str(Path(catalog).resolve()),
            "--locked-test-plan",
            str(Path(locked_test_plan).resolve()),
            "--output",
            str(Path(analysis_output).resolve()),
            *resume_flag,
        ]
    )
    _run(
        [
            python,
            "-m",
            "agentic_grounding_plan.live_agentic_v1.analysis.reporting",
            "--analysis",
            str(Path(analysis_output).resolve()),
            "--output-dir",
            str(Path(reporting_dir).resolve()),
            *resume_flag,
        ]
    )
    return {
        "study_freeze_artifact_sha256": freeze["artifact_sha256"],
        "catalog_artifact_sha256": built_catalog["artifact_sha256"],
        "model_keys": list(MODEL_KEYS),
        "analysis_output": str(Path(analysis_output).resolve()),
        "reporting_dir": str(Path(reporting_dir).resolve()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-locked-test-execution", action="store_true")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--model-manifest", type=Path, required=True)
    parser.add_argument("--calibration-root", type=Path, required=True)
    parser.add_argument("--locked-test-plan", type=Path, required=True)
    parser.add_argument("--private-metadata", type=Path, required=True)
    parser.add_argument("--public-menu-root", type=Path, required=True)
    parser.add_argument("--diagnostics-root", type=Path, required=True)
    parser.add_argument("--private-root", type=Path, required=True)
    parser.add_argument("--study-freeze", type=Path, required=True)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--evaluation-root", type=Path, required=True)
    parser.add_argument("--analysis-output", type=Path, required=True)
    parser.add_argument("--reporting-dir", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not args.allow_locked_test_execution:
        raise PermissionError(
            "all-model locked TEST execution requires explicit authorization"
        )
    result = run_study(
        python=args.python,
        model_manifest=args.model_manifest,
        calibration_root=args.calibration_root,
        locked_test_plan=args.locked_test_plan,
        private_metadata=args.private_metadata,
        public_menu_root=args.public_menu_root,
        diagnostics_root=args.diagnostics_root,
        private_root=args.private_root,
        study_freeze=args.study_freeze,
        catalog=args.catalog,
        run_root=args.run_root,
        evaluation_root=args.evaluation_root,
        analysis_output=args.analysis_output,
        reporting_dir=args.reporting_dir,
        resume=args.resume,
    )
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
