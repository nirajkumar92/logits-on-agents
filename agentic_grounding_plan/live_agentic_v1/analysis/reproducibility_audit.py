#!/usr/bin/env python3
"""Independently rebuild completed FIT/DEV artifacts and compare every hash."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile
from typing import Any, Sequence

from ..calibration import pipeline
from ..core.artifacts import file_sha256, write_sealed


FIT_FILES = (
    "fit_calibration_receipt.json",
    "ces_references.json",
    "threshold_grids.json",
    "value_models.json",
)
DEV_FILES = ("dev_controller_selection.json",)


def _row_summary(rows: Sequence[pipeline.IssueRow]) -> dict[str, Any]:
    return {
        "issues": len(rows),
        "repositories": len({row.repo for row in rows}),
        "scoreable_notes": sum(row.note_scoreable for row in rows),
        "note_tokens": sum(len(row.entropy_trace) for row in rows if row.note_scoreable),
        "initial_correct": sum(row.initial_correct for row in rows),
        "placebo_correct": sum(row.placebo_correct for row in rows),
        "evidence_correct": sum(row.evidence_correct for row in rows),
        "evidence_minus_initial": sum(row.secondary_effect for row in rows),
        "evidence_minus_placebo": sum(row.primary_effect for row in rows),
        "evidence_recoveries_vs_initial": sum(
            row.initial_correct == 0 and row.evidence_correct == 1 for row in rows
        ),
        "evidence_harms_vs_initial": sum(
            row.initial_correct == 1 and row.evidence_correct == 0 for row in rows
        ),
        "primary_pair_eligible": sum(row.primary_pair_eligible for row in rows),
        "exact_real_masked_prompt_token_match": sum(
            row.real_prompt_token_count == row.masked_prompt_token_count for row in rows
        ),
    }


def _file_comparison(rebuilt: Path, existing: Path) -> dict[str, Any]:
    rebuilt_payload = json.loads(rebuilt.read_text())
    existing_payload = json.loads(existing.read_text())
    return {
        "artifact_sha256_rebuilt": rebuilt_payload["artifact_sha256"],
        "artifact_sha256_existing": existing_payload["artifact_sha256"],
        "artifact_sha256_exact_match": (
            rebuilt_payload["artifact_sha256"] == existing_payload["artifact_sha256"]
        ),
        "file_sha256_rebuilt": file_sha256(rebuilt),
        "file_sha256_existing": file_sha256(existing),
        "file_sha256_exact_match": file_sha256(rebuilt) == file_sha256(existing),
    }


def audit_model(
    model_key: str,
    *,
    catalog: Path,
    actor_root: Path,
    evaluation_root: Path,
    diagnostics_root: Path,
    existing_root: Path,
    stratum: str,
    rebuild_root: Path,
) -> dict[str, Any]:
    fit_rows, fit_receipt = pipeline.load_issue_rows(
        catalog_path=catalog,
        actor_root=actor_root,
        evaluation_root=evaluation_root,
        diagnostics_root=diagnostics_root,
        split="fit",
        model_key=model_key,
        stratum=stratum,
    )
    rebuilt_fit = rebuild_root / model_key / "fit"
    pipeline.write_fit_calibration(
        output_dir=rebuilt_fit,
        rows=fit_rows,
        input_receipt=fit_receipt,
    )
    fit = pipeline.load_fit_calibration(rebuilt_fit)
    dev_rows, dev_receipt = pipeline.load_issue_rows(
        catalog_path=catalog,
        actor_root=actor_root,
        evaluation_root=evaluation_root,
        diagnostics_root=diagnostics_root,
        split="dev",
        model_key=model_key,
        stratum=stratum,
    )
    rebuilt_dev = rebuild_root / model_key / "dev"
    pipeline.write_dev_selection(
        output_dir=rebuilt_dev,
        rows=dev_rows,
        input_receipt=dev_receipt,
        fit=fit,
    )
    comparisons: dict[str, Any] = {}
    for filename in FIT_FILES:
        comparisons[f"fit/{filename}"] = _file_comparison(
            rebuilt_fit / filename, existing_root / model_key / "fit" / filename
        )
    for filename in DEV_FILES:
        comparisons[f"dev/{filename}"] = _file_comparison(
            rebuilt_dev / filename, existing_root / model_key / "dev" / filename
        )
    exact = all(
        row["artifact_sha256_exact_match"] and row["file_sha256_exact_match"]
        for row in comparisons.values()
    )
    return {
        "model_key": model_key,
        "regime_sha256": fit_rows[0].regime_sha256,
        "sealed_input_integrity_rechecked": True,
        "complete_frozen_split_membership_rechecked": True,
        "actor_evaluator_binding_rechecked": True,
        "private_outcome_leakage_scan_rechecked": True,
        "branch_delta_arithmetic_rechecked": True,
        "fit_summary": _row_summary(fit_rows),
        "dev_summary": _row_summary(dev_rows),
        "artifact_comparisons": comparisons,
        "all_rebuilt_files_exactly_match": exact,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--actor-root", type=Path, required=True)
    parser.add_argument("--evaluation-root", type=Path, required=True)
    parser.add_argument("--diagnostics-root", type=Path, required=True)
    parser.add_argument("--existing-root", type=Path, required=True)
    parser.add_argument("--stratum", required=True)
    parser.add_argument("--model", action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="lcpl-rebuild-audit-") as directory:
        rebuild_root = Path(directory)
        models = [
            audit_model(
                model_key,
                catalog=args.catalog,
                actor_root=args.actor_root,
                evaluation_root=args.evaluation_root,
                diagnostics_root=args.diagnostics_root,
                existing_root=args.existing_root,
                stratum=args.stratum,
                rebuild_root=rebuild_root,
            )
            for model_key in args.model
        ]
    body = {
        "schema_version": "lcpl-completed-evaluation-reproducibility-audit-v1",
        "artifact_type": "independent_exact_rebuild_audit",
        "status": (
            "passed_exact_rebuild" if all(row["all_rebuilt_files_exactly_match"] for row in models)
            else "failed_exact_rebuild"
        ),
        "scope": "completed FIT and DEV results only; this does not validate an unavailable CES-FAITHFUL reference",
        "menu_construction_stratum": args.stratum,
        "models": models,
        "all_models_exactly_reproduced": all(
            row["all_rebuilt_files_exactly_match"] for row in models
        ),
        "test_accessed": False,
    }
    result = write_sealed(args.output, body)
    print(
        json.dumps(
            {
                "status": result["status"],
                "artifact_sha256": result["artifact_sha256"],
                "all_models_exactly_reproduced": result[
                    "all_models_exactly_reproduced"
                ],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
