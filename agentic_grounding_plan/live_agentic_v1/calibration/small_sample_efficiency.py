#!/usr/bin/env python3
"""FIT-only 10/20-issue extension to the frozen calibration-stability study.

The prespecified stability implementation remains untouched. This module
reuses that implementation under a separately frozen protocol and writes a
separate sealed artifact. It never opens DEV or TEST data and cannot modify a
controller or threshold artifact.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from . import stability as base
from .pipeline import CalibrationError, IssueRow, load_fit_calibration, load_issue_rows
from ..core.artifacts import file_sha256, object_sha256, verify_sealed, write_sealed


SCHEMA_VERSION = "lcpl-fit-small-sample-calibration-efficiency-v1"
SEED = 20261122
REPLICATES = 200
ADDED_SIZES = (10, 20)
PLAN_PATH = (
    Path(__file__).resolve().parent.parent
    / "protocols"
    / "SMALL_SAMPLE_CALIBRATION_PLAN.md"
)


def build_small_sample_receipt(
    rows: Sequence[IssueRow],
    fit: Mapping[str, Any],
    input_receipt: Mapping[str, Any],
    prespecified_stability: Mapping[str, Any],
) -> dict[str, Any]:
    """Build a separate small-sample receipt without changing frozen outputs."""

    if prespecified_stability.get("schema_version") != base.SCHEMA_VERSION:
        raise CalibrationError("prespecified stability receipt has the wrong schema")
    if prespecified_stability.get("model_key") != fit["top"].get("model_key"):
        raise CalibrationError("prespecified stability receipt is for another model")
    parent_sha256 = prespecified_stability.get("artifact_sha256")
    if not isinstance(parent_sha256, str) or len(parent_sha256) != 64:
        raise CalibrationError("prespecified stability receipt is not sealed")

    original_sizes = base.REQUESTED_SIZES
    original_replicates = base.REPLICATES
    original_seed = base.SEED
    base.REQUESTED_SIZES = ADDED_SIZES
    base.REPLICATES = REPLICATES
    base.SEED = SEED
    try:
        receipt = base.build_stability_receipt(rows, fit, input_receipt)
    finally:
        base.REQUESTED_SIZES = original_sizes
        base.REPLICATES = original_replicates
        base.SEED = original_seed

    receipt["schema_version"] = SCHEMA_VERSION
    receipt["artifact_type"] = "fit_only_small_sample_calibration_efficiency"
    receipt["design"]["requested_issue_counts"] = list(ADDED_SIZES)
    receipt["design"]["seed"] = SEED
    receipt["design"]["replicates_per_nonfull_size"] = REPLICATES
    receipt["prespecified_stability_artifact_sha256"] = parent_sha256
    receipt["prespecified_issue_counts"] = list(
        prespecified_stability.get("design", {}).get("requested_issue_counts", [])
    )
    receipt["added_issue_counts"] = list(ADDED_SIZES)
    receipt["post_protocol_practical_extension"] = True
    receipt["selection_or_test_authorization_permitted"] = False
    receipt["reporting_merge_rule"] = (
        "report 10/20 points from this receipt and 30/45/60/75/90 points "
        "from the bound prespecified stability receipt"
    )
    receipt["protocol_path"] = str(PLAN_PATH)
    receipt["protocol_file_sha256"] = file_sha256(PLAN_PATH)
    receipt["implementation_file_sha256"] = file_sha256(Path(__file__))
    receipt["base_stability_implementation_file_sha256"] = file_sha256(
        Path(base.__file__)
    )
    return receipt


def write_small_sample_receipt(
    path: Path, body: Mapping[str, Any]
) -> dict[str, Any]:
    path = Path(path).resolve()
    if path.exists():
        existing = verify_sealed(
            json.loads(path.read_text()), schema=SCHEMA_VERSION
        )
        projection = {
            key: value for key, value in existing.items() if key != "artifact_sha256"
        }
        if object_sha256(projection) != object_sha256(dict(body)):
            raise FileExistsError(f"small-sample artifact differs: {path}")
        return existing
    return write_sealed(path, body)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--actor-root", type=Path, required=True)
    parser.add_argument("--evaluation-root", type=Path, required=True)
    parser.add_argument("--diagnostics-root", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--stratum", required=True)
    parser.add_argument("--fit-dir", type=Path, required=True)
    parser.add_argument("--prespecified-stability", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    rows, input_receipt = load_issue_rows(
        catalog_path=args.catalog,
        actor_root=args.actor_root,
        evaluation_root=args.evaluation_root,
        diagnostics_root=args.diagnostics_root,
        split="fit",
        model_key=args.model,
        stratum=args.stratum,
    )
    fit = load_fit_calibration(args.fit_dir)
    prespecified = verify_sealed(
        json.loads(args.prespecified_stability.read_text()),
        schema=base.SCHEMA_VERSION,
    )
    body = build_small_sample_receipt(rows, fit, input_receipt, prespecified)
    result = write_small_sample_receipt(args.output, body)
    print(
        json.dumps(
            {
                "model_key": result["model_key"],
                "status": result["status"],
                "artifact_sha256": result["artifact_sha256"],
                "output": str(Path(args.output).resolve()),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
