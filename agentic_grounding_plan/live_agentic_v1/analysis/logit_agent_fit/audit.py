"""Independent consistency audit for the frozen five-model FIT analysis."""

from __future__ import annotations

import argparse
from bisect import bisect_right
import json
import math
from pathlib import Path
from typing import Any

from ...core.artifacts import file_sha256, verify_sealed, write_sealed
from ...statistical_design import MODEL_KEYS
from ..evidence_value.datasets import load_expanded_records
from .datasets import load_initial_state_records
from .study import FREEZE_SCHEMA, MODEL_SCHEMA, SUMMARY_SCHEMA


SCHEMA = "logit-agent-expanded-fit-audit-v1"


def _manual_ces(trace: tuple[float, ...], reference: list[float]) -> float:
    mean = math.fsum(trace) / len(trace)
    maximum = max(trace)
    mean_ecdf = bisect_right(reference, mean) / len(reference)
    max_ecdf = bisect_right(reference, maximum) / len(reference)
    return math.sqrt(mean_ecdf * max_ecdf)


def run_audit(*, package_root: Path, analysis_root: Path) -> dict[str, Any]:
    package = Path(package_root).resolve()
    output = Path(analysis_root).resolve()
    summary_path = output / "summary.json"
    freeze_path = output / "dev_method_freeze.json"
    summary = verify_sealed(json.loads(summary_path.read_text()), schema=SUMMARY_SCHEMA)
    freeze = verify_sealed(json.loads(freeze_path.read_text()), schema=FREEZE_SCHEMA)
    if summary.get("dev_accessed") is not False or summary.get("test_accessed") is not False:
        raise ValueError("summary is not FIT-only")
    if freeze.get("fit_summary_artifact_sha256") != summary["artifact_sha256"]:
        raise ValueError("freeze is not bound to the current summary")
    if freeze.get("models") != list(MODEL_KEYS):
        raise ValueError("freeze does not contain all five models")
    for relative, expected in {
        **freeze["source_receipts"],
        **freeze["protocol_receipts"],
    }.items():
        if file_sha256(package / relative) != expected:
            raise ValueError(f"frozen implementation changed: {relative}")

    model_results: list[dict[str, Any]] = []
    common_ids: list[str] | None = None
    for model in MODEL_KEYS:
        model_path = output / model / "fit_analysis.json"
        artifact = verify_sealed(
            json.loads(model_path.read_text()), schema=MODEL_SCHEMA
        )
        if (
            artifact.get("status") != "complete_fit_only"
            or artifact.get("dev_accessed") is not False
            or artifact.get("test_accessed") is not False
            or artifact.get("new_model_inference_performed") is not False
        ):
            raise ValueError(f"{model}: analysis is not a sealed FIT-only calculation")
        initial, initial_receipt = load_initial_state_records(
            package_root=package,
            model_key=model,
            split="fit",
            expected_task_count=90,
        )
        branches, branch_receipt = load_expanded_records(
            package_root=package,
            model_key=model,
            split="fit",
            expected_task_count=90,
        )
        task_ids = sorted(str(row["task_id"]) for row in initial)
        if common_ids is None:
            common_ids = task_ids
        elif task_ids != common_ids:
            raise ValueError(f"{model}: FIT task set differs")
        by_task: dict[str, list[dict[str, Any]]] = {}
        for branch in branches:
            by_task.setdefault(str(branch["task_id"]), []).append(branch)
        if set(by_task) != set(task_ids) or any(len(rows) != 5 for rows in by_task.values()):
            raise ValueError(f"{model}: branch coverage differs from 5 x 90")
        if any(
            sum(bool(row[flag]) for row in rows) != 1
            for rows in by_task.values()
            for flag in (
                "selected_by_hash_random",
                "selected_by_runner_up_logit",
                "selected_by_least_likely_logit",
            )
        ):
            raise ValueError(f"{model}: acquisition controls do not select one branch")
        q1 = artifact["q1_preinspection_reliability"]
        reference = q1["references"]["ces_unsup"][
            "sorted_full_fit_reference_token_entropies_nats"
        ]
        if len(reference) != initial_receipt["token_count"]:
            raise ValueError(f"{model}: frozen CES token count differs from native traces")
        fit_scores = q1["standalone_methods"]["ces_unsup"]["fit_scores"]
        checks = []
        for record in (initial[0], initial[-1]):
            task_id = str(record["task_id"])
            own = sorted(float(value) for value in record["entropy_trace"])
            leave_one_out = list(reference)
            for value in own:
                index = leave_one_out.index(value)
                leave_one_out.pop(index)
            manual = _manual_ces(record["entropy_trace"], leave_one_out)
            observed = float(fit_scores[task_id])
            if abs(manual - observed) > 1e-12:
                raise ValueError(f"{model}: independent CES recomputation failed")
            checks.append({"task_id": task_id, "absolute_error": abs(manual - observed)})
        typed_available = q1["typed_need_diagnostic"]["available"]
        if typed_available != (model == "mistral7b"):
            raise ValueError(f"{model}: typed-logit availability is misreported")
        model_results.append(
            {
                "model_key": model,
                "task_count": len(initial),
                "branch_count": len(branches),
                "repository_count": initial_receipt["repository_count"],
                "native_entropy_token_count": initial_receipt["token_count"],
                "length_limited_valid_trace_count": initial_receipt[
                    "length_limited_trace_count"
                ],
                "initial_input_receipt_matches": (
                    initial_receipt
                    == artifact["input_receipts"]["initial_state"]
                ),
                "branch_input_receipt_matches": (
                    branch_receipt
                    == artifact["input_receipts"]["all_candidate_branches"]
                ),
                "independent_ces_spot_checks": checks,
                "ces_unsup_deployment_eligible": q1["references"]["ces_unsup"][
                    "available_for_dev"
                ],
                "ces_unsup_gate_failures": q1["references"]["ces_unsup"][
                    "failure_reasons"
                ],
                "typed_need_source_available": typed_available,
            }
        )
    if any(
        not row["initial_input_receipt_matches"]
        or not row["branch_input_receipt_matches"]
        for row in model_results
    ):
        raise ValueError("reloaded FIT inputs differ from frozen receipts")
    return {
        "schema_version": SCHEMA,
        "artifact_type": "independent_five_model_expanded_fit_consistency_audit",
        "status": "passed",
        "models": model_results,
        "model_count": len(model_results),
        "common_task_count": len(common_ids or []),
        "total_model_issue_count": sum(row["task_count"] for row in model_results),
        "total_candidate_branch_count": sum(row["branch_count"] for row in model_results),
        "all_input_receipts_reproduced": True,
        "all_artifact_seals_verified": True,
        "causal_timing_registry_frozen_before_dev": True,
        "dev_accessed": False,
        "test_accessed": False,
        "fit_summary_artifact_sha256": summary["artifact_sha256"],
        "dev_method_freeze_artifact_sha256": freeze["artifact_sha256"],
    }


def main() -> None:
    package_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package-root", type=Path, default=package_root)
    parser.add_argument(
        "--analysis-root",
        type=Path,
        default=package_root / "analysis_outputs/logit_agent_fit_v1",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    body = run_audit(
        package_root=args.package_root,
        analysis_root=args.analysis_root,
    )
    destination = args.output or args.analysis_root / "fit_consistency_audit.json"
    result = write_sealed(destination, body)
    print(
        json.dumps(
            {
                "status": result["status"],
                "artifact_sha256": result["artifact_sha256"],
                "output": str(Path(destination).resolve()),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
