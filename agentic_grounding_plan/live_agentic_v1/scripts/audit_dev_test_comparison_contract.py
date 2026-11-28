#!/usr/bin/env python3
"""Fail-closed coverage audit for the all-candidate comparison contract.

The audit is deliberately outcome-blind.  It checks the sealed comparison
contract, its protocol/FIT receipts, the five frozen FIT method registries, and
the structural completeness of any collected all-candidate actors.  It never
opens protected labels or scores.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping


SCHEMA = "logit-agent-dev-test-comparison-contract-v3"
MODELS = ("gemma3-1b", "gemma2-2b", "gemma3-4b", "ministral3-3b", "mistral7b")

EXPECTED_STANDALONE = {
    "action_margin_beta3",
    "ces_action",
    "ces_inverse",
    "ces_unsup",
    "choice_h",
    "choice_h_no_note",
    "choice_one_minus_margin",
    "egb_action_entropy",
    "entropy_max",
    "entropy_mean",
    "flare_min_token_probability",
    "note_influence_js",
    "note_length_control",
    "rotation_js",
    "selected_nll_mean",
    "targ_entropy_k20",
    "targ_margin_beta3_k20",
    "uala_entropy",
    "uala_logsum",
    "uala_minimum",
}
EXPECTED_LEARNED = {
    "context_plus_logit_ridge",
    "context_ridge",
    "logit_ridge",
    "logit_ridge_without_ces",
}
EXPECTED_ACQUISITION = {
    "pre_action_logits",
    "pre_context",
    "pre_context_plus_action_logits",
}
EXPECTED_ACCEPTANCE_METHODS = {
    "combined_logits",
    "context_only",
    "context_plus_combined_logits",
    "paired_evidence_contrast",
    "paired_switch_lve",
    "post_real_logits",
    "pre_action_logits",
    "pre_context",
    "pre_context_plus_action_logits",
}
EXPECTED_CROSS_GATES = {
    "combined_agent__paired_information",
    "post_real_agent__paired_information",
}


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def object_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(8 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def load_sealed(path: Path, schema: str) -> dict[str, Any]:
    payload = json.loads(path.read_text())
    body = dict(payload)
    claimed = body.pop("artifact_sha256", None)
    if claimed != object_sha256(body):
        raise ValueError(f"artifact seal mismatch: {path}")
    if body.get("schema_version") != schema:
        raise ValueError(
            f"expected {schema}, observed {body.get('schema_version')}: {path}"
        )
    return payload


def verify_receipt(package_root: Path, receipt: Mapping[str, Any]) -> None:
    path = package_root / str(receipt["path"])
    if not path.is_file() or file_sha256(path) != receipt.get("file_sha256"):
        raise ValueError(f"receipt mismatch: {path}")


def audit_fit_methods(package_root: Path) -> dict[str, Any]:
    root = package_root / "analysis_outputs/logit_agent_fit_v1"
    reports: dict[str, Any] = {}
    for model in MODELS:
        path = root / model / "fit_analysis.json"
        artifact = json.loads(path.read_text())
        q1 = artifact["q1_preinspection_reliability"]
        q23 = artifact["q2_q3_one_read_counterfactuals"]
        observed_standalone = set(q1["standalone_methods"])
        observed_learned = set(q1["learned_methods"])
        observed_acquisition = set(q23["q2_within_issue_acquisition"]["methods"])
        observed_acceptance = set(q23["methods"])
        observed_cross = set(q23["cross_gates"])
        mismatches = {
            "standalone": sorted(EXPECTED_STANDALONE ^ observed_standalone),
            "learned": sorted(EXPECTED_LEARNED ^ observed_learned),
            "acquisition": sorted(EXPECTED_ACQUISITION ^ observed_acquisition),
            "acceptance": sorted(EXPECTED_ACCEPTANCE_METHODS ^ observed_acceptance),
            "cross_gates": sorted(EXPECTED_CROSS_GATES ^ observed_cross),
        }
        nonempty = {name: values for name, values in mismatches.items() if values}
        if nonempty:
            raise ValueError(f"{model}: frozen FIT method mismatch: {nonempty}")
        reports[model] = {
            "standalone_count": len(observed_standalone),
            "learned_count": len(observed_learned),
            "acquisition_count": len(observed_acquisition),
            "acceptance_count": len(observed_acceptance),
            "cross_gate_count": len(observed_cross),
        }
    return reports


def audit_actor(path: Path) -> list[str]:
    actor = json.loads(path.read_text())
    errors: list[str] = []
    branches = actor.get("candidate_branches")
    if not isinstance(branches, list) or len(branches) != 5:
        return ["candidate_branches must contain exactly five entries"]
    if [branch.get("candidate_index") for branch in branches] != list(range(5)):
        errors.append("candidate indices are not exactly 0..4")
    paths = [branch.get("inspected_path") for branch in branches]
    if len(set(paths)) != 5 or any(not isinstance(value, str) for value in paths):
        errors.append("candidate paths are missing or non-unique")
    for branch in branches:
        index = branch.get("candidate_index")
        for name in ("evidence", "real_evidence_decision", "neutral_control_decision"):
            if not isinstance(branch.get(name), Mapping):
                errors.append(f"candidate {index}: missing {name}")
        if branch.get("all_prompt_token_counts_exactly_matched") is not True:
            errors.append(f"candidate {index}: real/neutral token counts differ")
    if actor.get("source_workspace_unchanged") is not True:
        errors.append("source workspace changed during actor execution")
    return errors


def audit_collected_actors(package_root: Path, split: str) -> dict[str, Any]:
    root = package_root / "runs/lcpl_action_aware_v2_multiwindow"
    counts = {model: 0 for model in MODELS}
    errors: list[dict[str, Any]] = []
    for path in sorted(root.rglob("actor_action_branches.json")):
        actor = json.loads(path.read_text())
        if actor.get("split") != split:
            continue
        model = str(actor.get("model_key"))
        if model not in counts:
            errors.append({"path": str(path), "errors": [f"unexpected model {model}"]})
            continue
        counts[model] += 1
        actor_errors = audit_actor(path)
        if actor_errors:
            errors.append({"path": str(path), "errors": actor_errors})
    if errors:
        raise ValueError(f"actor structural audit failed: {errors[:3]}")
    return {"split": split, "actor_counts": counts, "structural_error_count": 0}


def protected_evaluation_count(package_root: Path, split: str) -> int:
    root = package_root / "protected_evaluator/lcpl_action_aware_v2_multiwindow/evaluations"
    count = 0
    if not root.exists():
        return count
    for path in root.rglob("*.json"):
        try:
            payload = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        count += payload.get("split") == split
    return count


def main() -> None:
    package_root_default = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package-root", type=Path, default=package_root_default)
    parser.add_argument(
        "--contract",
        type=Path,
        default=package_root_default
        / "analysis_outputs/logit_agent_fit_v1/dev_test_comparison_contract_v3.json",
    )
    parser.add_argument("--split", choices=("fit", "dev", "test"), default="dev")
    parser.add_argument("--require-protected-outcomes-unopened", action="store_true")
    args = parser.parse_args()

    package_root = args.package_root.resolve()
    contract = load_sealed(args.contract.resolve(), SCHEMA)
    verify_receipt(package_root, contract["protocol_receipt"])
    verify_receipt(package_root, contract["fit_method_freeze"])
    fit = audit_fit_methods(package_root)
    actors = audit_collected_actors(package_root, args.split)
    evaluation_count = protected_evaluation_count(package_root, args.split)
    if args.require_protected_outcomes_unopened and evaluation_count != 0:
        raise PermissionError(
            f"expected zero protected {args.split} evaluations, found {evaluation_count}"
        )
    print(
        json.dumps(
            {
                "status": "comparison_contract_coverage_audit_passed",
                "contract_artifact_sha256": contract["artifact_sha256"],
                "fit_method_coverage": fit,
                "actors": actors,
                "protected_evaluation_count": evaluation_count,
                "test_accessed": False,
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
