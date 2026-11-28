#!/usr/bin/env python3
"""Create and verify the one-way study freeze required before LCPL TEST access.

This module never opens a TEST source, menu, private label, or outcome.  It
binds an already sealed public TEST plan by hash to one frozen FIT calibration
bundle and one DEV-selected controller per pinned model.  Later TEST code must
verify this receipt before it may parse the locked plan.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Mapping


HERE = Path(__file__).resolve().parent
PACKAGE_ROOT = HERE.parent
STUDY_FREEZE_SCHEMA = "lcpl-locked-test-study-freeze-v1"
TEST_PLAN_SCHEMA = "lcpl-locked-test-public-plan-v1"
MODEL_MANIFEST_SCHEMA = "live-agent-model-manifest-v1"
PINNED_MODEL_COUNT = 5
LOGIT_ONLY_CONTROLLER_IDS = frozenset(
    {
        "ces_unsup",
        "entropy_mean",
        "entropy_max",
        "selected_nll_mean",
        "choice_h",
        "choice_h_no_note",
        "choice_one_minus_margin",
        "rotation_js",
        "note_influence_js",
        "value_logit_only",
    }
)
RUNTIME_FILES = (
    "protocols/LCPL_PROTOCOL.md",
    "protocols/LCPL_TEST_ANALYSIS_PLAN.md",
    "protocols/LOGIT_METRIC_REGISTRY.md",
    "harness/decision_menu.py",
    "evaluation/decision_menu.py",
    "calibration/pipeline.py",
    "runtime/formal_runner.py",
    "evaluation/formal.py",
    "test_protocol/freeze.py",
    "test_protocol/catalog.py",
    "runtime/locked_test_runner.py",
    "evaluation/locked_test.py",
    "analysis/locked_test.py",
    "scripts/run_locked_test_study.py",
    "models/mlx_adapter.py",
    "core/artifacts.py",
    "core/branches.py",
    "models/loader.py",
    "data/source_materialization.py",
)


def _dev_candidate_order_key(candidate: Mapping[str, Any]) -> tuple[Any, ...]:
    """Reproduce the frozen DEV ordering without opening TEST outcomes."""

    return (
        -candidate["accuracy"]["policy_correct_count"],
        -candidate["causal_effect_sums"][
            "primary_real_minus_token_matched_placebo"
        ],
        -candidate["causal_effect_sums"]["secondary_real_minus_initial"],
        candidate["trigger_count"],
        candidate["controller_id"],
        candidate["threshold"],
    )


try:
    from ..harness.decision_menu import (
        PRIMARY_MENU_CONSTRUCTION,
        RANK_MATCHED_MENU_CONSTRUCTION,
    )
    from ..core.artifacts import file_sha256, object_sha256, verify_sealed, write_sealed
    from ..calibration.pipeline import DEV_SELECTION_SCHEMA, load_fit_calibration
except ImportError:  # pragma: no cover
    from agentic_grounding_plan.live_agentic_v1.decision_menu_harness import (
        PRIMARY_MENU_CONSTRUCTION,
        RANK_MATCHED_MENU_CONSTRUCTION,
    )
    from agentic_grounding_plan.live_agentic_v1.core.artifacts import (
        file_sha256,
        object_sha256,
        verify_sealed,
        write_sealed,
    )
    from agentic_grounding_plan.live_agentic_v1.calibration.pipeline import (
        DEV_SELECTION_SCHEMA,
        load_fit_calibration,
    )


ALLOWED_STRATA = (PRIMARY_MENU_CONSTRUCTION, RANK_MATCHED_MENU_CONSTRUCTION)


def _sealed(path: Path, schema: str) -> dict[str, Any]:
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    return verify_sealed(json.loads(path.read_text()), schema=schema)


def _runtime_hashes() -> dict[str, str]:
    missing = [name for name in RUNTIME_FILES if not (PACKAGE_ROOT / name).is_file()]
    if missing:
        raise FileNotFoundError(f"TEST freeze implementation is incomplete: {missing}")
    return {name: file_sha256(PACKAGE_ROOT / name) for name in RUNTIME_FILES}


def _write_once(path: Path, body: Mapping[str, Any]) -> dict[str, Any]:
    path = Path(path).resolve()
    if path.exists():
        existing = _sealed(path, str(body["schema_version"]))
        projection = {key: value for key, value in existing.items() if key != "artifact_sha256"}
        if object_sha256(projection) != object_sha256(dict(body)):
            raise FileExistsError(f"frozen TEST receipt differs: {path}")
        return existing
    return write_sealed(path, body)


def _verify_model_manifest(path: Path) -> dict[str, Any]:
    payload = json.loads(Path(path).resolve().read_text())
    body = dict(payload)
    claimed = body.pop("artifact_sha256", None)
    if (
        claimed != object_sha256(body)
        or payload.get("schema_version") != MODEL_MANIFEST_SCHEMA
        or payload.get("complete") is not True
        or not payload.get("models")
        or len(payload.get("models", {})) != PINNED_MODEL_COUNT
    ):
        raise ValueError(
            f"TEST freeze requires the complete sealed {PINNED_MODEL_COUNT}-model manifest"
        )
    return payload


def _controller_receipt(
    *,
    model_key: str,
    fit_dir: Path,
    dev_selection_path: Path,
    stratum: str,
) -> dict[str, Any]:
    fit_dir = Path(fit_dir).resolve()
    fit = load_fit_calibration(fit_dir)
    selection_path = Path(dev_selection_path).resolve()
    selection = _sealed(selection_path, DEV_SELECTION_SCHEMA)
    top = fit["top"]
    allowed_dev_statuses = {
        "controller_selected_candidate_for_separate_test_freeze",
        "stopped_before_test_no_admissible_dev_controller",
    }
    if (
        top.get("status") != "fit_calibration_available_for_dev"
        or top.get("test_accessed") is not False
        or top.get("test_execution_authorized") is not False
        or selection.get("status") not in allowed_dev_statuses
        or selection.get("test_accessed") is not False
        or selection.get("test_execution_authorized") is not False
    ):
        raise PermissionError(f"{model_key}: FIT/DEV did not authorize a TEST freeze")
    identity = (model_key, top.get("regime_sha256"), stratum)
    if (
        (top.get("model_key"), top.get("regime_sha256"), top.get("menu_construction_stratum"))
        != identity
        or (
            selection.get("model_key"),
            selection.get("regime_sha256"),
            selection.get("menu_construction_stratum"),
        )
        != identity
        or selection.get("fit_calibration_artifact_sha256")
        != top.get("artifact_sha256")
    ):
        raise ValueError(f"{model_key}: FIT/DEV controller identity mismatch")
    grids = fit["grids"]
    candidates = selection.get("candidates")
    if (
        grids.get("status") != "available"
        or top.get("dev_may_select_only_from_frozen_grid") is not True
        or not isinstance(candidates, list)
    ):
        raise ValueError(f"{model_key}: frozen FIT threshold grid is unavailable")

    def candidate_projection(
        candidate: Mapping[str, Any], *, role: str, require_admissible: bool
    ) -> dict[str, Any]:
        candidate = dict(candidate)
        matching_candidates = [
            row
            for row in candidates
            if isinstance(row, Mapping) and dict(row) == candidate
        ]
        controller_id = str(candidate.get("controller_id", ""))
        controller = grids.get("controllers", {}).get(controller_id)
        threshold = candidate.get("threshold")
        fit_quantile = candidate.get("fit_quantile")
        if (
            len(matching_candidates) != 1
            or not isinstance(controller, Mapping)
            or (require_admissible and candidate.get("admissible") is not True)
            or isinstance(threshold, bool)
            or not isinstance(threshold, (int, float))
            or not math.isfinite(float(threshold))
            or isinstance(fit_quantile, bool)
            or not isinstance(fit_quantile, (int, float))
            or not math.isfinite(float(fit_quantile))
            or candidate.get("threshold_rule") != "score > threshold"
            or candidate.get("controller_family") != controller.get("family")
        ):
            raise ValueError(f"{model_key}: invalid frozen DEV candidate {controller_id}")
        matching_points = [
            point
            for point in controller.get("grid", [])
            if point.get("threshold") == threshold
            and point.get("fit_quantile") == fit_quantile
        ]
        if len(matching_points) != 1:
            raise ValueError(f"{model_key}: DEV candidate is outside its FIT grid")
        return {
            "controller_id": controller_id,
            "controller_family": candidate["controller_family"],
            "threshold": threshold,
            "fit_quantile": fit_quantile,
            "threshold_rule": "score > threshold",
            "ineligible_action": "no_retrieval_and_retain_initial_decision",
            "comparison_role": role,
            "dev_candidate_sha256": object_sha256(candidate),
            "dev_candidate_admissible": candidate.get("admissible") is True,
        }

    all_controller_ids = set(grids.get("controllers", {})) | set(
        grids.get("unavailable_controllers", {})
    )
    admissible_map = selection.get("selected_by_controller")
    best_map = selection.get("best_admissible_by_controller")
    diagnostic_map = selection.get("best_budget_feasible_diagnostic_by_controller")
    if (
        not isinstance(admissible_map, Mapping)
        or not isinstance(best_map, Mapping)
        or admissible_map != best_map
        or not isinstance(diagnostic_map, Mapping)
        or set(admissible_map) != all_controller_ids
        or set(diagnostic_map) != all_controller_ids
    ):
        raise ValueError(f"{model_key}: DEV per-controller maps are incomplete")
    comparison_projections: dict[str, Any] = {}
    for controller_id in sorted(all_controller_ids):
        admissible_receipt = admissible_map[controller_id]
        diagnostic_receipt = diagnostic_map[controller_id]
        admissible_projection = None
        diagnostic_projection = None
        if admissible_receipt.get("status") == "selected_admissible_dev_threshold":
            candidate = admissible_receipt.get("candidate")
            if (
                admissible_receipt.get("deployable_candidate") is not True
                or not isinstance(candidate, Mapping)
                or admissible_receipt.get("candidate_sha256")
                != object_sha256(candidate)
                or candidate.get("controller_id") != controller_id
            ):
                raise ValueError(f"{model_key}: malformed admissible comparator receipt")
            admissible_projection = candidate_projection(
                candidate, role="admissible_per_controller_comparator", require_admissible=True
            )
        elif (
            admissible_receipt.get("status")
            != "unavailable_no_admissible_dev_threshold"
            or admissible_receipt.get("deployable_candidate") is not False
            or "candidate" in admissible_receipt
        ):
            raise ValueError(f"{model_key}: malformed unavailable comparator receipt")
        if (
            diagnostic_receipt.get("status")
            == "selected_budget_feasible_dev_diagnostic_threshold"
        ):
            candidate = diagnostic_receipt.get("candidate")
            constraints = candidate.get("constraints", {}) if isinstance(candidate, Mapping) else {}
            if (
                diagnostic_receipt.get("deployable_candidate") is not False
                or diagnostic_receipt.get("secondary_only") is not True
                or not isinstance(candidate, Mapping)
                or diagnostic_receipt.get("candidate_sha256")
                != object_sha256(candidate)
                or candidate.get("controller_id") != controller_id
                or constraints.get("minimum_trigger_count") is not True
                or constraints.get("maximum_trigger_fraction") is not True
            ):
                raise ValueError(f"{model_key}: malformed diagnostic comparator receipt")
            diagnostic_projection = candidate_projection(
                candidate,
                role="nondeployable_budget_feasible_diagnostic",
                require_admissible=False,
            )
        elif (
            diagnostic_receipt.get("status")
            != "unavailable_no_budget_feasible_dev_threshold"
            or diagnostic_receipt.get("deployable_candidate") is not False
            or diagnostic_receipt.get("secondary_only") is not True
            or "candidate" in diagnostic_receipt
        ):
            raise ValueError(f"{model_key}: malformed unavailable diagnostic receipt")
        comparison_projections[controller_id] = {
            "admissible": admissible_projection,
            "diagnostic": diagnostic_projection,
            "admissible_receipt_sha256": object_sha256(admissible_receipt),
            "diagnostic_receipt_sha256": object_sha256(diagnostic_receipt),
        }

    # The main method question concerns one logit-only controller, not a
    # hindsight winner over TEST. Select it now with the global DEV ordering,
    # restricted to the prespecified logit-only family. If none is admissible,
    # its deployment-style action is the frozen fail-closed no-retrieval rule.
    admissible_logit_candidates = [
        dict(receipt["candidate"])
        for controller_id, receipt in best_map.items()
        if controller_id in LOGIT_ONLY_CONTROLLER_IDS
        and receipt.get("status") == "selected_admissible_dev_threshold"
    ]
    admissible_logit_candidates.sort(key=_dev_candidate_order_key)
    if admissible_logit_candidates:
        selected_logit_candidate = admissible_logit_candidates[0]
        selected_logit_projection = candidate_projection(
            selected_logit_candidate,
            role="dev_selected_logit_only_primary_comparator",
            require_admissible=True,
        )
        selected_logit_policy = {
            "status": "frozen_dev_selected_logit_only_controller",
            "action": "apply_selected_logit_only_controller_threshold",
            "controller_projection": selected_logit_projection,
        }
    else:
        selected_logit_projection = None
        selected_logit_policy = {
            "status": "fail_closed_no_admissible_logit_only_controller",
            "action": "no_retrieval_and_retain_initial_decision",
            "controller_projection": None,
            "reason": "DEV selected no admissible logit-only intervention",
        }

    selected_value = selection.get("selected")
    if selection.get("status") == "controller_selected_candidate_for_separate_test_freeze":
        if not isinstance(selected_value, Mapping):
            raise ValueError(f"{model_key}: selected DEV policy is missing")
        selected_projection = candidate_projection(
            selected_value, role="globally_selected_deployable_policy", require_admissible=True
        )
        per_controller = comparison_projections[selected_projection["controller_id"]][
            "admissible"
        ]
        if (
            per_controller is None
            or per_controller["dev_candidate_sha256"]
            != selected_projection["dev_candidate_sha256"]
        ):
            raise ValueError(f"{model_key}: global DEV policy differs from controller map")
        deployed_policy = {
            "status": "frozen_dev_selected_controller",
            "action": "apply_selected_controller_threshold",
            "controller_projection": selected_projection,
        }
    else:
        if selected_value is not None:
            raise ValueError(f"{model_key}: DEV stop receipt unexpectedly selects a policy")
        selected_projection = None
        deployed_policy = {
            "status": "fail_closed_no_admissible_dev_controller",
            "action": "no_retrieval_and_retain_initial_decision",
            "controller_projection": None,
            "reason": "DEV selected no admissible intervention",
        }
    files = {
        name: {
            "path": str(fit_dir / name),
            "file_sha256": file_sha256(fit_dir / name),
        }
        for name in (
            "fit_calibration_receipt.json",
            "ces_references.json",
            "value_models.json",
            "threshold_grids.json",
        )
    }
    return {
        "model_key": model_key,
        "regime_sha256": top["regime_sha256"],
        "menu_construction_stratum": stratum,
        "fit_calibration_artifact_sha256": top["artifact_sha256"],
        "fit_bundle_files": files,
        "dev_selection_path": str(selection_path),
        "dev_selection_file_sha256": file_sha256(selection_path),
        "dev_selection_artifact_sha256": selection["artifact_sha256"],
        "selected_controller_projection": selected_projection,
        "deployed_policy_projection": deployed_policy,
        "logit_only_controller_ids": sorted(LOGIT_ONLY_CONTROLLER_IDS),
        "selected_logit_only_controller_projection": selected_logit_projection,
        "selected_logit_only_policy_projection": selected_logit_policy,
        "per_controller_comparison_projections": comparison_projections,
        "all_prespecified_comparators_frozen_before_test": True,
        "reference_or_threshold_refit_permitted": False,
    }


def create_study_freeze(
    *,
    model_manifest_path: Path,
    locked_test_plan_path: Path,
    controller_inputs: Mapping[str, Mapping[str, Path | str]],
    stratum: str,
    output_path: Path,
) -> dict[str, Any]:
    """Seal all FIT+DEV decisions before any TEST plan is parsed or source opened."""

    if stratum not in ALLOWED_STRATA:
        raise ValueError("unknown LCPL menu stratum")
    manifest_path = Path(model_manifest_path).resolve()
    manifest = _verify_model_manifest(manifest_path)
    expected_models = set(manifest["models"])
    if set(controller_inputs) != expected_models:
        raise ValueError("TEST freeze requires one FIT+DEV controller for every pinned model")
    plan_path = Path(locked_test_plan_path).resolve()
    # Only the file hash is read here. Parsing the TEST plan remains forbidden
    # until a later consumer has verified this completed study freeze.
    plan_file_hash = file_sha256(plan_path)
    controllers = {
        model_key: _controller_receipt(
            model_key=model_key,
            fit_dir=Path(controller_inputs[model_key]["fit_dir"]),
            dev_selection_path=Path(
                controller_inputs[model_key]["dev_selection_path"]
            ),
            stratum=stratum,
        )
        for model_key in sorted(expected_models)
    }
    body = {
        "schema_version": STUDY_FREEZE_SCHEMA,
        "artifact_type": "lcpl_one_way_fit_dev_to_locked_test_freeze",
        "status": "frozen_for_test",
        "test_execution_authorized": True,
        "test_plan_parsed_during_freeze": False,
        "test_source_or_private_label_accessed": False,
        "locked_test_plan_path": str(plan_path),
        "locked_test_plan_file_sha256": plan_file_hash,
        "menu_construction_stratum": stratum,
        "strata_combined": False,
        "model_manifest_path": str(manifest_path),
        "model_manifest_file_sha256": file_sha256(manifest_path),
        "model_manifest_artifact_sha256": manifest["artifact_sha256"],
        "model_keys": sorted(expected_models),
        "controllers": controllers,
        "all_models_have_frozen_fit_dev_controller": True,
        "reference_or_threshold_refit_permitted": False,
        "runtime_source_receipts": _runtime_hashes(),
        "test_ids_or_outcomes_present": False,
    }
    return _write_once(Path(output_path), body)


def verify_study_freeze(
    path: Path,
    *,
    locked_test_plan_path: Path | None = None,
    require_current_code: bool = True,
) -> dict[str, Any]:
    freeze = _sealed(Path(path), STUDY_FREEZE_SCHEMA)
    if (
        freeze.get("artifact_type")
        != "lcpl_one_way_fit_dev_to_locked_test_freeze"
        or freeze.get("status") != "frozen_for_test"
        or freeze.get("test_execution_authorized") is not True
        or freeze.get("test_plan_parsed_during_freeze") is not False
        or freeze.get("test_source_or_private_label_accessed") is not False
        or freeze.get("test_ids_or_outcomes_present") is not False
        or freeze.get("strata_combined") is not False
        or freeze.get("reference_or_threshold_refit_permitted") is not False
        or freeze.get("all_models_have_frozen_fit_dev_controller") is not True
        or freeze.get("menu_construction_stratum") not in ALLOWED_STRATA
    ):
        raise PermissionError("invalid or incomplete LCPL TEST study freeze")
    if set(freeze.get("controllers", {})) != set(freeze.get("model_keys", [])):
        raise ValueError("study freeze controller set is incomplete")
    manifest_path = Path(str(freeze.get("model_manifest_path", ""))).resolve()
    manifest = _verify_model_manifest(manifest_path)
    if (
        file_sha256(manifest_path) != freeze.get("model_manifest_file_sha256")
        or manifest.get("artifact_sha256")
        != freeze.get("model_manifest_artifact_sha256")
        or sorted(manifest.get("models", {})) != freeze.get("model_keys")
    ):
        raise PermissionError("model manifest changed after the TEST study freeze")
    if require_current_code and freeze.get("runtime_source_receipts") != _runtime_hashes():
        raise PermissionError("TEST code changed after the study freeze")
    if locked_test_plan_path is not None:
        plan_path = Path(locked_test_plan_path).resolve()
        if (
            str(plan_path) != freeze.get("locked_test_plan_path")
            or file_sha256(plan_path) != freeze.get("locked_test_plan_file_sha256")
        ):
            raise PermissionError("locked TEST plan differs from the study freeze")
    for model_key, receipt in freeze["controllers"].items():
        if (
            receipt.get("model_key") != model_key
            or receipt.get("menu_construction_stratum")
            != freeze["menu_construction_stratum"]
            or receipt.get("reference_or_threshold_refit_permitted") is not False
        ):
            raise ValueError("frozen controller receipt is malformed")
        expected_names = {
            "fit_calibration_receipt.json",
            "ces_references.json",
            "value_models.json",
            "threshold_grids.json",
        }
        files = receipt.get("fit_bundle_files")
        if not isinstance(files, Mapping) or set(files) != expected_names:
            raise ValueError("frozen controller omits an exact FIT bundle file")
        fit_parents: set[Path] = set()
        for name, file_receipt in files.items():
            file_path = Path(str(file_receipt.get("path", "")))
            if (
                file_path.name != name
                or not file_path.is_file()
                or file_sha256(file_path) != file_receipt.get("file_sha256")
            ):
                raise PermissionError("frozen FIT bundle changed after study freeze")
            fit_parents.add(file_path.resolve().parent)
        if len(fit_parents) != 1:
            raise ValueError("frozen FIT bundle files do not share one directory")
        dev_path = Path(str(receipt.get("dev_selection_path", "")))
        if not dev_path.is_file() or file_sha256(dev_path) != receipt.get(
            "dev_selection_file_sha256"
        ):
            raise PermissionError("frozen DEV selection changed after study freeze")
        recomputed = _controller_receipt(
            model_key=model_key,
            fit_dir=next(iter(fit_parents)),
            dev_selection_path=dev_path,
            stratum=str(freeze["menu_construction_stratum"]),
        )
        if object_sha256(recomputed) != object_sha256(receipt):
            raise PermissionError("frozen FIT+DEV controller projection is not reproducible")
    return freeze


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-manifest", type=Path, required=True)
    parser.add_argument("--locked-test-plan", type=Path, required=True)
    parser.add_argument("--controller-map", type=Path, required=True)
    parser.add_argument("--stratum", choices=ALLOWED_STRATA, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    controller_inputs = json.loads(args.controller_map.read_text())
    result = create_study_freeze(
        model_manifest_path=args.model_manifest,
        locked_test_plan_path=args.locked_test_plan,
        controller_inputs=controller_inputs,
        stratum=args.stratum,
        output_path=args.output,
    )
    print(json.dumps({"artifact_sha256": result["artifact_sha256"]}, sort_keys=True))


if __name__ == "__main__":
    main()
