#!/usr/bin/env python3
"""Seal the common five-model FIT/DEV execution regime before calibration."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from agentic_grounding_plan.live_agentic_v1.core.artifacts import (
    file_sha256,
    object_sha256,
    verify_sealed,
    write_sealed,
)
from agentic_grounding_plan.live_agentic_v1.runtime.formal_runner import (
    _runtime_source_receipts,
    verify_catalog,
)


SCHEMA = "lcpl-five-model-fit-dev-regime-freeze-v1"
PACKAGE_ROOT = Path(__file__).resolve().parent.parent
GENERATION = "lcpl_rank_matched_v4_modular"


def create_freeze(output_path: Path) -> dict[str, Any]:
    catalog_path = (
        PACKAGE_ROOT / "manifests" / "lcpl_fit_dev_rank_matched_catalog_v1.json"
    )
    catalog = verify_catalog(catalog_path)
    manifest_path = PACKAGE_ROOT / "model_manifest.json"
    manifest_payload = json.loads(manifest_path.read_text())
    manifest_body = dict(manifest_payload)
    manifest_claimed = manifest_body.pop("artifact_sha256", None)
    if (
        manifest_claimed != object_sha256(manifest_body)
        or manifest_payload.get("complete") is not True
        or len(manifest_payload.get("models", {})) != 5
    ):
        raise ValueError("five-model manifest is not complete and sealed")
    runtime = _runtime_source_receipts()
    preflights: dict[str, Any] = {}
    for model_key in sorted(manifest_payload["models"]):
        path = PACKAGE_ROOT / "preflights" / f"{model_key}.json"
        payload = json.loads(path.read_text())
        note = payload.get("lcpl_formal_note_scoreability", {})
        if (
            payload.get("passed") is not True
            or payload.get("runtime", {}).get("adapter_source_sha256")
            != runtime["models/mlx_adapter.py"]
            or note.get("passed") is not True
            or note.get("formal_runner_source_sha256")
            != runtime["runtime/formal_runner.py"]
            or note.get("expanded_logit_metrics_complete") is not True
            or note.get("formal_data_accessed") is not False
        ):
            raise ValueError(f"{model_key}: preflight does not match current regime")
        preflights[model_key] = {
            "path": str(path.resolve()),
            "file_sha256": file_sha256(path),
            "model_id": payload["model_id"],
            "revision": payload["revision"],
        }
    body = {
        "schema_version": SCHEMA,
        "artifact_type": "common_five_model_fit_dev_execution_regime",
        "generation": GENERATION,
        "status": "frozen_for_fit_dev_collection",
        "catalog_path": str(catalog_path.resolve()),
        "catalog_file_sha256": file_sha256(catalog_path),
        "catalog_artifact_sha256": catalog["artifact_sha256"],
        "menu_construction_stratum": catalog["menu_construction_stratum"],
        "model_manifest_path": str(manifest_path.resolve()),
        "model_manifest_file_sha256": file_sha256(manifest_path),
        "model_manifest_artifact_sha256": manifest_payload["artifact_sha256"],
        "model_keys": sorted(manifest_payload["models"]),
        "preflights": preflights,
        "runtime_source_receipts": runtime,
        "fit_and_dev_only": True,
        "test_ids_sources_labels_or_outcomes_accessed": False,
        "private_outcome_material_present": False,
    }
    output_path = Path(output_path).resolve()
    if output_path.exists():
        existing = verify_sealed(json.loads(output_path.read_text()), schema=SCHEMA)
        existing_body = {
            key: value for key, value in existing.items() if key != "artifact_sha256"
        }
        if object_sha256(existing_body) != object_sha256(body):
            raise RuntimeError("existing FIT/DEV regime freeze differs")
        return existing
    return write_sealed(output_path, body)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=PACKAGE_ROOT / "freezes" / f"{GENERATION}_fit_dev.json",
    )
    args = parser.parse_args()
    result = create_freeze(args.output)
    print(json.dumps({"artifact_sha256": result["artifact_sha256"]}, sort_keys=True))


if __name__ == "__main__":
    main()
