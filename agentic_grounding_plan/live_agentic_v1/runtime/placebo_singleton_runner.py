#!/usr/bin/env python3
"""Run placebo controls for repositories with no same-repository donor.

The main placebo runner deliberately fails when a requested donor does not
exist.  This companion handles only the structurally singleton case.  It uses
the unchanged control implementations, omits only the impossible
``same_repository_other_issue`` control, and binds its own source hash into
the sealed actor identity.  The protected analysis therefore reports that
control on its eligible denominator instead of inventing a cross-repository
fallback under a misleading name.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Mapping

from ..controls.placebo import DEFAULT_CONTROL_SPECS
from ..core.artifacts import file_sha256
from ..models.loader import build_model, load_model_receipt
from .formal_runner import FormalRunConfig
from . import placebo_ablation_runner as base


PACKAGE_ROOT = Path(__file__).resolve().parent.parent
SOURCE_NAME = "runtime/placebo_singleton_runner.py"
SAME_REPOSITORY_SCOPE = "same_repository_other_issue"
_BASE_SOURCE_RECEIPTS = base._source_receipts


def _source_receipts() -> dict[str, str]:
    """Return the base receipts plus this explicit repair implementation."""

    return _BASE_SOURCE_RECEIPTS() | {
        SOURCE_NAME: file_sha256(PACKAGE_ROOT / SOURCE_NAME)
    }


def _same_repository_donor_ids(
    target: Mapping[str, Any], actors: Mapping[str, Mapping[str, Any]]
) -> list[str]:
    target_task = str(target["task_id"])
    target_repo = str(target["repo"])
    return sorted(
        task_id
        for task_id, record in actors.items()
        if task_id != target_task
        and str(record["artifact"].get("repo")) == target_repo
        and str(record["artifact"].get("evidence", {}).get("output", "")).strip()
    )


def _singleton_specs():
    omitted = tuple(
        spec
        for spec in DEFAULT_CONTROL_SPECS
        if spec.donor_scope == SAME_REPOSITORY_SCOPE
    )
    if len(omitted) != 1:
        raise RuntimeError("expected exactly one same-repository control")
    return tuple(
        spec
        for spec in DEFAULT_CONTROL_SPECS
        if spec.donor_scope != SAME_REPOSITORY_SCOPE
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="gemma3-1b")
    parser.add_argument("--split", choices=("fit", "dev"), default="dev")
    parser.add_argument("--task-id", action="append", required=True)
    parser.add_argument("--catalog", type=Path, default=base.DEFAULT_CATALOG)
    parser.add_argument("--actor-root", type=Path, default=base.DEFAULT_ACTOR_ROOT)
    parser.add_argument("--output-root", type=Path, default=base.DEFAULT_OUTPUT_ROOT)
    parser.add_argument(
        "--model-manifest", type=Path, default=PACKAGE_ROOT / "model_manifest.json"
    )
    parser.add_argument("--model-preflight", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    catalog = base.verify_catalog(args.catalog)
    catalog_items = {
        str(item["task_id"]): item
        for item in catalog["items"]
        if item["split"] == args.split
    }
    split_actors = base._load_actor_pairs(
        args.actor_root, model_key=args.model, split=args.split
    )
    donor_actors = base._load_actor_pairs(args.actor_root, model_key=args.model)
    requested = set(args.task_id)
    if requested - set(split_actors) or requested - set(catalog_items):
        raise PermissionError(
            f"unknown or incomplete singleton actor tasks: "
            f"{sorted(requested - set(split_actors))}"
        )
    for task_id in sorted(requested):
        donors = _same_repository_donor_ids(
            split_actors[task_id]["artifact"], donor_actors
        )
        if donors:
            raise PermissionError(
                f"{task_id} is not structurally singleton; donors={donors}"
            )

    model_entry, model_receipt = load_model_receipt(
        args.model,
        args.model_manifest,
        preflight_path=args.model_preflight,
    )
    config = FormalRunConfig()
    model = build_model(model_entry, config)
    specs = _singleton_specs()

    # ``run_one`` resolves this function through the base module's globals.
    # The override is process-local and makes the repair source part of every
    # singleton artifact identity without changing the original 30 receipts.
    base._source_receipts = _source_receipts
    for task_id in sorted(requested):
        base.run_one(
            model=model,
            model_key=args.model,
            model_entry=model_entry,
            model_receipt=model_receipt,
            catalog=catalog,
            catalog_item=catalog_items[task_id],
            actor_record=split_actors[task_id],
            donor_actors=donor_actors,
            output_root=args.output_root,
            specs=specs,
            config=config,
            resume=args.resume,
        )


if __name__ == "__main__":
    main()
