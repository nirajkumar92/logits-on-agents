#!/usr/bin/env python3
"""Build the locked LCPL TEST catalog only after the one-way study freeze.

The module is intentionally separate from FIT/DEV construction.  It has no
FIT/DEV selector and refuses reserve rows.  Importing it performs no TEST I/O;
the builder first verifies the study freeze and only then parses the locked
public plan or opens the private metadata needed to construct labels.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
from typing import Any, Mapping


HERE = Path(__file__).resolve().parent
TEST_CATALOG_SCHEMA = "lcpl-locked-test-public-catalog-v1"
TEST_PRIVATE_BUILD_SCHEMA = "lcpl-locked-test-private-build-v1"
SOURCE_RECEIPT_FIELDS = {
    "archive_sha256",
    "clean_catalog_artifact_sha256",
    "clean_entry_sha256",
    "origin",
    "original_receipt_file_sha256",
    "owner_read_only",
    "source_path",
    "source_tree_sha256",
}
PRIVATE_KEYS = {
    "patch", "test_patch", "FAIL_TO_PASS", "PASS_TO_PASS",
    "canonical_gold_path", "canonical_gold_label", "all_gold_modified_paths",
    "eligible_gold_source_paths", "gold_modified_paths", "gold_paths",
    "correct_path", "correct_label", "private_label_artifact_sha256",
}


try:
    from ..evaluation.decision_menu import (
        build_private_item,
        build_private_rank_matched_item,
    )
    from ..harness.decision_menu import (
        MENU_SCHEMA,
        PRIMARY_MENU_CONSTRUCTION,
        RANK_MATCHED_MENU_CONSTRUCTION,
    )
    from ..core.artifacts import file_sha256, object_sha256, verify_sealed, write_sealed
    from .freeze import (
        STUDY_FREEZE_SCHEMA,
        TEST_PLAN_SCHEMA,
        verify_study_freeze,
    )
except ImportError:  # pragma: no cover
    from agentic_grounding_plan.live_agentic_v1.decision_menu_evaluation import (
        build_private_item,
        build_private_rank_matched_item,
    )
    from agentic_grounding_plan.live_agentic_v1.decision_menu_harness import (
        MENU_SCHEMA,
        PRIMARY_MENU_CONSTRUCTION,
        RANK_MATCHED_MENU_CONSTRUCTION,
    )
    from agentic_grounding_plan.live_agentic_v1.core.artifacts import (
        file_sha256,
        object_sha256,
        verify_sealed,
        write_sealed,
    )
    from agentic_grounding_plan.live_agentic_v1.test_protocol.freeze import (
        STUDY_FREEZE_SCHEMA,
        TEST_PLAN_SCHEMA,
        verify_study_freeze,
    )


def _write_once(path: Path, body: Mapping[str, Any]) -> dict[str, Any]:
    path = Path(path).resolve()
    if path.exists():
        existing = verify_sealed(json.loads(path.read_text()), schema=str(body["schema_version"]))
        projection = {key: value for key, value in existing.items() if key != "artifact_sha256"}
        if object_sha256(projection) != object_sha256(dict(body)):
            raise FileExistsError(f"locked TEST artifact differs: {path}")
        return existing
    return write_sealed(path, body)


def _verify_plan(path: Path, freeze: Mapping[str, Any]) -> dict[str, Any]:
    payload = verify_sealed(json.loads(Path(path).read_text()), schema=TEST_PLAN_SCHEMA)
    items = payload.get("items")
    if (
        payload.get("status") != "locked_before_test_access"
        or payload.get("authorized_split") != "test"
        or payload.get("reserve_rows_included") is not False
        or payload.get("menu_construction_stratum")
        != freeze.get("menu_construction_stratum")
        or payload.get("strata_combined") is not False
        or not isinstance(items, list)
        or not items
    ):
        raise PermissionError("locked TEST public plan violates its split/stratum contract")
    def leaked(value: Any) -> bool:
        if isinstance(value, Mapping):
            return bool(set(value).intersection(PRIVATE_KEYS)) or any(
                leaked(child) for child in value.values()
            )
        if isinstance(value, list):
            return any(leaked(child) for child in value)
        return False

    if leaked(items):
        raise ValueError("locked TEST public plan contains private outcome material")
    task_ids = [str(item.get("task_id", "")) for item in items]
    if any(
        not value
        or Path(value).name != value
        or value in {".", ".."}
        or "\\" in value
        for value in task_ids
    ) or len(task_ids) != len(set(task_ids)):
        raise ValueError("locked TEST plan has unsafe or duplicate task IDs")
    for item in items:
        source_receipt = item.get("source_receipt")
        problem = item.get("problem_statement")
        if (
            item.get("split") != "test"
            or item.get("menu_construction_stratum")
            != freeze["menu_construction_stratum"]
            or not isinstance(source_receipt, Mapping)
            or set(source_receipt) != SOURCE_RECEIPT_FIELDS
            or source_receipt.get("origin")
            != "unified_pristine_locked_test_source_catalog"
            or source_receipt.get("owner_read_only") is not True
            or source_receipt.get("source_path") != item.get("source_path")
        ):
            raise ValueError("locked TEST item lacks a pristine read-only receipt")
        if (
            not isinstance(problem, str)
            or not problem.strip()
            or hashlib.sha256(problem.encode()).hexdigest()
            != item.get("public_problem_sha256")
        ):
            raise ValueError("locked TEST item has an invalid public problem receipt")
        # These are deliberately independent commitments.  ``source_exact_sha256``
        # is the exact-tree snapshot used by the actor/menu contract, whereas the
        # clean-source catalog receipt uses its own archival digest definition.
        # They must each be well formed and later reproduced independently; they
        # must not be forced equal.
        for field, value in (
            ("source_exact_sha256", item.get("source_exact_sha256")),
            (
                "source_receipt.source_tree_sha256",
                source_receipt.get("source_tree_sha256"),
            ),
        ):
            if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
                raise ValueError(f"locked TEST item has an invalid {field}")
    return payload


def verify_locked_test_catalog(
    path: Path,
    *,
    study_freeze_path: Path,
    locked_test_plan_path: Path | None = None,
) -> dict[str, Any]:
    """Fail closed on a sealed actor-safe TEST catalog and its study freeze."""

    freeze = verify_study_freeze(
        study_freeze_path,
        locked_test_plan_path=locked_test_plan_path,
        require_current_code=True,
    )
    catalog_path = Path(path).resolve()
    catalog = verify_sealed(
        json.loads(catalog_path.read_text()), schema=TEST_CATALOG_SCHEMA
    )
    items = catalog.get("items")
    if (
        catalog.get("status") != "frozen_for_test_execution"
        or catalog.get("authorized_split") != "test"
        or catalog.get("reserve_rows_included") is not False
        or catalog.get("menu_construction_stratum")
        != freeze.get("menu_construction_stratum")
        or catalog.get("strata_combined") is not False
        or catalog.get("study_freeze_artifact_sha256")
        != freeze.get("artifact_sha256")
        or catalog.get("study_freeze_file_sha256")
        != file_sha256(Path(study_freeze_path))
        or catalog.get("locked_test_plan_file_sha256")
        != freeze.get("locked_test_plan_file_sha256")
        or catalog.get("private_patch_or_label_present") is not False
        or catalog.get("private_label_artifact_hash_present") is not False
        or catalog.get("no_post_model_item_filtering") is not True
        or catalog.get("controller_or_reference_refit_permitted") is not False
        or not isinstance(items, list)
        or not items
        or catalog.get("available_item_count") != len(items)
        or catalog.get("expected_task_count")
        != len(items) + int(catalog.get("unavailable_pre_model_count", -1))
    ):
        raise PermissionError("locked TEST catalog violates its frozen contract")
    selectors = {
        PRIMARY_MENU_CONSTRUCTION: "primary_top5",
        RANK_MATCHED_MENU_CONSTRUCTION: "rank_matched",
    }
    if catalog.get("construction_selector") != selectors[
        freeze["menu_construction_stratum"]
    ]:
        raise ValueError("locked TEST catalog construction selector mismatch")
    def leaked(value: Any) -> bool:
        if isinstance(value, Mapping):
            return bool(set(value).intersection(PRIVATE_KEYS)) or any(
                leaked(child) for child in value.values()
            )
        if isinstance(value, list):
            return any(leaked(child) for child in value)
        return False

    if leaked(catalog):
        raise ValueError("private TEST material leaked into the actor-safe catalog")
    seen: set[str] = set()
    for item in items:
        task_id = str(item.get("task_id", ""))
        receipt = item.get("source_receipt")
        problem = item.get("problem_statement")
        if (
            not task_id
            or Path(task_id).name != task_id
            or task_id in seen
            or item.get("split") != "test"
            or item.get("menu_construction_stratum")
            != freeze["menu_construction_stratum"]
            or item.get("private_label_built") is not True
            or item.get("private_label_path_disclosed_to_actor") is not False
            or not isinstance(receipt, Mapping)
            or set(receipt) != SOURCE_RECEIPT_FIELDS
            or receipt.get("source_path") != item.get("source_path")
            or receipt.get("owner_read_only") is not True
            or not isinstance(problem, str)
            or hashlib.sha256(problem.encode()).hexdigest()
            != item.get("public_problem_sha256")
        ):
            raise ValueError("locked TEST catalog item violates its actor contract")
        seen.add(task_id)
        for field, value in (
            ("source_exact_sha256", item.get("source_exact_sha256")),
            ("clean_source_tree_sha256", receipt.get("source_tree_sha256")),
            ("public_menu_file_sha256", item.get("public_menu_file_sha256")),
            ("public_menu_artifact_sha256", item.get("public_menu_artifact_sha256")),
        ):
            if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
                raise ValueError(f"locked TEST item has an invalid {field}")
        menu_path = Path(str(item.get("public_menu_path", ""))).resolve()
        if not menu_path.is_file() or file_sha256(menu_path) != item[
            "public_menu_file_sha256"
        ]:
            raise PermissionError("locked TEST public menu changed after catalog seal")
    return catalog


def _metadata_index(path: Path) -> dict[str, dict[str, Any]]:
    rows = json.loads(Path(path).read_text())
    if not isinstance(rows, list):
        raise TypeError("private TEST metadata must be a list")
    indexed: dict[str, dict[str, Any]] = {}
    for row in rows:
        task_id = str(row.get("instance_id", ""))
        if not task_id or task_id in indexed:
            raise ValueError("private TEST metadata has blank or duplicate IDs")
        indexed[task_id] = dict(row)
    return indexed


def build_locked_test_catalog(
    *,
    study_freeze_path: Path,
    locked_test_plan_path: Path,
    private_metadata_path: Path,
    public_menu_root: Path,
    private_root: Path,
    catalog_path: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Materialize only the TEST items authorized by an immutable study freeze."""

    freeze = verify_study_freeze(
        study_freeze_path,
        locked_test_plan_path=locked_test_plan_path,
        require_current_code=True,
    )
    plan = _verify_plan(Path(locked_test_plan_path), freeze)
    metadata = _metadata_index(Path(private_metadata_path))
    stratum = str(freeze["menu_construction_stratum"])
    constructor = (
        build_private_item
        if stratum == PRIMARY_MENU_CONSTRUCTION
        else build_private_rank_matched_item
    )
    public_menu_root = Path(public_menu_root).resolve()
    private_root = Path(private_root).resolve()
    catalog_path = Path(catalog_path).resolve()

    def overlaps(left: Path, right: Path) -> bool:
        return left == right or left in right.parents or right in left.parents

    for public_path in (public_menu_root, catalog_path.parent):
        if overlaps(public_path, private_root):
            raise ValueError("actor-safe TEST outputs and protected labels must be disjoint")
    public_items: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    private_receipts: dict[str, str] = {}
    for item in sorted(plan["items"], key=lambda row: str(row["task_id"])):
        task_id = str(item["task_id"])
        private = metadata.get(task_id)
        if private is None:
            raise KeyError(f"locked private TEST metadata lacks {task_id}")
        if (
            str(private.get("repo")) != str(item["repo"])
            or str(private.get("base_commit")) != str(item["base_commit"])
            or private.get("problem_statement") != item["problem_statement"]
        ):
            raise ValueError(f"locked TEST public/private identity mismatch for {task_id}")
        actor_task = {
            "task_id": task_id,
            "repo": item["repo"],
            "base_commit": item["base_commit"],
            "partition": "test",
            # The actor-facing problem is sourced exclusively from the already
            # sealed public TEST plan.  Private metadata may only confirm exact
            # equality; it is never an actor input source.
            "problem_statement": item["problem_statement"],
            "workspace_source": item["source_path"],
        }
        try:
            menu, private_label = constructor(
                private_data=Path(private_metadata_path),
                actor_task=actor_task,
                public_menu_root=public_menu_root,
                private_root=private_root,
            )
        except (ValueError, FileNotFoundError) as exc:
            failures.append(
                {"task_id": task_id, "reason": f"{type(exc).__name__}: {exc}"}
            )
            continue
        if (
            menu.get("schema_version") != MENU_SCHEMA
            or menu.get("construction") != stratum
            or menu.get("source_exact_sha256") != item["source_exact_sha256"]
        ):
            raise ValueError(f"locked TEST menu identity drift for {task_id}")
        menu_path = public_menu_root / f"{task_id}.json"
        private_receipts[task_id] = str(private_label["artifact_sha256"])
        public_items.append(
            {
                **{
                    key: item[key]
                    for key in (
                        "task_id", "split", "repo", "version", "base_commit",
                        "problem_statement", "public_problem_sha256", "source_path",
                        "source_exact_sha256", "source_receipt",
                        "menu_construction_stratum",
                    )
                },
                "public_menu_path": str(menu_path),
                "public_menu_file_sha256": file_sha256(menu_path),
                "public_menu_artifact_sha256": menu["artifact_sha256"],
                "private_label_built": True,
                "private_label_path_disclosed_to_actor": False,
            }
        )
    body = {
        "schema_version": TEST_CATALOG_SCHEMA,
        "artifact_type": "actor_safe_locked_test_lcpl_catalog",
        "status": "frozen_for_test_execution",
        "authorized_split": "test",
        "reserve_rows_included": False,
        "menu_construction_stratum": stratum,
        "construction_selector": (
            "primary_top5"
            if stratum == PRIMARY_MENU_CONSTRUCTION
            else "rank_matched"
        ),
        "strata_combined": False,
        "study_freeze_artifact_sha256": freeze["artifact_sha256"],
        "study_freeze_file_sha256": file_sha256(Path(study_freeze_path)),
        "locked_test_plan_artifact_sha256": plan["artifact_sha256"],
        "locked_test_plan_file_sha256": file_sha256(Path(locked_test_plan_path)),
        "expected_task_count": len(plan["items"]),
        "available_item_count": len(public_items),
        "unavailable_pre_model_count": len(failures),
        "unavailable_task_ids_present": False,
        "items": public_items,
        "private_patch_or_label_present": False,
        "private_label_artifact_hash_present": False,
        "no_post_model_item_filtering": True,
        "controller_or_reference_refit_permitted": False,
    }
    if leaked(body):
        raise ValueError("private TEST material leaked into the final public catalog")
    catalog = _write_once(catalog_path, body)
    private_root.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(private_root, 0o700)
    private_body = {
        "schema_version": TEST_PRIVATE_BUILD_SCHEMA,
        "artifact_type": "protected_locked_test_lcpl_build_summary",
        "public_catalog_artifact_sha256": catalog["artifact_sha256"],
        "study_freeze_artifact_sha256": freeze["artifact_sha256"],
        "menu_construction_stratum": stratum,
        "private_metadata_path": str(Path(private_metadata_path).resolve()),
        "private_metadata_file_sha256": file_sha256(Path(private_metadata_path)),
        "failures": failures,
        "available_private_label_artifact_sha256": {
            task_id: private_receipts[task_id] for task_id in sorted(private_receipts)
        },
    }
    summary_path = private_root / "private_build_summary.json"
    summary = _write_once(summary_path, private_body)
    os.chmod(summary_path, 0o600)
    return catalog, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-locked-test-build", action="store_true")
    parser.add_argument("--study-freeze", type=Path, required=True)
    parser.add_argument("--locked-test-plan", type=Path, required=True)
    parser.add_argument("--private-metadata", type=Path, required=True)
    parser.add_argument("--public-menu-root", type=Path, required=True)
    parser.add_argument("--private-root", type=Path, required=True)
    parser.add_argument("--catalog", type=Path, required=True)
    args = parser.parse_args()
    if not args.allow_locked_test_build:
        raise PermissionError("locked TEST construction requires explicit authorization")
    catalog, _ = build_locked_test_catalog(
        study_freeze_path=args.study_freeze,
        locked_test_plan_path=args.locked_test_plan,
        private_metadata_path=args.private_metadata,
        public_menu_root=args.public_menu_root,
        private_root=args.private_root,
        catalog_path=args.catalog,
    )
    print(json.dumps({"artifact_sha256": catalog["artifact_sha256"]}, sort_keys=True))


if __name__ == "__main__":
    main()
