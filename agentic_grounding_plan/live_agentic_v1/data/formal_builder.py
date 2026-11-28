#!/usr/bin/env python3
"""Pre-inference FIT/DEV item construction for the LCPL benchmark.

This is the only LCPL component that reads the private SWE-bench patch field.
It publishes sealed actor-safe menus and a public FIT/DEV catalog, while gold
labels and construction failures remain in a mode-0700 evaluator tree. The
outcome-blind top-five and explicitly gold-conditioned rank-matched designs
use separate roots and catalogs and can never be combined. TEST and reserve
partitions are structurally unselectable.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Mapping, Sequence


HERE = Path(__file__).resolve().parent
PACKAGE_ROOT = HERE.parent
STUDY = PACKAGE_ROOT.parent / "study"
CATALOG_SCHEMA = "lcpl-fit-dev-public-catalog-v2"
PRIVATE_BUILD_SCHEMA = "lcpl-fit-dev-private-build-v2"
ALLOWED_SPLITS = ("fit", "dev")

DEFAULT_V2 = PACKAGE_ROOT / "manifests" / "task_manifest_v2.json"
DEFAULT_V1 = PACKAGE_ROOT / "manifests" / "task_manifest.json"
DEFAULT_METADATA = STUDY / "benchmark_data" / "swe_bench_lite_test.json"
DEFAULT_CLEAN_SOURCE_CATALOG = PACKAGE_ROOT / "clean_source_cache_v2" / "catalog.json"
DEFAULT_PUBLIC_MENUS = PACKAGE_ROOT / "manifests" / "lcpl_fit_dev_v2"
DEFAULT_PRIVATE_ROOT = PACKAGE_ROOT / "protected_evaluator" / "lcpl_fit_dev_v2"
DEFAULT_CATALOG = PACKAGE_ROOT / "manifests" / "lcpl_fit_dev_catalog_v2.json"
DEFAULT_RANK_MATCHED_PUBLIC_MENUS = (
    PACKAGE_ROOT / "manifests" / "lcpl_fit_dev_rank_matched_v1"
)
DEFAULT_RANK_MATCHED_PRIVATE_ROOT = (
    PACKAGE_ROOT / "protected_evaluator" / "lcpl_fit_dev_rank_matched_v1"
)
DEFAULT_RANK_MATCHED_CATALOG = (
    PACKAGE_ROOT / "manifests" / "lcpl_fit_dev_rank_matched_catalog_v1.json"
)
CONSTRUCTION_CHOICES = ("primary_top5", "rank_matched")


try:
    from ..build_task_manifest import object_sha256
    from ..build_task_manifest_v2 import validate_v2
    from ..evaluation.decision_menu import (
        build_private_item,
        build_private_rank_matched_item,
    )
    from ..harness.decision_menu import (
        MENU_SCHEMA,
        PRIMARY_MENU_CONSTRUCTION,
        RANK_MATCHED_MENU_CONSTRUCTION,
    )
    from ..core.artifacts import file_sha256, write_sealed
    from .source_materialization import EXPECTED_V2_MANIFEST_SHA256
    from ..clean_source_catalog import (
        catalog_index,
        validate_clean_source_catalog,
    )
except ImportError:  # pragma: no cover
    from agentic_grounding_plan.live_agentic_v1.build_task_manifest import object_sha256
    from agentic_grounding_plan.live_agentic_v1.build_task_manifest_v2 import validate_v2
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
        write_sealed,
    )
    from agentic_grounding_plan.live_agentic_v1.fetch_v2_sources import (
        EXPECTED_V2_MANIFEST_SHA256,
    )
    from agentic_grounding_plan.live_agentic_v1.clean_source_catalog import (
        catalog_index,
        validate_clean_source_catalog,
    )


REQUIRED_MENU_SCHEMA = MENU_SCHEMA


def construction_id(name: str) -> str:
    if name == "primary_top5":
        return PRIMARY_MENU_CONSTRUCTION
    if name == "rank_matched":
        return RANK_MATCHED_MENU_CONSTRUCTION
    raise ValueError(f"unknown LCPL construction: {name!r}")


def default_roots(name: str) -> tuple[Path, Path, Path]:
    if name == "primary_top5":
        return DEFAULT_PUBLIC_MENUS, DEFAULT_PRIVATE_ROOT, DEFAULT_CATALOG
    if name == "rank_matched":
        return (
            DEFAULT_RANK_MATCHED_PUBLIC_MENUS,
            DEFAULT_RANK_MATCHED_PRIVATE_ROOT,
            DEFAULT_RANK_MATCHED_CATALOG,
        )
    raise ValueError(f"unknown LCPL construction: {name!r}")


def _load_manifests(v2_path: Path, v1_path: Path) -> tuple[dict, dict]:
    v2 = json.loads(Path(v2_path).read_text())
    v1 = json.loads(Path(v1_path).read_text())
    validate_v2(v2, v1)
    if v2.get("artifact_sha256") != EXPECTED_V2_MANIFEST_SHA256:
        raise ValueError("LCPL builder refuses an unexpected v2 manifest")
    return v2, v1


def _metadata_index(path: Path) -> dict[str, dict[str, Any]]:
    rows = json.loads(Path(path).read_text())
    if not isinstance(rows, list):
        raise TypeError("SWE-bench metadata must be a list")
    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        task_id = str(row.get("instance_id", ""))
        if not task_id or task_id in result:
            raise ValueError("private metadata has a blank or duplicate instance_id")
        result[task_id] = dict(row)
    return result


def resolve_public_source(
    entry: Mapping[str, Any],
    *,
    v2_manifest: Mapping[str, Any],
    clean_catalog: Mapping[str, Any],
    clean_sources_by_id: Mapping[str, Mapping[str, Any]],
) -> tuple[Path, dict[str, Any]]:
    """Resolve one FIT/DEV source exclusively through the sealed clean catalog."""

    split = str(entry.get("partition"))
    task_id = str(entry.get("task_id"))
    if split not in ALLOWED_SPLITS:
        raise PermissionError(f"LCPL source resolution forbids split {split!r}")
    if clean_catalog.get("provenance", {}).get(
        "v2_manifest_artifact_sha256"
    ) != v2_manifest["artifact_sha256"]:
        raise ValueError("clean source catalog and v2 manifest differ")
    clean = clean_sources_by_id.get(task_id)
    if clean is None:
        raise FileNotFoundError(f"clean source catalog lacks authorized task {task_id}")
    expected = {
        "task_id": task_id,
        "split": split,
        "repo": entry["repo"],
        "version": entry["version"],
        "base_commit": entry["base_commit"],
        "allocation_generation": entry["allocation_generation"],
    }
    if any(clean.get(field) != value for field, value in expected.items()):
        raise ValueError(f"clean source identity mismatch for {task_id}")
    source = Path(str(clean["source_path"])).resolve()
    if not source.is_dir() or source.is_symlink():
        raise FileNotFoundError(source)
    return source, {
        "origin": "unified_pristine_fit_dev_source_catalog",
        "clean_catalog_artifact_sha256": clean_catalog["artifact_sha256"],
        "clean_entry_sha256": object_sha256(dict(clean)),
        "source_tree_sha256": clean["source_tree_sha256"],
        "source_path": str(source),
        "archive_sha256": clean["archive_sha256"],
        "original_receipt_file_sha256": clean[
            "original_receipt_file_sha256"
        ],
        "owner_read_only": clean["owner_read_only"],
    }


def build_catalog(
    *,
    v2_path: Path = DEFAULT_V2,
    v1_path: Path = DEFAULT_V1,
    metadata_path: Path = DEFAULT_METADATA,
    clean_source_catalog_path: Path = DEFAULT_CLEAN_SOURCE_CATALOG,
    public_menu_root: Path | None = None,
    private_root: Path | None = None,
    catalog_path: Path | None = None,
    splits: Sequence[str] = ALLOWED_SPLITS,
    task_ids: set[str] | None = None,
    construction: str = "primary_top5",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build actor-safe items and evaluator-private labels before inference."""

    stratum = construction_id(construction)
    default_public, default_private, default_catalog = default_roots(construction)
    public_menu_root = Path(public_menu_root or default_public).resolve()
    private_root = Path(private_root or default_private).resolve()
    catalog_path = Path(catalog_path or default_catalog).resolve()
    item_builder = (
        build_private_item
        if stratum == PRIMARY_MENU_CONSTRUCTION
        else build_private_rank_matched_item
    )
    requested = tuple(dict.fromkeys(str(value) for value in splits))
    if not requested or any(value not in ALLOWED_SPLITS for value in requested):
        raise PermissionError("LCPL construction accepts FIT and DEV only")
    v2, v1 = _load_manifests(Path(v2_path), Path(v1_path))
    metadata = _metadata_index(Path(metadata_path))
    clean_catalog = validate_clean_source_catalog(
        Path(clean_source_catalog_path),
        verify_files=True,
        v2_manifest_path=Path(v2_path),
        v1_manifest_path=Path(v1_path),
    )
    clean_sources = catalog_index(clean_catalog)
    protected_ids = {
        str(row["task_id"])
        for name in ("test_id_locked", "test_ood_locked", "test_reserves_locked_v2")
        for row in v2["partitions"][name]
    }
    selected_rows = [
        dict(row)
        for split in requested
        for row in v2["partitions"][split]
        if task_ids is None or str(row["task_id"]) in task_ids
    ]
    selected_ids = {str(row["task_id"]) for row in selected_rows}
    if task_ids is not None and selected_ids != set(task_ids):
        unknown = sorted(set(task_ids) - selected_ids)
        raise PermissionError(f"requested IDs are absent from authorized FIT/DEV: {unknown}")
    if selected_ids & protected_ids:
        raise PermissionError("LCPL construction intersects TEST or reserve IDs")

    public_items: list[dict[str, Any]] = []
    private_failures: list[dict[str, str]] = []
    private_label_receipts: dict[str, str] = {}
    for entry in sorted(selected_rows, key=lambda row: (row["partition"], row["task_id"])):
        task_id = str(entry["task_id"])
        row = metadata.get(task_id)
        if row is None:
            private_failures.append({"task_id": task_id, "reason": "metadata_missing"})
            continue
        public_identity = {
            "repo": str(row.get("repo")),
            "base_commit": str(row.get("base_commit")),
            "problem_sha256": __import__("hashlib").sha256(
                str(row.get("problem_statement", "")).encode()
            ).hexdigest(),
        }
        expected_identity = {
            "repo": str(entry["repo"]),
            "base_commit": str(entry["base_commit"]),
            "problem_sha256": str(entry["public_problem_sha256"]),
        }
        if public_identity != expected_identity:
            raise ValueError(f"manifest/metadata public identity mismatch for {task_id}")
        source, source_receipt = resolve_public_source(
            entry,
            v2_manifest=v2,
            clean_catalog=clean_catalog,
            clean_sources_by_id=clean_sources,
        )
        actor_task = {
            "task_id": task_id,
            "repo": entry["repo"],
            "version": entry["version"],
            "base_commit": entry["base_commit"],
            "partition": entry["partition"],
            "problem_statement": row["problem_statement"],
            "workspace_source": str(source),
        }
        try:
            public_menu, private_label = item_builder(
                private_data=Path(metadata_path),
                actor_task=actor_task,
                public_menu_root=public_menu_root,
                private_root=private_root,
            )
        except (ValueError, FileNotFoundError) as exc:
            private_failures.append(
                {"task_id": task_id, "reason": f"{type(exc).__name__}: {exc}"}
            )
            continue
        if public_menu.get("schema_version") != REQUIRED_MENU_SCHEMA:
            raise ValueError(
                f"LCPL builder requires {REQUIRED_MENU_SCHEMA} for {task_id}"
            )
        if public_menu.get("construction") != stratum:
            raise ValueError(f"LCPL menu construction drift for {task_id}")
        menu_path = public_menu_root / f"{task_id}.json"
        private_label_receipts[task_id] = str(private_label["artifact_sha256"])
        public_items.append(
            {
                "task_id": task_id,
                "split": entry["partition"],
                "repo": entry["repo"],
                "version": entry["version"],
                "base_commit": entry["base_commit"],
                "problem_statement": row["problem_statement"],
                "public_problem_sha256": entry["public_problem_sha256"],
                "source_path": str(source),
                "source_exact_sha256": public_menu["source_exact_sha256"],
                "source_receipt": source_receipt,
                "public_menu_path": str(menu_path),
                "public_menu_file_sha256": file_sha256(menu_path),
                "public_menu_artifact_sha256": public_menu["artifact_sha256"],
                "menu_construction_stratum": stratum,
                "private_label_built": True,
                "private_label_path_disclosed_to_actor": False,
            }
        )

    public_body = {
        "schema_version": CATALOG_SCHEMA,
        "artifact_type": "actor_safe_fit_dev_lcpl_catalog",
        "status": "frozen_before_model_runs",
        "menu_construction_stratum": stratum,
        "construction_selector": construction,
        "strata_combined": False,
        "authorized_splits": list(requested),
        "test_or_reserve_rows_included": False,
        "v2_manifest_artifact_sha256": v2["artifact_sha256"],
        "v2_manifest_file_sha256": file_sha256(Path(v2_path)),
        "v1_manifest_artifact_sha256": v1["artifact_sha256"],
        "clean_source_catalog_path": str(Path(clean_source_catalog_path).resolve()),
        "clean_source_catalog_file_sha256": file_sha256(
            Path(clean_source_catalog_path)
        ),
        "clean_source_catalog_artifact_sha256": clean_catalog[
            "artifact_sha256"
        ],
        "metadata_public_identity_source_sha256": file_sha256(Path(metadata_path)),
        "selected_task_count": len(selected_rows),
        "available_item_count": len(public_items),
        "unavailable_pre_model_count": len(private_failures),
        "unavailable_task_ids": sorted(row["task_id"] for row in private_failures),
        "items": public_items,
        "private_patch_or_label_present": False,
        "no_post_model_item_filtering": True,
        "required_public_menu_schema": REQUIRED_MENU_SCHEMA,
    }
    if catalog_path.exists():
        existing = json.loads(catalog_path.read_text())
        candidate = dict(public_body)
        if existing.get("artifact_sha256") != object_sha256(candidate):
            raise FileExistsError(f"frozen LCPL catalog differs: {catalog_path}")
        public_payload = existing
    else:
        public_payload = write_sealed(catalog_path, public_body)

    private_root.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(private_root, 0o700)
    private_summary_path = private_root / "private_build_summary.json"
    private_body = {
        "schema_version": PRIVATE_BUILD_SCHEMA,
        "artifact_type": "private_fit_dev_lcpl_build_summary",
        "menu_construction_stratum": stratum,
        "construction_selector": construction,
        "strata_combined": False,
        "public_catalog_artifact_sha256": public_payload["artifact_sha256"],
        "metadata_file_sha256": file_sha256(Path(metadata_path)),
        "failures": private_failures,
        "available_private_label_artifact_sha256": {
            task_id: private_label_receipts[task_id]
            for task_id in sorted(private_label_receipts)
        },
    }
    if private_summary_path.exists():
        existing_private = json.loads(private_summary_path.read_text())
        if existing_private.get("artifact_sha256") != object_sha256(private_body):
            raise FileExistsError("frozen private LCPL build summary differs")
        private_payload = existing_private
    else:
        private_payload = write_sealed(private_summary_path, private_body)
        os.chmod(private_summary_path, 0o600)
    return public_payload, private_payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-private-build", action="store_true")
    parser.add_argument("--v2", type=Path, default=DEFAULT_V2)
    parser.add_argument("--v1", type=Path, default=DEFAULT_V1)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument(
        "--clean-source-catalog",
        type=Path,
        default=DEFAULT_CLEAN_SOURCE_CATALOG,
    )
    parser.add_argument(
        "--construction", choices=CONSTRUCTION_CHOICES, default="primary_top5"
    )
    parser.add_argument("--public-menu-root", type=Path)
    parser.add_argument("--private-root", type=Path)
    parser.add_argument("--catalog", type=Path)
    parser.add_argument("--split", action="append", choices=ALLOWED_SPLITS)
    parser.add_argument("--task-id", action="append")
    args = parser.parse_args()
    if not args.allow_private_build:
        raise PermissionError("formal LCPL item construction requires explicit private-build review")
    public, private = build_catalog(
        v2_path=args.v2,
        v1_path=args.v1,
        metadata_path=args.metadata,
        clean_source_catalog_path=args.clean_source_catalog,
        public_menu_root=args.public_menu_root,
        private_root=args.private_root,
        catalog_path=args.catalog,
        splits=args.split or ALLOWED_SPLITS,
        task_ids=set(args.task_id) if args.task_id else None,
        construction=args.construction,
    )
    _, _, default_catalog = default_roots(args.construction)
    catalog_output = Path(args.catalog or default_catalog).resolve()
    print(
        json.dumps(
            {
                "catalog": str(catalog_output),
                "menu_construction_stratum": public[
                    "menu_construction_stratum"
                ],
                "catalog_artifact_sha256": public["artifact_sha256"],
                "available_item_count": public["available_item_count"],
                "unavailable_pre_model_count": public["unavailable_pre_model_count"],
                "private_summary_artifact_sha256": private["artifact_sha256"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
