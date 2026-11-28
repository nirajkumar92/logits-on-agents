#!/usr/bin/env python3
"""Pre-model coverage audit for the outcome-blind LCPL top-five menu.

This script reads private patch paths only after computing each public lexical
ranking. It never writes a public menu. Aggregate coverage is safe to report;
task-level gold-rank rows remain in the protected evaluator tree.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import statistics
from typing import Any, Mapping


HERE = Path(__file__).resolve().parent
STUDY = HERE.parent / "study"
DEFAULT_V2 = HERE / "manifests" / "task_manifest_v2.json"
DEFAULT_V1 = HERE / "manifests" / "task_manifest.json"
DEFAULT_METADATA = STUDY / "benchmark_data" / "swe_bench_lite_test.json"
DEFAULT_CACHE = HERE / "source_cache_v2"
DEFAULT_PUBLIC_OUTPUT = (
    HERE / "manifests" / "lcpl_menu_coverage_audit_v3_production.json"
)
DEFAULT_PRIVATE_OUTPUT = (
    HERE
    / "protected_evaluator"
    / "lcpl_menu_coverage_audit_v3_production"
    / "private_rows.json"
)
AUDIT_SCHEMA = "lcpl-outcome-blind-production-top5-coverage-audit-v2"
PRIVATE_SCHEMA = "lcpl-outcome-blind-production-top5-private-rows-v2"
SUPERSEDED_NON_PRODUCTION_AUDIT_SHA256 = (
    "8bd7258efc762e8fa58d8ace39a39935d275f88fbecbbd8dcc77d95c585bede6"
)


try:
    from .build_task_manifest import object_sha256
    from .build_task_manifest_v2 import validate_v2
    from .decision_menu_evaluation import patch_paths
    from .decision_menu_harness import (
        MENU_LABELS,
        PRIMARY_MENU_CONSTRUCTION,
        RETRIEVER_VERSION,
        SOURCE_SUFFIXES,
        lexical_file_ranking,
    )
    from .episode_runner import file_sha256, verify_sealed, write_sealed
    from .fetch_v2_sources import (
        EXPECTED_V2_MANIFEST_SHA256,
        cache_paths,
        select_fetch_rows,
    )
except ImportError:  # pragma: no cover
    from build_task_manifest import object_sha256
    from build_task_manifest_v2 import validate_v2
    from decision_menu_evaluation import patch_paths
    from decision_menu_harness import (
        MENU_LABELS,
        PRIMARY_MENU_CONSTRUCTION,
        RETRIEVER_VERSION,
        SOURCE_SUFFIXES,
        lexical_file_ranking,
    )
    from episode_runner import file_sha256, verify_sealed, write_sealed
    from fetch_v2_sources import (
        EXPECTED_V2_MANIFEST_SHA256,
        cache_paths,
        select_fetch_rows,
    )


def _metadata_index(path: Path) -> dict[str, dict[str, Any]]:
    rows = json.loads(Path(path).read_text())
    result = {str(row["instance_id"]): dict(row) for row in rows}
    if len(result) != len(rows):
        raise ValueError("private metadata contains duplicate task IDs")
    return result


def _source_for_entry(
    entry: Mapping[str, Any],
    *,
    cache_root: Path,
    fetch_rows: Mapping[str, Any],
) -> Path:
    if entry.get("source_available") and entry.get("source_path"):
        source = Path(str(entry["source_path"])).resolve()
    else:
        row = fetch_rows.get(str(entry["task_id"]))
        if row is None:
            raise FileNotFoundError(f"no archive-backed source for {entry['task_id']}")
        source = cache_paths(Path(cache_root).resolve(), row).source.resolve()
    if not source.is_dir():
        raise FileNotFoundError(source)
    return source


def _rank_bucket(rank: int | None) -> str:
    if rank is None:
        return "absent"
    if rank == 1:
        return "1"
    if rank <= 5:
        return "2-5"
    if rank <= 10:
        return "6-10"
    if rank <= 20:
        return "11-20"
    if rank <= 50:
        return "21-50"
    return ">50"


def _aggregate(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[str(row[key])].append(row)
    result: dict[str, Any] = {}
    for value, group in sorted(groups.items()):
        exactly_one = sum(row["coverage_class"] == "exactly_one" for row in group)
        result[value] = {
            "task_count": len(group),
            "exactly_one_gold_top5_count": exactly_one,
            "zero_gold_top5_count": sum(
                row["coverage_class"] == "zero" for row in group
            ),
            "multiple_gold_top5_count": sum(
                row["coverage_class"] == "multiple" for row in group
            ),
            "coverage_rate": exactly_one / len(group),
        }
    return result


def run_audit(
    *,
    v2_path: Path = DEFAULT_V2,
    v1_path: Path = DEFAULT_V1,
    metadata_path: Path = DEFAULT_METADATA,
    cache_root: Path = DEFAULT_CACHE,
    public_output: Path = DEFAULT_PUBLIC_OUTPUT,
    private_output: Path = DEFAULT_PRIVATE_OUTPUT,
) -> tuple[dict[str, Any], dict[str, Any]]:
    v2 = json.loads(Path(v2_path).read_text())
    v1 = json.loads(Path(v1_path).read_text())
    validate_v2(v2, v1)
    if v2.get("artifact_sha256") != EXPECTED_V2_MANIFEST_SHA256:
        raise ValueError("coverage audit refuses an unexpected v2 manifest")
    selected = [
        dict(row)
        for split in ("fit", "dev")
        for row in v2["partitions"][split]
    ]
    protected = {
        str(row["task_id"])
        for name in ("test_id_locked", "test_ood_locked", "test_reserves_locked_v2")
        for row in v2["partitions"][name]
    }
    selected_ids = {str(row["task_id"]) for row in selected}
    if selected_ids & protected:
        raise PermissionError("coverage audit intersects TEST or reserve IDs")
    if len(selected) != 160 or len(selected_ids) != 160:
        raise ValueError("coverage audit expects exactly 100 FIT and 60 DEV tasks")

    metadata = _metadata_index(Path(metadata_path))
    fetch_rows = {row.task_id: row for row in select_fetch_rows(v2, scope="all")}
    private_rows: list[dict[str, Any]] = []
    for index, entry in enumerate(
        sorted(selected, key=lambda row: (row["partition"], row["task_id"])),
        start=1,
    ):
        task_id = str(entry["task_id"])
        private = metadata.get(task_id)
        if private is None:
            raise KeyError(f"missing private metadata for {task_id}")
        if (
            str(private.get("repo")) != str(entry["repo"])
            or str(private.get("base_commit")) != str(entry["base_commit"])
        ):
            raise ValueError(f"manifest/private identity mismatch for {task_id}")
        source = _source_for_entry(
            entry, cache_root=Path(cache_root), fetch_rows=fetch_rows
        )

        # Public ranking precedes the patch read in the formal builder. The
        # audit already has the row in memory, but does not inspect its patch
        # until this outcome-blind ranking has completed.
        ranking = lexical_file_ranking(source, str(private["problem_statement"]))
        ranked_paths = [str(row["path"]) for row in ranking["ranking"]]
        rank_by_path = {path: rank for rank, path in enumerate(ranked_paths, start=1)}
        top5 = set(ranked_paths[: len(MENU_LABELS)])

        all_gold = patch_paths(str(private.get("patch", "")))
        eligible_gold = [
            path
            for path in all_gold
            if path in rank_by_path
            and Path(path).suffix.lower() in SOURCE_SUFFIXES
            and (source / path).is_file()
        ]
        covered = sorted(top5.intersection(eligible_gold))
        coverage_class = (
            "exactly_one"
            if len(covered) == 1
            else "zero"
            if not covered
            else "multiple"
        )
        ranks = sorted(rank_by_path[path] for path in eligible_gold)
        private_rows.append(
            {
                "task_id": task_id,
                "split": str(entry["partition"]),
                "repo": str(entry["repo"]),
                "allocation_generation": str(entry["allocation_generation"]),
                "eligible_gold_source_path_count": len(eligible_gold),
                "patch_multiplicity": (
                    "single" if len(eligible_gold) == 1 else "multi" if eligible_gold else "none"
                ),
                "gold_source_path_ranks": ranks,
                "minimum_gold_rank": min(ranks) if ranks else None,
                "minimum_gold_rank_bucket": _rank_bucket(min(ranks) if ranks else None),
                "gold_in_public_top5_count": len(covered),
                "coverage_class": coverage_class,
                "eligible_gold_path_hashes": sorted(
                    hashlib.sha256(path.encode()).hexdigest() for path in eligible_gold
                ),
                "public_top5_set_sha256": object_sha256(sorted(top5)),
            }
        )
        if index % 10 == 0 or index == len(selected):
            print(
                json.dumps(
                    {
                        "processed": index,
                        "total": len(selected),
                        "exactly_one": sum(
                            row["coverage_class"] == "exactly_one"
                            for row in private_rows
                        ),
                    },
                    sort_keys=True,
                ),
                flush=True,
            )

    minimum_ranks = [
        int(row["minimum_gold_rank"])
        for row in private_rows
        if row["minimum_gold_rank"] is not None
    ]
    public_body = {
        "schema_version": AUDIT_SCHEMA,
        "artifact_type": "aggregate_pre_model_outcome_blind_top5_coverage_audit",
        "status": "diagnostic_only_before_clean_source_catalog_and_model_inference",
        "construction": PRIMARY_MENU_CONSTRUCTION,
        "retriever_version": RETRIEVER_VERSION,
        "candidate_role_filter": "production",
        "supersedes_non_production_top5_audit_artifact_sha256": (
            SUPERSEDED_NON_PRODUCTION_AUDIT_SHA256
        ),
        "v2_manifest_artifact_sha256": v2["artifact_sha256"],
        "v2_manifest_file_sha256": file_sha256(Path(v2_path)),
        "metadata_file_sha256": file_sha256(Path(metadata_path)),
        "authorized_task_count": len(private_rows),
        "test_or_reserve_task_count": 0,
        "source_caveat": (
            "pre-restoration trees used only for ranking coverage; retriever skips "
            "__pycache__ and .pyc is not an allowed source suffix; formal menus use "
            "fresh read-only archive extractions"
        ),
        "overall": _aggregate([{**row, "all": "all"} for row in private_rows], "all")["all"],
        "by_split": _aggregate(private_rows, "split"),
        "by_repo": _aggregate(private_rows, "repo"),
        "by_patch_multiplicity": _aggregate(private_rows, "patch_multiplicity"),
        "minimum_gold_rank_histogram": dict(
            sorted(Counter(row["minimum_gold_rank_bucket"] for row in private_rows).items())
        ),
        "minimum_gold_rank_summary": {
            "count": len(minimum_ranks),
            "median": statistics.median(minimum_ranks) if minimum_ranks else None,
            "minimum": min(minimum_ranks) if minimum_ranks else None,
            "maximum": max(minimum_ranks) if minimum_ranks else None,
        },
        "task_level_gold_data_present": False,
        "formal_menu_written": False,
    }
    private_body = {
        "schema_version": PRIVATE_SCHEMA,
        "artifact_type": "private_pre_model_top5_coverage_rows",
        "public_aggregate_sha256_without_seal": object_sha256(public_body),
        "v2_manifest_artifact_sha256": v2["artifact_sha256"],
        "rows": private_rows,
        "model_output_observed": False,
        "formal_menu_written": False,
    }

    public_output = Path(public_output).resolve()
    private_output = Path(private_output).resolve()
    if public_output.exists() or private_output.exists():
        raise FileExistsError("coverage audit outputs already exist; refusing overwrite")
    public_payload = write_sealed(public_output, public_body)
    private_output.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(private_output.parent, 0o700)
    private_payload = write_sealed(private_output, private_body)
    os.chmod(private_output, 0o600)
    return public_payload, private_payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-private-audit", action="store_true")
    parser.add_argument("--v2", type=Path, default=DEFAULT_V2)
    parser.add_argument("--v1", type=Path, default=DEFAULT_V1)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--cache-root", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--public-output", type=Path, default=DEFAULT_PUBLIC_OUTPUT)
    parser.add_argument("--private-output", type=Path, default=DEFAULT_PRIVATE_OUTPUT)
    args = parser.parse_args()
    if not args.allow_private_audit:
        raise PermissionError("coverage audit requires explicit private-audit review")
    public, private = run_audit(
        v2_path=args.v2,
        v1_path=args.v1,
        metadata_path=args.metadata,
        cache_root=args.cache_root,
        public_output=args.public_output,
        private_output=args.private_output,
    )
    print(
        json.dumps(
            {
                "public_output": str(Path(args.public_output).resolve()),
                "public_artifact_sha256": public["artifact_sha256"],
                "private_artifact_sha256": private["artifact_sha256"],
                "overall": public["overall"],
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
