#!/usr/bin/env python3
"""Pre-model coverage audit for the separate strict rank-matched stratum.

This audit never materializes menus and never observes model output.  It asks
whether each authorized FIT/DEV task could support the prespecified secondary
constructor: one production gold file with public lexical rank at most 50 and
at least twelve non-gold production files matching its suffix and directory-
depth bucket exactly.  Task-level rows remain evaluator-private; only grouped
counts are published.  This stratum must never be pooled with the outcome-
blind public top-five stratum.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import statistics
from typing import Any


HERE = Path(__file__).resolve().parent
DEFAULT_PUBLIC_OUTPUT = (
    HERE / "manifests" / "lcpl_rank_matched_coverage_audit_v1.json"
)
DEFAULT_PRIVATE_OUTPUT = (
    HERE
    / "protected_evaluator"
    / "lcpl_rank_matched_coverage_audit_v1"
    / "private_rows.json"
)
AUDIT_SCHEMA = "lcpl-strict-rank-matched-coverage-audit-v1"
PRIVATE_SCHEMA = "lcpl-strict-rank-matched-private-rows-v1"


try:
    from .build_task_manifest import object_sha256
    from .build_task_manifest_v2 import validate_v2
    from .decision_menu_evaluation import patch_paths
    from .decision_menu_harness import (
        RANK_MATCHED_DISTRACTOR_POOL_SIZE,
        RANK_MATCHED_GOLD_RANK_CAP,
        RANK_MATCHED_MENU_CONSTRUCTION,
        RETRIEVER_VERSION,
        SOURCE_SUFFIXES,
        lexical_file_ranking,
        path_depth_bucket,
        path_role,
    )
    from .episode_runner import file_sha256, write_sealed
    from .fetch_v2_sources import (
        EXPECTED_V2_MANIFEST_SHA256,
        cache_paths,
        select_fetch_rows,
    )
    from .lcpl_menu_coverage_audit import (
        DEFAULT_CACHE,
        DEFAULT_METADATA,
        DEFAULT_V1,
        DEFAULT_V2,
        _metadata_index,
        _source_for_entry,
    )
except ImportError:  # pragma: no cover - direct script use.
    from build_task_manifest import object_sha256
    from build_task_manifest_v2 import validate_v2
    from decision_menu_evaluation import patch_paths
    from decision_menu_harness import (
        RANK_MATCHED_DISTRACTOR_POOL_SIZE,
        RANK_MATCHED_GOLD_RANK_CAP,
        RANK_MATCHED_MENU_CONSTRUCTION,
        RETRIEVER_VERSION,
        SOURCE_SUFFIXES,
        lexical_file_ranking,
        path_depth_bucket,
        path_role,
    )
    from episode_runner import file_sha256, write_sealed
    from fetch_v2_sources import (
        EXPECTED_V2_MANIFEST_SHA256,
        cache_paths,
        select_fetch_rows,
    )
    from lcpl_menu_coverage_audit import (
        DEFAULT_CACHE,
        DEFAULT_METADATA,
        DEFAULT_V1,
        DEFAULT_V2,
        _metadata_index,
        _source_for_entry,
    )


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


def _grouped(rows: list[dict[str, Any]], field: str) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[str(row[field])].append(row)
    output: dict[str, Any] = {}
    for key, group in sorted(groups.items()):
        eligible = sum(bool(row["eligible"]) for row in group)
        output[key] = {
            "task_count": len(group),
            "eligible_count": eligible,
            "eligibility_rate": eligible / len(group),
            "exclusion_reason_counts": dict(
                sorted(
                    Counter(
                        str(row["reason_code"])
                        for row in group
                        if not row["eligible"]
                    ).items()
                )
            ),
        }
    return output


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
        raise ValueError("rank-matched audit refuses an unexpected v2 manifest")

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
        raise PermissionError("rank-matched audit intersects TEST or reserve IDs")
    if len(selected) != 160 or len(selected_ids) != 160:
        raise ValueError("rank-matched audit expects exactly 100 FIT and 60 DEV tasks")

    metadata = _metadata_index(Path(metadata_path))
    fetch_rows = {row.task_id: row for row in select_fetch_rows(v2, scope="all")}
    private_rows: list[dict[str, Any]] = []
    for index, entry in enumerate(
        sorted(selected, key=lambda value: (value["partition"], value["task_id"])),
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

        # Freeze the complete production-only public ranking before opening
        # the patch field below.
        ranking = lexical_file_ranking(
            source,
            str(private["problem_statement"]),
            role_filter="production",
        )
        ranked_rows = [dict(value) for value in ranking["ranking"]]
        rank_by_path = {
            str(value["path"]): rank
            for rank, value in enumerate(ranked_rows, start=1)
        }

        all_gold = patch_paths(str(private.get("patch", "")))
        production_gold = [
            path
            for path in all_gold
            if path in rank_by_path
            and Path(path).suffix.lower() in SOURCE_SUFFIXES
            and path_role(path) == "production"
            and (source / path).is_file()
        ]
        gold_path = production_gold[0] if len(production_gold) == 1 else None
        gold_rank = rank_by_path.get(gold_path) if gold_path is not None else None
        signature = None
        stratum_count = 0
        if gold_path is not None:
            signature = (
                "production",
                Path(gold_path).suffix.lower(),
                path_depth_bucket(gold_path),
            )
            all_gold_set = set(all_gold)
            stratum_count = sum(
                str(value["path"]) not in all_gold_set
                and (
                    path_role(str(value["path"])),
                    Path(str(value["path"])).suffix.lower(),
                    path_depth_bucket(str(value["path"])),
                )
                == signature
                for value in ranked_rows
            )

        if not production_gold:
            reason_code = "no_production_gold_source_path"
        elif len(production_gold) != 1:
            reason_code = "multiple_production_gold_source_paths"
        elif gold_rank is None or gold_rank > RANK_MATCHED_GOLD_RANK_CAP:
            reason_code = "gold_rank_exceeds_frozen_cap"
        elif stratum_count < RANK_MATCHED_DISTRACTOR_POOL_SIZE:
            reason_code = "exact_stratum_has_fewer_than_12_non_gold_files"
        else:
            reason_code = "eligible"

        private_rows.append(
            {
                "task_id": task_id,
                "split": str(entry["partition"]),
                "repo": str(entry["repo"]),
                "allocation_generation": str(entry["allocation_generation"]),
                "eligible": reason_code == "eligible",
                "reason_code": reason_code,
                "production_gold_source_path_count": len(production_gold),
                "gold_rank": gold_rank,
                "gold_rank_bucket": _rank_bucket(gold_rank),
                "exact_match_signature": (
                    {
                        "path_role": signature[0],
                        "suffix": signature[1],
                        "depth_bucket": signature[2],
                    }
                    if signature is not None
                    else None
                ),
                "exact_stratum_non_gold_count": stratum_count,
                "gold_path_hashes": sorted(
                    hashlib.sha256(path.encode()).hexdigest()
                    for path in production_gold
                ),
            }
        )
        if index % 10 == 0 or index == len(selected):
            print(
                json.dumps(
                    {
                        "processed": index,
                        "total": len(selected),
                        "eligible": sum(row["eligible"] for row in private_rows),
                    },
                    sort_keys=True,
                ),
                flush=True,
            )

    gold_ranks = [
        int(row["gold_rank"])
        for row in private_rows
        if row["gold_rank"] is not None
    ]
    stratum_sizes = [
        int(row["exact_stratum_non_gold_count"])
        for row in private_rows
        if row["production_gold_source_path_count"] == 1
    ]
    all_group = _grouped([{**row, "all": "all"} for row in private_rows], "all")[
        "all"
    ]
    public_body = {
        "schema_version": AUDIT_SCHEMA,
        "artifact_type": "aggregate_pre_model_strict_rank_matched_coverage_audit",
        "status": "diagnostic_only_before_clean_source_catalog_and_model_inference",
        "construction": RANK_MATCHED_MENU_CONSTRUCTION,
        "construction_conditioning": "explicitly_gold_conditioned_rank_matched",
        "retriever_version": RETRIEVER_VERSION,
        "candidate_role_filter": "production",
        "frozen_design": {
            "gold_rank_cap": RANK_MATCHED_GOLD_RANK_CAP,
            "exact_match_fields": ["path_role", "suffix", "depth_bucket"],
            "required_non_gold_pool_size": RANK_MATCHED_DISTRACTOR_POOL_SIZE,
            "separate_private_distractor_and_label_salts_required_at_materialization": True,
        },
        "v2_manifest_artifact_sha256": v2["artifact_sha256"],
        "v2_manifest_file_sha256": file_sha256(Path(v2_path)),
        "metadata_file_sha256": file_sha256(Path(metadata_path)),
        "authorized_task_count": len(private_rows),
        "test_or_reserve_task_count": 0,
        "source_caveat": (
            "pre-restoration trees used only for coverage; formal menus use fresh "
            "read-only archive extractions from the sealed clean-source catalog"
        ),
        "overall": all_group,
        "by_split": _grouped(private_rows, "split"),
        "by_repo": _grouped(private_rows, "repo"),
        "reason_counts": dict(
            sorted(Counter(str(row["reason_code"]) for row in private_rows).items())
        ),
        "gold_rank_histogram": dict(
            sorted(Counter(str(row["gold_rank_bucket"]) for row in private_rows).items())
        ),
        "gold_rank_summary": {
            "count": len(gold_ranks),
            "median": statistics.median(gold_ranks) if gold_ranks else None,
            "minimum": min(gold_ranks) if gold_ranks else None,
            "maximum": max(gold_ranks) if gold_ranks else None,
        },
        "exact_stratum_non_gold_count_summary": {
            "count": len(stratum_sizes),
            "median": statistics.median(stratum_sizes) if stratum_sizes else None,
            "minimum": min(stratum_sizes) if stratum_sizes else None,
            "maximum": max(stratum_sizes) if stratum_sizes else None,
        },
        "task_level_gold_data_present": False,
        "formal_menu_written": False,
        "analysis_pooling_policy": (
            "report separately from outcome-blind top-five; never pool estimates"
        ),
    }
    private_body = {
        "schema_version": PRIVATE_SCHEMA,
        "artifact_type": "private_pre_model_strict_rank_matched_coverage_rows",
        "public_aggregate_sha256_without_seal": object_sha256(public_body),
        "v2_manifest_artifact_sha256": v2["artifact_sha256"],
        "rows": private_rows,
        "model_output_observed": False,
        "formal_menu_written": False,
    }

    public_output = Path(public_output).resolve()
    private_output = Path(private_output).resolve()
    if public_output.exists() or private_output.exists():
        raise FileExistsError("rank-matched audit outputs exist; refusing overwrite")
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
        raise PermissionError("rank-matched audit requires explicit private-audit review")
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
