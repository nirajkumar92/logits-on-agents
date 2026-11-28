#!/usr/bin/env python3
"""Fail-closed leakage and reconstruction audit for formal rank-matched menus."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import stat
from typing import Any, Mapping


HERE = Path(__file__).resolve().parent
DEFAULT_CATALOG = HERE / "manifests" / "lcpl_fit_dev_rank_matched_catalog_v1.json"
DEFAULT_PUBLIC_ROOT = HERE / "manifests" / "lcpl_fit_dev_rank_matched_v1"
DEFAULT_PRIVATE_ROOT = HERE / "protected_evaluator" / "lcpl_fit_dev_rank_matched_v1"
DEFAULT_V2 = HERE / "manifests" / "task_manifest_v2.json"
DEFAULT_OUTPUT = HERE / "manifests" / "lcpl_rank_matched_integrity_audit_v1.json"
AUDIT_SCHEMA = "lcpl-rank-matched-leakage-integrity-audit-v1"


try:
    from .build_task_manifest import object_sha256
    from .decision_menu_evaluation import (
        PRIVATE_COVERAGE_SCHEMA,
        PRIVATE_LABEL_SCHEMA,
        PRIVATE_SALT_SCHEMA,
        _salted_order,
    )
    from .decision_menu_harness import (
        MENU_LABELS,
        PUBLIC_DIAGNOSTICS_SCHEMA,
        RANK_MATCHED_DISTRACTOR_POOL_SIZE,
        RANK_MATCHED_GOLD_RANK_CAP,
        RANK_MATCHED_MENU_CONSTRUCTION,
        RETRIEVER_VERSION,
        lexical_file_ranking,
        load_public_menu,
        path_depth_bucket,
        path_role,
        path_size_bucket,
    )
    from .episode_runner import file_sha256, verify_sealed, write_sealed
    from .lcpl_formal_builder import CATALOG_SCHEMA, PRIVATE_BUILD_SCHEMA
except ImportError:  # pragma: no cover
    from build_task_manifest import object_sha256
    from decision_menu_evaluation import (
        PRIVATE_COVERAGE_SCHEMA,
        PRIVATE_LABEL_SCHEMA,
        PRIVATE_SALT_SCHEMA,
        _salted_order,
    )
    from decision_menu_harness import (
        MENU_LABELS,
        PUBLIC_DIAGNOSTICS_SCHEMA,
        RANK_MATCHED_DISTRACTOR_POOL_SIZE,
        RANK_MATCHED_GOLD_RANK_CAP,
        RANK_MATCHED_MENU_CONSTRUCTION,
        RETRIEVER_VERSION,
        lexical_file_ranking,
        load_public_menu,
        path_depth_bucket,
        path_role,
        path_size_bucket,
    )
    from episode_runner import file_sha256, verify_sealed, write_sealed
    from lcpl_formal_builder import CATALOG_SCHEMA, PRIVATE_BUILD_SCHEMA


DIAGNOSTIC_KEYS = {
    "label",
    "path",
    "public_retrieval_rank",
    "public_retrieval_score",
    "matched_public_term_count",
    "path_role",
    "suffix",
    "depth_bucket",
    "size_bucket",
}
FORBIDDEN_PUBLIC_KEYS = {
    "correct_label",
    "correct_path",
    "canonical_gold_label",
    "canonical_gold_path",
    "gold_modified_paths",
    "all_gold_modified_paths",
    "eligible_gold_source_paths",
    "patch",
    "test_patch",
    "FAIL_TO_PASS",
    "PASS_TO_PASS",
    "private_label_artifact_sha256",
}


def _assert_mode(path: Path, expected: int) -> None:
    observed = stat.S_IMODE(path.stat().st_mode)
    if observed != expected:
        raise PermissionError(f"unexpected mode {oct(observed)} for {path}")


def _walk_keys(value: Any) -> set[str]:
    if isinstance(value, Mapping):
        return set(map(str, value)) | set().union(
            *(_walk_keys(item) for item in value.values()), set()
        )
    if isinstance(value, list):
        return set().union(*(_walk_keys(item) for item in value), set())
    return set()


def _under(path: Path, root: Path) -> Path:
    resolved = path.resolve()
    resolved.relative_to(root.resolve())
    return resolved


def _load_sealed(path: Path, schema: str) -> dict[str, Any]:
    return verify_sealed(json.loads(path.read_text()), schema=schema)


def audit(
    *,
    catalog_path: Path = DEFAULT_CATALOG,
    public_root: Path = DEFAULT_PUBLIC_ROOT,
    private_root: Path = DEFAULT_PRIVATE_ROOT,
    v2_path: Path = DEFAULT_V2,
    output_path: Path = DEFAULT_OUTPUT,
) -> dict[str, Any]:
    catalog_path = Path(catalog_path).resolve()
    public_root = Path(public_root).resolve()
    private_root = Path(private_root).resolve()
    output_path = Path(output_path).resolve()
    catalog = _load_sealed(catalog_path, CATALOG_SCHEMA)
    summary_path = private_root / "private_build_summary.json"
    summary = _load_sealed(summary_path, PRIVATE_BUILD_SCHEMA)
    v2 = json.loads(Path(v2_path).read_text())

    if catalog.get("menu_construction_stratum") != RANK_MATCHED_MENU_CONSTRUCTION:
        raise ValueError("catalog is not the strict rank-matched stratum")
    if catalog.get("construction_selector") != "rank_matched":
        raise ValueError("catalog construction selector mismatch")
    if catalog.get("strata_combined") is not False:
        raise ValueError("catalog improperly combines construction strata")
    if catalog.get("private_patch_or_label_present") is not False:
        raise ValueError("catalog advertises private localization material")
    if catalog.get("no_post_model_item_filtering") is not True:
        raise ValueError("catalog permits post-model item filtering")
    leaked_keys = _walk_keys(catalog).intersection(FORBIDDEN_PUBLIC_KEYS)
    if leaked_keys:
        raise ValueError(f"private keys leaked into public catalog: {sorted(leaked_keys)}")
    if summary.get("public_catalog_artifact_sha256") != catalog["artifact_sha256"]:
        raise ValueError("private summary is not bound to the public catalog")
    if summary.get("menu_construction_stratum") != RANK_MATCHED_MENU_CONSTRUCTION:
        raise ValueError("private summary construction mismatch")
    _assert_mode(private_root, 0o700)
    _assert_mode(summary_path, 0o600)

    allowed = {
        str(row["task_id"])
        for split in ("fit", "dev")
        for row in v2["partitions"][split]
    }
    protected = {
        str(row["task_id"])
        for split in ("test_id_locked", "test_ood_locked", "test_reserves_locked_v2")
        for row in v2["partitions"][split]
    }
    items = [dict(value) for value in catalog.get("items", [])]
    item_ids = {str(value["task_id"]) for value in items}
    unavailable = set(map(str, catalog.get("unavailable_task_ids", [])))
    if len(item_ids) != len(items):
        raise ValueError("catalog contains duplicate task IDs")
    if item_ids & protected or unavailable & protected:
        raise PermissionError("catalog or failures intersect TEST/reserve")
    if item_ids | unavailable != allowed or item_ids & unavailable:
        raise ValueError("available/unavailable partition does not equal FIT+DEV")
    if catalog.get("selected_task_count") != len(allowed):
        raise ValueError("catalog selected-task count mismatch")
    if catalog.get("available_item_count") != len(items):
        raise ValueError("catalog available-item count mismatch")
    if catalog.get("unavailable_pre_model_count") != len(unavailable):
        raise ValueError("catalog unavailable count mismatch")

    salt_path = private_root / "rank_matched_private_salts.json"
    salts = _load_sealed(salt_path, PRIVATE_SALT_SCHEMA)
    _assert_mode(salt_path, 0o600)
    for field, secret_field in (
        ("distractor_salt_commitment_sha256", "distractor_salt_hex"),
        ("label_salt_commitment_sha256", "label_permutation_salt_hex"),
    ):
        expected = hashlib.sha256(bytes.fromhex(str(salts[secret_field]))).hexdigest()
        if salts.get(field) != expected:
            raise ValueError(f"private salt commitment mismatch: {field}")

    reconstructed = 0
    diagnostics_verified = 0
    for index, item in enumerate(sorted(items, key=lambda value: value["task_id"]), 1):
        task_id = str(item["task_id"])
        if item.get("menu_construction_stratum") != RANK_MATCHED_MENU_CONSTRUCTION:
            raise ValueError(f"catalog item construction mismatch: {task_id}")
        menu_path = _under(Path(str(item["public_menu_path"])), public_root)
        if menu_path != public_root / f"{task_id}.json":
            raise ValueError(f"noncanonical public menu path: {task_id}")
        if file_sha256(menu_path) != item["public_menu_file_sha256"]:
            raise ValueError(f"public menu file hash mismatch: {task_id}")
        menu = load_public_menu(
            menu_path,
            task_id=task_id,
            repo=str(item["repo"]),
            base_commit=str(item["base_commit"]),
            source_exact_sha256=str(item["source_exact_sha256"]),
            expected_construction=RANK_MATCHED_MENU_CONSTRUCTION,
        )
        if menu["artifact_sha256"] != item["public_menu_artifact_sha256"]:
            raise ValueError(f"public menu artifact mismatch: {task_id}")
        if _walk_keys(menu).intersection(FORBIDDEN_PUBLIC_KEYS):
            raise ValueError(f"private key leaked into public menu: {task_id}")

        source = Path(str(item["source_path"])).resolve()
        ranking = lexical_file_ranking(
            source, str(item["problem_statement"]), role_filter="production"
        )
        ranked_rows = [dict(value) for value in ranking["ranking"]]
        rank_by_path = {
            str(value["path"]): rank
            for rank, value in enumerate(ranked_rows, start=1)
        }
        row_by_path = {str(value["path"]): value for value in ranked_rows}

        private_dir = private_root / task_id
        _assert_mode(private_dir, 0o700)
        label_path = private_dir / "private_localization.json"
        label = _load_sealed(label_path, PRIVATE_LABEL_SCHEMA)
        _assert_mode(label_path, 0o600)
        if label["artifact_sha256"] != summary[
            "available_private_label_artifact_sha256"
        ][task_id]:
            raise ValueError(f"private summary label binding mismatch: {task_id}")
        if label.get("public_menu_artifact_sha256") != menu["artifact_sha256"]:
            raise ValueError(f"private/public menu binding mismatch: {task_id}")
        candidate_by_label = {
            str(value["label"]): str(value["path"])
            for value in menu["candidates"]
        }
        gold_path = str(label["canonical_gold_path"])
        if candidate_by_label.get(str(label["canonical_gold_label"])) != gold_path:
            raise ValueError(f"canonical label/path mismatch: {task_id}")
        gold_rank = rank_by_path.get(gold_path)
        if gold_rank != label.get("gold_public_retrieval_rank"):
            raise ValueError(f"gold rank mismatch: {task_id}")
        if gold_rank is None or gold_rank > RANK_MATCHED_GOLD_RANK_CAP:
            raise ValueError(f"gold rank exceeds frozen cap: {task_id}")

        signature = (
            path_role(gold_path),
            Path(gold_path).suffix.lower(),
            path_depth_bucket(gold_path),
        )
        if label.get("exact_match_signature") != {
            "path_role": signature[0],
            "suffix": signature[1],
            "depth_bucket": signature[2],
        }:
            raise ValueError(f"exact-match signature mismatch: {task_id}")
        all_gold = set(map(str, label["all_gold_modified_paths"]))
        stratum = [
            (rank, row)
            for rank, row in enumerate(ranked_rows, start=1)
            if str(row["path"]) not in all_gold
            and (
                path_role(str(row["path"])),
                Path(str(row["path"])).suffix.lower(),
                path_depth_bucket(str(row["path"])),
            )
            == signature
        ]
        if len(stratum) != label.get("non_gold_exact_stratum_count"):
            raise ValueError(f"exact-stratum count mismatch: {task_id}")
        if len(stratum) < RANK_MATCHED_DISTRACTOR_POOL_SIZE:
            raise ValueError(f"exact-stratum pool too small: {task_id}")
        gold_score = float(row_by_path[gold_path]["retrieval_score"])
        pool = sorted(
            stratum,
            key=lambda pair: (
                abs(math.log1p(pair[0]) - math.log1p(gold_rank)),
                abs(float(pair[1]["retrieval_score"]) - gold_score),
                hashlib.sha256(str(pair[1]["path"]).encode()).hexdigest(),
            ),
        )[:RANK_MATCHED_DISTRACTOR_POOL_SIZE]
        expected_pool_hashes = sorted(
            hashlib.sha256(str(pair[1]["path"]).encode()).hexdigest()
            for pair in pool
        )
        if label.get("distractor_pool_path_hashes") != expected_pool_hashes:
            raise ValueError(f"rank-matched pool mismatch: {task_id}")
        distractors = sorted(
            pool,
            key=lambda pair: _salted_order(
                str(salts["distractor_salt_hex"]),
                namespace="rank-matched-distractor-v1",
                task_id=task_id,
                path=str(pair[1]["path"]),
            ),
        )[:4]
        selected = [gold_path, *[str(pair[1]["path"]) for pair in distractors]]
        selected.sort(
            key=lambda path: _salted_order(
                str(salts["label_permutation_salt_hex"]),
                namespace="rank-matched-label-v1",
                task_id=task_id,
                path=path,
            )
        )
        expected_candidates = [
            {"label": label_name, "path": path}
            for label_name, path in zip(MENU_LABELS, selected, strict=True)
        ]
        if menu["candidates"] != expected_candidates:
            raise ValueError(f"rank-matched menu reconstruction mismatch: {task_id}")
        design = menu["rank_matched_design"]
        if design["distractor_salt_commitment_sha256"] != salts[
            "distractor_salt_commitment_sha256"
        ] or design["label_salt_commitment_sha256"] != salts[
            "label_salt_commitment_sha256"
        ]:
            raise ValueError(f"public/private salt commitment mismatch: {task_id}")
        reconstructed += 1

        diagnostic_path = private_dir / "rank_matched_public_retrieval_diagnostics.json"
        diagnostic = _load_sealed(diagnostic_path, PUBLIC_DIAGNOSTICS_SCHEMA)
        _assert_mode(diagnostic_path, 0o600)
        if diagnostic["artifact_sha256"] != menu[
            "construction_diagnostics_artifact_sha256"
        ]:
            raise ValueError(f"diagnostics commitment mismatch: {task_id}")
        if diagnostic.get("private_gold_marker_present") is not False:
            raise ValueError(f"diagnostics contain a gold marker: {task_id}")
        rows = diagnostic.get("candidate_diagnostics")
        if not isinstance(rows, list) or len(rows) != len(MENU_LABELS):
            raise ValueError(f"diagnostics row count mismatch: {task_id}")
        for candidate, row in zip(menu["candidates"], rows, strict=True):
            if set(row) != DIAGNOSTIC_KEYS:
                raise ValueError(f"asymmetric diagnostics schema: {task_id}")
            path = str(candidate["path"])
            ranked = row_by_path[path]
            expected = {
                "label": candidate["label"],
                "path": path,
                "public_retrieval_rank": rank_by_path[path],
                "public_retrieval_score": float(ranked["retrieval_score"]),
                "matched_public_term_count": len(ranked["matched_terms"]),
                "path_role": path_role(path),
                "suffix": Path(path).suffix.lower(),
                "depth_bucket": path_depth_bucket(path),
                "size_bucket": path_size_bucket((source / path).stat().st_size),
            }
            if row != expected or row["path_role"] != "production":
                raise ValueError(f"diagnostics value mismatch: {task_id}")
        diagnostics_verified += 1
        if index % 20 == 0 or index == len(items):
            print(json.dumps({"verified": index, "total": len(items)}), flush=True)

    public_files = {path.resolve() for path in public_root.glob("*.json")}
    expected_files = {
        Path(str(item["public_menu_path"])).resolve() for item in items
    }
    if public_files != expected_files:
        raise ValueError("public menu root contains unindexed or missing artifacts")
    failure_count = 0
    for task_id in sorted(unavailable):
        private_dir = private_root / task_id
        _assert_mode(private_dir, 0o700)
        failure_path = private_dir / "rank_matched_coverage_failure.json"
        failure = _load_sealed(failure_path, PRIVATE_COVERAGE_SCHEMA)
        _assert_mode(failure_path, 0o600)
        if failure.get("model_output_observed") is not False:
            raise ValueError(f"coverage failure observed model output: {task_id}")
        if failure.get("reason_code") != "rank_matched_gold_rank_exceeds_frozen_cap":
            raise ValueError(f"unexpected coverage failure: {task_id}")
        failure_count += 1

    body = {
        "schema_version": AUDIT_SCHEMA,
        "artifact_type": "aggregate_formal_rank_matched_leakage_integrity_audit",
        "status": "passed_before_model_inference",
        "menu_construction_stratum": RANK_MATCHED_MENU_CONSTRUCTION,
        "retriever_version": RETRIEVER_VERSION,
        "public_catalog_artifact_sha256": catalog["artifact_sha256"],
        "public_catalog_file_sha256": file_sha256(catalog_path),
        "private_build_summary_artifact_sha256": summary["artifact_sha256"],
        "private_salt_receipt_artifact_sha256": salts["artifact_sha256"],
        "authorized_fit_dev_count": len(allowed),
        "verified_available_menu_count": reconstructed,
        "verified_diagnostics_count": diagnostics_verified,
        "verified_pre_model_exclusion_count": failure_count,
        "test_or_reserve_item_count": 0,
        "private_keys_in_public_catalog_count": 0,
        "unindexed_public_menu_count": 0,
        "rank_matched_reconstruction_failure_count": 0,
        "diagnostics_commitment_failure_count": 0,
        "permission_failure_count": 0,
        "model_output_observed": False,
        "strata_combined": False,
    }
    if output_path.exists():
        existing = _load_sealed(output_path, AUDIT_SCHEMA)
        if existing.get("artifact_sha256") != object_sha256(body):
            raise FileExistsError(f"frozen integrity audit differs: {output_path}")
        return existing
    return write_sealed(output_path, body)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-private-audit", action="store_true")
    parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    parser.add_argument("--public-root", type=Path, default=DEFAULT_PUBLIC_ROOT)
    parser.add_argument("--private-root", type=Path, default=DEFAULT_PRIVATE_ROOT)
    parser.add_argument("--v2", type=Path, default=DEFAULT_V2)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if not args.allow_private_audit:
        raise PermissionError("integrity audit requires explicit private-audit review")
    result = audit(
        catalog_path=args.catalog,
        public_root=args.public_root,
        private_root=args.private_root,
        v2_path=args.v2,
        output_path=args.output,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
