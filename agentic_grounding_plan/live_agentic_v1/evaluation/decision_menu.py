#!/usr/bin/env python3
"""Private post-inference evaluation for live next-file decisions.

The actor-side menu runner never imports this module and never receives a gold
path.  This evaluator derives patch-localization labels from the private
SWE-bench record, seals them under the protected tree, and scores an already
completed actor artifact by hash.  Evaluation therefore cannot affect the
model prompt, candidate menu, retrieval decision, or repository evidence.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import re
import secrets
from typing import Any, Mapping


HERE = Path(__file__).resolve().parent
PACKAGE_ROOT = HERE.parent
STUDY = PACKAGE_ROOT.parent / "study"
DEFAULT_PRIVATE_DATA = STUDY / "benchmark_data" / "swebench_selected_private.json"
DEFAULT_ACTOR_DATA = STUDY / "benchmark_data" / "actor_tasks.json"
DEFAULT_PRIVATE_ROOT = PACKAGE_ROOT / "protected_evaluator" / "decision_menu_smoke_v2"
DEFAULT_PUBLIC_ROOT = PACKAGE_ROOT / "manifests" / "decision_menu_smoke_v2"
PRIVATE_LABEL_SCHEMA = "private-decision-menu-localization-v2"
EVALUATION_SCHEMA = "decision-menu-post-inference-evaluation-v2"
PRIVATE_COVERAGE_SCHEMA = "private-decision-menu-coverage-v1"
PRIVATE_SALT_SCHEMA = "private-rank-matched-menu-salts-v1"


try:
    from ..core.branches import exact_tree_snapshot
    from ..harness.decision_menu import (
        MENU_LABELS,
        MENU_SCHEMA,
        PRIMARY_MENU_CONSTRUCTION,
        PRIMARY_PRIVATE_ELIGIBILITY_RULE,
        PUBLIC_DIAGNOSTICS_SCHEMA,
        RANK_MATCHED_DISTRACTOR_POOL_SIZE,
        RANK_MATCHED_GOLD_RANK_CAP,
        RANK_MATCHED_MENU_CONSTRUCTION,
        RESULT_SCHEMA,
        RETRIEVER_VERSION,
        SOURCE_SUFFIXES,
        _safe_relative_source,
        lexical_file_ranking,
        path_depth_bucket,
        path_role,
        path_size_bucket,
        rank_candidate_files,
    )
    from ..core.artifacts import file_sha256, object_sha256, verify_sealed, write_sealed
except ImportError:  # pragma: no cover
    from agentic_grounding_plan.live_agentic_v1.core.branches import exact_tree_snapshot
    from agentic_grounding_plan.live_agentic_v1.harness.decision_menu import (
        MENU_LABELS,
        MENU_SCHEMA,
        PRIMARY_MENU_CONSTRUCTION,
        PRIMARY_PRIVATE_ELIGIBILITY_RULE,
        PUBLIC_DIAGNOSTICS_SCHEMA,
        RANK_MATCHED_DISTRACTOR_POOL_SIZE,
        RANK_MATCHED_GOLD_RANK_CAP,
        RANK_MATCHED_MENU_CONSTRUCTION,
        RESULT_SCHEMA,
        RETRIEVER_VERSION,
        SOURCE_SUFFIXES,
        _safe_relative_source,
        lexical_file_ranking,
        path_depth_bucket,
        path_role,
        path_size_bucket,
        rank_candidate_files,
    )
    from agentic_grounding_plan.live_agentic_v1.core.artifacts import (
        file_sha256,
        object_sha256,
        verify_sealed,
        write_sealed,
    )


DIFF_HEADER = re.compile(r"^\+\+\+ b/(.+)$", flags=re.MULTILINE)


class MenuCoverageUnavailable(ValueError):
    """Raised before inference when a frozen public top-five lacks one gold."""

    def __init__(self, reason_code: str) -> None:
        self.reason_code = reason_code
        super().__init__(f"item unavailable before inference: {reason_code}")


def patch_paths(patch: str) -> tuple[str, ...]:
    paths = sorted(set(DIFF_HEADER.findall(patch or "")))
    if not paths:
        raise ValueError("private patch has no modified b/ paths")
    if any(not _safe_relative_source(path) for path in paths):
        raise ValueError("private patch contains an unsafe path")
    return tuple(paths)


def _private_row(private_data: Path, task_id: str) -> dict[str, Any]:
    rows = json.loads(private_data.read_text())
    matches = [row for row in rows if row.get("instance_id") == task_id]
    if len(matches) != 1:
        raise ValueError(f"expected one private row for {task_id}, observed {len(matches)}")
    return copy.deepcopy(matches[0])


def _rank_matched_salts(private_root: Path) -> dict[str, Any]:
    """Create or load evaluator-private salts committed before model inference."""

    private_root = Path(private_root).resolve()
    private_root.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(private_root, 0o700)
    path = private_root / "rank_matched_private_salts.json"
    if path.exists():
        payload = verify_sealed(json.loads(path.read_text()), schema=PRIVATE_SALT_SCHEMA)
    else:
        distractor_salt = secrets.token_hex(32)
        label_salt = secrets.token_hex(32)
        body = {
            "schema_version": PRIVATE_SALT_SCHEMA,
            "artifact_type": "private_precommitted_rank_matched_sampling_salts",
            "status": "frozen_before_rank_matched_menu_inference",
            "distractor_salt_hex": distractor_salt,
            "label_permutation_salt_hex": label_salt,
            "distractor_salt_commitment_sha256": hashlib.sha256(
                bytes.fromhex(distractor_salt)
            ).hexdigest(),
            "label_salt_commitment_sha256": hashlib.sha256(
                bytes.fromhex(label_salt)
            ).hexdigest(),
            "salts_disclosed_to_actor": False,
        }
        payload = write_sealed(path, body)
        os.chmod(path, 0o600)
    for key in ("distractor_salt_hex", "label_permutation_salt_hex"):
        value = payload.get(key)
        if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
            raise ValueError("rank-matched private salt receipt is invalid")
    return payload


def _salted_order(salt_hex: str, *, namespace: str, task_id: str, path: str) -> str:
    digest = hashlib.sha256()
    digest.update(bytes.fromhex(salt_hex))
    digest.update(f"\0{namespace}\0{task_id}\0{path}".encode())
    return digest.hexdigest()


def _candidate_diagnostic(
    source: Path,
    *,
    label: str,
    ranking_row: Mapping[str, Any],
    public_rank: int,
) -> dict[str, Any]:
    path = str(ranking_row["path"])
    return {
        "label": label,
        "path": path,
        "public_retrieval_rank": public_rank,
        "public_retrieval_score": float(ranking_row["retrieval_score"]),
        "matched_public_term_count": len(ranking_row["matched_terms"]),
        "path_role": path_role(path),
        "suffix": Path(path).suffix.lower(),
        "depth_bucket": path_depth_bucket(path),
        "size_bucket": path_size_bucket((source / path).stat().st_size),
    }


def build_private_item(
    *,
    private_data: Path,
    actor_task: Mapping[str, Any],
    public_menu_root: Path,
    private_root: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Freeze a public-only top-five, then apply a private coverage gate.

    The candidate set and symmetric construction diagnostics are completed
    using only the public issue and base repository. Only afterward is the
    patch opened. An item is eligible exactly when one patch-modified source
    path is already present in that frozen top-five; gold is never injected.
    """

    task_id = str(actor_task["task_id"])
    private_data = Path(private_data).resolve()
    source = Path(actor_task["workspace_source"]).resolve()
    problem = str(actor_task["problem_statement"])

    # Outcome-blind first stage. Private-row access must remain below this
    # sealed candidate-set construction.
    public_first_stage = rank_candidate_files(source, problem, task_id=task_id)
    source_snapshot = exact_tree_snapshot(source)
    candidates = [dict(candidate) for candidate in public_first_stage["candidates"]]
    candidate_paths = [str(candidate["path"]) for candidate in candidates]

    private_root = Path(private_root).resolve()
    private_directory = private_root / task_id
    private_directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(private_root, 0o700)
    os.chmod(private_directory, 0o700)
    diagnostics_path = private_directory / "public_retrieval_diagnostics.json"
    diagnostics_body = {
        "schema_version": PUBLIC_DIAGNOSTICS_SCHEMA,
        "artifact_type": "actor_withheld_public_only_menu_construction_diagnostics",
        "status": "frozen_before_private_gold_coverage_check_and_model_inference",
        "task_id": task_id,
        "repo": actor_task["repo"],
        "base_commit": actor_task["base_commit"],
        "public_problem_sha256": hashlib.sha256(problem.encode()).hexdigest(),
        "source_exact_sha256": source_snapshot["sha256"],
        "construction": PRIMARY_MENU_CONSTRUCTION,
        "retriever_version": RETRIEVER_VERSION,
        "candidate_role_filter": public_first_stage["candidate_role_filter"],
        "query_terms": public_first_stage["query_terms"],
        "scanned_source_files": public_first_stage["scanned_source_files"],
        "candidate_diagnostics": public_first_stage["candidate_diagnostics"],
        "artifact_baseline_feature_contract": public_first_stage[
            "artifact_baseline_feature_contract"
        ],
        "candidate_set_sha256": object_sha256(candidates),
        "private_gold_marker_present": False,
        "actor_prompt_access": False,
        "disclosure_policy": (
            "withheld from actor/controller until inference artifacts are sealed; "
            "may then be released for construction-artifact baselines"
        ),
    }
    if diagnostics_path.exists():
        diagnostics_payload = verify_sealed(
            json.loads(diagnostics_path.read_text()), schema=PUBLIC_DIAGNOSTICS_SCHEMA
        )
        if object_sha256(diagnostics_body) != object_sha256(
            {
                key: value
                for key, value in diagnostics_payload.items()
                if key != "artifact_sha256"
            }
        ):
            raise FileExistsError(
                f"frozen construction diagnostics differ: {diagnostics_path}"
            )
    else:
        diagnostics_payload = write_sealed(diagnostics_path, diagnostics_body)
        os.chmod(diagnostics_path, 0o600)

    # Private patch access starts only after the public candidate-set receipt.
    row = _private_row(private_data, task_id)
    if row["repo"] != actor_task["repo"] or row["base_commit"] != actor_task["base_commit"]:
        raise ValueError("private/actor repository identity mismatch")
    all_gold = patch_paths(str(row.get("patch", "")))
    eligible_gold = [
        path
        for path in all_gold
        if _safe_relative_source(path)
        and Path(path).suffix.lower() in SOURCE_SUFFIXES
        and (source / path).is_file()
    ]
    covered_gold = sorted(set(candidate_paths).intersection(eligible_gold))
    if len(covered_gold) != 1:
        if not eligible_gold:
            reason_code = "no_patch_modified_source_path_in_base_repository"
        elif not covered_gold:
            reason_code = "public_top5_contains_zero_gold_source_paths"
        else:
            reason_code = "public_top5_contains_multiple_gold_source_paths"
        failure_path = private_directory / "coverage_failure.json"
        failure_body = {
            "schema_version": PRIVATE_COVERAGE_SCHEMA,
            "artifact_type": "private_pre_model_public_top5_coverage_failure",
            "status": "unavailable_before_model_inference",
            "reason_code": reason_code,
            "task_id": task_id,
            "repo": row["repo"],
            "base_commit": row["base_commit"],
            "public_candidate_set_sha256": object_sha256(candidates),
            "public_diagnostics_artifact_sha256": diagnostics_payload[
                "artifact_sha256"
            ],
            "eligible_gold_source_path_count": len(eligible_gold),
            "gold_paths_in_frozen_public_top5_count": len(covered_gold),
            "eligible_gold_path_hashes": sorted(
                hashlib.sha256(path.encode()).hexdigest() for path in eligible_gold
            ),
            "private_source_file_sha256": file_sha256(private_data),
            "private_source_row_sha256": object_sha256(row),
            "candidate_replacement_after_gold_check": False,
            "model_output_observed": False,
        }
        if failure_path.exists():
            existing_failure = verify_sealed(
                json.loads(failure_path.read_text()), schema=PRIVATE_COVERAGE_SCHEMA
            )
            if object_sha256(failure_body) != object_sha256(
                {
                    key: value
                    for key, value in existing_failure.items()
                    if key != "artifact_sha256"
                }
            ):
                raise FileExistsError(f"frozen coverage failure differs: {failure_path}")
        else:
            write_sealed(failure_path, failure_body)
            os.chmod(failure_path, 0o600)
        raise MenuCoverageUnavailable(reason_code)

    canonical_path = covered_gold[0]
    correct_label = next(
        candidate["label"]
        for candidate in candidates
        if candidate["path"] == canonical_path
    )
    public_body = {
        "schema_version": MENU_SCHEMA,
        "artifact_type": "public_canonical_patch_file_localization_menu",
        "status": "frozen_before_model_runs",
        "task_id": task_id,
        "repo": actor_task["repo"],
        "base_commit": actor_task["base_commit"],
        "public_problem_sha256": hashlib.sha256(problem.encode()).hexdigest(),
        "source_exact_sha256": source_snapshot["sha256"],
        "construction": PRIMARY_MENU_CONSTRUCTION,
        "endpoint": "canonical patch file localization proxy for next-action usefulness",
        "retriever_version": RETRIEVER_VERSION,
        "candidate_role_filter": public_first_stage["candidate_role_filter"],
        "query_terms": public_first_stage["query_terms"],
        "candidate_count": len(MENU_LABELS),
        "candidates": candidates,
        "construction_diagnostics_artifact_sha256": diagnostics_payload[
            "artifact_sha256"
        ],
        "private_eligibility_rule": PRIMARY_PRIVATE_ELIGIBILITY_RULE,
        "candidate_replacement_after_private_check": False,
        "private_localization_material_present": False,
        "no_post_model_item_filtering": True,
    }
    public_menu_root = Path(public_menu_root).resolve()
    public_path = public_menu_root / f"{task_id}.json"
    if public_path.exists():
        public_payload = verify_sealed(json.loads(public_path.read_text()), schema=MENU_SCHEMA)
        if object_sha256(public_body) != object_sha256(
            {key: value for key, value in public_payload.items() if key != "artifact_sha256"}
        ):
            raise FileExistsError(f"frozen public menu differs: {public_path}")
    else:
        public_payload = write_sealed(public_path, public_body)

    private_path = private_directory / "private_localization.json"
    private_body = {
        "schema_version": PRIVATE_LABEL_SCHEMA,
        "artifact_type": "private_canonical_patch_file_localization",
        "status": "frozen_before_model_runs",
        "task_id": task_id,
        "repo": row["repo"],
        "base_commit": row["base_commit"],
        "canonical_gold_path": canonical_path,
        "canonical_gold_label": correct_label,
        "all_gold_modified_paths": list(all_gold),
        "eligible_gold_source_paths": list(eligible_gold),
        "gold_path_ambiguity": (
            "single_patch_source_path"
            if len(eligible_gold) == 1
            else "multiple_patch_source_paths_but_exactly_one_in_public_top5"
        ),
        "canonicalization_rule": (
            "the sole gold source path already present in the frozen "
            "outcome-blind public top-five"
        ),
        "other_gold_paths_excluded_from_distractors": True,
        "public_top5_frozen_before_private_patch_read": True,
        "candidate_replacement_after_gold_check": False,
        "public_diagnostics_artifact_sha256": diagnostics_payload[
            "artifact_sha256"
        ],
        "public_diagnostics_path_disclosed_to_actor": False,
        "public_menu_artifact_sha256": public_payload["artifact_sha256"],
        "public_menu_file_sha256": file_sha256(public_path),
        "private_source_file_sha256": file_sha256(private_data),
        "private_source_row_sha256": object_sha256(row),
        "coverage_gate_passed": True,
        "no_post_model_item_filtering": True,
    }
    if private_path.exists():
        private_payload = verify_sealed(
            json.loads(private_path.read_text()), schema=PRIVATE_LABEL_SCHEMA
        )
        if object_sha256(private_body) != object_sha256(
            {key: value for key, value in private_payload.items() if key != "artifact_sha256"}
        ):
            raise FileExistsError(f"frozen private label differs: {private_path}")
    else:
        private_payload = write_sealed(private_path, private_body)
        os.chmod(private_path, 0o600)
    return public_payload, private_payload


def build_private_rank_matched_item(
    *,
    private_data: Path,
    actor_task: Mapping[str, Any],
    public_menu_root: Path,
    private_root: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build the separate, explicitly gold-conditioned rank-matched stratum.

    This constructor is never pooled with the outcome-blind top-five stratum.
    It requires one production gold path within the frozen rank cap and a
    twelve-file non-gold pool matching role, suffix, and depth bucket exactly.
    Four distractors and label positions are chosen with separate evaluator-
    private salts whose commitments are published before model inference.
    """

    task_id = str(actor_task["task_id"])
    private_data = Path(private_data).resolve()
    source = Path(actor_task["workspace_source"]).resolve()
    problem = str(actor_task["problem_statement"])
    private_root = Path(private_root).resolve()
    salts = _rank_matched_salts(private_root)

    # Public ranking is computed before the patch is opened. The subsequent
    # selection is intentionally gold-conditioned and labeled as such.
    ranking = lexical_file_ranking(source, problem, role_filter="production")
    ranked_rows = [dict(value) for value in ranking["ranking"]]
    rank_by_path = {
        str(value["path"]): index
        for index, value in enumerate(ranked_rows, start=1)
    }
    row_by_path = {str(value["path"]): value for value in ranked_rows}

    row = _private_row(private_data, task_id)
    if row["repo"] != actor_task["repo"] or row["base_commit"] != actor_task["base_commit"]:
        raise ValueError("private/actor repository identity mismatch")
    all_gold = patch_paths(str(row.get("patch", "")))
    eligible_gold = [
        path
        for path in all_gold
        if path in rank_by_path
        and Path(path).suffix.lower() in SOURCE_SUFFIXES
        and path_role(path) == "production"
        and (source / path).is_file()
    ]

    private_directory = private_root / task_id
    private_directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(private_directory, 0o700)

    reason_code: str | None = None
    if len(eligible_gold) != 1:
        reason_code = (
            "rank_matched_requires_one_production_gold_source_path"
            if eligible_gold
            else "rank_matched_has_no_production_gold_source_path"
        )
    canonical_path = eligible_gold[0] if len(eligible_gold) == 1 else None
    gold_rank = rank_by_path.get(canonical_path) if canonical_path is not None else None
    if reason_code is None and int(gold_rank) > RANK_MATCHED_GOLD_RANK_CAP:
        reason_code = "rank_matched_gold_rank_exceeds_frozen_cap"

    stratum_rows: list[tuple[int, dict[str, Any]]] = []
    if reason_code is None and canonical_path is not None:
        signature = (
            path_role(canonical_path),
            Path(canonical_path).suffix.lower(),
            path_depth_bucket(canonical_path),
        )
        all_gold_set = set(all_gold)
        stratum_rows = [
            (rank, candidate)
            for rank, candidate in enumerate(ranked_rows, start=1)
            if str(candidate["path"]) not in all_gold_set
            and (
                path_role(str(candidate["path"])),
                Path(str(candidate["path"])).suffix.lower(),
                path_depth_bucket(str(candidate["path"])),
            )
            == signature
        ]
        if len(stratum_rows) < RANK_MATCHED_DISTRACTOR_POOL_SIZE:
            reason_code = "rank_matched_exact_stratum_has_fewer_than_12_non_gold_files"

    if reason_code is not None:
        failure_path = private_directory / "rank_matched_coverage_failure.json"
        failure_body = {
            "schema_version": PRIVATE_COVERAGE_SCHEMA,
            "artifact_type": "private_pre_model_rank_matched_coverage_failure",
            "status": "unavailable_before_model_inference",
            "construction": RANK_MATCHED_MENU_CONSTRUCTION,
            "reason_code": reason_code,
            "task_id": task_id,
            "repo": row["repo"],
            "base_commit": row["base_commit"],
            "eligible_production_gold_source_path_count": len(eligible_gold),
            "gold_rank": gold_rank,
            "rank_cap": RANK_MATCHED_GOLD_RANK_CAP,
            "exact_stratum_non_gold_count": len(stratum_rows),
            "required_pool_size": RANK_MATCHED_DISTRACTOR_POOL_SIZE,
            "salt_artifact_sha256": salts["artifact_sha256"],
            "distractor_salt_commitment_sha256": salts[
                "distractor_salt_commitment_sha256"
            ],
            "label_salt_commitment_sha256": salts[
                "label_salt_commitment_sha256"
            ],
            "model_output_observed": False,
        }
        if failure_path.exists():
            existing = verify_sealed(
                json.loads(failure_path.read_text()), schema=PRIVATE_COVERAGE_SCHEMA
            )
            if object_sha256(failure_body) != object_sha256(
                {key: value for key, value in existing.items() if key != "artifact_sha256"}
            ):
                raise FileExistsError(f"frozen rank-matched failure differs: {failure_path}")
        else:
            write_sealed(failure_path, failure_body)
            os.chmod(failure_path, 0o600)
        raise MenuCoverageUnavailable(reason_code)

    assert canonical_path is not None and gold_rank is not None
    gold_score = float(row_by_path[canonical_path]["retrieval_score"])
    pool = sorted(
        stratum_rows,
        key=lambda item: (
            abs(math.log1p(item[0]) - math.log1p(gold_rank)),
            abs(float(item[1]["retrieval_score"]) - gold_score),
            hashlib.sha256(str(item[1]["path"]).encode()).hexdigest(),
        ),
    )[:RANK_MATCHED_DISTRACTOR_POOL_SIZE]
    selected_distractors = sorted(
        pool,
        key=lambda item: _salted_order(
            str(salts["distractor_salt_hex"]),
            namespace="rank-matched-distractor-v1",
            task_id=task_id,
            path=str(item[1]["path"]),
        ),
    )[:4]
    selected_paths = [canonical_path, *[str(item[1]["path"]) for item in selected_distractors]]
    selected_paths.sort(
        key=lambda path: _salted_order(
            str(salts["label_permutation_salt_hex"]),
            namespace="rank-matched-label-v1",
            task_id=task_id,
            path=path,
        )
    )
    candidates = [
        {"label": label, "path": path}
        for label, path in zip(MENU_LABELS, selected_paths, strict=True)
    ]
    correct_label = next(
        candidate["label"]
        for candidate in candidates
        if candidate["path"] == canonical_path
    )
    source_snapshot = exact_tree_snapshot(source)
    candidate_diagnostics = [
        _candidate_diagnostic(
            source,
            label=str(candidate["label"]),
            ranking_row=row_by_path[str(candidate["path"])],
            public_rank=rank_by_path[str(candidate["path"])],
        )
        for candidate in candidates
    ]
    diagnostics_path = private_directory / "rank_matched_public_retrieval_diagnostics.json"
    diagnostics_body = {
        "schema_version": PUBLIC_DIAGNOSTICS_SCHEMA,
        "artifact_type": "actor_withheld_rank_matched_menu_construction_diagnostics",
        "status": "frozen_before_model_inference",
        "task_id": task_id,
        "repo": actor_task["repo"],
        "base_commit": actor_task["base_commit"],
        "public_problem_sha256": hashlib.sha256(problem.encode()).hexdigest(),
        "source_exact_sha256": source_snapshot["sha256"],
        "construction": RANK_MATCHED_MENU_CONSTRUCTION,
        "construction_conditioning": "explicitly_gold_conditioned_rank_matched",
        "retriever_version": RETRIEVER_VERSION,
        "candidate_role_filter": "production",
        "query_terms": ranking["query_terms"],
        "scanned_source_files": ranking["scanned_source_files"],
        "candidate_diagnostics": candidate_diagnostics,
        "artifact_baseline_feature_contract": [
            "public_retrieval_rank",
            "public_retrieval_score",
            "matched_public_term_count",
            "path_role",
            "suffix",
            "depth_bucket",
            "size_bucket",
        ],
        "candidate_set_sha256": object_sha256(candidates),
        "private_gold_marker_present": False,
        "actor_prompt_access": False,
        "disclosure_policy": "withheld until inference artifacts are sealed",
    }
    if diagnostics_path.exists():
        diagnostics_payload = verify_sealed(
            json.loads(diagnostics_path.read_text()), schema=PUBLIC_DIAGNOSTICS_SCHEMA
        )
        if object_sha256(diagnostics_body) != object_sha256(
            {key: value for key, value in diagnostics_payload.items() if key != "artifact_sha256"}
        ):
            raise FileExistsError(f"frozen rank-matched diagnostics differ: {diagnostics_path}")
    else:
        diagnostics_payload = write_sealed(diagnostics_path, diagnostics_body)
        os.chmod(diagnostics_path, 0o600)

    public_body = {
        "schema_version": MENU_SCHEMA,
        "artifact_type": "public_rank_matched_canonical_patch_file_localization_menu",
        "status": "frozen_before_model_runs",
        "task_id": task_id,
        "repo": actor_task["repo"],
        "base_commit": actor_task["base_commit"],
        "public_problem_sha256": hashlib.sha256(problem.encode()).hexdigest(),
        "source_exact_sha256": source_snapshot["sha256"],
        "construction": RANK_MATCHED_MENU_CONSTRUCTION,
        "construction_conditioning": "explicitly_gold_conditioned_rank_matched",
        "endpoint": "rank-matched canonical patch file localization proxy",
        "retriever_version": RETRIEVER_VERSION,
        "candidate_role_filter": "production",
        "query_terms": ranking["query_terms"],
        "candidate_count": len(MENU_LABELS),
        "candidates": candidates,
        "construction_diagnostics_artifact_sha256": diagnostics_payload[
            "artifact_sha256"
        ],
        "rank_matched_design": {
            "gold_rank_cap": RANK_MATCHED_GOLD_RANK_CAP,
            "exact_match_fields": ["path_role", "suffix", "depth_bucket"],
            "distractor_pool_size": RANK_MATCHED_DISTRACTOR_POOL_SIZE,
            "selected_distractor_count": 4,
            "distractor_salt_commitment_sha256": salts[
                "distractor_salt_commitment_sha256"
            ],
            "label_salt_commitment_sha256": salts[
                "label_salt_commitment_sha256"
            ],
        },
        "candidate_replacement_after_private_check": False,
        "private_localization_material_present": False,
        "no_post_model_item_filtering": True,
    }
    public_menu_root = Path(public_menu_root).resolve()
    public_path = public_menu_root / f"{task_id}.json"
    if public_path.exists():
        public_payload = verify_sealed(json.loads(public_path.read_text()), schema=MENU_SCHEMA)
        if object_sha256(public_body) != object_sha256(
            {key: value for key, value in public_payload.items() if key != "artifact_sha256"}
        ):
            raise FileExistsError(f"frozen rank-matched public menu differs: {public_path}")
    else:
        public_payload = write_sealed(public_path, public_body)

    private_path = private_directory / "private_localization.json"
    private_body = {
        "schema_version": PRIVATE_LABEL_SCHEMA,
        "artifact_type": "private_rank_matched_canonical_patch_file_localization",
        "status": "frozen_before_model_runs",
        "construction": RANK_MATCHED_MENU_CONSTRUCTION,
        "task_id": task_id,
        "repo": row["repo"],
        "base_commit": row["base_commit"],
        "canonical_gold_path": canonical_path,
        "canonical_gold_label": correct_label,
        "all_gold_modified_paths": list(all_gold),
        "eligible_gold_source_paths": list(eligible_gold),
        "gold_path_ambiguity": "single_patch_source_path",
        "canonicalization_rule": "unique production gold source path",
        "other_gold_paths_excluded_from_distractors": True,
        "gold_public_retrieval_rank": gold_rank,
        "rank_cap": RANK_MATCHED_GOLD_RANK_CAP,
        "exact_match_signature": {
            "path_role": path_role(canonical_path),
            "suffix": Path(canonical_path).suffix.lower(),
            "depth_bucket": path_depth_bucket(canonical_path),
        },
        "non_gold_exact_stratum_count": len(stratum_rows),
        "distractor_pool_path_hashes": sorted(
            hashlib.sha256(str(item[1]["path"]).encode()).hexdigest() for item in pool
        ),
        "salt_artifact_sha256": salts["artifact_sha256"],
        "salts_disclosed_to_actor": False,
        "public_diagnostics_artifact_sha256": diagnostics_payload[
            "artifact_sha256"
        ],
        "public_diagnostics_path_disclosed_to_actor": False,
        "public_menu_artifact_sha256": public_payload["artifact_sha256"],
        "public_menu_file_sha256": file_sha256(public_path),
        "private_source_file_sha256": file_sha256(private_data),
        "private_source_row_sha256": object_sha256(row),
        "coverage_gate_passed": True,
        "no_post_model_item_filtering": True,
        "candidate_replacement_after_gold_check": False,
    }
    if private_path.exists():
        private_payload = verify_sealed(
            json.loads(private_path.read_text()), schema=PRIVATE_LABEL_SCHEMA
        )
        if object_sha256(private_body) != object_sha256(
            {key: value for key, value in private_payload.items() if key != "artifact_sha256"}
        ):
            raise FileExistsError(f"frozen rank-matched private label differs: {private_path}")
    else:
        private_payload = write_sealed(private_path, private_body)
        os.chmod(private_path, 0o600)
    return public_payload, private_payload


def build_private_label(
    *,
    private_data: Path,
    task_id: str,
    output_root: Path,
) -> dict[str, Any]:
    """Build one private label receipt; no test selector or patch is copied."""

    private_data = Path(private_data).resolve()
    output_root = Path(output_root).resolve()
    row = _private_row(private_data, task_id)
    paths = patch_paths(str(row.get("patch", "")))
    directory = output_root / task_id
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(output_root, 0o700)
    os.chmod(directory, 0o700)
    output = directory / "private_localization.json"
    if output.exists():
        existing = verify_sealed(
            json.loads(output.read_text()), schema=PRIVATE_LABEL_SCHEMA
        )
        return existing
    body = {
        "schema_version": PRIVATE_LABEL_SCHEMA,
        "artifact_type": "private_patch_localization_only",
        "task_id": task_id,
        "repo": row["repo"],
        "base_commit": row["base_commit"],
        "gold_modified_paths": list(paths),
        "gold_modified_path_count": len(paths),
        "private_source_file_sha256": file_sha256(private_data),
        "private_source_row_sha256": object_sha256(row),
        "excluded_private_fields": [
            "patch text",
            "test_patch",
            "FAIL_TO_PASS",
            "PASS_TO_PASS",
            "hints_text",
        ],
    }
    payload = write_sealed(output, body)
    os.chmod(output, 0o600)
    return payload


def evaluate_actor_result(
    *,
    actor_result_path: Path,
    private_label_path: Path,
    output_path: Path,
) -> dict[str, Any]:
    """Score an immutable actor artifact after inference has completed."""

    actor_result_path = Path(actor_result_path).resolve()
    private_label_path = Path(private_label_path).resolve()
    actor = verify_sealed(json.loads(actor_result_path.read_text()), schema=RESULT_SCHEMA)
    private = verify_sealed(
        json.loads(private_label_path.read_text()), schema=PRIVATE_LABEL_SCHEMA
    )
    if actor["task_id"] != private["task_id"]:
        raise ValueError("actor/private task mismatch")
    if actor["repo"] != private["repo"] or actor["base_commit"] != private["base_commit"]:
        raise ValueError("actor/private repository identity mismatch")
    if actor.get("protected_evaluation", {}).get("invoked"):
        raise ValueError("actor artifact claims prior protected evaluation")

    candidates = actor["menu"]["candidates"]
    if [candidate["label"] for candidate in candidates] != list(MENU_LABELS):
        raise ValueError("actor menu labels are not the frozen A-E set")
    path_by_label = {candidate["label"]: candidate["path"] for candidate in candidates}
    if len(path_by_label) != len(MENU_LABELS):
        raise ValueError("actor menu labels are duplicated")
    if "canonical_gold_path" in private:
        if actor["menu"].get("artifact_sha256") != private["public_menu_artifact_sha256"]:
            raise ValueError("actor used a different public menu than the private label receipt")
        canonical_path = private["canonical_gold_path"]
        canonical_label = private["canonical_gold_label"]
        if path_by_label.get(canonical_label) != canonical_path:
            raise ValueError("private canonical label is not an exact member of the actor menu")
        other_gold = set(private["all_gold_modified_paths"]) - {canonical_path}
        if other_gold.intersection(path_by_label.values()):
            raise ValueError("a noncanonical gold path leaked into the distractor set")
        gold = {canonical_path}
        covered_labels = [canonical_label]
    else:  # Synthetic/legacy unit-test fixture.
        gold = set(private["gold_modified_paths"])
        covered_labels = sorted(
            label for label, path in path_by_label.items() if path in gold
        )
    initial_label = actor["initial_decision"]["choice"]
    final_label = actor["final_decision"]["choice"]
    if initial_label not in path_by_label or final_label not in path_by_label:
        raise ValueError("actor selected a label outside its menu")

    initial_correct = path_by_label[initial_label] in gold
    final_correct = path_by_label[final_label] in gold
    initial_mass = sum(
        float(actor["initial_decision"]["candidate_probabilities"][label])
        for label in covered_labels
    )
    final_mass = sum(
        float(actor["final_decision"]["candidate_probabilities"][label])
        for label in covered_labels
    )
    evaluable = bool(covered_labels)
    body = {
        "schema_version": EVALUATION_SCHEMA,
        "artifact_type": "post_inference_private_localization_score",
        "task_id": actor["task_id"],
        "actor_result_path": str(actor_result_path),
        "actor_result_file_sha256": file_sha256(actor_result_path),
        "actor_result_artifact_sha256": actor["artifact_sha256"],
        "private_label_artifact_sha256": private["artifact_sha256"],
        "private_label_path_disclosed_to_actor": False,
        "menu_gold_coverage": evaluable,
        "covered_gold_action_count": len(covered_labels),
        "initial_correct": initial_correct if evaluable else None,
        "final_correct": final_correct if evaluable else None,
        "correctness_delta": (
            int(final_correct) - int(initial_correct) if evaluable else None
        ),
        "initial_gold_probability_mass": initial_mass if evaluable else None,
        "final_gold_probability_mass": final_mass if evaluable else None,
        "gold_probability_mass_delta": final_mass - initial_mass if evaluable else None,
        "retrieval_executed": bool(actor["retrieval_decision"]["retrieve"]),
        "reconsideration_executed": bool(actor["retrieval_decision"].get("reconsider")),
        "decision_changed": bool(actor["decision_changed"]),
        "interpretation": (
            "canonical patch file localization is a proxy for next-action usefulness; "
            "this is not a universal best-inspection label or end-to-end repair success claim"
        ),
        "private_gold_paths_in_public_receipt": False,
    }
    output_path = Path(output_path).resolve()
    if output_path.exists():
        raise FileExistsError(output_path)
    return write_sealed(output_path, body)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    build = subparsers.add_parser("build-private-label")
    build.add_argument("--allow-private-build", action="store_true")
    build.add_argument("--private-data", type=Path, default=DEFAULT_PRIVATE_DATA)
    build.add_argument("--task-id", action="append", required=True)
    build.add_argument("--output-root", type=Path, default=DEFAULT_PRIVATE_ROOT)
    items = subparsers.add_parser("build-smoke-items")
    items.add_argument("--allow-private-build", action="store_true")
    items.add_argument("--private-data", type=Path, default=DEFAULT_PRIVATE_DATA)
    items.add_argument("--actor-data", type=Path, default=DEFAULT_ACTOR_DATA)
    items.add_argument("--task-id", action="append", required=True)
    items.add_argument("--public-menu-root", type=Path, default=DEFAULT_PUBLIC_ROOT)
    items.add_argument("--private-root", type=Path, default=DEFAULT_PRIVATE_ROOT)
    evaluate = subparsers.add_parser("evaluate")
    evaluate.add_argument("--actor-result", type=Path, required=True)
    evaluate.add_argument("--private-label", type=Path, required=True)
    evaluate.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if args.command == "build-private-label":
        if not args.allow_private_build:
            raise PermissionError("private label construction requires explicit review flag")
        for task_id in sorted(set(args.task_id)):
            payload = build_private_label(
                private_data=args.private_data,
                task_id=task_id,
                output_root=args.output_root,
            )
            print(
                json.dumps(
                    {
                        "task_id": task_id,
                        "private_label_artifact_sha256": payload["artifact_sha256"],
                        "output": str((args.output_root / task_id / "private_localization.json").resolve()),
                    },
                    sort_keys=True,
                )
            )
        return
    if args.command == "build-smoke-items":
        if not args.allow_private_build:
            raise PermissionError("private item construction requires explicit review flag")
        actor_rows = json.loads(Path(args.actor_data).read_text())
        actor_by_id = {row["task_id"]: row for row in actor_rows}
        for task_id in sorted(set(args.task_id)):
            handle_directory = (
                HERE
                / "manifests"
                / "evaluator_handles"
                / "engineering_smoke"
                / task_id
            )
            if len(list(handle_directory.glob("*.json"))) != 1:
                raise PermissionError(
                    f"smoke item lacks one qualified opaque evaluator handle: {task_id}"
                )
            if task_id not in actor_by_id:
                raise KeyError(task_id)
            public, private = build_private_item(
                private_data=args.private_data,
                actor_task=actor_by_id[task_id],
                public_menu_root=args.public_menu_root,
                private_root=args.private_root,
            )
            print(
                json.dumps(
                    {
                        "task_id": task_id,
                        "public_menu_artifact_sha256": public["artifact_sha256"],
                        "private_label_artifact_sha256": private["artifact_sha256"],
                        "status": "frozen_before_model_runs",
                    },
                    sort_keys=True,
                )
            )
        return
    payload = evaluate_actor_result(
        actor_result_path=args.actor_result,
        private_label_path=args.private_label,
        output_path=args.output,
    )
    print(
        json.dumps(
            {
                "task_id": payload["task_id"],
                "menu_gold_coverage": payload["menu_gold_coverage"],
                "initial_correct": payload["initial_correct"],
                "final_correct": payload["final_correct"],
                "artifact_sha256": payload["artifact_sha256"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
