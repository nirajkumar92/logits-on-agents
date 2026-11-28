#!/usr/bin/env python3
"""Private post-inference evaluation of formal LCPL paired actor artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any, Mapping


HERE = Path(__file__).resolve().parent
PACKAGE_ROOT = HERE.parent
PAIR_SCHEMA = "lcpl-formal-paired-actor-v2"
EVALUATION_SCHEMA = "lcpl-formal-paired-evaluation-v2"
ALLOWED_SPLITS = ("fit", "dev")
DEFAULT_PRIVATE_ROOT = PACKAGE_ROOT / "protected_evaluator" / "lcpl_fit_dev_v2"
DEFAULT_RANK_MATCHED_PRIVATE_ROOT = (
    PACKAGE_ROOT / "protected_evaluator" / "lcpl_fit_dev_rank_matched_v1"
)


try:
    from ..harness.decision_menu import (
        MENU_SCHEMA,
        PRIMARY_MENU_CONSTRUCTION,
        PRIMARY_PRIVATE_ELIGIBILITY_RULE,
        RANK_MATCHED_DISTRACTOR_POOL_SIZE,
        RANK_MATCHED_GOLD_RANK_CAP,
        RANK_MATCHED_MENU_CONSTRUCTION,
        RETRIEVER_VERSION,
    )
    from .decision_menu import PRIVATE_LABEL_SCHEMA
    from ..core.artifacts import file_sha256, object_sha256, verify_sealed, write_sealed
except ImportError:  # pragma: no cover
    from agentic_grounding_plan.live_agentic_v1.decision_menu_harness import (
        MENU_SCHEMA,
        PRIMARY_MENU_CONSTRUCTION,
        PRIMARY_PRIVATE_ELIGIBILITY_RULE,
        RANK_MATCHED_DISTRACTOR_POOL_SIZE,
        RANK_MATCHED_GOLD_RANK_CAP,
        RANK_MATCHED_MENU_CONSTRUCTION,
        RETRIEVER_VERSION,
    )
    from agentic_grounding_plan.live_agentic_v1.decision_menu_evaluation import (
        PRIVATE_LABEL_SCHEMA,
    )
    from agentic_grounding_plan.live_agentic_v1.core.artifacts import (
        file_sha256,
        object_sha256,
        verify_sealed,
        write_sealed,
    )


def _safe_task_component(task_id: Any) -> str:
    value = str(task_id)
    if (
        not value
        or Path(value).name != value
        or value in {".", ".."}
        or "\\" in value
    ):
        raise ValueError(f"unsafe actor task ID: {value!r}")
    return value


def _default_private_root(stratum: Any) -> Path:
    if stratum == PRIMARY_MENU_CONSTRUCTION:
        return DEFAULT_PRIVATE_ROOT
    if stratum == RANK_MATCHED_MENU_CONSTRUCTION:
        return DEFAULT_RANK_MATCHED_PRIVATE_ROOT
    raise ValueError("actor pair has an unknown LCPL menu stratum")


def _score_decision(
    decision: Mapping[str, Any],
    canonical_path: str,
    candidate_paths: set[str],
) -> dict[str, Any]:
    probabilities = decision.get("path_probabilities")
    if not isinstance(probabilities, Mapping) or canonical_path not in probabilities:
        raise ValueError("balanced decision does not score the private canonical path")
    numeric = {str(path): float(value) for path, value in probabilities.items()}
    if (
        set(numeric) != candidate_paths
        or any(not math.isfinite(value) or value < 0.0 or value > 1.0 for value in numeric.values())
        or abs(math.fsum(numeric.values()) - 1.0) > 1e-9
    ):
        raise ValueError("balanced decision has an invalid path distribution")
    selected = str(decision.get("choice_path"))
    if selected not in numeric:
        raise ValueError("balanced decision selected a path outside its distribution")
    return {
        "correct": selected == canonical_path,
        "canonical_probability_mass": numeric[canonical_path],
        "eligible_for_primary_choice_analysis": bool(
            decision.get("valid_primary_use", False)
        ),
    }


def evaluate_pair(
    *,
    actor_pair_path: Path,
    private_label_path: Path,
    output_path: Path,
    resume: bool = False,
) -> dict[str, Any]:
    actor_pair_path = Path(actor_pair_path).resolve()
    private_label_path = Path(private_label_path).resolve()
    actor = verify_sealed(json.loads(actor_pair_path.read_text()), schema=PAIR_SCHEMA)
    private = verify_sealed(
        json.loads(private_label_path.read_text()), schema=PRIVATE_LABEL_SCHEMA
    )
    if actor.get("status") != "completed" or actor.get("split") not in ALLOWED_SPLITS:
        raise PermissionError("private LCPL evaluator accepts completed FIT/DEV pairs only")
    for key in ("task_id", "repo", "base_commit"):
        if actor.get(key) != private.get(key):
            raise ValueError(f"actor/private {key} mismatch")
    if actor.get("protected_evaluation", {}).get("invoked"):
        raise ValueError("actor pair claims prior protected evaluation")
    if (
        actor.get("protected_evaluation", {}).get("private_material_available_to_actor")
        is not False
        or actor.get("workspace_clone_created") is not False
        or actor.get("source_workspace_unchanged") is not True
        or actor.get("source_exact_sha256_before")
        != actor.get("source_exact_sha256_after")
        or actor.get("full_vocab_vectors_persisted") is not False
    ):
        raise ValueError("actor pair violates the read-only/private-data contract")
    menu = actor["public_menu"]
    if menu.get("schema_version") != MENU_SCHEMA:
        raise ValueError("actor pair does not contain the current public menu schema")
    menu_body = dict(menu)
    menu_claimed = menu_body.pop("artifact_sha256", None)
    if menu_claimed != object_sha256(menu_body):
        raise ValueError("actor pair contains an invalid nested public-menu seal")
    stratum = actor.get("menu_construction_stratum")
    selectors = {
        PRIMARY_MENU_CONSTRUCTION: "primary_top5",
        RANK_MATCHED_MENU_CONSTRUCTION: "rank_matched",
    }
    if (
        stratum not in selectors
        or menu.get("construction") != stratum
        or actor.get("construction_selector") != selectors[stratum]
        or actor.get("strata_combined") is not False
    ):
        raise ValueError("actor pair does not bind exactly one approved menu stratum")
    expected_menu_contract = {
        "retriever_version": RETRIEVER_VERSION,
        "candidate_role_filter": "production",
        "candidate_replacement_after_private_check": False,
        "private_localization_material_present": False,
        "no_post_model_item_filtering": True,
    }
    if stratum == PRIMARY_MENU_CONSTRUCTION:
        expected_menu_contract["private_eligibility_rule"] = (
            PRIMARY_PRIVATE_ELIGIBILITY_RULE
        )
    else:
        expected_menu_contract["construction_conditioning"] = (
            "explicitly_gold_conditioned_rank_matched"
        )
    menu_mismatches = [
        key
        for key, expected in expected_menu_contract.items()
        if menu.get(key) != expected
    ]
    if menu_mismatches:
        raise ValueError(f"actor public-menu contract mismatch: {menu_mismatches}")
    if stratum == RANK_MATCHED_MENU_CONSTRUCTION:
        design = menu.get("rank_matched_design")
        if (
            not isinstance(design, Mapping)
            or design.get("gold_rank_cap") != RANK_MATCHED_GOLD_RANK_CAP
            or design.get("distractor_pool_size")
            != RANK_MATCHED_DISTRACTOR_POOL_SIZE
            or design.get("selected_distractor_count") != 4
            or design.get("exact_match_fields")
            != ["path_role", "suffix", "depth_bucket"]
        ):
            raise ValueError("actor rank-matched menu has an invalid frozen design")
        for key in (
            "distractor_salt_commitment_sha256",
            "label_salt_commitment_sha256",
        ):
            value = design.get(key)
            if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
                raise ValueError("actor rank-matched menu lacks a salt commitment")
    candidates = menu.get("candidates")
    if (
        not isinstance(candidates, list)
        or len(candidates) != 5
        or [row.get("label") for row in candidates] != list("ABCDE")
        or any(set(row) != {"label", "path"} for row in candidates)
    ):
        raise ValueError("actor public menu does not contain exact A-E path rows")
    diagnostics_commitment = menu.get("construction_diagnostics_artifact_sha256")
    if not isinstance(diagnostics_commitment, str) or not re.fullmatch(
        r"[0-9a-f]{64}", diagnostics_commitment
    ):
        raise ValueError("actor public menu lacks its construction commitment")
    if menu.get("artifact_sha256") != private.get("public_menu_artifact_sha256"):
        raise ValueError("actor/private public menu receipt mismatch")
    expected_private_contract = {
        "status": "frozen_before_model_runs",
        "coverage_gate_passed": True,
        "candidate_replacement_after_gold_check": False,
        "public_diagnostics_artifact_sha256": diagnostics_commitment,
        "public_diagnostics_path_disclosed_to_actor": False,
        "other_gold_paths_excluded_from_distractors": True,
        "no_post_model_item_filtering": True,
    }
    if stratum == PRIMARY_MENU_CONSTRUCTION:
        expected_private_contract.update(
            {
                "artifact_type": "private_canonical_patch_file_localization",
                "public_top5_frozen_before_private_patch_read": True,
            }
        )
    else:
        expected_private_contract.update(
            {
                "artifact_type": (
                    "private_rank_matched_canonical_patch_file_localization"
                ),
                "construction": RANK_MATCHED_MENU_CONSTRUCTION,
                "salts_disclosed_to_actor": False,
                "rank_cap": RANK_MATCHED_GOLD_RANK_CAP,
            }
        )
    private_mismatches = [
        key
        for key, expected in expected_private_contract.items()
        if private.get(key) != expected
    ]
    if private_mismatches:
        raise ValueError(f"private coverage-gate contract mismatch: {private_mismatches}")
    if stratum == RANK_MATCHED_MENU_CONSTRUCTION:
        gold_rank = private.get("gold_public_retrieval_rank")
        signature = private.get("exact_match_signature")
        pool_hashes = private.get("distractor_pool_path_hashes")
        stratum_count = private.get("non_gold_exact_stratum_count")
        if (
            isinstance(gold_rank, bool)
            or not isinstance(gold_rank, int)
            or not 1 <= gold_rank <= RANK_MATCHED_GOLD_RANK_CAP
            or not isinstance(signature, Mapping)
            or set(signature) != {"path_role", "suffix", "depth_bucket"}
            or signature.get("path_role") != "production"
            or not isinstance(pool_hashes, list)
            or len(pool_hashes) != RANK_MATCHED_DISTRACTOR_POOL_SIZE
            or len(set(pool_hashes)) != len(pool_hashes)
            or any(
                not isinstance(value, str)
                or not re.fullmatch(r"[0-9a-f]{64}", value)
                for value in pool_hashes
            )
            or isinstance(stratum_count, bool)
            or not isinstance(stratum_count, int)
            or stratum_count < RANK_MATCHED_DISTRACTOR_POOL_SIZE
        ):
            raise ValueError("private rank-matched construction receipt is invalid")
    canonical_path = str(private["canonical_gold_path"])
    candidate_paths = {str(row["path"]) for row in candidates}
    if len(candidate_paths) != 5:
        raise ValueError("actor public menu contains duplicate paths")
    if canonical_path not in candidate_paths:
        raise ValueError("private canonical path is absent from actor menu")
    menu_label = next(
        str(row["label"]) for row in menu["candidates"] if row["path"] == canonical_path
    )
    if menu_label != str(private.get("canonical_gold_label")):
        raise ValueError("private canonical label does not match the sealed public menu")
    other_gold = set(private.get("all_gold_modified_paths", [])) - {canonical_path}
    if candidate_paths & other_gold:
        raise ValueError("noncanonical gold path appears as an actor distractor")
    primary_receipts = actor.get("primary_token_matched_receipts")
    if not isinstance(primary_receipts, list) or len(primary_receipts) != 5:
        raise ValueError("actor lacks five token-matched primary receipts")
    evidence_rotations = actor.get("evidence_decision", {}).get("rotation_receipts", [])
    placebo_rotations = actor.get("placebo_decision", {}).get("rotation_receipts", [])
    if len(evidence_rotations) != 5 or len(placebo_rotations) != 5:
        raise ValueError("actor primary decisions lack five cyclic rotations")
    paths_by_label = {label: set() for label in ("A", "B", "C", "D", "E")}
    for expected_shift, row in enumerate(primary_receipts):
        mapping = row.get("label_to_path", {})
        if set(mapping) != set(paths_by_label) or set(mapping.values()) != candidate_paths:
            raise ValueError("actor token-matched receipt has an invalid label-path map")
        for label, path in mapping.items():
            paths_by_label[label].add(path)
        neutral = dict(row.get("neutral_mask_receipt", {}))
        claimed = neutral.pop("receipt_sha256", None)
        suffix_count = neutral.get("common_suffix_token_count")
        prefix_count = neutral.get("common_prefix_token_count")
        span_count = neutral.get("real_differing_span_token_count")
        real_count = row.get("real_prompt_token_count")
        masked_count = row.get("masked_prompt_token_count")
        evidence_rotation = evidence_rotations[expected_shift]
        placebo_rotation = placebo_rotations[expected_shift]
        if (
            row.get("shift") != expected_shift
            or claimed != object_sha256(neutral)
            or neutral.get("schema_version") != "token-matched-neutral-prompt-v1"
            or not neutral.get("exact_total_prompt_token_count_preserved")
            or not neutral.get("exact_completion_boundary_suffix_preserved")
            or not neutral.get("forbidden_strings_absent_from_filler")
            or not neutral.get("special_token_ids_excluded")
            or isinstance(suffix_count, bool)
            or not isinstance(suffix_count, int)
            or suffix_count <= 0
            or isinstance(prefix_count, bool)
            or not isinstance(prefix_count, int)
            or prefix_count <= 0
            or isinstance(span_count, bool)
            or not isinstance(span_count, int)
            or span_count <= 0
            or isinstance(real_count, bool)
            or not isinstance(real_count, int)
            or real_count <= 0
            or isinstance(masked_count, bool)
            or not isinstance(masked_count, int)
            or masked_count <= 0
            or prefix_count + span_count + suffix_count != real_count
            or neutral.get("neutral_filler_token_count")
            != span_count
            or neutral.get("full_prompt_token_ids_persisted") is not False
            or row.get("real_prompt_sha256") != neutral.get("real_prompt_sha256")
            or row.get("masked_prompt_sha256") != neutral.get("masked_prompt_sha256")
            or row.get("real_prompt_token_count")
            != row.get("masked_prompt_token_count")
            or row.get("real_prompt_token_count")
            != neutral.get("real_prompt_token_count")
            or row.get("masked_prompt_token_count")
            != neutral.get("masked_prompt_token_count")
            or row.get("real_label_validation_receipt_sha256")
            != row.get("masked_label_validation_receipt_sha256")
            or evidence_rotation.get("shift") != expected_shift
            or placebo_rotation.get("shift") != expected_shift
            or evidence_rotation.get("label_to_path") != mapping
            or placebo_rotation.get("label_to_path") != mapping
            or evidence_rotation.get("prompt_sha256")
            != row.get("real_prompt_sha256")
            or placebo_rotation.get("prompt_sha256")
            != row.get("masked_prompt_sha256")
            or evidence_rotation.get("prompt_token_count") != real_count
            or placebo_rotation.get("prompt_token_count") != masked_count
            or evidence_rotation.get("prompt_binding_receipt_sha256") is not None
            or placebo_rotation.get("prompt_binding_receipt_sha256")
            != claimed
            or evidence_rotation.get("label_validation_receipt_sha256")
            != row.get("real_label_validation_receipt_sha256")
            or placebo_rotation.get("label_validation_receipt_sha256")
            != row.get("masked_label_validation_receipt_sha256")
        ):
            raise ValueError("actor token-matched primary receipt is invalid")
    if any(paths != candidate_paths for paths in paths_by_label.values()):
        raise ValueError("actor cyclic receipts do not put every path under every label")
    for name, decision in (
        ("evidence", actor.get("evidence_decision", {})),
        ("placebo", actor.get("placebo_decision", {})),
    ):
        if (
            decision.get("permutation_count") != 5
            or decision.get("pooling_rule")
            != "cyclic_mean_log_probability_then_path_softmax"
            or decision.get("full_prompt_token_ids_persisted") is not False
            or decision.get("valid_primary_use") is not True
        ):
            raise ValueError(f"actor {name} decision violates the direct primary contract")
    contract = actor.get("paired_contract", {})
    if (
        contract.get("primary_branch_note_generation_used") is not False
        or not contract.get("all_primary_prompt_token_counts_exactly_matched")
    ):
        raise ValueError("actor primary contrast is not the frozen direct token match")
    if (
        actor.get("evidence_decision", {}).get("information_condition")
        != "real_selected_file_evidence"
        or actor.get("placebo_decision", {}).get("information_condition")
        != "token_count_matched_neutral_evidence_placebo"
    ):
        raise ValueError("actor primary decision conditions are mislabeled")

    raw_evidence = str(actor.get("evidence", {}).get("output", ""))
    if (
        actor.get("evidence", {}).get("selected_file_sha256_before")
        != actor.get("evidence", {}).get("selected_file_sha256_after")
    ):
        raise ValueError("actor selected-file evidence lacks an immutable read receipt")
    diagnostic_mask = actor.get("diagnostic_character_masked_evidence", {})
    diagnostic_output = str(diagnostic_mask.get("output", ""))
    if diagnostic_mask and (
        diagnostic_output != re.sub(r"[A-Za-z0-9_]", "x", raw_evidence)
        or len(diagnostic_output) != len(raw_evidence)
        or diagnostic_mask.get("raw_output_sha256")
        != hashlib.sha256(raw_evidence.encode()).hexdigest()
    ):
        raise ValueError("actor diagnostic character mask receipt is invalid")

    output_path = Path(output_path).resolve()
    if output_path.exists():
        if not resume:
            raise FileExistsError(output_path)
        existing = verify_sealed(
            json.loads(output_path.read_text()), schema=EVALUATION_SCHEMA
        )
        expected = {
            "task_id": actor["task_id"],
            "split": actor["split"],
            "repo": actor["repo"],
            "model_key": actor["model_key"],
            "menu_construction_stratum": stratum,
            "actor_pair_file_sha256": file_sha256(actor_pair_path),
            "actor_pair_artifact_sha256": actor["artifact_sha256"],
            "private_label_artifact_sha256": private["artifact_sha256"],
            "evaluator_sha256": file_sha256(Path(__file__)),
        }
        mismatches = [
            key for key, value in expected.items() if existing.get(key) != value
        ]
        if mismatches:
            raise RuntimeError(
                f"existing evaluation does not match sealed inputs: {mismatches}"
            )
        return existing

    branches = {
        "menu_only_no_note": _score_decision(
            actor["menu_only_no_note"], canonical_path, candidate_paths
        ),
        "initial_no_retrieval": _score_decision(
            actor["initial_decision"], canonical_path, candidate_paths
        ),
        "placebo": _score_decision(
            actor["placebo_decision"], canonical_path, candidate_paths
        ),
        "evidence": _score_decision(
            actor["evidence_decision"], canonical_path, candidate_paths
        ),
    }
    initial = branches["initial_no_retrieval"]
    placebo = branches["placebo"]
    evidence = branches["evidence"]
    body = {
        "schema_version": EVALUATION_SCHEMA,
        "artifact_type": "post_inference_private_lcpl_paired_score",
        "task_id": actor["task_id"],
        "split": actor["split"],
        "repo": actor["repo"],
        "model_key": actor["model_key"],
        "menu_construction_stratum": stratum,
        "strata_combined": False,
        "actor_pair_file_sha256": file_sha256(actor_pair_path),
        "actor_pair_artifact_sha256": actor["artifact_sha256"],
        "private_label_artifact_sha256": private["artifact_sha256"],
        "evaluator_sha256": file_sha256(Path(__file__)),
        "private_label_path_disclosed_to_actor": False,
        "placebo_definition": (
            "direct fixed-prompt rescoring after a sealed 1-for-1 neutral-token "
            "replacement of the evidence-differing prompt span"
        ),
        "branches": branches,
        "evidence_correctness_delta_vs_initial": (
            int(evidence["correct"]) - int(initial["correct"])
        ),
        "placebo_correctness_delta_vs_initial": (
            int(placebo["correct"]) - int(initial["correct"])
        ),
        "evidence_increment_over_placebo": (
            int(evidence["correct"]) - int(placebo["correct"])
        ),
        "evidence_gold_mass_delta_vs_initial": (
            evidence["canonical_probability_mass"]
            - initial["canonical_probability_mass"]
        ),
        "placebo_gold_mass_delta_vs_initial": (
            placebo["canonical_probability_mass"]
            - initial["canonical_probability_mass"]
        ),
        "evidence_gold_mass_increment_over_placebo": (
            evidence["canonical_probability_mass"]
            - placebo["canonical_probability_mass"]
        ),
        "evidence_recovery": (not initial["correct"] and evidence["correct"]),
        "evidence_harm": (initial["correct"] and not evidence["correct"]),
        "placebo_recovery": (not initial["correct"] and placebo["correct"]),
        "placebo_harm": (initial["correct"] and not placebo["correct"]),
        "canonical_path_or_label_disclosed_in_evaluation": False,
        "all_primary_choice_branches_eligible": all(
            branches[name]["eligible_for_primary_choice_analysis"]
            for name in ("initial_no_retrieval", "placebo", "evidence")
        ),
        "interpretation": (
            "canonical patch-file localization mechanism endpoint; not full repair"
        ),
    }
    return write_sealed(output_path, body)


def evaluate_batch(
    *,
    actor_root: Path,
    private_root: Path,
    output_root: Path,
    resume: bool = False,
) -> dict[str, Any]:
    """Evaluate every completed actor pair under a tree without exposing labels."""

    actor_root = Path(actor_root).resolve()
    private_root = Path(private_root).resolve()
    output_root = Path(output_root).resolve()
    if not actor_root.is_dir() or not private_root.is_dir():
        raise FileNotFoundError("batch actor/private root is missing")
    actor_paths = sorted(actor_root.rglob("actor_pair.json"))
    if not actor_paths:
        raise FileNotFoundError(f"no actor_pair.json artifacts under {actor_root}")
    loaded: list[tuple[Path, dict[str, Any]]] = []
    seen_artifacts: set[str] = set()
    for actor_path in actor_paths:
        actor = verify_sealed(json.loads(actor_path.read_text()), schema=PAIR_SCHEMA)
        if actor.get("status") != "completed" or actor.get("split") not in ALLOWED_SPLITS:
            raise PermissionError("batch evaluator accepts completed FIT/DEV pairs only")
        task_id = _safe_task_component(actor.get("task_id", ""))
        if actor["artifact_sha256"] in seen_artifacts:
            raise ValueError("duplicate actor pair artifact in batch tree")
        seen_artifacts.add(actor["artifact_sha256"])
        loaded.append((actor_path, actor))
    strata = {str(actor.get("menu_construction_stratum", "")) for _, actor in loaded}
    if len(strata) != 1:
        raise ValueError("batch evaluation must not combine LCPL menu strata")
    observed_stratum = next(iter(strata))
    _default_private_root(observed_stratum)

    receipts: list[dict[str, Any]] = []
    created = 0
    resumed = 0
    for actor_path, actor in loaded:
        task_id = _safe_task_component(actor.get("task_id", ""))
        relative_parent = actor_path.relative_to(actor_root).parent
        output_path = output_root / relative_parent / "evaluation.json"
        existed = output_path.exists()
        result = evaluate_pair(
            actor_pair_path=actor_path,
            private_label_path=private_root / task_id / "private_localization.json",
            output_path=output_path,
            resume=resume,
        )
        resumed += int(existed)
        created += int(not existed)
        receipts.append(
            {
                "task_id": task_id,
                "split": actor["split"],
                "model_key": actor["model_key"],
                "menu_construction_stratum": observed_stratum,
                "actor_pair_artifact_sha256": actor["artifact_sha256"],
                "evaluation_artifact_sha256": result["artifact_sha256"],
                "output_path": str(output_path),
                "resumed": existed,
            }
        )
    return {
        "actor_root": str(actor_root),
        "private_root": str(private_root),
        "output_root": str(output_root),
        "pair_count": len(receipts),
        "menu_construction_stratum": observed_stratum,
        "strata_combined": False,
        "created_count": created,
        "resumed_count": resumed,
        "private_path_or_label_disclosed_in_scores": False,
        "receipts": receipts,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--actor-pair", type=Path)
    mode.add_argument("--batch-actor-root", type=Path)
    parser.add_argument("--private-root", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--batch-output-root", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.batch_actor_root is not None:
        if args.batch_output_root is None or args.output is not None:
            parser.error("batch mode requires --batch-output-root and forbids --output")
        private_root = args.private_root
        if private_root is None:
            candidates = sorted(Path(args.batch_actor_root).resolve().rglob("actor_pair.json"))
            if not candidates:
                raise FileNotFoundError(
                    f"no actor_pair.json artifacts under {args.batch_actor_root}"
                )
            first_actor = verify_sealed(
                json.loads(candidates[0].read_text()), schema=PAIR_SCHEMA
            )
            private_root = _default_private_root(
                first_actor.get("menu_construction_stratum")
            )
        summary = evaluate_batch(
            actor_root=args.batch_actor_root,
            private_root=private_root,
            output_root=args.batch_output_root,
            resume=args.resume,
        )
        print(json.dumps(summary, sort_keys=True))
        return
    if args.output is None or args.batch_output_root is not None:
        parser.error("single-pair mode requires --output and forbids --batch-output-root")
    actor = verify_sealed(json.loads(args.actor_pair.read_text()), schema=PAIR_SCHEMA)
    task_id = _safe_task_component(actor.get("task_id", ""))
    private_root = args.private_root or _default_private_root(
        actor.get("menu_construction_stratum")
    )
    private_path = (
        Path(private_root)
        / task_id
        / "private_localization.json"
    )
    result = evaluate_pair(
        actor_pair_path=args.actor_pair,
        private_label_path=private_path,
        output_path=args.output,
        resume=args.resume,
    )
    print(
        json.dumps(
            {
                "task_id": result["task_id"],
                "model_key": result["model_key"],
                "evidence_correctness_delta_vs_initial": result[
                    "evidence_correctness_delta_vs_initial"
                ],
                "evidence_increment_over_placebo": result[
                    "evidence_increment_over_placebo"
                ],
                "artifact_sha256": result["artifact_sha256"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
