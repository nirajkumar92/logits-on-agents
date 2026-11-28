"""Verified loaders for the two saved evidence-value regimes."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from ...action_aware.evaluation import EVALUATION_SCHEMA as ACTION_EVALUATION_SCHEMA
from ...action_aware.runner import SCHEMA as ACTION_ACTOR_SCHEMA
from ...calibration.pipeline import (
    CONTEXT_FEATURES,
    PUBLIC_DIAGNOSTICS_SCHEMA,
    RANK_MATCHED_MENU_CONSTRUCTION,
    load_issue_rows,
)
from ...core.artifacts import file_sha256, object_sha256, verify_sealed
from ...runtime.formal_runner import PAIR_SCHEMA
from .features import (
    COMBINED_LOGIT_FEATURES,
    PAIRED_CONTRAST_FEATURES,
    POST_REAL_FEATURES,
    PRE_ACTION_FEATURES,
    distribution_features,
)


LEGACY_CONTEXT_FEATURES = CONTEXT_FEATURES + ("context_evidence_log_characters",)

BRANCH_PRE_LOGIT_FEATURES = PRE_ACTION_FEATURES + (
    "pre_inspected_path_probability",
    "pre_candidate_rank_fraction",
)
BRANCH_POST_REAL_FEATURES = POST_REAL_FEATURES + (
    "post_real_inspected_path_log_support",
)
BRANCH_PAIRED_FEATURES = PAIRED_CONTRAST_FEATURES + (
    "paired_inspected_path_log_support",
)
BRANCH_COMBINED_LOGIT_FEATURES = (
    BRANCH_PRE_LOGIT_FEATURES
    + BRANCH_POST_REAL_FEATURES
    + BRANCH_PAIRED_FEATURES
)
BRANCH_PRE_CONTEXT_FEATURES = (
    "context_retrieval_rank_log1p",
    "context_retrieval_score",
    "context_matched_term_count",
    "context_depth_ordinal",
    "context_size_ordinal",
)
BRANCH_CONTEXT_FEATURES = BRANCH_PRE_CONTEXT_FEATURES + (
    "context_evidence_log_characters",
)

_DEPTH_ORDINAL = {"0-1": 0.0, "2": 1.0, "3": 2.0, ">=4": 3.0}
_SIZE_ORDINAL = {"<4KiB": 0.0, "4-16KiB": 1.0, "16-64KiB": 2.0, ">=64KiB": 3.0}


def _load_sealed(path: Path, schema: str) -> dict[str, Any]:
    return verify_sealed(json.loads(Path(path).read_text()), schema=schema)


def _actor_index(
    actor_root: Path, *, split: str, model_key: str
) -> dict[str, tuple[Path, dict[str, Any]]]:
    indexed: dict[str, tuple[Path, dict[str, Any]]] = {}
    for path in sorted(Path(actor_root).rglob("actor_pair.json")):
        raw = json.loads(path.read_text())
        if raw.get("split") != split or raw.get("model_key") != model_key:
            continue
        actor = verify_sealed(raw, schema=PAIR_SCHEMA)
        task_id = str(actor["task_id"])
        if task_id in indexed:
            raise ValueError(f"duplicate legacy actor for {task_id}")
        indexed[task_id] = (path, actor)
    return indexed


def load_legacy_records(
    *,
    package_root: Path,
    model_key: str,
    split: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load the original one-file FIT or DEV regime.

    The protected pipeline performs the completeness, seal, regime, and
    outcome-leakage checks.  This loader only joins the already-verified rows
    to the saved real and neutral action distributions.
    """

    root = Path(package_root)
    catalog = root / "manifests/lcpl_fit_dev_rank_matched_catalog_v1.json"
    actor_root = root / "runs/lcpl_rank_matched_v4_modular"
    evaluation_root = (
        root / "protected_evaluator/lcpl_rank_matched_v4_modular/evaluations"
    )
    diagnostics_root = root / "protected_evaluator/lcpl_fit_dev_rank_matched_v1"
    rows, verified_receipt = load_issue_rows(
        catalog_path=catalog,
        actor_root=actor_root,
        evaluation_root=evaluation_root,
        diagnostics_root=diagnostics_root,
        split=split,
        model_key=model_key,
        stratum=RANK_MATCHED_MENU_CONSTRUCTION,
    )
    actors = _actor_index(actor_root, split=split, model_key=model_key)
    if set(actors) != {row.task_id for row in rows}:
        raise ValueError("legacy actor set differs from the verified issue set")

    records: list[dict[str, Any]] = []
    actor_receipts: list[dict[str, str]] = []
    for row in rows:
        actor_path, actor = actors[row.task_id]
        if actor["artifact_sha256"] != row.actor_artifact_sha256:
            raise ValueError(f"legacy actor seal mismatch for {row.task_id}")
        initial = actor["no_retrieval_decision"]
        real = actor["evidence_decision"]
        neutral = actor["placebo_decision"]
        inspected_path = str(actor.get("evidence", {}).get("window", {}).get("path", ""))
        if not inspected_path:
            inspected_path = str(initial["choice_path"])
        features = distribution_features(
            initial, real, neutral, inspected_path=inspected_path
        )
        features.update({name: float(row.context_features[name]) for name in CONTEXT_FEATURES})
        features["context_evidence_log_characters"] = math.log1p(
            row.evidence_character_count
        )
        records.append(
            {
                "record_id": row.task_id,
                "task_id": row.task_id,
                "repo": row.repo,
                "initial_correct": int(row.initial_correct),
                "real_correct": int(row.evidence_correct),
                "neutral_correct": int(row.placebo_correct),
                "initial_mass": float(row.initial_gold_mass),
                "real_mass": float(row.evidence_gold_mass),
                "neutral_mass": float(row.placebo_gold_mass),
                "primary_effect": int(row.primary_effect),
                "secondary_effect": int(row.secondary_effect),
                "primary_mass_effect": float(row.primary_mass_effect),
                "secondary_mass_effect": float(row.secondary_mass_effect),
                **features,
            }
        )
        actor_receipts.append(
            {
                "task_id": row.task_id,
                "artifact_sha256": str(actor["artifact_sha256"]),
                "file_sha256": file_sha256(actor_path),
            }
        )
    return records, {
        "regime": "legacy_selected_file",
        "model_key": model_key,
        "split": split,
        "record_count": len(records),
        "repository_count": len({record["repo"] for record in records}),
        "verified_input_receipt_sha256": object_sha256(verified_receipt),
        "actor_receipts_sha256": object_sha256(actor_receipts),
        "test_accessed": False,
    }


def _context_by_path(diagnostics_root: Path, task_id: str) -> dict[str, dict[str, float]]:
    path = (
        Path(diagnostics_root)
        / task_id
        / "rank_matched_public_retrieval_diagnostics.json"
    )
    diagnostics = _load_sealed(path, PUBLIC_DIAGNOSTICS_SCHEMA)
    if diagnostics.get("task_id") != task_id:
        raise ValueError("candidate diagnostics task mismatch")
    result: dict[str, dict[str, float]] = {}
    for row in diagnostics["candidate_diagnostics"]:
        candidate_path = str(row["path"])
        result[candidate_path] = {
            "context_retrieval_rank_log1p": math.log1p(
                float(row["public_retrieval_rank"])
            ),
            "context_retrieval_score": float(row["public_retrieval_score"]),
            "context_matched_term_count": float(row["matched_public_term_count"]),
            "context_depth_ordinal": _DEPTH_ORDINAL[str(row["depth_bucket"])],
            "context_size_ordinal": _SIZE_ORDINAL[str(row["size_bucket"])],
        }
    if len(result) != 5:
        raise ValueError("candidate diagnostics do not contain five paths")
    return result


def _expanded_actor_index(
    actor_root: Path, *, model_key: str, split: str
) -> dict[str, tuple[Path, dict[str, Any]]]:
    indexed: dict[str, tuple[Path, dict[str, Any]]] = {}
    for path in sorted(Path(actor_root).rglob("actor_action_branches.json")):
        raw = json.loads(path.read_text())
        if raw.get("model_key") != model_key or raw.get("split") != split:
            continue
        actor = verify_sealed(raw, schema=ACTION_ACTOR_SCHEMA)
        if actor.get("status") != "completed" or len(actor.get("candidate_branches", [])) != 5:
            raise ValueError(f"incomplete expanded actor at {path}")
        task_id = str(actor["task_id"])
        if task_id in indexed:
            raise ValueError(f"duplicate expanded actor for {task_id}")
        indexed[task_id] = (path, actor)
    return indexed


def _expanded_evaluation_index(
    evaluation_root: Path, *, model_key: str, split: str
) -> dict[str, tuple[Path, dict[str, Any]]]:
    indexed: dict[str, tuple[Path, dict[str, Any]]] = {}
    for path in sorted(Path(evaluation_root).rglob("evaluation.json")):
        raw = json.loads(path.read_text())
        if raw.get("model_key") != model_key or raw.get("split") != split:
            continue
        evaluation = verify_sealed(raw, schema=ACTION_EVALUATION_SCHEMA)
        task_id = str(evaluation["task_id"])
        if task_id in indexed:
            raise ValueError(f"duplicate expanded evaluation for {task_id}")
        indexed[task_id] = (path, evaluation)
    return indexed


def load_expanded_records(
    *,
    package_root: Path,
    model_key: str,
    split: str = "fit",
    expected_task_count: int | None = 90,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load all five saved file-inspection branches per task."""

    root = Path(package_root)
    actor_root = root / "runs/lcpl_action_aware_v2_multiwindow"
    evaluation_root = (
        root
        / "protected_evaluator/lcpl_action_aware_v2_multiwindow/evaluations"
    )
    diagnostics_root = root / "protected_evaluator/lcpl_fit_dev_rank_matched_v1"
    actors = _expanded_actor_index(actor_root, model_key=model_key, split=split)
    evaluations = _expanded_evaluation_index(
        evaluation_root, model_key=model_key, split=split
    )
    if set(actors) != set(evaluations):
        raise ValueError("expanded actor and evaluation task sets differ")
    if expected_task_count is not None and len(actors) != expected_task_count:
        raise ValueError(
            f"expected {expected_task_count} expanded tasks, observed {len(actors)}"
        )

    records: list[dict[str, Any]] = []
    input_receipts: list[dict[str, str]] = []
    for task_id in sorted(actors):
        actor_path, actor = actors[task_id]
        evaluation_path, evaluation = evaluations[task_id]
        if (
            evaluation.get("actor_artifact_sha256") != actor["artifact_sha256"]
            or evaluation.get("actor_file_sha256") != file_sha256(actor_path)
            or actor.get("repo") != evaluation.get("repo")
        ):
            raise ValueError(f"expanded actor/evaluation mismatch for {task_id}")
        initial = actor["initial_decision"]
        initial_eval = evaluation["initial"]
        eval_by_index = {
            int(row["candidate_index"]): row
            for row in evaluation["candidate_branches"]
        }
        public_paths = [
            str(row["path"]) for row in actor["public_menu"]["candidates"]
        ]
        ranked = sorted(
            public_paths,
            key=lambda path: (-float(initial["path_probabilities"][path]), path),
        )
        rank_by_path = {path: index + 1 for index, path in enumerate(ranked)}
        context_by_path = _context_by_path(diagnostics_root, task_id)
        seen_paths: set[str] = set()
        for branch in actor["candidate_branches"]:
            candidate_index = int(branch["candidate_index"])
            inspected_path = str(branch["inspected_path"])
            if (
                candidate_index not in eval_by_index
                or candidate_index != public_paths.index(inspected_path)
                or inspected_path in seen_paths
            ):
                raise ValueError(f"invalid candidate branch for {task_id}")
            seen_paths.add(inspected_path)
            branch_eval = eval_by_index[candidate_index]
            real = branch["real_evidence_decision"]
            neutral = branch["neutral_control_decision"]
            features = distribution_features(
                initial, real, neutral, inspected_path=inspected_path
            )
            rank = rank_by_path[inspected_path]
            features["pre_candidate_rank_fraction"] = (rank - 1) / 4.0
            features.update(context_by_path[inspected_path])
            features["context_evidence_log_characters"] = math.log1p(
                int(branch.get("evidence", {}).get("output_character_count", 0))
            )
            real_correct = int(bool(branch_eval["real"]["correct"]))
            neutral_correct = int(bool(branch_eval["neutral"]["correct"]))
            initial_correct = int(bool(initial_eval["correct"]))
            real_mass = float(branch_eval["real"]["canonical_probability_mass"])
            neutral_mass = float(
                branch_eval["neutral"]["canonical_probability_mass"]
            )
            initial_mass = float(initial_eval["canonical_probability_mass"])
            records.append(
                {
                    "record_id": f"{task_id}::candidate-{candidate_index}",
                    "task_id": task_id,
                    "candidate_index": candidate_index,
                    "candidate_rank": rank,
                    "repo": str(actor["repo"]),
                    "initial_correct": initial_correct,
                    "real_correct": real_correct,
                    "neutral_correct": neutral_correct,
                    "initial_mass": initial_mass,
                    "real_mass": real_mass,
                    "neutral_mass": neutral_mass,
                    "primary_effect": real_correct - neutral_correct,
                    "secondary_effect": real_correct - initial_correct,
                    "primary_mass_effect": real_mass - neutral_mass,
                    "secondary_mass_effect": real_mass - initial_mass,
                    "inspected_canonical_path": bool(
                        branch_eval["inspected_canonical_path"]
                    ),
                    "selected_by_hash_random": bool(
                        actor.get("acquisition_policies", {}).get("hash_random")
                        == inspected_path
                    ),
                    "selected_by_runner_up_logit": bool(
                        actor.get("acquisition_policies", {}).get(
                            "runner_up_logit"
                        )
                        == inspected_path
                    ),
                    "selected_by_least_likely_logit": bool(
                        actor.get("acquisition_policies", {}).get(
                            "least_likely_logit_control"
                        )
                        == inspected_path
                    ),
                    **features,
                }
            )
        if seen_paths != set(public_paths):
            raise ValueError(f"expanded branches do not cover the menu for {task_id}")
        input_receipts.append(
            {
                "task_id": task_id,
                "actor_artifact_sha256": str(actor["artifact_sha256"]),
                "actor_file_sha256": file_sha256(actor_path),
                "evaluation_artifact_sha256": str(evaluation["artifact_sha256"]),
                "evaluation_file_sha256": file_sha256(evaluation_path),
            }
        )
    return records, {
        "regime": "expanded_all_candidate_counterfactuals",
        "model_key": model_key,
        "split": split,
        "task_count": len(actors),
        "record_count": len(records),
        "repository_count": len({record["repo"] for record in records}),
        "input_receipts_sha256": object_sha256(input_receipts),
        "test_accessed": False,
    }


def require_features(
    records: Sequence[Mapping[str, Any]], feature_names: Sequence[str]
) -> None:
    missing = [
        str(record.get("record_id"))
        for record in records
        if any(name not in record for name in feature_names)
    ]
    if missing:
        raise ValueError(f"records are missing requested features: {missing[:5]}")
    for record in records:
        for name in feature_names:
            value = float(record[name])
            if not math.isfinite(value):
                raise ValueError(f"feature {name} is non-finite")
