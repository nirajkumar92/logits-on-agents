"""Verified task-level inputs for the five-model expanded FIT study.

The all-candidate loader in :mod:`analysis.evidence_value.datasets` produces
one record per file-inspection branch.  This module verifies the same sealed
artifacts and produces one record per issue for the pre-inspection reliability
question.  It also verifies and reopens the exact source actor so note-free
action scores and the complete native trace are not silently lost when the
smaller action-branch artifact is used.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping

from ...action_aware.evaluation import EVALUATION_SCHEMA
from ...calibration.pipeline import (
    PAIR_SCHEMA,
    _trace_and_logit_features,
)
from ...core.artifacts import file_sha256, object_sha256, verify_sealed
from ...analysis.literature_controllers.metrics import (
    action_space_metrics,
    flare_min_token_probability_uncertainty,
    targ_prefix_metrics,
    uala_single_inference_metrics,
)
from ..evidence_value.datasets import (
    _context_by_path,
    _expanded_actor_index,
    _expanded_evaluation_index,
)


INITIAL_CONTEXT_FEATURES = (
    "ctx_retrieval_score_mean",
    "ctx_retrieval_score_max",
    "ctx_retrieval_score_spread",
    "ctx_matched_terms_mean",
    "ctx_matched_terms_max",
    "ctx_depth_mean",
    "ctx_depth_max",
    "ctx_size_mean",
    "ctx_size_max",
)


def _mean(values: list[float]) -> float:
    if not values:
        raise ValueError("cannot average an empty list")
    return math.fsum(values) / len(values)


def _context_summary(rows: Mapping[str, Mapping[str, float]]) -> dict[str, float]:
    scores = [float(row["context_retrieval_score"]) for row in rows.values()]
    terms = [float(row["context_matched_term_count"]) for row in rows.values()]
    depths = [float(row["context_depth_ordinal"]) for row in rows.values()]
    sizes = [float(row["context_size_ordinal"]) for row in rows.values()]
    if len(scores) != 5:
        raise ValueError("context summary requires exactly five candidates")
    return {
        "ctx_retrieval_score_mean": _mean(scores),
        "ctx_retrieval_score_max": max(scores),
        "ctx_retrieval_score_spread": max(scores) - min(scores),
        "ctx_matched_terms_mean": _mean(terms),
        "ctx_matched_terms_max": max(terms),
        "ctx_depth_mean": _mean(depths),
        "ctx_depth_max": max(depths),
        "ctx_size_mean": _mean(sizes),
        "ctx_size_max": max(sizes),
    }


def _verified_source_actor(action_actor: Mapping[str, Any]) -> tuple[Path, dict[str, Any]]:
    path = Path(str(action_actor.get("source_actor_path", ""))).resolve()
    if not path.is_file():
        raise ValueError(f"missing source actor: {path}")
    if file_sha256(path) != action_actor.get("source_actor_file_sha256"):
        raise ValueError("source actor file hash differs from action receipt")
    source = verify_sealed(json.loads(path.read_text()), schema=PAIR_SCHEMA)
    if source.get("artifact_sha256") != action_actor.get("source_actor_artifact_sha256"):
        raise ValueError("source actor artifact hash differs from action receipt")
    for key in ("task_id", "split", "repo", "model_key", "base_commit"):
        if source.get(key) != action_actor.get(key):
            raise ValueError(f"source/action identity mismatch: {key}")
    if object_sha256(source.get("initial_note")) != object_sha256(
        action_actor.get("initial_note")
    ):
        raise ValueError("source/action initial notes differ")
    if object_sha256(source.get("initial_decision")) != object_sha256(
        action_actor.get("initial_decision")
    ):
        raise ValueError("source/action initial decisions differ")
    if object_sha256(source.get("public_menu")) != object_sha256(
        action_actor.get("public_menu")
    ):
        raise ValueError("source/action public menus differ")
    if not isinstance(source.get("menu_only_no_note"), Mapping):
        raise ValueError("source actor omits the note-free action distribution")
    return path, source


def _external_logit_features(source: Mapping[str, Any]) -> dict[str, float]:
    note = source["initial_note"]
    decision = source["initial_decision"]
    targ = targ_prefix_metrics(note)
    uala = uala_single_inference_metrics(note)
    action = action_space_metrics(decision)
    return {
        "targ_entropy_k20": float(targ["entropy"]),
        "targ_margin_beta3_k20": float(targ["margin_uncertainty"]),
        "uala_minimum": float(uala["minimum"]),
        "uala_average": float(uala["average"]),
        "uala_entropy": float(uala["entropy"]),
        "uala_logsum": float(uala["log_sum"]),
        "flare_min_token_probability": float(
            flare_min_token_probability_uncertainty(note)
        ),
        "egb_action_entropy": float(action["entropy_nats"]),
        "action_margin_beta3": float(action["margin_uncertainty_beta3"]),
        "note_length_control": float(len(note["token_trace"])),
    }


def _typed_mistral_features(source: Mapping[str, Any]) -> dict[str, float]:
    need = source.get("need_decision")
    combined = source.get("combined_stop_read_decision")
    if not isinstance(need, Mapping) or not isinstance(combined, Mapping):
        return {}
    if need.get("valid_primary_use") is not True or combined.get("valid_primary_use") is not True:
        return {}
    return {
        "typed_probability_need_evidence": float(need["probability_need_evidence"]),
        "typed_need_entropy_nats": float(need["entropy_nats"]),
        "typed_probability_read_any": float(combined["probability_read_any"]),
        "typed_probability_stop": float(combined["probability_stop"]),
    }


def load_initial_state_records(
    *,
    package_root: Path,
    model_key: str,
    split: str = "fit",
    expected_task_count: int | None = 90,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load one fully verified pre-inspection record per issue."""

    root = Path(package_root)
    actor_root = root / "runs/lcpl_action_aware_v2_multiwindow"
    evaluation_root = root / "protected_evaluator/lcpl_action_aware_v2_multiwindow/evaluations"
    diagnostics_root = root / "protected_evaluator/lcpl_fit_dev_rank_matched_v1"
    actors = _expanded_actor_index(actor_root, model_key=model_key, split=split)
    evaluations = _expanded_evaluation_index(
        evaluation_root, model_key=model_key, split=split
    )
    if set(actors) != set(evaluations):
        raise ValueError("expanded actor and evaluation task sets differ")
    if expected_task_count is not None and len(actors) != expected_task_count:
        raise ValueError(
            f"expected {expected_task_count} initial states, observed {len(actors)}"
        )

    records: list[dict[str, Any]] = []
    receipts: list[dict[str, str]] = []
    for task_id in sorted(actors):
        action_path, action = actors[task_id]
        evaluation_path, evaluation = evaluations[task_id]
        if (
            evaluation.get("schema_version") != EVALUATION_SCHEMA
            or evaluation.get("actor_artifact_sha256") != action["artifact_sha256"]
            or evaluation.get("actor_file_sha256") != file_sha256(action_path)
        ):
            raise ValueError(f"action/evaluation mismatch for {task_id}")
        source_path, source = _verified_source_actor(action)
        (
            note_scoreable,
            failures,
            entropies,
            nlls,
            base_features,
            feature_failures,
        ) = _trace_and_logit_features(source)
        if not note_scoreable:
            raise ValueError(f"invalid native trace for {task_id}: {failures}")
        missing = [
            name
            for name in (
                "entropy_mean_nats",
                "entropy_max_nats",
                "selected_nll_mean",
                "choice_h_normalized",
                "choice_no_note_h_normalized",
                "choice_margin",
                "rotation_js_divergence",
                "note_influence_js_divergence",
            )
            if name not in base_features
        ]
        if missing:
            raise ValueError(
                f"required initial logit features unavailable for {task_id}: {missing}"
            )
        context = _context_summary(_context_by_path(diagnostics_root, task_id))
        initial = evaluation["initial"]
        provenance = source["initial_note"].get("generation_provenance", {})
        record = {
            "record_id": task_id,
            "task_id": task_id,
            "repo": str(action["repo"]),
            "initial_correct": int(bool(initial["correct"])),
            "initial_error": int(not bool(initial["correct"])),
            "initial_gold_mass": float(initial["canonical_probability_mass"]),
            "entropy_trace": tuple(float(value) for value in entropies),
            "nll_trace": tuple(float(value) for value in nlls),
            "length_limited": bool(provenance.get("finish_reason") == "length"),
            "choice_one_minus_margin": 1.0 - float(base_features["choice_margin"]),
            **{name: float(value) for name, value in base_features.items()},
            **context,
            **_external_logit_features(source),
            **_typed_mistral_features(source),
        }
        if any(
            not math.isfinite(float(value))
            for key, value in record.items()
            if isinstance(value, (int, float)) and key not in {"initial_correct", "initial_error"}
        ):
            raise ValueError(f"non-finite initial feature for {task_id}")
        records.append(record)
        receipts.append(
            {
                "task_id": task_id,
                "action_artifact_sha256": str(action["artifact_sha256"]),
                "action_file_sha256": file_sha256(action_path),
                "evaluation_artifact_sha256": str(evaluation["artifact_sha256"]),
                "evaluation_file_sha256": file_sha256(evaluation_path),
                "source_actor_artifact_sha256": str(source["artifact_sha256"]),
                "source_actor_file_sha256": file_sha256(source_path),
                "feature_failures_sha256": object_sha256(feature_failures),
            }
        )
    return records, {
        "regime": "expanded_all_candidate_preinspection_state",
        "model_key": model_key,
        "split": split,
        "task_count": len(records),
        "repository_count": len({record["repo"] for record in records}),
        "scoreable_trace_count": sum(bool(record["entropy_trace"]) for record in records),
        "length_limited_trace_count": sum(bool(record["length_limited"]) for record in records),
        "token_count": sum(len(record["entropy_trace"]) for record in records),
        "task_ids_sha256": object_sha256(sorted(record["task_id"] for record in records)),
        "input_receipts_sha256": object_sha256(receipts),
        "test_accessed": False,
    }
