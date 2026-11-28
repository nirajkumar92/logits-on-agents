"""Exact-token-matched scoring for arbitrary candidate-file inspections."""

from __future__ import annotations

import math
import re
from typing import Any, Mapping, Sequence

from ..models.mlx_adapter import token_matched_neutral_prompt
from .prompts import MENU_LABELS, cyclic_menu, final_choice_messages


def _pool_rotations(
    menu: Mapping[str, Any],
    rotations: Sequence[Mapping[str, Any]],
    *,
    score_key: str,
    information_condition: str,
) -> dict[str, Any]:
    """Cancel fixed A--E token priors with cyclic log pooling."""

    canonical_label_by_path = {
        str(row["path"]): str(row["label"]) for row in menu["candidates"]
    }
    if len(rotations) != len(MENU_LABELS):
        raise ValueError("all five cyclic rotations are required")
    log_sums = {path: 0.0 for path in canonical_label_by_path}
    probability_sums = {path: 0.0 for path in canonical_label_by_path}
    receipts: list[dict[str, Any]] = []
    for expected_shift, rotation in enumerate(rotations):
        mapping = dict(rotation["label_to_path"])
        score = rotation[score_key]
        if (
            rotation["shift"] != expected_shift
            or set(mapping) != set(MENU_LABELS)
            or set(mapping.values()) != set(canonical_label_by_path)
        ):
            raise ValueError("cyclic rotation does not cover the public menu")
        probabilities = score["normalized_sequence_probabilities"]
        logprobs = score["normalized_sequence_logprobs"]
        details = score["details"]
        if set(probabilities) != set(MENU_LABELS) or set(logprobs) != set(MENU_LABELS):
            raise ValueError("fixed-prompt score does not contain A--E")
        if abs(math.fsum(float(value) for value in probabilities.values()) - 1.0) > 1e-9:
            raise ValueError("fixed-prompt probabilities do not sum to one")
        for label in MENU_LABELS:
            detail = details[label]
            if (
                detail.get("text") != label
                or detail.get("token_count") != 1
                or len(detail.get("token_ids", [])) != 1
                or detail.get("tokenization", {}).get("contextual_prompt_prefix_exact")
                is not True
            ):
                raise ValueError("A--E must be exact single-token completions")
            path = mapping[label]
            probability = float(probabilities[label])
            logprob = float(logprobs[label])
            if not math.isfinite(probability) or not math.isfinite(logprob):
                raise ValueError("non-finite fixed-prompt score")
            probability_sums[path] += probability
            log_sums[path] += logprob
        receipts.append(
            {
                "shift": expected_shift,
                "label_to_path": mapping,
                "prompt_sha256": score["prompt_sha256"],
                "prompt_token_count": score["prompt_token_count"],
                "label_validation_receipt_sha256": score[
                    "label_validation_receipt_sha256"
                ],
                "prompt_binding_receipt_sha256": score.get(
                    "prompt_binding_receipt_sha256"
                ),
                "raw_label_probabilities": dict(probabilities),
                "raw_label_logprobs": dict(logprobs),
                "completion_token_ids": {
                    label: list(details[label]["token_ids"]) for label in MENU_LABELS
                },
            }
        )

    mean_log_scores = {
        path: total / len(rotations) for path, total in log_sums.items()
    }
    maximum = max(mean_log_scores.values())
    weights = {path: math.exp(value - maximum) for path, value in mean_log_scores.items()}
    denominator = math.fsum(weights.values())
    path_probabilities = {path: value / denominator for path, value in weights.items()}
    ordered = sorted(path_probabilities, key=lambda path: (-path_probabilities[path], path))
    first, second = ordered[:2]
    entropy = -math.fsum(
        value * math.log(value) for value in path_probabilities.values() if value > 0
    )
    return {
        "choice": canonical_label_by_path[first],
        "choice_path": first,
        "candidate_probabilities": {
            canonical_label_by_path[path]: value
            for path, value in path_probabilities.items()
        },
        "path_probabilities": path_probabilities,
        "candidate_entropy_nats": entropy,
        "candidate_entropy_normalized": entropy / math.log(len(MENU_LABELS)),
        "max_candidate_probability": path_probabilities[first],
        "top1_top2_probability_margin": (
            path_probabilities[first] - path_probabilities[second]
        ),
        "mean_mapped_logprob": mean_log_scores,
        "arithmetic_mean_path_probabilities_diagnostic": {
            path: total / len(rotations)
            for path, total in probability_sums.items()
        },
        "pooling_rule": "cyclic_mean_log_probability_then_path_softmax",
        "label_bias_control": (
            "five cyclic label-path permutations with equal-weight logarithmic pooling"
        ),
        "information_condition": information_condition,
        "permutation_count": len(rotations),
        "rotation_receipts": receipts,
        "valid_primary_use": True,
        "full_prompt_token_ids_persisted": False,
        "metric_scope": (
            "direct final A-E rescoring after an explicitly named candidate-file inspection"
        ),
    }


def score_token_matched_evidence_pair(
    model: Any,
    problem: str,
    menu: Mapping[str, Any],
    *,
    initial_note: str,
    initial_path: str,
    inspected_path: str,
    evidence: str,
) -> dict[str, Any]:
    """Score real evidence and a one-for-one neutral-token control.

    Both prompts name the same inspected candidate.  Only the evidence token
    span differs, and the neutral branch has exactly the same token count and
    completion-boundary suffix as the real branch.
    """

    required = ("render_prompt_tokens", "score_fixed_prompt_completions")
    if any(not callable(getattr(model, name, None)) for name in required):
        raise TypeError("action-aware scoring requires the fixed-prompt model API")
    if not hasattr(model, "tokenizer"):
        raise TypeError("action-aware scoring requires the model tokenizer")
    paths = {str(row["path"]) for row in menu["candidates"]}
    if inspected_path not in paths or initial_path not in paths:
        raise ValueError("inspection paths must belong to the public menu")
    forbidden = {
        problem.strip(),
        initial_note.strip(),
        initial_path,
        inspected_path,
        *paths,
        *(str(value) for value in menu.get("query_terms", [])),
        *re.findall(r"[A-Za-z0-9_./-]{3,}", problem),
    }
    forbidden_strings = sorted(value for value in forbidden if value)
    completions = {label: label for label in MENU_LABELS}
    rotations: list[dict[str, Any]] = []
    for shift in range(len(MENU_LABELS)):
        rotated = cyclic_menu(menu, shift)
        real_messages = final_choice_messages(
            problem,
            rotated,
            initial_note=initial_note,
            initial_path=initial_path,
            inspected_path=inspected_path,
            evidence=evidence,
        )
        empty_messages = final_choice_messages(
            problem,
            rotated,
            initial_note=initial_note,
            initial_path=initial_path,
            inspected_path=inspected_path,
            evidence="",
        )
        real_render = model.render_prompt_tokens(real_messages)
        empty_render = model.render_prompt_tokens(empty_messages)
        intervention = token_matched_neutral_prompt(
            model.tokenizer,
            real_render["prompt_token_ids"],
            empty_render["prompt_token_ids"],
            forbidden_strings=forbidden_strings,
        )
        real_score = model.score_fixed_prompt_completions(
            real_render["prompt_token_ids"],
            validation_messages=real_messages,
            completions=completions,
        )
        neutral_score = model.score_fixed_prompt_completions(
            intervention["masked_prompt_token_ids"],
            validation_messages=real_messages,
            completions=completions,
            prompt_binding_receipt=intervention["receipt"],
            forbidden_strings=forbidden_strings,
        )
        if real_score["prompt_token_count"] != neutral_score["prompt_token_count"]:
            raise AssertionError("real and neutral prompts differ in token count")
        if (
            real_score.get("prompt_sha256") != real_render.get("prompt_sha256")
            or neutral_score.get("prompt_sha256")
            != intervention["receipt"].get("masked_prompt_sha256")
            or real_score.get("validation_prompt_sha256")
            != real_render.get("prompt_sha256")
            or neutral_score.get("validation_prompt_sha256")
            != real_render.get("prompt_sha256")
            or real_score.get("label_validation_receipt_sha256")
            != neutral_score.get("label_validation_receipt_sha256")
            or real_score.get("prompt_binding_receipt_sha256") is not None
            or neutral_score.get("prompt_binding_receipt_sha256")
            != intervention["receipt"].get("receipt_sha256")
        ):
            raise ValueError("fixed-prompt scores are not bound to their prompt receipts")
        rotations.append(
            {
                "shift": shift,
                "label_to_path": {
                    str(row["label"]): str(row["path"])
                    for row in rotated["candidates"]
                },
                "neutral_mask_receipt": intervention["receipt"],
                "real_score": real_score,
                "neutral_score": neutral_score,
            }
        )

    real = _pool_rotations(
        menu,
        rotations,
        score_key="real_score",
        information_condition="real_candidate_file_evidence",
    )
    neutral = _pool_rotations(
        menu,
        rotations,
        score_key="neutral_score",
        information_condition="exact_token_matched_neutral_control",
    )
    receipts = [
        {
            "shift": row["shift"],
            "label_to_path": row["label_to_path"],
            "neutral_mask_receipt": row["neutral_mask_receipt"],
            "real_prompt_sha256": row["real_score"]["prompt_sha256"],
            "neutral_prompt_sha256": row["neutral_score"]["prompt_sha256"],
            "real_prompt_token_count": row["real_score"]["prompt_token_count"],
            "neutral_prompt_token_count": row["neutral_score"]["prompt_token_count"],
        }
        for row in rotations
    ]
    return {
        "inspected_path": inspected_path,
        "real_evidence_decision": real,
        "neutral_control_decision": neutral,
        "rotation_receipts": receipts,
        "all_prompt_token_counts_exactly_matched": all(
            row["real_prompt_token_count"] == row["neutral_prompt_token_count"]
            for row in receipts
        ),
        "full_prompt_token_ids_persisted": False,
    }
