#!/usr/bin/env python3
"""Disk-safe paired FIT/DEV runner for Live Canonical-Patch Localization.

The runner is actor-only. It opens one sealed public catalog/menu stratum,
reuses the single receipted source tree read-only, and saves no repository
clone. One initial note/choice prefix feeds direct rescoring after real
selected-file evidence versus an exact-input-token-count neutral replacement.
Same-seed generated reconsideration notes are retained only as diagnostics.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import re
import time
from typing import Any, Mapping, Sequence


HERE = Path(__file__).resolve().parent
PACKAGE_ROOT = HERE.parent
CATALOG_SCHEMA = "lcpl-fit-dev-public-catalog-v2"
PAIR_SCHEMA = "lcpl-formal-paired-actor-v2"
ALLOWED_SPLITS = ("fit", "dev")
DEFAULT_CATALOG = PACKAGE_ROOT / "manifests" / "lcpl_fit_dev_catalog_v2.json"
DEFAULT_OUTPUT = PACKAGE_ROOT / "runs" / "lcpl_fit_dev_v2"
MENU_LABELS = ("A", "B", "C", "D", "E")
NOTE_TOKEN_TRACE_SCHEMA = "lcpl-compact-native-logit-trace-v3-registry"
RUNTIME_SOURCE_FILES = (
    "runtime/formal_runner.py",
    "harness/decision_menu.py",
    "models/mlx_adapter.py",
    "core/artifacts.py",
    "core/branches.py",
    "models/loader.py",
    "data/source_materialization.py",
    "protocols/LOGIT_METRIC_REGISTRY.md",
)


try:
    from ..core.branches import exact_tree_snapshot
    from ..harness.decision_menu import (
        MENU_SCHEMA,
        PRIMARY_MENU_CONSTRUCTION,
        RANK_MATCHED_MENU_CONSTRUCTION,
        decision_note_features,
        evidence_window,
        load_public_menu,
        score_balanced_menu,
    )
    from ..core.artifacts import (
        file_sha256,
        object_sha256,
        slug,
        verify_sealed,
        write_sealed,
    )
    from ..models.loader import build_model, load_model_receipt
    from ..models.mlx_adapter import token_matched_neutral_prompt
    from ..data.source_materialization import source_tree_receipt
except ImportError:  # pragma: no cover
    from agentic_grounding_plan.live_agentic_v1.branch_runner import exact_tree_snapshot
    from agentic_grounding_plan.live_agentic_v1.decision_menu_harness import (
        MENU_SCHEMA,
        PRIMARY_MENU_CONSTRUCTION,
        RANK_MATCHED_MENU_CONSTRUCTION,
        decision_note_features,
        evidence_window,
        load_public_menu,
        score_balanced_menu,
    )
    from agentic_grounding_plan.live_agentic_v1.core.artifacts import (
        file_sha256,
        object_sha256,
        slug,
        verify_sealed,
        write_sealed,
    )
    from agentic_grounding_plan.live_agentic_v1.models.loader import (
        build_model,
        load_model_receipt,
    )
    from agentic_grounding_plan.live_agentic_v1.mlx_adapter import (
        token_matched_neutral_prompt,
    )
    from agentic_grounding_plan.live_agentic_v1.fetch_v2_sources import (
        source_tree_receipt,
    )


NOTE_SYSTEM = """You are localizing the canonical fix for a public software issue.
Write exactly one sentence of at most 35 words naming the candidate file path most likely
to require modification and the concrete issue fact supporting it. Use no heading, list,
code, command, or A-E label. Use only the issue, paths, and repository evidence shown."""

DIRECT_CHOICE_SYSTEM = """Choose the candidate file most likely to require modification
for the canonical fix. Return exactly one label: A, B, C, D, or E. Do not explain."""

@dataclass(frozen=True)
class FormalRunConfig:
    seed: int = 17
    temperature: float = 0.0
    max_tokens: int = 8
    note_max_tokens: int = 128
    context_tokens: int = 8192
    max_evidence_chars: int = 12_000

    def validate(self) -> None:
        if self.temperature != 0.0:
            raise ValueError("LCPL primary execution is frozen to greedy decoding")
        for name in ("max_tokens", "note_max_tokens", "context_tokens", "max_evidence_chars"):
            if int(getattr(self, name)) <= 0:
                raise ValueError(f"{name} must be positive")


def _verify_catalog_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    body = dict(payload)
    claimed = body.pop("artifact_sha256", None)
    if claimed != object_sha256(body) or body.get("schema_version") != CATALOG_SCHEMA:
        raise ValueError("invalid formal LCPL catalog seal or schema")
    if body.get("test_or_reserve_rows_included") or not body.get("items"):
        raise PermissionError("LCPL catalog is empty or includes protected rows")
    if body.get("required_public_menu_schema") != MENU_SCHEMA:
        raise ValueError("LCPL catalog does not require the current public menu schema")
    stratum = body.get("menu_construction_stratum")
    selectors = {
        PRIMARY_MENU_CONSTRUCTION: "primary_top5",
        RANK_MATCHED_MENU_CONSTRUCTION: "rank_matched",
    }
    if (
        stratum not in selectors
        or body.get("construction_selector") != selectors[stratum]
        or body.get("strata_combined") is not False
    ):
        raise ValueError("LCPL catalog does not bind exactly one approved stratum")
    if (
        body.get("status") != "frozen_before_model_runs"
        or body.get("private_patch_or_label_present") is not False
        or body.get("no_post_model_item_filtering") is not True
    ):
        raise ValueError("LCPL catalog is not a frozen actor-safe catalog")
    if any(item.get("split") not in ALLOWED_SPLITS for item in body["items"]):
        raise PermissionError("LCPL catalog contains a non-FIT/DEV item")
    forbidden = {
        "patch",
        "test_patch",
        "FAIL_TO_PASS",
        "PASS_TO_PASS",
        "canonical_gold_path",
        "canonical_gold_label",
        "all_gold_modified_paths",
        "eligible_gold_source_paths",
        "correct_label",
        "correct_path",
        "gold_modified_paths",
        "private_label_artifact_sha256",
    }

    def contains_forbidden_key(value: Any) -> bool:
        if isinstance(value, Mapping):
            return bool(forbidden.intersection(value)) or any(
                contains_forbidden_key(child) for child in value.values()
            )
        if isinstance(value, list):
            return any(contains_forbidden_key(child) for child in value)
        return False

    if any(contains_forbidden_key(item) for item in body["items"]):
        raise ValueError("private localization material leaked into the actor catalog")
    task_ids = [str(item.get("task_id", "")) for item in body["items"]]
    if (
        any(
            not task_id
            or Path(task_id).name != task_id
            or task_id in {".", ".."}
            or "\\" in task_id
            for task_id in task_ids
        )
        or len(task_ids) != len(set(task_ids))
    ):
        raise ValueError("LCPL catalog has blank or duplicate task IDs")
    for item in body["items"]:
        source_receipt = item.get("source_receipt")
        if (
            not isinstance(source_receipt, Mapping)
            or source_receipt.get("origin")
            != "unified_pristine_fit_dev_source_catalog"
            or source_receipt.get("owner_read_only") is not True
            or source_receipt.get("source_path") != item.get("source_path")
            or item.get("private_label_built") is not True
            or item.get("private_label_path_disclosed_to_actor") is not False
            or item.get("menu_construction_stratum") != stratum
        ):
            raise ValueError("LCPL item lacks its read-only/private-boundary receipt")
        for field in (
            "source_exact_sha256",
            "public_menu_file_sha256",
            "public_menu_artifact_sha256",
        ):
            value = item.get(field)
            if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
                raise ValueError(f"LCPL item has an invalid {field}")
        clean_tree_hash = source_receipt.get("source_tree_sha256")
        if not isinstance(clean_tree_hash, str) or not re.fullmatch(
            r"[0-9a-f]{64}", clean_tree_hash
        ):
            raise ValueError("LCPL item has an invalid clean source-tree receipt")
    authorized = body.get("authorized_splits")
    if (
        not isinstance(authorized, list)
        or not authorized
        or not set(authorized).issubset(ALLOWED_SPLITS)
        or {item["split"] for item in body["items"]} - set(authorized)
    ):
        raise PermissionError("LCPL catalog split authorization is invalid")
    return dict(payload)


def verify_catalog(path: Path) -> dict[str, Any]:
    return _verify_catalog_payload(json.loads(Path(path).read_text()))


def _runtime_source_receipts() -> dict[str, str]:
    return {name: file_sha256(PACKAGE_ROOT / name) for name in RUNTIME_SOURCE_FILES}


def _issue_paths(problem: str, menu: Mapping[str, Any]) -> str:
    """Label-free note context shared by all cyclic scoring permutations."""

    paths = "\n".join(f"- {row['path']}" for row in menu["candidates"])
    return f"Public issue:\n{problem.strip()}\n\nCandidate file paths:\n{paths}"


def _note_messages(
    problem: str,
    menu: Mapping[str, Any],
    *,
    initial_note: str | None = None,
    initial_path: str | None = None,
    evidence: str | None = None,
    placebo: bool = False,
) -> list[dict[str, str]]:
    content = _issue_paths(problem, menu)
    if initial_note is not None:
        content += f"\n\nInitial decision note: {initial_note.strip()}"
    if initial_path is not None:
        content += f"\n\nInitial proposed path: {initial_path}"
    if placebo:
        content += "\n\nNo repository inspection was executed. Reconsider without new evidence."
    elif evidence is not None:
        content += f"\n\nSelected-file repository evidence:\n<repository_evidence>\n{evidence}\n</repository_evidence>"
    content += "\n\nWrite exactly one concise sentence."
    return [{"role": "system", "content": NOTE_SYSTEM}, {"role": "user", "content": content}]


def balanced_score(
    model: Any,
    problem: str,
    menu: Mapping[str, Any],
    note: str | None,
    *,
    reconsideration_note: str | None = None,
    initial_path: str | None = None,
    evidence: str | None = None,
    placebo: bool = False,
) -> dict[str, Any]:
    """Cancel additive label priors with cyclic log-linear pooling.

    For an additive completion score ``a_label + s_path``, the mean mapped
    log-probability for every path contains every ``a_label`` exactly once.
    The label term and the per-rotation normalizers therefore cancel after a
    softmax over paths, while the path evidence ``s_path`` remains.  An
    arithmetic mean of probabilities is retained only as a diagnostic: it
    can become nearly uniform when one label token has an extreme prior.
    """
    reconsideration = None
    if initial_path is not None:
        if reconsideration_note is None:
            raise ValueError("a continuation choice requires a reconsideration note")
        reconsideration = {
            "initial_path": initial_path,
            "candidate_path": initial_path,
            "evidence_output": (
                "NO_NEW_REPOSITORY_EVIDENCE" if placebo else str(evidence or "")
            ),
            "reconsideration_note": reconsideration_note,
            "evidence_was_retrieved": not placebo,
        }
    shared = score_balanced_menu(
        model,
        problem_statement=problem,
        menu=menu,
        decision_note=note,
        reconsideration=reconsideration,
    )
    rotations: list[dict[str, Any]] = []
    for detail in shared["permutation_details"]:
        mapping = dict(detail["label_to_path"])
        path_to_label = {path: label for label, path in mapping.items()}
        rotations.append(
            {
                "shift": detail["shift"],
                "label_to_path": mapping,
                "raw_score": {
                    "choice": detail["raw_label_choice"],
                    "candidate_probabilities": dict(detail["raw_label_probabilities"]),
                    "candidate_logprobs": {
                        path_to_label[path]: value
                        for path, value in detail["mapped_path_logprobs"].items()
                    },
                    "scoring_prompt_sha256": detail["scoring_prompt_sha256"],
                    "completion_token_ids": {
                        label: detail["completion_details"][label]["token_ids"]
                        for label in MENU_LABELS
                    },
                },
            }
        )
    return {
        "choice": shared["choice"],
        "choice_path": shared["choice_path"],
        "candidate_probabilities": dict(shared["candidate_probabilities"]),
        "candidate_logprobs": dict(shared["candidate_logprobs"]),
        "path_probabilities": dict(shared["path_probabilities"]),
        "choice_h_nats": shared["candidate_entropy_nats"],
        "candidate_entropy_nats": shared["candidate_entropy_nats"],
        "candidate_entropy_normalized": shared["candidate_entropy_normalized"],
        "conditional_choice_entropy_nats": shared["candidate_entropy_nats"],
        "conditional_choice_entropy_normalized": shared["candidate_entropy_normalized"],
        "max_candidate_probability": shared["max_candidate_probability"],
        "max_path_probability": shared["max_candidate_probability"],
        "top1_top2_probability_margin": shared["top1_top2_probability_margin"],
        "top1_top2_path_probability_margin": shared["top1_top2_probability_margin"],
        "selected_candidate_nll": shared["selected_candidate_nll"],
        "selected_path_nll": shared["selected_candidate_nll"],
        "label_bias_control": shared["label_bias_control"],
        "balancing": shared["label_bias_control"],
        "pooling_rule": "cyclic_mean_log_probability_then_path_softmax",
        "mean_mapped_logprob": dict(shared["mean_path_log_scores"]),
        "arithmetic_mean_path_probabilities_diagnostic": dict(
            shared["arithmetic_mean_path_probabilities_diagnostic"]
        ),
        "raw_single_mapping_diagnostic": rotations[0],
        "rotation_receipts": rotations,
        "permutation_count": len(rotations),
        "valid_primary_use": shared["valid_primary_use"],
        "shared_scorer_prompt_sha256": shared["scoring_prompt_sha256"],
        "metric_scope": shared["metric_scope"],
    }


def _cyclic_menu(menu: Mapping[str, Any], shift: int) -> dict[str, Any]:
    paths = [str(row["path"]) for row in menu["candidates"]]
    rotated = dict(menu)
    rotated["candidates"] = [
        {"label": label, "path": paths[(index + shift) % len(paths)]}
        for index, label in enumerate(MENU_LABELS)
    ]
    return rotated


def _direct_evidence_choice_messages(
    problem: str,
    menu: Mapping[str, Any],
    *,
    initial_note: str,
    initial_path: str,
    evidence: str,
) -> list[dict[str, str]]:
    candidates = "\n".join(
        f"{row['label']}: inspect {row['path']}" for row in menu["candidates"]
    )
    content = (
        f"Public issue:\n{problem.strip()}\n\nCandidate files:\n{candidates}\n\n"
        f"Initial decision note: {initial_note.strip()}\n"
        f"Initial selected path: {initial_path}\n\n"
        "Selected-file repository evidence:\n<repository_evidence>\n"
        f"{evidence}\n</repository_evidence>\n\n"
        "Return exactly one label: A, B, C, D, or E."
    )
    return [
        {"role": "system", "content": DIRECT_CHOICE_SYSTEM},
        {"role": "user", "content": content},
    ]


def _pooled_fixed_decision(
    menu: Mapping[str, Any],
    rotations: Sequence[Mapping[str, Any]],
    *,
    score_key: str,
    condition: str,
) -> dict[str, Any]:
    if len(rotations) != len(MENU_LABELS):
        raise ValueError("fixed-prompt pooling requires all five cyclic rotations")
    base_label_by_path = {
        str(row["path"]): str(row["label"]) for row in menu["candidates"]
    }
    log_sums = {path: 0.0 for path in base_label_by_path}
    probability_sums = {path: 0.0 for path in base_label_by_path}
    compact_rotations: list[dict[str, Any]] = []
    for expected_shift, rotation in enumerate(rotations):
        mapping = dict(rotation["label_to_path"])
        score = rotation[score_key]
        if (
            rotation.get("shift") != expected_shift
            or set(mapping) != set(MENU_LABELS)
            or set(mapping.values()) != set(base_label_by_path)
            or set(score.get("normalized_sequence_logprobs", {}))
            != set(MENU_LABELS)
            or set(score.get("normalized_sequence_probabilities", {}))
            != set(MENU_LABELS)
            or set(score.get("details", {})) != set(MENU_LABELS)
            or score.get("fixed_prompt_token_ids_persisted") is not False
        ):
            raise ValueError("fixed-prompt cyclic score violates the formal contract")
        for label in MENU_LABELS:
            detail = score["details"][label]
            if (
                detail.get("text") != label
                or detail.get("token_count") != 1
                or len(detail.get("token_ids", [])) != 1
                or detail.get("tokenization", {}).get(
                    "contextual_prompt_prefix_exact"
                )
                is not True
            ):
                raise ValueError("fixed-prompt score has a nonexact A-E completion")
        for label in MENU_LABELS:
            path = mapping[label]
            logprob = float(score["normalized_sequence_logprobs"][label])
            probability = float(score["normalized_sequence_probabilities"][label])
            if not math.isfinite(logprob) or not math.isfinite(probability):
                raise ValueError("fixed-prompt A-E score is nonfinite")
            log_sums[path] += logprob
            probability_sums[path] += probability
        if abs(
            math.fsum(float(value) for value in score["normalized_sequence_probabilities"].values())
            - 1.0
        ) > 1e-9:
            raise ValueError("fixed-prompt A-E probabilities do not sum to one")
        compact_rotations.append(
            {
                "shift": rotation["shift"],
                "label_to_path": mapping,
                "prompt_sha256": score["prompt_sha256"],
                "prompt_token_count": score["prompt_token_count"],
                "label_validation_receipt_sha256": score[
                    "label_validation_receipt_sha256"
                ],
                "prompt_binding_receipt_sha256": score.get(
                    "prompt_binding_receipt_sha256"
                ),
                "raw_label_probabilities": dict(
                    score["normalized_sequence_probabilities"]
                ),
                "raw_label_logprobs": dict(score["normalized_sequence_logprobs"]),
                "completion_token_ids": {
                    label: list(score["details"][label]["token_ids"])
                    for label in MENU_LABELS
                },
            }
        )
    mean_log_scores = {
        path: total / len(rotations) for path, total in log_sums.items()
    }
    maximum = max(mean_log_scores.values())
    weights = {path: math.exp(value - maximum) for path, value in mean_log_scores.items()}
    denominator = math.fsum(weights.values())
    log_normalizer = maximum + math.log(denominator)
    normalized_path_logprobs = {
        path: value - log_normalizer for path, value in mean_log_scores.items()
    }
    path_probabilities = {
        path: value / denominator for path, value in weights.items()
    }
    arithmetic = {
        path: total / len(rotations) for path, total in probability_sums.items()
    }
    ordered_paths = sorted(
        path_probabilities, key=lambda path: (-path_probabilities[path], path)
    )
    selected_path, second_path = ordered_paths[:2]
    candidate_probabilities = {
        base_label_by_path[path]: value for path, value in path_probabilities.items()
    }
    entropy = -math.fsum(
        value * math.log(value) for value in path_probabilities.values() if value > 0
    )
    return {
        "choice": base_label_by_path[selected_path],
        "choice_path": selected_path,
        "candidate_probabilities": candidate_probabilities,
        "candidate_logprobs": {
            base_label_by_path[path]: value
            for path, value in normalized_path_logprobs.items()
        },
        "path_probabilities": path_probabilities,
        "choice_h_nats": entropy,
        "candidate_entropy_nats": entropy,
        "candidate_entropy_normalized": entropy / math.log(len(MENU_LABELS)),
        "conditional_choice_entropy_nats": entropy,
        "conditional_choice_entropy_normalized": entropy / math.log(len(MENU_LABELS)),
        "max_candidate_probability": path_probabilities[selected_path],
        "top1_top2_probability_margin": (
            path_probabilities[selected_path] - path_probabilities[second_path]
        ),
        "selected_candidate_nll": -math.log(path_probabilities[selected_path]),
        "mean_mapped_logprob": mean_log_scores,
        "arithmetic_mean_path_probabilities_diagnostic": arithmetic,
        "pooling_rule": "cyclic_mean_log_probability_then_path_softmax",
        "label_bias_control": (
            "five cyclic label-path permutations with equal-weight logarithmic pooling"
        ),
        "information_condition": condition,
        "permutation_count": len(rotations),
        "rotation_receipts": compact_rotations,
        "raw_single_mapping_diagnostic": compact_rotations[0],
        "valid_primary_use": True,
        "full_prompt_token_ids_persisted": False,
        "metric_scope": (
            "direct fixed-prompt A-E rescoring without a generated branch note"
        ),
    }


def token_matched_primary_pair(
    model: Any,
    problem: str,
    menu: Mapping[str, Any],
    *,
    initial_note: str,
    initial_path: str,
    evidence: str,
) -> dict[str, Any]:
    """Directly compare real evidence with an exact-token-count neutral mask."""

    required_methods = ("render_prompt_tokens", "score_fixed_prompt_completions")
    if any(not callable(getattr(model, name, None)) for name in required_methods):
        raise TypeError("formal primary requires the fixed-prompt MLX scoring API")
    if not hasattr(model, "tokenizer"):
        raise TypeError("formal primary requires access to the model's actual tokenizer")
    forbidden = {
        problem.strip(),
        initial_note.strip(),
        initial_path,
        *(str(row["path"]) for row in menu["candidates"]),
        *(str(value) for value in menu.get("query_terms", [])),
        *re.findall(r"[A-Za-z0-9_./-]{3,}", problem),
    }
    rotations: list[dict[str, Any]] = []
    completions = {label: label for label in MENU_LABELS}
    for shift in range(len(MENU_LABELS)):
        rotated = _cyclic_menu(menu, shift)
        real_messages = _direct_evidence_choice_messages(
            problem,
            rotated,
            initial_note=initial_note,
            initial_path=initial_path,
            evidence=evidence,
        )
        empty_messages = _direct_evidence_choice_messages(
            problem,
            rotated,
            initial_note=initial_note,
            initial_path=initial_path,
            evidence="",
        )
        real_render = model.render_prompt_tokens(real_messages)
        empty_render = model.render_prompt_tokens(empty_messages)
        intervention = token_matched_neutral_prompt(
            model.tokenizer,
            real_render["prompt_token_ids"],
            empty_render["prompt_token_ids"],
            forbidden_strings=sorted(forbidden),
        )
        real_score = model.score_fixed_prompt_completions(
            real_render["prompt_token_ids"],
            validation_messages=real_messages,
            completions=completions,
        )
        masked_score = model.score_fixed_prompt_completions(
            intervention["masked_prompt_token_ids"],
            validation_messages=real_messages,
            completions=completions,
            prompt_binding_receipt=intervention["receipt"],
            forbidden_strings=sorted(forbidden),
        )
        if real_score["prompt_token_count"] != masked_score["prompt_token_count"]:
            raise AssertionError("real and masked fixed prompts differ in token count")
        if (
            real_score.get("prompt_sha256") != real_render.get("prompt_sha256")
            or masked_score.get("prompt_sha256")
            != intervention["receipt"].get("masked_prompt_sha256")
            or real_score.get("validation_prompt_sha256")
            != real_render.get("prompt_sha256")
            or masked_score.get("validation_prompt_sha256")
            != real_render.get("prompt_sha256")
            or real_score.get("label_validation_receipt_sha256")
            != masked_score.get("label_validation_receipt_sha256")
            or real_score.get("prompt_binding_receipt_sha256") is not None
            or masked_score.get("prompt_binding_receipt_sha256")
            != intervention["receipt"].get("receipt_sha256")
        ):
            raise ValueError("fixed-prompt score receipt is not bound to its rendered prompt")
        rotations.append(
            {
                "shift": shift,
                "label_to_path": {
                    str(row["label"]): str(row["path"])
                    for row in rotated["candidates"]
                },
                "neutral_mask_receipt": intervention["receipt"],
                "real_score": real_score,
                "masked_score": masked_score,
            }
        )
    real_decision = _pooled_fixed_decision(
        menu,
        rotations,
        score_key="real_score",
        condition="real_selected_file_evidence",
    )
    masked_decision = _pooled_fixed_decision(
        menu,
        rotations,
        score_key="masked_score",
        condition="token_count_matched_neutral_evidence_placebo",
    )
    receipts = [
        {
            "shift": row["shift"],
            "label_to_path": row["label_to_path"],
            "neutral_mask_receipt": row["neutral_mask_receipt"],
            "real_prompt_sha256": row["real_score"]["prompt_sha256"],
            "masked_prompt_sha256": row["masked_score"]["prompt_sha256"],
            "real_prompt_token_count": row["real_score"]["prompt_token_count"],
            "masked_prompt_token_count": row["masked_score"]["prompt_token_count"],
            "real_label_validation_receipt_sha256": row["real_score"][
                "label_validation_receipt_sha256"
            ],
            "masked_label_validation_receipt_sha256": row["masked_score"][
                "label_validation_receipt_sha256"
            ],
        }
        for row in rotations
    ]
    return {
        "real_evidence_decision": real_decision,
        "token_matched_placebo_decision": masked_decision,
        "rotation_receipts": receipts,
        "all_prompt_token_counts_exactly_matched": all(
            row["real_prompt_token_count"] == row["masked_prompt_token_count"]
            for row in receipts
        ),
        "branch_note_generation_used_for_primary": False,
        "full_prompt_token_ids_persisted": False,
    }


def _compact_note(
    generation: Mapping[str, Any],
    *,
    max_tokens: int,
    candidate_paths: Sequence[str],
) -> dict[str, Any]:
    raw_value = generation.get("raw_text", "")
    raw_text = "" if raw_value is None else str(raw_value)
    finish_reason = str(generation.get("finish_reason", "stop"))
    truncated = finish_reason == "length"
    tokens = [token for token in generation.get("tokens", []) if not token.get("eos")]
    shared_features = decision_note_features(generation)
    native_trace_valid = bool(shared_features["native_trace_valid"])
    features = {
        key: value
        for key, value in shared_features.items()
        if key not in {"entropy_trace", "selected_token_nll_trace", "token_ids"}
    }

    word_count = len(re.findall(r"\b\w+\b", raw_text))
    one_line = "\n" not in raw_text.strip()
    sentence_endings = len(
        re.findall(r"[.!?](?:[\"')\]]*)\s*(?:$|\s)", raw_text.strip())
    )
    style_compliant = bool(
        raw_text.strip()
        and word_count <= 35
        and one_line
        and sentence_endings <= 1
        and not raw_text.lstrip().startswith(("#", "-", "*"))
    )
    mentioned_paths = [path for path in candidate_paths if path in raw_text]
    explicit_label_reference = bool(
        re.search(r"(?i)\b(?:option|label|choice)\s*[:#-]?\s*[A-E]\b", raw_text)
        or re.search(r"^\s*[A-E]\s*[:.)-]", raw_text)
    )
    label_free_path_protocol_valid = bool(mentioned_paths) and not explicit_label_reference

    reasons: list[str] = []
    if truncated:
        reasons.append("generation_truncated_at_note_limit")
    if not raw_text.strip():
        reasons.append("empty_note_text")
    reasons.extend(str(value) for value in shared_features["native_trace_validation_errors"])
    if generation.get("alignment_valid") is not True:
        reasons.append("native_token_alignment_invalid")
    expanded_metric_errors: list[str] = []
    for position, token in enumerate(tokens):
        try:
            varentropy = float(token["full_vocab_varentropy_nats2"])
        except (KeyError, TypeError, ValueError, OverflowError):
            expanded_metric_errors.append(
                f"token_{position}_full_vocab_varentropy_missing_or_invalid"
            )
            continue
        if not math.isfinite(varentropy) or varentropy < 0.0:
            expanded_metric_errors.append(
                f"token_{position}_full_vocab_varentropy_nonfinite_or_negative"
            )
        try:
            renyi2 = float(token["full_vocab_renyi2_entropy_nats"])
        except (KeyError, TypeError, ValueError, OverflowError):
            expanded_metric_errors.append(
                f"token_{position}_full_vocab_renyi2_missing_or_invalid"
            )
        else:
            if not math.isfinite(renyi2) or renyi2 < 0.0:
                expanded_metric_errors.append(
                    f"token_{position}_full_vocab_renyi2_nonfinite_or_negative"
                )
        vocabulary_size = token.get("vocabulary_size")
        rank = token.get("selected_token_rank_pessimistic")
        if (
            isinstance(vocabulary_size, bool)
            or not isinstance(vocabulary_size, int)
            or vocabulary_size <= 0
        ):
            expanded_metric_errors.append(
                f"token_{position}_vocabulary_size_missing_or_invalid"
            )
        if (
            isinstance(rank, bool)
            or not isinstance(rank, int)
            or not isinstance(vocabulary_size, int)
            or isinstance(vocabulary_size, bool)
            or not 1 <= rank <= vocabulary_size
        ):
            expanded_metric_errors.append(
                f"token_{position}_selected_rank_missing_or_invalid"
            )
        try:
            top5_mass = float(token["top5_probability_mass"])
            top20_mass = float(token["top20_probability_mass"])
        except (KeyError, TypeError, ValueError, OverflowError):
            expanded_metric_errors.append(
                f"token_{position}_topk_mass_missing_or_invalid"
            )
        else:
            if (
                not math.isfinite(top5_mass)
                or not math.isfinite(top20_mass)
                or not 0.0 <= top5_mass <= 1.0 + 1e-5
                or not 0.0 <= top20_mass <= 1.0 + 1e-5
                or top5_mass > top20_mass + 1e-6
            ):
                expanded_metric_errors.append(
                    f"token_{position}_topk_mass_out_of_range"
                )
    scoreable = bool(
        raw_text.strip()
        and not truncated
        and generation.get("alignment_valid") is True
        and native_trace_valid
    )

    def finite_or_none(value: Any) -> Any:
        if isinstance(value, (int, str, bool)) or value is None:
            return value
        try:
            result = float(value)
        except (TypeError, ValueError):
            return None
        return result if math.isfinite(result) else None

    token_trace = [
        {
            key: finite_or_none(token.get(key))
            for key in (
                "index", "token_id", "token_text", "full_vocab_entropy_nats",
                "full_vocab_varentropy_nats2",
                "full_vocab_renyi2_entropy_nats", "selected_token_logprob",
                "selected_token_nll", "top1_logprob", "top2_logprob",
                "top1_probability", "top2_probability",
                "top1_top2_probability_margin", "top1_top2_logit_margin",
                "selected_token_rank_pessimistic", "top5_probability_mass",
                "top20_probability_mass", "vocabulary_size",
                "normalized_probability_mass",
            )
        }
        for token in tokens
    ]
    return {
        "raw_text": raw_text,
        "features": features,
        "token_trace": token_trace,
        "token_trace_schema_version": NOTE_TOKEN_TRACE_SCHEMA,
        "token_trace_full_vocab_vectors_persisted": False,
        "expanded_logit_metrics_complete": bool(tokens) and not expanded_metric_errors,
        "expanded_logit_metric_validation_errors": expanded_metric_errors,
        "scoreable_for_ces": scoreable,
        "unscoreable_reason": reasons[0] if reasons else None,
        "unscoreable_reasons": reasons,
        "style_diagnostic": {
            "word_count": word_count,
            "one_line": one_line,
            "sentence_ending_count": sentence_endings,
            "one_sentence_at_most_35_words": style_compliant,
        },
        "label_free_path_diagnostic": {
            "mentioned_candidate_paths": mentioned_paths,
            "explicit_a_to_e_label_reference": explicit_label_reference,
            "valid": label_free_path_protocol_valid,
        },
        "note_max_tokens": max_tokens,
        "generation_provenance": {
            key: generation.get(key)
            for key in (
                "model_id",
                "model_revision",
                "prompt_sha256",
                "prompt_tokens",
                "generation_tokens",
                "generation_seed",
                "finish_reason",
                "alignment_valid",
                "entropy_convention",
                "effective_stop_token_ids",
            )
        },
    }


def _generate_note(
    model: Any,
    messages: Sequence[Mapping[str, Any]],
    *,
    seed: int,
    max_tokens: int,
    namespace: str,
    candidate_paths: Sequence[str],
) -> dict[str, Any]:
    generation = model.generate(
        messages,
        max_tokens=max_tokens,
        rng_seed=seed,
        cache_namespace=namespace,
        use_prompt_cache=False,
        record=False,
    )
    compact = _compact_note(
        generation,
        max_tokens=max_tokens,
        candidate_paths=candidate_paths,
    )
    compact["prompt_contract_sha256"] = object_sha256(
        {
            "messages": [dict(message) for message in messages],
            "seed": seed,
            "max_tokens": max_tokens,
            "namespace": namespace,
        }
    )
    return compact


def read_selected_file_evidence(
    source: Path,
    relative_path: str,
    query_terms: Sequence[str],
    *,
    max_chars: int,
) -> dict[str, Any]:
    """Execute the frozen sed-equivalent read without creating a writable clone."""

    source = Path(source).resolve()
    unresolved = source / relative_path
    if unresolved.is_symlink():
        raise ValueError("formal selected-file evidence may not follow a symlink")
    window = evidence_window(source, relative_path, query_terms)
    path = (source / relative_path).resolve()
    before = file_sha256(path)
    lines = path.read_text(errors="replace").splitlines()
    output = "\n".join(lines[window["start_line"] - 1 : window["end_line"]])
    if output:
        output += "\n"
    truncated = len(output) > max_chars
    if truncated:
        output = output[:max_chars]
    after = file_sha256(path)
    if before != after:
        raise RuntimeError("selected-file evidence read mutated its source")
    return {
        "command_semantics": window["command"],
        "execution_backend": "fixed in-process read equivalent to frozen sed window; no model shell",
        "window": window,
        "output": output,
        "output_truncated": truncated,
        "selected_file_sha256_before": before,
        "selected_file_sha256_after": after,
        "returncode": 0,
    }


def semantic_mask_evidence(evidence: Mapping[str, Any]) -> dict[str, Any]:
    """Mask lexical content while preserving exact character layout and read receipt."""

    raw = str(evidence["output"])
    masked = re.sub(r"[A-Za-z0-9_]", "x", raw)
    if len(masked) != len(raw):
        raise AssertionError("semantic evidence mask changed character count")
    for original, replacement in zip(raw, masked):
        expected = "x" if original.isascii() and (original.isalnum() or original == "_") else original
        if replacement != expected:
            raise AssertionError("semantic evidence mask violated its frozen rule")
    return {
        "mask_rule": (
            "replace every ASCII letter, digit, or underscore with lowercase x; "
            "preserve all other characters, whitespace, newlines, and length"
        ),
        "source_read_executed": True,
        "source_read_receipt_sha256": object_sha256(
            {key: value for key, value in evidence.items() if key != "output"}
        ),
        "raw_output_sha256": hashlib.sha256(raw.encode()).hexdigest(),
        "masked_output_sha256": hashlib.sha256(masked.encode()).hexdigest(),
        "raw_character_count": len(raw),
        "masked_character_count": len(masked),
        "character_count_preserved": True,
        "line_break_count_preserved": raw.count("\n") == masked.count("\n"),
        "output": masked,
        "selected_file_sha256_before": evidence["selected_file_sha256_before"],
        "selected_file_sha256_after": evidence["selected_file_sha256_after"],
    }


class FormalPairRunner:
    def __init__(
        self,
        *,
        model: Any,
        model_key: str,
        model_entry: Mapping[str, Any],
        catalog: Mapping[str, Any],
        output_root: Path,
        model_receipt: Mapping[str, Any] | None = None,
    ) -> None:
        self.model = model
        self.model_key = model_key
        self.model_entry = dict(model_entry)
        self.loaded_model_artifact_manifest = dict(
            getattr(model, "artifact_manifest", {}) or {}
        )
        expected_weights = self.model_entry.get("weights_sha256")
        loaded_weights = self.loaded_model_artifact_manifest.get("weights_sha256")
        if expected_weights and loaded_weights != object_sha256(expected_weights):
            raise ValueError("loaded model weights differ from the sealed model manifest")
        self.catalog = _verify_catalog_payload(catalog)
        self._catalog_items = {
            str(item["task_id"]): dict(item) for item in self.catalog["items"]
        }
        self.output_root = Path(output_root).resolve()
        self.model_receipt = dict(model_receipt or {})
        self.fixed_prompt_preflight: dict[str, Any] = {}
        self.lcpl_note_preflight: dict[str, Any] = {}
        if self.model_receipt:
            preflight_path = Path(str(self.model_receipt.get("preflight_path", "")))
            if (
                not preflight_path.is_file()
                or file_sha256(preflight_path)
                != self.model_receipt.get("preflight_file_sha256")
            ):
                raise ValueError("formal model preflight file differs from its receipt")
            preflight = json.loads(preflight_path.read_text())
            fixed = preflight.get("fixed_prompt_token_matching")
            if (
                not isinstance(fixed, Mapping)
                or not fixed.get("passed")
                or fixed.get("full_prompt_token_ids_persisted") is not False
            ):
                raise PermissionError(
                    "model preflight did not pass fixed-prompt token matching"
                )
            note_preflight = preflight.get("lcpl_formal_note_scoreability")
            if (
                not isinstance(note_preflight, Mapping)
                or note_preflight.get("passed") is not True
                or note_preflight.get("engineering_only") is not True
                or note_preflight.get("formal_data_accessed") is not False
                or note_preflight.get("note_max_tokens") != 128
                or note_preflight.get("finish_reason") == "length"
                or note_preflight.get("scoreable_for_ces") is not True
                or note_preflight.get("token_trace_schema_version")
                != NOTE_TOKEN_TRACE_SCHEMA
                or note_preflight.get("expanded_logit_metrics_complete") is not True
                or note_preflight.get("full_vocab_vectors_persisted") is not False
                or note_preflight.get("formal_runner_source_sha256")
                != file_sha256(Path(__file__))
            ):
                raise PermissionError(
                    "model preflight did not pass the frozen LCPL note-scoreability gate"
                )
            self.fixed_prompt_preflight = dict(fixed)
            self.lcpl_note_preflight = dict(note_preflight)
        elif self.model_entry.get("weights_sha256"):
            raise PermissionError("formal real-model execution requires a preflight receipt")

    def run_item(
        self,
        item: Mapping[str, Any],
        config: FormalRunConfig,
        *,
        resume: bool = False,
    ) -> dict[str, Any]:
        config.validate()
        catalog_item = self._catalog_items.get(str(item.get("task_id", "")))
        if catalog_item is None or object_sha256(dict(item)) != object_sha256(catalog_item):
            raise PermissionError("formal LCPL item is not an exact member of the sealed catalog")
        if item.get("split") not in ALLOWED_SPLITS:
            raise PermissionError("formal LCPL runner accepts FIT/DEV only")
        source = Path(item["source_path"]).resolve()
        if source == self.output_root or source in self.output_root.parents:
            raise ValueError("formal output root may not be inside the shared source tree")
        before = exact_tree_snapshot(source)
        if before["sha256"] != item["source_exact_sha256"]:
            raise ValueError("source tree differs from frozen LCPL catalog")
        clean_tree = source_tree_receipt(source)
        if (
            clean_tree.get("source_tree_sha256")
            != item["source_receipt"]["source_tree_sha256"]
        ):
            raise ValueError("source tree differs from its independent clean-source receipt")
        menu_path = Path(item["public_menu_path"])
        if file_sha256(menu_path) != item["public_menu_file_sha256"]:
            raise ValueError("public menu file bytes differ from catalog receipt")
        menu = load_public_menu(
            menu_path,
            task_id=item["task_id"],
            repo=item["repo"],
            base_commit=item["base_commit"],
            source_exact_sha256=before["sha256"],
            expected_construction=self.catalog["menu_construction_stratum"],
        )
        if menu["artifact_sha256"] != item["public_menu_artifact_sha256"]:
            raise ValueError("public menu differs from catalog receipt")
        source_code_receipts = _runtime_source_receipts()
        identity = {
            "schema": PAIR_SCHEMA,
            "catalog_artifact_sha256": self.catalog["artifact_sha256"],
            "menu_construction_stratum": self.catalog[
                "menu_construction_stratum"
            ],
            "public_menu_artifact_sha256": menu["artifact_sha256"],
            "source_exact_sha256": before["sha256"],
            "task_id": item["task_id"],
            "split": item["split"],
            "model_key": self.model_key,
            "model_id": self.model_entry["repository"],
            "model_revision": self.model_entry["revision"],
            "model_entry_sha256": object_sha256(self.model_entry),
            "model_weights_sha256": object_sha256(
                self.model_entry.get("weights_sha256", {})
            ),
            "model_receipt_sha256": object_sha256(self.model_receipt),
            "fixed_prompt_preflight_sha256": object_sha256(
                self.fixed_prompt_preflight
            ),
            "lcpl_note_preflight_sha256": object_sha256(
                self.lcpl_note_preflight
            ),
            "loaded_model_artifact_manifest_sha256": object_sha256(
                self.loaded_model_artifact_manifest
            ),
            "configuration": asdict(config),
            "runtime_source_receipts": source_code_receipts,
        }
        run_id = object_sha256(identity)
        directory = (
            self.output_root
            / self.catalog["construction_selector"]
            / slug(self.model_key)
            / slug(item["task_id"])
            / f"paired-seed-{config.seed}-{run_id[:12]}"
        )
        if directory.exists():
            if not resume:
                raise FileExistsError(directory)
            actor_path = directory / "actor_pair.json"
            contents = sorted(path.name for path in directory.iterdir())
            if contents != ["actor_pair.json"] or not actor_path.is_file():
                raise RuntimeError(f"partial or unexpected formal run directory: {directory}")
            existing = verify_sealed(
                json.loads(actor_path.read_text()), schema=PAIR_SCHEMA
            )
            expected = {
                "status": "completed",
                "run_id": run_id,
                "task_id": item["task_id"],
                "split": item["split"],
                "repo": item["repo"],
                "base_commit": item["base_commit"],
                "model_key": self.model_key,
                "model_id": self.model_entry["repository"],
                "model_revision": self.model_entry["revision"],
                "configuration": asdict(config),
                "public_catalog_artifact_sha256": self.catalog["artifact_sha256"],
                "menu_construction_stratum": self.catalog[
                    "menu_construction_stratum"
                ],
                "source_exact_sha256_before": before["sha256"],
                "source_exact_sha256_after": before["sha256"],
            }
            mismatches = [
                key for key, value in expected.items() if existing.get(key) != value
            ]
            if (
                existing.get("public_menu", {}).get("artifact_sha256")
                != menu["artifact_sha256"]
            ):
                mismatches.append("public_menu.artifact_sha256")
            if mismatches:
                raise RuntimeError(
                    f"existing formal pair does not match resume identity: {mismatches}"
                )
            print(
                json.dumps(
                    {
                        "task_id": item["task_id"],
                        "split": item["split"],
                        "model": self.model_key,
                        "status": "skipped_verified_complete",
                        "output": str(directory),
                        "artifact_sha256": existing["artifact_sha256"],
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
            return existing
        directory.mkdir(parents=True)
        problem = str(item["problem_statement"])
        candidate_paths = [str(row["path"]) for row in menu["candidates"]]
        started = time.perf_counter()

        self.model.reset(seed=config.seed, temperature=config.temperature)
        note_free = balanced_score(self.model, problem, menu, None)
        note_free["note_context_protocol_valid"] = True

        self.model.reset(seed=config.seed, temperature=config.temperature)
        initial_note = _generate_note(
            self.model,
            _note_messages(problem, menu),
            seed=config.seed,
            max_tokens=config.note_max_tokens,
            namespace="actor",
            candidate_paths=candidate_paths,
        )
        initial = balanced_score(
            self.model, problem, menu, initial_note["raw_text"]
        )
        initial_note_context_valid = bool(
            initial_note["label_free_path_diagnostic"]["valid"]
        )
        initial["note_context_protocol_valid"] = initial_note_context_valid
        initial_path = initial["choice_path"]
        evidence = read_selected_file_evidence(
            source,
            initial_path,
            menu["query_terms"],
            max_chars=config.max_evidence_chars,
        )
        masked_evidence = semantic_mask_evidence(evidence)
        primary_pair = token_matched_primary_pair(
            self.model,
            problem,
            menu,
            initial_note=initial_note["raw_text"],
            initial_path=initial_path,
            evidence=evidence["output"],
        )
        continuation_seed = config.seed + 1_000_003

        self.model.reset(seed=config.seed, temperature=config.temperature)
        placebo_note = _generate_note(
            self.model,
            _note_messages(
                problem,
                menu,
                initial_note=initial_note["raw_text"],
                initial_path=initial_path,
                evidence=masked_evidence["output"],
            ),
            seed=continuation_seed,
            max_tokens=config.note_max_tokens,
            namespace="reconsider",
            candidate_paths=candidate_paths,
        )
        placebo_note_conditioned = balanced_score(
            self.model,
            problem,
            menu,
            initial_note["raw_text"],
            reconsideration_note=placebo_note["raw_text"],
            initial_path=initial_path,
            evidence=masked_evidence["output"],
        )
        placebo_note_context_valid = bool(
            initial_note_context_valid
            and placebo_note["label_free_path_diagnostic"]["valid"]
        )
        placebo_note_conditioned[
            "note_context_protocol_valid"
        ] = placebo_note_context_valid

        self.model.reset(seed=config.seed, temperature=config.temperature)
        evidence_note = _generate_note(
            self.model,
            _note_messages(
                problem,
                menu,
                initial_note=initial_note["raw_text"],
                initial_path=initial_path,
                evidence=evidence["output"],
            ),
            seed=continuation_seed,
            max_tokens=config.note_max_tokens,
            namespace="reconsider",
            candidate_paths=candidate_paths,
        )
        evidence_note_conditioned = balanced_score(
            self.model,
            problem,
            menu,
            initial_note["raw_text"],
            reconsideration_note=evidence_note["raw_text"],
            initial_path=initial_path,
            evidence=evidence["output"],
        )
        evidence_note_context_valid = bool(
            initial_note_context_valid
            and evidence_note["label_free_path_diagnostic"]["valid"]
        )
        evidence_note_conditioned[
            "note_context_protocol_valid"
        ] = evidence_note_context_valid
        masked_prompt_tokens = placebo_note["generation_provenance"].get("prompt_tokens")
        raw_prompt_tokens = evidence_note["generation_provenance"].get("prompt_tokens")
        if (
            isinstance(masked_prompt_tokens, bool)
            or not isinstance(masked_prompt_tokens, int)
            or masked_prompt_tokens <= 0
            or isinstance(raw_prompt_tokens, bool)
            or not isinstance(raw_prompt_tokens, int)
            or raw_prompt_tokens <= 0
        ):
            raise ValueError("adapter did not report positive reconsideration-note prompt counts")
        prompt_compute_match = {
            "scope": (
                "diagnostic realism ablation only: actual adapter prompt tokens for "
                "the paired reconsideration-note generations"
            ),
            "masked_placebo_prompt_tokens": masked_prompt_tokens,
            "raw_evidence_prompt_tokens": raw_prompt_tokens,
            "masked_to_raw_prompt_token_ratio": masked_prompt_tokens / raw_prompt_tokens,
            "smaller_to_larger_prompt_token_ratio": (
                min(masked_prompt_tokens, raw_prompt_tokens)
                / max(masked_prompt_tokens, raw_prompt_tokens)
            ),
            "absolute_prompt_token_difference": abs(masked_prompt_tokens - raw_prompt_tokens),
            "masked_placebo_prompt_sha256": placebo_note["generation_provenance"].get(
                "prompt_sha256"
            ),
            "raw_evidence_prompt_sha256": evidence_note["generation_provenance"].get(
                "prompt_sha256"
            ),
            "same_source_character_count": masked_evidence["character_count_preserved"],
        }
        after = exact_tree_snapshot(source)
        if after["sha256"] != before["sha256"]:
            raise RuntimeError("formal LCPL execution changed the shared source tree")
        if _runtime_source_receipts() != source_code_receipts:
            raise RuntimeError("formal LCPL implementation changed during execution")
        if self.model_receipt:
            preflight_path = Path(str(self.model_receipt["preflight_path"]))
            if file_sha256(preflight_path) != self.model_receipt.get(
                "preflight_file_sha256"
            ):
                raise RuntimeError("model preflight receipt changed during execution")
        prefix = {
            "problem_sha256": hashlib.sha256(problem.encode()).hexdigest(),
            "menu_artifact_sha256": menu["artifact_sha256"],
            "source_exact_sha256": before["sha256"],
            "initial_note_sha256": object_sha256(initial_note),
            "initial_score_sha256": object_sha256(initial),
            "continuation_seed": continuation_seed,
        }
        prefix["projection_sha256"] = object_sha256(prefix)
        body = {
            "schema_version": PAIR_SCHEMA,
            "artifact_type": "actor_only_lcpl_paired_potential_outcomes",
            "status": "completed",
            "run_id": run_id,
            "task_id": item["task_id"],
            "split": item["split"],
            "repo": item["repo"],
            "base_commit": item["base_commit"],
            "model_key": self.model_key,
            "model_id": self.model_entry["repository"],
            "model_revision": self.model_entry["revision"],
            "model_entry_sha256": object_sha256(self.model_entry),
            "model_weights_sha256": self.model_entry.get("weights_sha256", {}),
            "model_receipt_sha256": object_sha256(self.model_receipt),
            "fixed_prompt_preflight_sha256": object_sha256(
                self.fixed_prompt_preflight
            ),
            "lcpl_note_preflight_sha256": object_sha256(
                self.lcpl_note_preflight
            ),
            "loaded_model_artifact_manifest_sha256": object_sha256(
                self.loaded_model_artifact_manifest
            ),
            "runtime_source_receipts": source_code_receipts,
            "configuration": asdict(config),
            "public_catalog_artifact_sha256": self.catalog["artifact_sha256"],
            "menu_construction_stratum": self.catalog[
                "menu_construction_stratum"
            ],
            "construction_selector": self.catalog["construction_selector"],
            "strata_combined": False,
            "public_menu": menu,
            "shared_prefix": prefix,
            "menu_only_no_note": note_free,
            "initial_note": initial_note,
            "initial_decision": initial,
            "no_retrieval_decision": initial,
            "placebo_note": placebo_note,
            "placebo_note_conditioned_decision": placebo_note_conditioned,
            "diagnostic_character_masked_evidence": masked_evidence,
            "evidence": evidence,
            "evidence_note": evidence_note,
            "evidence_note_conditioned_decision": evidence_note_conditioned,
            "placebo_decision": primary_pair["token_matched_placebo_decision"],
            "evidence_decision": primary_pair["real_evidence_decision"],
            "primary_token_matched_receipts": primary_pair["rotation_receipts"],
            "paired_contract": {
                "byte_identical_initial_prefix": True,
                "placebo_and_evidence_continuation_seed_equal": True,
                "primary_contrast": (
                    "direct candidate rescoring after raw selected-file evidence versus "
                    "a sealed 1-for-1 neutral replacement of the evidence-differing "
                    "prompt-token span"
                ),
                "primary_branch_note_generation_used": False,
                "all_primary_prompt_token_counts_exactly_matched": primary_pair[
                    "all_prompt_token_counts_exactly_matched"
                ],
                "diagnostic_character_mask_note_prompt_compute": prompt_compute_match,
                "no_separate_arm_reruns": True,
            },
            "source_exact_sha256_before": before["sha256"],
            "source_exact_sha256_after": after["sha256"],
            "source_workspace_unchanged": True,
            "workspace_clone_created": False,
            "full_vocab_vectors_persisted": False,
            "model_receipt": self.model_receipt,
            "wall_seconds": time.perf_counter() - started,
            "protected_evaluation": {
                "invoked": False,
                "private_material_available_to_actor": False,
            },
        }
        result = write_sealed(directory / "actor_pair.json", body)
        print(
            json.dumps(
                {
                    "task_id": item["task_id"],
                    "split": item["split"],
                    "model": self.model_key,
                    "status": result["status"],
                    "output": str(directory),
                    "artifact_sha256": result["artifact_sha256"],
                },
                sort_keys=True,
            ),
            flush=True,
        )
        return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--split", choices=ALLOWED_SPLITS, required=True)
    parser.add_argument("--task-id", action="append")
    parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--model-manifest", type=Path, default=PACKAGE_ROOT / "model_manifest.json"
    )
    parser.add_argument("--model-preflight", type=Path)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--note-max-tokens", type=int, default=128)
    parser.add_argument("--context-tokens", type=int, default=8192)
    parser.add_argument("--max-evidence-chars", type=int, default=12_000)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="skip exact sealed completed pairs; reject partial or mismatched directories",
    )
    args = parser.parse_args()
    catalog = verify_catalog(args.catalog)
    items = [item for item in catalog["items"] if item["split"] == args.split]
    if args.task_id:
        requested = set(args.task_id)
        items = [item for item in items if item["task_id"] in requested]
        observed = {item["task_id"] for item in items}
        if observed != requested:
            raise PermissionError(f"unknown or unavailable FIT/DEV tasks: {sorted(requested-observed)}")
    model_entry, model_receipt = load_model_receipt(
        args.model, args.model_manifest, preflight_path=args.model_preflight
    )
    config = FormalRunConfig(
        seed=args.seed,
        note_max_tokens=args.note_max_tokens,
        context_tokens=args.context_tokens,
        max_evidence_chars=args.max_evidence_chars,
    )
    model = build_model(model_entry, config)
    runner = FormalPairRunner(
        model=model,
        model_key=args.model,
        model_entry=model_entry,
        catalog=catalog,
        output_root=args.output_root,
        model_receipt=model_receipt,
    )
    for item in sorted(items, key=lambda row: row["task_id"]):
        runner.run_item(item, config, resume=args.resume)


if __name__ == "__main__":
    main()
