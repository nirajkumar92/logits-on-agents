"""Deterministic, exact-token-count controls for evidence-branch ablations.

The formal LCPL run uses one neutral-token replacement.  This module creates
additional diagnostic controls without changing any formal actor, calibration,
selection, or TEST artifact.  Every control replaces exactly the prompt-token
span that differs between real and empty evidence while preserving the real
prompt's prefix, suffix, total length, and completion boundary.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import random
from typing import Any, Mapping, Sequence

try:
    from ..core.artifacts import object_sha256
except ImportError:  # pragma: no cover - direct discovery from the study root.
    from agentic_grounding_plan.live_agentic_v1.core.artifacts import object_sha256


@dataclass(frozen=True)
class ControlSpec:
    """One frozen placebo-ablation condition."""

    control_id: str
    family: str
    seed: int
    donor_scope: str | None = None

    def receipt(self) -> dict[str, Any]:
        return asdict(self)


DEFAULT_CONTROL_SPECS: tuple[ControlSpec, ...] = (
    ControlSpec("neutral_101", "neutral_tokens", 101),
    ControlSpec("neutral_202", "neutral_tokens", 202),
    ControlSpec("neutral_303", "neutral_tokens", 303),
    ControlSpec("neutral_404", "neutral_tokens", 404),
    ControlSpec("neutral_505", "neutral_tokens", 505),
    ControlSpec("shuffle_1101", "evidence_token_shuffle", 1101),
    ControlSpec("shuffle_1202", "evidence_token_shuffle", 1202),
    ControlSpec("shuffle_1303", "evidence_token_shuffle", 1303),
    ControlSpec(
        "code_cross_repo_2101",
        "realistic_code",
        2101,
        donor_scope="different_repository",
    ),
    ControlSpec(
        "code_same_repo_2201",
        "realistic_code",
        2201,
        donor_scope="same_repository_other_issue",
    ),
)


def _rng(seed: int, namespace: str) -> random.Random:
    digest = hashlib.sha256(f"{seed}:{namespace}".encode()).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def _special_token_ids(tokenizer: Any) -> set[int]:
    identifiers: set[int] = set()
    for attribute in ("all_special_ids", "eos_token_ids"):
        value = getattr(tokenizer, attribute, None)
        if value is None:
            continue
        try:
            identifiers.update(int(token) for token in value)
        except TypeError:
            identifiers.add(int(value))
    for attribute in ("bos_token_id", "eos_token_id", "pad_token_id", "unk_token_id"):
        value = getattr(tokenizer, attribute, None)
        if value is not None:
            identifiers.add(int(value))
    return identifiers


def replacement_span(
    real_prompt_token_ids: Sequence[int],
    empty_evidence_prompt_token_ids: Sequence[int],
) -> dict[str, Any]:
    """Locate the evidence-dependent token span by common prefix and suffix."""

    real = [int(value) for value in real_prompt_token_ids]
    empty = [int(value) for value in empty_evidence_prompt_token_ids]
    if not real or not empty:
        raise ValueError("real and empty prompts must be nonempty")
    prefix_count = 0
    while prefix_count < min(len(real), len(empty)) and real[prefix_count] == empty[prefix_count]:
        prefix_count += 1
    suffix_count = 0
    while (
        suffix_count < len(real) - prefix_count
        and suffix_count < len(empty) - prefix_count
        and real[-1 - suffix_count] == empty[-1 - suffix_count]
    ):
        suffix_count += 1
    real_end = len(real) - suffix_count
    empty_end = len(empty) - suffix_count
    if prefix_count <= 0 or suffix_count <= 0 or real_end <= prefix_count:
        raise ValueError("prompts do not expose a bounded evidence-dependent span")
    return {
        "prefix_count": prefix_count,
        "suffix_count": suffix_count,
        "real_span_start": prefix_count,
        "real_span_end": real_end,
        "real_span_count": real_end - prefix_count,
        "empty_span_count": empty_end - prefix_count,
        "real_span_token_ids": real[prefix_count:real_end],
    }


def _neutral_pool(tokenizer: Any, forbidden_strings: Sequence[str]) -> list[int]:
    special = _special_token_ids(tokenizer)
    forbidden = {
        str(value).strip().lower()
        for value in forbidden_strings
        if str(value).strip()
    }
    candidates: list[int] = []
    materials = (
        " x q v z j k",
        " ~ . , ; :",
        " n r m p t s",
        " 0 1 2 3 4 5 6 7 8 9",
        " a b c d e f g h i l o u w y",
    )
    for material in materials:
        for value in tokenizer.encode(material, add_special_tokens=False):
            identifier = int(value)
            if identifier in special or identifier in candidates:
                continue
            decoded = str(tokenizer.decode([identifier]))
            if (
                not decoded
                or any(character in decoded for character in ("<", ">", "\x00"))
                or any(text in decoded.lower() for text in forbidden)
            ):
                continue
            candidates.append(identifier)
    if len(candidates) < 3:
        raise ValueError("tokenizer provides too few safe neutral filler tokens")
    return candidates


def _neutral_span(
    tokenizer: Any,
    *,
    count: int,
    seed: int,
    namespace: str,
    forbidden_strings: Sequence[str],
) -> tuple[list[int], dict[str, Any]]:
    pool = _neutral_pool(tokenizer, forbidden_strings)
    forbidden = [
        str(value).strip().lower()
        for value in forbidden_strings
        if str(value).strip()
    ]
    for attempt in range(64):
        ordered = list(pool)
        _rng(seed + attempt, namespace).shuffle(ordered)
        offset = _rng(seed + 10_000 + attempt, namespace).randrange(len(ordered))
        ordered = ordered[offset:] + ordered[:offset]
        tokens = [ordered[index % len(ordered)] for index in range(count)]
        decoded = str(tokenizer.decode(tokens))
        if not any(value in decoded.lower() for value in forbidden):
            return tokens, {
                "construction": "seeded_permutation_and_cycle_of_safe_neutral_tokens",
                "attempt": attempt,
                "candidate_pool_count": len(pool),
                "candidate_pool_sha256": object_sha256(pool),
                "decoded_span_sha256": hashlib.sha256(decoded.encode()).hexdigest(),
                "forbidden_strings_absent": True,
                "lexical_evidence_preserved": False,
            }
    raise ValueError("could not construct a collision-free neutral control span")


def _shuffle_span(
    tokenizer: Any,
    real_span: Sequence[int],
    *,
    seed: int,
    namespace: str,
) -> tuple[list[int], dict[str, Any]]:
    tokens = [int(value) for value in real_span]
    if len(tokens) < 2:
        raise ValueError("evidence span is too short to shuffle")
    if any(value in _special_token_ids(tokenizer) for value in tokens):
        raise ValueError("evidence span unexpectedly contains a special token")
    shuffled = list(tokens)
    _rng(seed, namespace).shuffle(shuffled)
    if shuffled == tokens:
        shuffled = shuffled[1:] + shuffled[:1]
    return shuffled, {
        "construction": "deterministic_whole_token_permutation",
        "token_multiset_preserved": sorted(shuffled) == sorted(tokens),
        "token_order_preserved": False,
        "lexical_evidence_preserved": True,
        "original_span_sha256": object_sha256(tokens),
        "shuffled_span_sha256": object_sha256(shuffled),
        "decoded_span_sha256": hashlib.sha256(
            str(tokenizer.decode(shuffled)).encode()
        ).hexdigest(),
    }


def _code_span(
    tokenizer: Any,
    donor_text: str,
    *,
    count: int,
    seed: int,
    namespace: str,
) -> tuple[list[int], dict[str, Any]]:
    encoded = [
        int(value)
        for value in tokenizer.encode(str(donor_text), add_special_tokens=False)
    ]
    special = _special_token_ids(tokenizer)
    if not encoded or any(value in special for value in encoded):
        raise ValueError("realistic-code donor is empty or contains a special token")
    repeated = len(encoded) < count
    if repeated:
        copies = (count + len(encoded) - 1) // len(encoded)
        selected = (encoded * copies)[:count]
        start = 0
    else:
        start = _rng(seed, namespace).randrange(len(encoded) - count + 1)
        selected = encoded[start : start + count]
    return selected, {
        "construction": "deterministic_contiguous_token_window_from_real_code",
        "donor_token_count": len(encoded),
        "donor_text_sha256": hashlib.sha256(str(donor_text).encode()).hexdigest(),
        "window_start_token": start,
        "donor_repeated_to_fill_span": repeated,
        "lexical_evidence_preserved": False,
        "decoded_span_sha256": hashlib.sha256(
            str(tokenizer.decode(selected)).encode()
        ).hexdigest(),
    }


def construct_control_span(
    spec: ControlSpec,
    tokenizer: Any,
    *,
    real_span_token_ids: Sequence[int],
    namespace: str,
    forbidden_strings: Sequence[str] = (),
    donor_text: str | None = None,
    donor_receipt: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Construct one control span with the exact real-evidence span length."""

    count = len(real_span_token_ids)
    if count <= 0:
        raise ValueError("control span length must be positive")
    if spec.family == "neutral_tokens":
        tokens, detail = _neutral_span(
            tokenizer,
            count=count,
            seed=spec.seed,
            namespace=namespace,
            forbidden_strings=forbidden_strings,
        )
    elif spec.family == "evidence_token_shuffle":
        tokens, detail = _shuffle_span(
            tokenizer,
            real_span_token_ids,
            seed=spec.seed,
            namespace=namespace,
        )
    elif spec.family == "realistic_code":
        if donor_text is None or donor_receipt is None:
            raise ValueError("realistic-code controls require a sealed donor")
        tokens, detail = _code_span(
            tokenizer,
            donor_text,
            count=count,
            seed=spec.seed,
            namespace=namespace,
        )
        detail["donor_receipt"] = dict(donor_receipt)
    else:
        raise ValueError(f"unknown control family: {spec.family}")
    if len(tokens) != count:
        raise AssertionError("control construction changed evidence-span length")
    return {
        "control_spec": spec.receipt(),
        "control_span_token_ids": tokens,
        "compact_construction_receipt": detail
        | {
            "control_span_token_count": count,
            "control_span_token_ids_sha256": object_sha256(tokens),
            "full_control_span_token_ids_persisted": False,
        },
    }


def build_compatible_control_prompt(
    tokenizer: Any,
    real_prompt_token_ids: Sequence[int],
    empty_evidence_prompt_token_ids: Sequence[int],
    control_span_token_ids: Sequence[int],
    *,
    spec: ControlSpec,
    compact_construction_receipt: Mapping[str, Any],
) -> dict[str, Any]:
    """Bind a diagnostic control to the existing fixed-prompt scoring API.

    The MLX adapter's sealed scorer validates the original neutral-mask schema.
    For diagnostic controls we supply the full replacement span as its one-pass
    compatibility cycle.  The compatibility receipt is used only in memory;
    outputs retain hashes and the honest outer control-family receipt, never the
    prompt or full token sequence.
    """

    real = [int(value) for value in real_prompt_token_ids]
    empty = [int(value) for value in empty_evidence_prompt_token_ids]
    span = replacement_span(real, empty)
    control = [int(value) for value in control_span_token_ids]
    if len(control) != span["real_span_count"]:
        raise ValueError("control token count differs from real evidence span")
    special = _special_token_ids(tokenizer)
    if any(value in special for value in control):
        raise ValueError("diagnostic control contains a special token")
    prefix = int(span["prefix_count"])
    suffix = int(span["suffix_count"])
    real_end = int(span["real_span_end"])
    fixed = real[:prefix] + control + real[real_end:]
    if len(fixed) != len(real) or fixed[-suffix:] != real[-suffix:]:
        raise AssertionError("diagnostic control changed prompt length or suffix")
    decoded = str(tokenizer.decode(control))
    compatibility_body = {
        "schema_version": "token-matched-neutral-prompt-v1",
        "real_prompt_sha256": object_sha256(real),
        "empty_evidence_prompt_sha256": object_sha256(empty),
        "masked_prompt_sha256": object_sha256(fixed),
        "real_prompt_token_count": len(real),
        "empty_evidence_prompt_token_count": len(empty),
        "masked_prompt_token_count": len(fixed),
        "common_prefix_token_count": prefix,
        "common_suffix_token_count": suffix,
        "real_differing_span_token_count": len(control),
        "empty_differing_span_token_count": int(span["empty_span_count"]),
        "neutral_cycle_token_ids": control,
        "neutral_filler_token_count": len(control),
        "neutral_filler_decoded_sha256": hashlib.sha256(decoded.encode()).hexdigest(),
        "forbidden_strings_sha256": object_sha256([]),
        "special_token_ids_excluded": True,
        "forbidden_strings_absent_from_filler": True,
        "exact_total_prompt_token_count_preserved": True,
        "exact_completion_boundary_suffix_preserved": True,
        "full_prompt_token_ids_persisted": False,
        "diagnostic_ablation_only": True,
        "ablation_control_id": spec.control_id,
        "ablation_control_family": spec.family,
        "ablation_seed": spec.seed,
        "ablation_compact_construction_sha256": object_sha256(
            dict(compact_construction_receipt)
        ),
    }
    compatibility = compatibility_body | {
        "receipt_sha256": object_sha256(compatibility_body)
    }
    compact = {
        "control_spec": spec.receipt(),
        "real_prompt_sha256": object_sha256(real),
        "empty_evidence_prompt_sha256": object_sha256(empty),
        "control_prompt_sha256": object_sha256(fixed),
        "real_prompt_token_count": len(real),
        "control_prompt_token_count": len(fixed),
        "common_prefix_token_count": prefix,
        "common_suffix_token_count": suffix,
        "control_span_token_count": len(control),
        "control_span_token_ids_sha256": object_sha256(control),
        "control_span_decoded_sha256": hashlib.sha256(decoded.encode()).hexdigest(),
        "scorer_compatibility_receipt_sha256": compatibility["receipt_sha256"],
        "exact_total_prompt_token_count_preserved": True,
        "exact_completion_boundary_suffix_preserved": True,
        "full_prompt_token_ids_persisted": False,
        "compact_construction_receipt": dict(compact_construction_receipt),
    }
    return {
        "control_prompt_token_ids": fixed,
        "scorer_compatibility_receipt": compatibility,
        "compact_receipt": compact,
    }
