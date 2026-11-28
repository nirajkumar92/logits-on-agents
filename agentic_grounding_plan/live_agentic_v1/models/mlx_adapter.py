"""Native-logit MLX-LM adapter for the live agent-control experiment.

The adapter records the distribution that the model produced *before* a
sampling temperature is applied.  An identity MLX-LM logits processor captures
the model's raw full-vocabulary vector immediately before log-softmax and the
sampler; metrics are computed after a float32 cast, while the original array is
returned unchanged so decoding behavior is unaffected.

MLX is imported lazily.  Pure parsing, span, hashing, and numerical helpers can
therefore be tested in a CPU-only or sandboxed process where Metal is absent.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import re
import time
from typing import Any, Iterable, Mapping, Sequence


ACTION_CLASS_MAP = {
    "A": "INSPECT",
    "B": "TEST",
    "C": "EDIT",
    "D": "FINISH",
    "E": "OTHER",
}
ACTION_TYPES = tuple(ACTION_CLASS_MAP.values())
STRUCTURED_FIELDS = ("ACTION_TYPE", "EVIDENCE_BASIS", "EXPECTED_EFFECT")
ENTROPY_CONVENTION = (
    "full-vocabulary raw model logits captured before MLX-LM log-softmax and "
    "sampling temperature/truncation, normalized in float32"
)


class ContextBudgetExceeded(RuntimeError):
    """The fixed prompt plus reserved generation exceeds the declared budget."""


class TemplateApplicationError(RuntimeError):
    """A chat template failed both natively and under the disclosed fallback."""


class ActionLabelTokenizationError(RuntimeError):
    """The A--E primary action distribution is not a five-token softmax."""


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path, *, chunk_bytes: int = 8 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_bytes):
            digest.update(chunk)
    return digest.hexdigest()


def model_artifact_manifest(
    model_path: str | Path, *, include_weight_hashes: bool = True
) -> dict[str, Any]:
    """Hash local model inputs, ignoring downloader bookkeeping.

    A combined weight digest hashes the canonical map of filename to file
    digest; it is not the digest of a concatenated byte stream.  The distinction
    is retained in ``weights_digest_definition``.
    """

    root = Path(model_path).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"local model directory does not exist: {root}")
    files: dict[str, dict[str, Any]] = {}
    weight_hashes: dict[str, str] = {}
    metadata_suffixes = {".json", ".model", ".jinja", ".jinja2", ".txt"}
    for path in sorted(root.rglob("*")):
        if not path.is_file() or ".cache" in path.relative_to(root).parts:
            continue
        relative = path.relative_to(root).as_posix()
        is_weight = path.suffix == ".safetensors"
        if not is_weight and path.suffix not in metadata_suffixes:
            continue
        record: dict[str, Any] = {"bytes": path.stat().st_size}
        if not is_weight or include_weight_hashes:
            record["sha256"] = sha256_file(path)
        files[relative] = record
        if is_weight and include_weight_hashes:
            weight_hashes[relative] = record["sha256"]
    if not any(name.endswith(".safetensors") for name in files):
        raise ValueError(f"no .safetensors weights found in {root}")
    return {
        "model_path": str(root),
        "files": files,
        "weight_hashes_complete": include_weight_hashes,
        "weights_sha256": (
            sha256_bytes(canonical_json_bytes(weight_hashes))
            if include_weight_hashes
            else None
        ),
        "weights_digest_definition": (
            "sha256(canonical JSON map of relative weight filename to sha256)"
        ),
        "manifest_sha256": sha256_bytes(canonical_json_bytes(files)),
    }


def summarize_normalized_logprobs(
    logprobs: Sequence[float], selected_index: int
) -> dict[str, float | int]:
    """Reference implementation for tests and independent arithmetic audits."""

    if not logprobs:
        raise ValueError("logprobs must be nonempty")
    if not 0 <= selected_index < len(logprobs):
        raise IndexError("selected token lies outside the vocabulary")
    values = [float(value) for value in logprobs]
    if not all(math.isfinite(value) for value in values):
        raise ValueError("logprobs must be finite")
    maximum = max(values)
    normalizer = maximum + math.log(math.fsum(math.exp(v - maximum) for v in values))
    normalized = [value - normalizer for value in values]
    probabilities = [math.exp(value) for value in normalized]
    order = sorted(range(len(values)), key=lambda index: normalized[index], reverse=True)
    first, second = order[:2] if len(order) > 1 else (order[0], order[0])
    entropy = -math.fsum(p * lp for p, lp in zip(probabilities, normalized))
    varentropy = math.fsum(
        probability * ((-logprob) - entropy) ** 2
        for probability, logprob in zip(probabilities, normalized)
    )
    renyi2_entropy = -math.log(math.fsum(p * p for p in probabilities))
    selected_probability = probabilities[selected_index]
    selected_rank = sum(
        probability >= selected_probability for probability in probabilities
    )
    top5_mass = math.fsum(probabilities[index] for index in order[:5])
    top20_mass = math.fsum(probabilities[index] for index in order[:20])
    return {
        "full_vocab_entropy_nats": entropy,
        "full_vocab_varentropy_nats2": varentropy,
        "full_vocab_renyi2_entropy_nats": renyi2_entropy,
        "selected_token_rank_pessimistic": selected_rank,
        "top5_probability_mass": top5_mass,
        "top20_probability_mass": top20_mass,
        "vocabulary_size": len(probabilities),
        "selected_token_logprob": normalized[selected_index],
        "selected_token_nll": -normalized[selected_index],
        "top1_logprob": normalized[first],
        "top2_logprob": normalized[second],
        "top1_probability": probabilities[first],
        "top2_probability": probabilities[second],
        "top1_top2_probability_margin": probabilities[first] - probabilities[second],
        "top1_top2_logit_margin": normalized[first] - normalized[second],
        "normalized_probability_mass": math.fsum(probabilities),
    }


def _clean_messages(messages: Sequence[Mapping[str, Any]]) -> list[dict[str, str]]:
    clean: list[dict[str, str]] = []
    for index, message in enumerate(messages):
        role = message.get("role")
        if role not in {"system", "user", "assistant"}:
            raise ValueError(f"message {index} has unsupported role {role!r}")
        content = message.get("content", "")
        if not isinstance(content, str):
            raise TypeError(f"message {index} content must be a string")
        clean.append({"role": str(role), "content": content})
    if not clean:
        raise ValueError("at least one chat message is required")
    return clean


def _fold_system_into_first_user(messages: Sequence[Mapping[str, str]]) -> list[dict[str, str]]:
    system = "\n\n[ADDITIONAL SYSTEM INSTRUCTION]\n".join(
        message["content"] for message in messages if message["role"] == "system"
    )
    non_system = [dict(message) for message in messages if message["role"] != "system"]
    envelope = f"[SYSTEM INSTRUCTION]\n{system}\n[END SYSTEM INSTRUCTION]"
    for message in non_system:
        if message["role"] == "user":
            message["content"] = envelope + "\n\n[USER MESSAGE]\n" + message["content"]
            break
    else:
        non_system.insert(0, {"role": "user", "content": envelope})
    return non_system


def _merge_consecutive_roles(
    messages: Sequence[Mapping[str, str]],
) -> list[dict[str, str]]:
    """Preserve content while satisfying templates that require alternation.

    The live loop can legitimately append an observation and a reconsideration
    request as two adjacent user messages.  Gemma templates reject that role
    sequence.  This transformation is attempted only after the native template
    has rejected the unmodified messages, and its use is recorded and hashed.
    """

    merged: list[dict[str, str]] = []
    for message in messages:
        current = dict(message)
        if merged and merged[-1]["role"] == current["role"]:
            marker = f"[ADDITIONAL {current['role'].upper()} MESSAGE]"
            merged[-1]["content"] += f"\n\n{marker}\n{current['content']}"
        else:
            merged.append(current)
    return merged


def format_chat_prompt(
    tokenizer: Any,
    messages: Sequence[Mapping[str, Any]],
    *,
    add_generation_prompt: bool = True,
) -> tuple[list[int], list[dict[str, str]], dict[str, Any]]:
    """Apply a native template, then disclosed content-preserving fallbacks.

    The original list is always tried first.  A rejected system role is folded
    into the first user message inside an explicit envelope; no system content
    is discarded.  Some Gemma templates additionally require strict
    user/assistant alternation, so adjacent same-role messages are merged only
    if the preceding attempts fail.  The exact transformed list and prompt IDs
    are cryptographically bound in the returned policy record.
    """

    clean = _clean_messages(messages)
    attempts: list[dict[str, str]] = []

    def apply(candidate: list[dict[str, str]], name: str) -> Any:
        try:
            return tokenizer.apply_chat_template(
                candidate,
                tokenize=True,
                add_generation_prompt=add_generation_prompt,
            )
        except Exception as exc:
            attempts.append(
                {"attempt": name, "error": f"{type(exc).__name__}: {exc}"}
            )
            raise

    try:
        prompt = apply(clean, "native_unmodified_messages")
        policy = {
            "system_message_policy": "native_chat_template",
            "role_sequence_policy": "native_chat_template",
            "native_template_error": None,
        }
        rendered = clean
    except Exception as exc:
        has_system = any(message["role"] == "system" for message in clean)
        base = _fold_system_into_first_user(clean) if has_system else clean
        try:
            if not has_system:
                raise exc
            prompt = apply(base, "system_folded_into_first_user")
            rendered = base
            role_policy = "native_role_sequence_after_system_fold"
        except Exception as folded_exc:
            rendered = _merge_consecutive_roles(base)
            if rendered == base:
                detail = "; ".join(
                    f"{item['attempt']}={item['error']}" for item in attempts
                )
                raise TemplateApplicationError(
                    f"chat template rejected all applicable transformations: {detail}"
                ) from folded_exc
            try:
                prompt = apply(rendered, "merged_consecutive_roles")
            except Exception as merged_exc:
                detail = "; ".join(
                    f"{item['attempt']}={item['error']}" for item in attempts
                )
                raise TemplateApplicationError(
                    f"chat template rejected all applicable transformations: {detail}"
                ) from merged_exc
            role_policy = "merged_consecutive_roles_after_template_rejection"
        policy = {
            "system_message_policy": (
                "folded_into_first_user_after_native_rejection"
                if has_system
                else "no_system_message"
            ),
            "role_sequence_policy": role_policy,
            "native_template_error": f"{type(exc).__name__}: {exc}",
        }
    if hasattr(prompt, "tolist"):
        prompt = prompt.tolist()
    prompt_ids = [int(token) for token in prompt]
    if not prompt_ids:
        raise TemplateApplicationError("chat template returned an empty prompt")
    policy["template_attempts"] = attempts
    policy["input_messages_sha256"] = sha256_bytes(canonical_json_bytes(clean))
    policy["rendered_messages_sha256"] = sha256_bytes(canonical_json_bytes(rendered))
    policy["prompt_token_ids_sha256"] = sha256_bytes(canonical_json_bytes(prompt_ids))
    policy["message_transformation_applied"] = rendered != clean
    return prompt_ids, rendered, policy


def token_matched_neutral_prompt(
    tokenizer: Any,
    real_prompt_token_ids: Sequence[int],
    empty_evidence_prompt_token_ids: Sequence[int],
    *,
    forbidden_strings: Sequence[str],
) -> dict[str, Any]:
    """Replace the evidence-differing token span with neutral tokens 1-for-1.

    The longest common prefix/suffix identifies the token span changed by
    replacing real evidence with an empty evidence field. Only the real span
    is replaced; exact prompt length and the exact completion-boundary suffix
    are preserved. Full prompt token IDs are returned only as an in-memory
    execution input and are deliberately absent from the sealed receipt.
    """

    real = [int(value) for value in real_prompt_token_ids]
    empty = [int(value) for value in empty_evidence_prompt_token_ids]
    if not real or not empty:
        raise ValueError("real and empty-evidence prompts must be nonempty")
    prefix_count = 0
    while prefix_count < min(len(real), len(empty)) and real[prefix_count] == empty[prefix_count]:
        prefix_count += 1
    suffix_count = 0
    while (
        suffix_count < len(real) - prefix_count
        and suffix_count < len(empty) - prefix_count
        and real[len(real) - 1 - suffix_count] == empty[len(empty) - 1 - suffix_count]
    ):
        suffix_count += 1
    real_span_end = len(real) - suffix_count
    empty_span_end = len(empty) - suffix_count
    real_span_count = real_span_end - prefix_count
    empty_span_count = empty_span_end - prefix_count
    if prefix_count <= 0 or real_span_count <= 0 or suffix_count <= 0:
        raise ValueError("evidence prompts do not expose a bounded differing token span")

    special_ids: set[int] = set()
    for attribute in ("all_special_ids", "eos_token_ids"):
        value = getattr(tokenizer, attribute, None)
        if value is not None:
            try:
                special_ids.update(int(token) for token in value)
            except TypeError:
                special_ids.add(int(value))
    for attribute in ("bos_token_id", "eos_token_id", "pad_token_id", "unk_token_id"):
        value = getattr(tokenizer, attribute, None)
        if value is not None:
            special_ids.add(int(value))

    candidate_ids: list[int] = []
    for material in (" x q v z j k", " ~ . , ; :", " n r m p t s"):
        for token in tokenizer.encode(material, add_special_tokens=False):
            identifier = int(token)
            if identifier in special_ids or identifier in candidate_ids:
                continue
            decoded = str(tokenizer.decode([identifier]))
            if not decoded or any(character in decoded for character in ("<", ">", "\x00")):
                continue
            candidate_ids.append(identifier)
    if not candidate_ids:
        raise ValueError("tokenizer provides no preflightable neutral filler token cycle")

    forbidden = sorted(
        {
            str(value).strip().lower()
            for value in forbidden_strings
            if str(value).strip()
        }
    )
    usable_ids = [
        identifier
        for identifier in candidate_ids
        if not any(value in str(tokenizer.decode([identifier])).lower() for value in forbidden)
    ]
    if not usable_ids:
        raise ValueError("all neutral filler tokens collide with forbidden issue material")
    filler = [usable_ids[index % len(usable_ids)] for index in range(real_span_count)]
    filler_text = str(tokenizer.decode(filler))
    collisions = [value for value in forbidden if value in filler_text.lower()]
    if collisions:
        raise ValueError(f"neutral filler decodes to forbidden issue material: {collisions}")
    if any(identifier in special_ids for identifier in filler):
        raise AssertionError("neutral filler contains a special token")

    masked = real[:prefix_count] + filler + real[real_span_end:]
    if len(masked) != len(real) or masked[-suffix_count:] != real[-suffix_count:]:
        raise AssertionError("token-matched neutral prompt changed length or suffix")
    body = {
        "schema_version": "token-matched-neutral-prompt-v1",
        "real_prompt_sha256": sha256_bytes(canonical_json_bytes(real)),
        "empty_evidence_prompt_sha256": sha256_bytes(canonical_json_bytes(empty)),
        "masked_prompt_sha256": sha256_bytes(canonical_json_bytes(masked)),
        "real_prompt_token_count": len(real),
        "empty_evidence_prompt_token_count": len(empty),
        "masked_prompt_token_count": len(masked),
        "common_prefix_token_count": prefix_count,
        "common_suffix_token_count": suffix_count,
        "real_differing_span_token_count": real_span_count,
        "empty_differing_span_token_count": empty_span_count,
        "neutral_cycle_token_ids": usable_ids,
        "neutral_filler_token_count": len(filler),
        "neutral_filler_decoded_sha256": hashlib.sha256(filler_text.encode()).hexdigest(),
        "forbidden_strings_sha256": sha256_bytes(canonical_json_bytes(forbidden)),
        "special_token_ids_excluded": True,
        "forbidden_strings_absent_from_filler": True,
        "exact_total_prompt_token_count_preserved": True,
        "exact_completion_boundary_suffix_preserved": True,
        "full_prompt_token_ids_persisted": False,
    }
    receipt = body | {"receipt_sha256": sha256_bytes(canonical_json_bytes(body))}
    return {"masked_prompt_token_ids": masked, "receipt": receipt}


def derive_effective_stop_ids(tokenizer: Any) -> dict[str, Any]:
    """Add Gemma's exact chat end-of-turn token when the template uses it.

    Some Gemma artifacts declare only ``<eos>`` in generation config while the
    instruction template closes every assistant turn with the distinct special
    token ``<end_of_turn>``.  MLX-LM consults ``eos_token_ids`` while streaming;
    without this explicit reconciliation it runs past a complete assistant
    packet to the length limit.  We add only an exact, single-token special
    token that is demonstrably used by the installed chat template.
    """

    declared = sorted({int(value) for value in (tokenizer.eos_token_ids or [])})
    marker = "<end_of_turn>"
    candidate_id: int | None = None
    candidate_encoding: list[int] = []
    exact_token = False
    errors: list[str] = []
    try:
        candidate_encoding = [
            int(value) for value in tokenizer.encode(marker, add_special_tokens=False)
        ]
        if len(candidate_encoding) == 1:
            candidate_id = candidate_encoding[0]
            converted = tokenizer.convert_ids_to_tokens(candidate_id)
            exact_token = converted == marker
    except Exception as exc:
        errors.append(f"marker_lookup={type(exc).__name__}: {exc}")

    template = getattr(tokenizer, "chat_template", None)
    template_mentions_marker = isinstance(template, str) and marker in template
    rendered_prompt_contains_marker_id = False
    if exact_token and candidate_id is not None:
        try:
            rendered = tokenizer.apply_chat_template(
                [
                    {"role": "user", "content": "stop-policy probe"},
                    {"role": "assistant", "content": "probe response"},
                ],
                tokenize=True,
                add_generation_prompt=False,
            )
            if hasattr(rendered, "tolist"):
                rendered = rendered.tolist()
            rendered_prompt_contains_marker_id = candidate_id in {
                int(value) for value in rendered
            }
        except Exception as exc:
            errors.append(f"template_probe={type(exc).__name__}: {exc}")

    marker_used = template_mentions_marker or rendered_prompt_contains_marker_id
    effective = set(declared)
    added: list[int] = []
    if exact_token and marker_used and candidate_id is not None:
        if candidate_id not in effective:
            added.append(candidate_id)
        effective.add(candidate_id)
    return {
        "declared_stop_token_ids": declared,
        "effective_stop_token_ids": sorted(effective),
        "added_stop_token_ids": added,
        "policy": (
            "retain declared EOS IDs; add exact single-token <end_of_turn> only "
            "when the installed chat template demonstrably uses it"
        ),
        "end_of_turn_probe": {
            "marker": marker,
            "encoding": candidate_encoding,
            "candidate_id": candidate_id,
            "exact_token_roundtrip": exact_token,
            "template_literal_match": template_mentions_marker,
            "rendered_template_contains_id": rendered_prompt_contains_marker_id,
            "used_by_template": marker_used,
        },
        "probe_errors": errors,
    }


def attach_character_alignment(
    tokenizer: Any, raw_text: str, tokens: Sequence[Mapping[str, Any]]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Attach exact character intervals only when prefix decoding is monotone."""

    output = [dict(token) for token in tokens]
    visible = [token for token in output if not token.get("eos", False)]
    ids = [int(token["token_id"]) for token in visible]
    prefixes = [tokenizer.decode(ids[: index + 1]) for index in range(len(ids))]
    decoded = tokenizer.decode(ids)
    reasons: list[str] = []
    if decoded != raw_text:
        reasons.append("decoded_non_eos_tokens_do_not_equal_stream_text")
    if any(not later.startswith(earlier) for earlier, later in zip(prefixes, prefixes[1:])):
        reasons.append("decoded_prefixes_are_not_monotone")
    if prefixes and prefixes[-1] != decoded:
        reasons.append("last_prefix_differs_from_full_decode")
    valid = not reasons
    if valid:
        previous = 0
        for token, prefix in zip(visible, prefixes):
            token["char_start"] = previous
            token["char_end"] = len(prefix)
            previous = len(prefix)
    else:
        for token in visible:
            token["char_start"] = None
            token["char_end"] = None
    for token in output:
        if token.get("eos", False):
            token["char_start"] = None
            token["char_end"] = None
    return output, {
        "alignment_valid": valid,
        "alignment_failure_reasons": reasons,
        "decoded_token_text": decoded,
    }


def token_indices_for_char_span(
    record: Mapping[str, Any], start: int, end: int
) -> list[int]:
    if not record.get("alignment_valid") or start < 0 or end <= start:
        return []
    return [
        int(token["index"])
        for token in record.get("tokens", [])
        if not token.get("eos", False)
        and token.get("char_start") is not None
        and int(token["char_end"]) > start
        and int(token["char_start"]) < end
    ]


def _trimmed_group_span(match: re.Match[str], group: int) -> tuple[int, int]:
    """Return a regex group's half-open span without surrounding whitespace."""

    start, end = match.span(group)
    value = match.group(group)
    return start + (len(value) - len(value.lstrip())), end - (
        len(value) - len(value.rstrip())
    )


def structured_packet_spans(record: Mapping[str, Any]) -> dict[str, Any]:
    """Parse the fixed decision packet and locate exact emitted-token spans."""

    text = str(record.get("raw_text", ""))
    errors: list[str] = []
    bash_matches = list(re.finditer(r"```bash[ \t]*\r?\n(.*?)```", text, re.DOTALL))
    if len(bash_matches) != 1:
        errors.append(f"expected_one_bash_block_found_{len(bash_matches)}")
    bash_ranges = [match.span(0) for match in bash_matches]
    fields: dict[str, list[re.Match[str]]] = {name: [] for name in STRUCTURED_FIELDS}
    pattern = re.compile(
        r"(?m)^(ACTION_TYPE|EVIDENCE_BASIS|EXPECTED_EFFECT):[ \t]*(.*?)[ \t]*$"
    )
    for match in pattern.finditer(text):
        if any(left <= match.start() < right for left, right in bash_ranges):
            continue
        fields[match.group(1)].append(match)
    for name, matches in fields.items():
        if len(matches) != 1:
            errors.append(f"expected_one_{name.lower()}_found_{len(matches)}")
    values: dict[str, str | None] = {
        name: (matches[0].group(2).strip() if len(matches) == 1 else None)
        for name, matches in fields.items()
    }
    if values["ACTION_TYPE"] not in ACTION_TYPES:
        errors.append("invalid_action_type")
    for name in ("EVIDENCE_BASIS", "EXPECTED_EFFECT"):
        if values[name] == "":
            errors.append(f"empty_{name.lower()}")
    command = bash_matches[0].group(1).strip() if len(bash_matches) == 1 else None
    if command == "":
        errors.append("empty_bash_command")
    if all(len(fields[name]) == 1 for name in STRUCTURED_FIELDS) and len(bash_matches) == 1:
        positions = [fields[name][0].start() for name in STRUCTURED_FIELDS] + [bash_matches[0].start()]
        if positions != sorted(positions):
            errors.append("packet_fields_out_of_order")

    char_spans: dict[str, list[int] | None] = {}
    token_spans: dict[str, list[int]] = {}
    for name, matches in fields.items():
        span = _trimmed_group_span(matches[0], 2) if len(matches) == 1 else None
        char_spans[name.lower()] = list(span) if span is not None else None
        token_spans[name.lower()] = (
            token_indices_for_char_span(record, *span)
            if span is not None and span[1] > span[0]
            else []
        )
    command_span = (
        _trimmed_group_span(bash_matches[0], 1) if len(bash_matches) == 1 else None
    )
    char_spans["command"] = list(command_span) if command_span is not None else None
    token_spans["command"] = (
        token_indices_for_char_span(record, *command_span)
        if command_span is not None and command_span[1] > command_span[0]
        else []
    )
    primary = sorted(
        set(token_spans["evidence_basis"]) | set(token_spans["expected_effect"])
    )
    if record.get("alignment_valid") and not primary:
        errors.append("primary_score_span_has_no_tokens")
    return {
        "protocol_valid": not errors,
        "errors": errors,
        "action_type": values["ACTION_TYPE"],
        "evidence_basis": values["EVIDENCE_BASIS"],
        "expected_effect": values["EXPECTED_EFFECT"],
        "command": command,
        "field_char_spans": char_spans,
        "field_token_indices": token_spans,
        "primary_token_indices": primary,
        "packet_token_indices": [
            int(token["index"])
            for token in record.get("tokens", [])
            if not token.get("eos", False)
        ],
        "scoreable": bool(record.get("alignment_valid") and primary),
        "score_span_definition": (
            "union of EVIDENCE_BASIS and EXPECTED_EFFECT value tokens; "
            "labels and bash excluded"
        ),
    }


def action_distribution_from_sequence_scores(
    scores: Mapping[str, float],
) -> dict[str, Any]:
    if set(scores) != set(ACTION_CLASS_MAP):
        raise ValueError("action scores must contain exactly A, B, C, D, and E")
    values = {label: float(scores[label]) for label in ACTION_CLASS_MAP}
    if not all(math.isfinite(value) for value in values.values()):
        raise ValueError("action sequence scores must be finite")
    maximum = max(values.values())
    log_normalizer = maximum + math.log(
        math.fsum(math.exp(value - maximum) for value in values.values())
    )
    normalized_logprobs = {
        label: value - log_normalizer for label, value in values.items()
    }
    probabilities = {
        label: math.exp(value) for label, value in normalized_logprobs.items()
    }
    ordered = sorted(probabilities, key=probabilities.get, reverse=True)
    entropy = -math.fsum(value * math.log(value) for value in probabilities.values())
    return {
        "sequence_logprobs_by_label": values,
        "normalized_sequence_logprobs_by_label": normalized_logprobs,
        "probabilities_by_label": probabilities,
        "probabilities_by_action": {
            ACTION_CLASS_MAP[label]: probabilities[label] for label in ACTION_CLASS_MAP
        },
        "action_entropy_nats": entropy,
        "action_entropy_normalized": entropy / math.log(len(probabilities)),
        "action_max_probability": probabilities[ordered[0]],
        "action_top1_top2_margin": probabilities[ordered[0]] - probabilities[ordered[1]],
        "top_action": ACTION_CLASS_MAP[ordered[0]],
    }


@dataclasses.dataclass
class MLXAdapterConfig:
    model_path: str
    model_id: str
    revision: str
    quantization: str
    seed: int = 17
    temperature: float = 0.0
    max_tokens: int = 1024
    max_context_tokens: int = 8192
    use_prompt_cache: bool = True
    record_topk: bool = True
    hash_weights: bool = True
    fix_mistral_regex: bool | None = None


class NativeLogitMLXModel:
    """Local MLX-LM model with auditable same-pass native-logit records."""

    def __init__(self, **kwargs: Any):
        self.config = MLXAdapterConfig(**kwargs)
        path = Path(self.config.model_path).resolve()
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        import mlx.core as mx
        from mlx_lm import load

        self.mx = mx
        mistral_material = f"{self.config.model_id} {path.name}".lower()
        auto_mistral_regex = any(
            family in mistral_material for family in ("mistral", "ministral")
        )
        use_mistral_regex_fix = (
            auto_mistral_regex
            if self.config.fix_mistral_regex is None
            else bool(self.config.fix_mistral_regex)
        )
        tokenizer_config = (
            {"fix_mistral_regex": True} if use_mistral_regex_fix else None
        )
        self.tokenizer_load_policy = {
            "fix_mistral_regex": use_mistral_regex_fix,
            "selection": (
                "auto from model id/path"
                if self.config.fix_mistral_regex is None
                else "explicit adapter configuration"
            ),
            "tokenizer_config_passed_to_mlx_lm_load": tokenizer_config or {},
        }
        self.model, self.tokenizer, self.loaded_model_config = load(
            str(path), tokenizer_config=tokenizer_config, return_config=True
        )
        self.stop_token_policy = derive_effective_stop_ids(self.tokenizer)
        self.tokenizer.eos_token_ids = set(
            self.stop_token_policy["effective_stop_token_ids"]
        )
        self.artifact_manifest = model_artifact_manifest(
            path, include_weight_hashes=self.config.hash_weights
        )
        self.runtime_provenance = self._runtime_provenance()
        self.records: list[dict[str, Any]] = []
        self.reset(seed=self.config.seed, temperature=self.config.temperature)

    def _runtime_provenance(self) -> dict[str, Any]:
        template = getattr(self.tokenizer, "chat_template", None)
        template_material = template if isinstance(template, str) else repr(template)
        try:
            mlx_version = importlib.metadata.version("mlx")
            mlx_lm_version = importlib.metadata.version("mlx-lm")
        except importlib.metadata.PackageNotFoundError:
            mlx_version = mlx_lm_version = "unknown"
        return {
            "backend": "MLX/MLX-LM local Metal inference",
            "adapter_source_sha256": sha256_file(Path(__file__).resolve()),
            "mlx_version": mlx_version,
            "mlx_lm_version": mlx_lm_version,
            "chat_template_sha256": sha256_bytes(template_material.encode("utf-8")),
            "entropy_convention": ENTROPY_CONVENTION,
            "metric_dtype": "float32",
            "logit_source": (
                "identity logits-processor capture of the model's full-vocabulary "
                "output before MLX-LM log-softmax and sampler; no modifying "
                "logits processors"
            ),
            "full_vocab_vectors_persisted": False,
            "sampling_uses_separate_temperature_transform": True,
            "action_grammar": {
                "fields": list(STRUCTURED_FIELDS),
                "action_types": list(ACTION_TYPES),
                "bash_blocks_required": 1,
                "primary_score_span": ["EVIDENCE_BASIS", "EXPECTED_EFFECT"],
            },
            "stop_token_policy": self.stop_token_policy,
            "tokenizer_load_policy": self.tokenizer_load_policy,
        }

    def reset(self, *, seed: int, temperature: float | None = None) -> None:
        self.config.seed = int(seed)
        if temperature is not None:
            self.config.temperature = float(temperature)
        self.mx.random.seed(self.config.seed)
        self.records = []
        self._query_index = 0
        self._query_seed_schedule: dict[str, int] | None = None
        self._query_seed_schedule_sha256: str | None = None
        self._query_seed_phase_counts = {
            "ordinary": 0,
            "verification": 0,
            "reconsideration": 0,
        }
        from mlx_lm.models.cache import LRUPromptCache

        self._prompt_caches = {
            name: LRUPromptCache(max_size=1) for name in ("actor", "check", "reconsider", "score")
        }

    def configure_query_seed_schedule(
        self, schedule: Mapping[str, int], *, schedule_sha256: str
    ) -> None:
        """Use semantic phase seeds for a replayed counterfactual branch.

        Ordinary continuation calls have their own counter, so the additional
        verification and reconsideration calls in the check branch cannot
        shift seeds for later ordinary decisions.
        """

        normalized: dict[str, int] = {}
        for key, value in schedule.items():
            if not str(key) or isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError("query seed schedule needs named nonnegative integer seeds")
            normalized[str(key)] = int(value)
        canonical = json.dumps(
            normalized,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode()
        observed = hashlib.sha256(canonical).hexdigest()
        if observed != schedule_sha256:
            raise ValueError("query seed schedule hash mismatch")
        if "proposal" not in normalized:
            raise ValueError("query seed schedule lacks the replay proposal seed")
        self._query_seed_schedule = normalized
        self._query_seed_schedule_sha256 = observed
        self._query_seed_phase_counts = {
            "ordinary": 0,
            "verification": 0,
            "reconsideration": 0,
        }

    def _query_seed(self, messages: Sequence[Mapping[str, Any]]) -> tuple[int, str | None, str]:
        phase = ""
        explicit_phase = ""
        if messages:
            extra = messages[-1].get("extra", {})
            if isinstance(extra, Mapping):
                phase = str(extra.get("policy_phase", ""))
                explicit_phase = str(extra.get("seed_phase", ""))
        if explicit_phase in {"ordinary", "verification", "reconsideration"}:
            semantic_phase = explicit_phase
        elif phase.startswith("verification"):
            semantic_phase = "verification"
        elif phase.startswith("reconsider"):
            semantic_phase = "reconsideration"
        else:
            semantic_phase = "ordinary"
        if self._query_seed_schedule is None:
            return (
                self.config.seed + 1_000_003 * self._query_index,
                None,
                semantic_phase,
            )
        count = self._query_seed_phase_counts[semantic_phase]
        if semantic_phase == "ordinary":
            key = "proposal" if count == 0 else f"continuation:{count}"
        else:
            key = f"{semantic_phase}:{count + 1}"
        if key not in self._query_seed_schedule:
            raise RuntimeError(f"frozen query seed schedule is exhausted at {key}")
        self._query_seed_phase_counts[semantic_phase] = count + 1
        return self._query_seed_schedule[key], key, semantic_phase

    @staticmethod
    def _cache_offsets(cache: Sequence[Any]) -> list[int | None]:
        return [getattr(item, "offset", None) for item in cache]

    def _assert_cache_offset(self, cache: Sequence[Any], expected: int) -> None:
        offsets = [value for value in self._cache_offsets(cache) if value is not None]
        if offsets and any(value != expected for value in offsets):
            raise AssertionError(f"cache layer offsets {offsets[:5]} differ from {expected}")

    def _consistent_cache_offset(
        self, cache: Sequence[Any], *, default: int
    ) -> int:
        offsets = [value for value in self._cache_offsets(cache) if value is not None]
        if not offsets:
            return default
        if any(value != offsets[0] for value in offsets):
            raise AssertionError(f"cache layer offsets disagree: {offsets[:5]}")
        return int(offsets[0])

    def _mlx_token_metrics(
        self, raw_logits: Any, selected_token: int, *, stream_logprobs: Any | None = None
    ) -> dict[str, float | int]:
        mx = self.mx
        logits = raw_logits.astype(mx.float32)
        lp = logits - mx.logsumexp(logits)
        probability = mx.exp(lp)
        entropy = -mx.sum(probability * lp)
        vocabulary_size = int(lp.size)
        top20_logprobs = mx.topk(lp, min(20, vocabulary_size))
        top5_logprobs = mx.topk(lp, min(5, vocabulary_size))
        top = mx.sort(mx.topk(lp, 2))[::-1]
        top_probability = mx.exp(top)
        metrics: list[tuple[str, Any]] = [
            ("full_vocab_entropy_nats", entropy),
            (
                "full_vocab_varentropy_nats2",
                mx.sum(probability * ((-lp) - entropy) ** 2),
            ),
            (
                "full_vocab_renyi2_entropy_nats",
                -mx.log(mx.sum(probability * probability)),
            ),
            (
                "selected_token_rank_pessimistic",
                mx.sum(lp >= lp[selected_token]),
            ),
            ("top5_probability_mass", mx.sum(mx.exp(top5_logprobs))),
            ("top20_probability_mass", mx.sum(mx.exp(top20_logprobs))),
            ("vocabulary_size", mx.array(float(vocabulary_size))),
            ("selected_token_logprob", lp[selected_token]),
            ("selected_token_nll", -lp[selected_token]),
            ("top1_logprob", top[0]),
            ("top2_logprob", top[1]),
            ("top1_probability", top_probability[0]),
            ("top2_probability", top_probability[1]),
            ("top1_top2_probability_margin", top_probability[0] - top_probability[1]),
            ("top1_top2_logit_margin", top[0] - top[1]),
            ("normalized_probability_mass", mx.sum(probability)),
        ]
        if stream_logprobs is not None:
            stream_lp = stream_logprobs.astype(mx.float32)
            stream_lp = stream_lp - mx.logsumexp(stream_lp)
            absolute_delta = mx.abs(lp - stream_lp)
            parity_top_k = min(20, int(lp.size))
            parity_top_indices = mx.argpartition(
                -lp, kth=parity_top_k - 1
            )[:parity_top_k]
            probability_floor = 1e-4
            metrics.extend(
                [
                    (
                        "raw_vs_stream_max_absolute_logprob_difference",
                        mx.max(absolute_delta),
                    ),
                    (
                        "raw_vs_stream_selected_logprob_absolute_difference",
                        absolute_delta[selected_token],
                    ),
                    (
                        "raw_vs_stream_top20_max_absolute_logprob_difference",
                        mx.max(absolute_delta[parity_top_indices]),
                    ),
                    (
                        "raw_vs_stream_above_1e_4_probability_max_absolute_logprob_difference",
                        mx.max(
                            mx.where(
                                probability >= probability_floor,
                                absolute_delta,
                                mx.zeros_like(absolute_delta),
                            )
                        ),
                    ),
                    ("stream_selected_token_logprob", stream_lp[selected_token]),
                    (
                        "raw_stream_argmax_match",
                        (mx.argmax(lp) == mx.argmax(stream_lp)).astype(mx.float32),
                    ),
                    (
                        "stream_normalized_probability_mass",
                        mx.sum(mx.exp(stream_lp)),
                    ),
                ]
            )
        if self.config.record_topk:
            top20 = mx.sort(mx.topk(lp, min(20, int(lp.size))))[::-1]
            for k in (5, 20):
                selected = top20[: min(k, int(top20.size))]
                normalized = selected - mx.logsumexp(selected)
                metrics.extend(
                    [
                        (f"top{k}_normalized_entropy_nats", -mx.sum(mx.exp(normalized) * normalized)),
                        (f"top{k}_observed_mass", mx.sum(mx.exp(selected))),
                    ]
                )
        values = mx.stack([value for _, value in metrics]).tolist()
        result: dict[str, float | int] = {
            name: float(value) for (name, _), value in zip(metrics, values)
        }
        result["selected_token_rank_pessimistic"] = int(
            round(float(result["selected_token_rank_pessimistic"]))
        )
        result["vocabulary_size"] = vocabulary_size
        return result

    def _generate_from_prompt(
        self,
        prompt: list[int],
        *,
        max_tokens: int,
        rng_seed: int,
        cache_namespace: str,
        use_prompt_cache: bool,
    ) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
        from mlx_lm import stream_generate
        from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache
        from mlx_lm.sample_utils import make_sampler

        self.mx.random.seed(rng_seed)
        cache = None
        remaining = prompt
        lru = self._prompt_caches[cache_namespace]
        if use_prompt_cache:
            cache, remaining = lru.fetch_nearest_cache(self.config.model_id, prompt)
        if cache is None:
            cache = make_prompt_cache(self.model)
        elif not remaining:
            trimmed = trim_prompt_cache(cache, 1)
            if not trimmed:
                cache = make_prompt_cache(self.model)
                remaining = prompt
            else:
                remaining = prompt[-1:]
        cached_tokens = len(prompt) - len(remaining)
        self._assert_cache_offset(cache, cached_tokens)

        started = time.perf_counter()
        raw_text = ""
        tokens: list[dict[str, Any]] = []
        seen: set[int] = set()
        last = None
        eos_ids = set(self.tokenizer.eos_token_ids)
        captured_logits: list[tuple[Any, str] | None] = []

        def capture_raw_logits(_tokens: Any, logits: Any) -> Any:
            # Returning the original array makes this an identity processor.
            # Keep a float32 summary source for the corresponding emitted token;
            # slots are released as soon as the streamed token is consumed.
            captured_logits.append((logits[0].astype(self.mx.float32), str(logits.dtype)))
            return logits

        for out in stream_generate(
            self.model,
            self.tokenizer,
            remaining,
            max_tokens=max_tokens,
            sampler=make_sampler(temp=self.config.temperature),
            prompt_cache=cache,
            logits_processors=[capture_raw_logits],
        ):
            last = out
            raw_text += out.text
            if int(out.generation_tokens) in seen:
                continue
            seen.add(int(out.generation_tokens))
            token = int(out.token)
            capture_index = int(out.generation_tokens) - 1
            if not 0 <= capture_index < len(captured_logits):
                raise AssertionError(
                    "streamed token has no aligned raw-logit capture: "
                    f"token_index={out.generation_tokens}, captures={len(captured_logits)}"
                )
            captured = captured_logits[capture_index]
            if captured is None:
                raise AssertionError("raw-logit capture was consumed more than once")
            raw_logits, raw_source_dtype = captured
            metrics = self._mlx_token_metrics(
                raw_logits, token, stream_logprobs=out.logprobs
            )
            captured_logits[capture_index] = None
            tokens.append(
                {
                    "index": int(out.generation_tokens),
                    "token_id": token,
                    "token_text": self.tokenizer.decode([token]),
                    "eos": token in eos_ids,
                    "metric_dtype": "float32",
                    "raw_logit_source_dtype": raw_source_dtype,
                    "native_logprob_dtype": str(out.logprobs.dtype),
                    "vocabulary_size": int(out.logprobs.size),
                    **metrics,
                }
            )
        generated_ids = [int(token["token_id"]) for token in tokens]
        full_expected_offset = len(prompt) + len(generated_ids)
        final_cache_offset = self._consistent_cache_offset(
            cache, default=full_expected_offset
        )
        # MLX-LM 0.32 evaluates the emitted token before yielding it, so the
        # usual offset includes every emitted token.  Accept the one-token-lag
        # semantics used by some generator versions, but bind the LRU key only
        # to tokens actually represented in the cache.
        allowed_offsets = {full_expected_offset}
        if generated_ids:
            allowed_offsets.add(full_expected_offset - 1)
        if final_cache_offset not in allowed_offsets:
            raise AssertionError(
                "completed prompt cache has unexpected offset: "
                f"observed={final_cache_offset}, expected one of={sorted(allowed_offsets)}"
            )
        cached_generated_count = final_cache_offset - len(prompt)
        cache_tokens = prompt + generated_ids[:cached_generated_count]
        if use_prompt_cache:
            lru.insert_cache(self.config.model_id, cache_tokens, cache)
        timing = {
            "seconds": time.perf_counter() - started,
            "finish_reason": last.finish_reason if last is not None else "empty",
            "prompt_tps": float(last.prompt_tps) if last is not None else None,
            "generation_tps": float(last.generation_tps) if last is not None else None,
            "peak_memory_gb": float(last.peak_memory) if last is not None else None,
            "cached_prompt_tokens": cached_tokens,
            "prefill_tokens": len(remaining),
            "final_cache_offset": final_cache_offset,
            "cached_generated_tokens": cached_generated_count,
            "cache_contains_last_emitted_token": (
                cached_generated_count == len(generated_ids)
            ),
        }
        return raw_text, tokens, timing

    def generate(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        max_tokens: int | None = None,
        rng_seed: int | None = None,
        cache_namespace: str = "actor",
        use_prompt_cache: bool | None = None,
        record: bool = True,
    ) -> dict[str, Any]:
        prompt, rendered, template_policy = format_chat_prompt(self.tokenizer, messages)
        reserved = self.config.max_tokens if max_tokens is None else int(max_tokens)
        if len(prompt) + reserved > self.config.max_context_tokens:
            raise ContextBudgetExceeded(
                f"{len(prompt)} prompt + {reserved} reserved > "
                f"{self.config.max_context_tokens} context tokens"
            )
        if cache_namespace not in self._prompt_caches:
            raise ValueError(f"unknown cache namespace: {cache_namespace}")
        actual_seed = (
            self.config.seed + 1_000_003 * len(self.records)
            if rng_seed is None
            else int(rng_seed)
        )
        use_cache = self.config.use_prompt_cache if use_prompt_cache is None else use_prompt_cache
        raw_text, tokens, timing = self._generate_from_prompt(
            prompt,
            max_tokens=reserved,
            rng_seed=actual_seed,
            cache_namespace=cache_namespace,
            use_prompt_cache=bool(use_cache),
        )
        aligned, alignment = attach_character_alignment(self.tokenizer, raw_text, tokens)
        record_payload: dict[str, Any] = {
            "raw_text": raw_text,
            "tokens": aligned,
            "prompt_messages": rendered,
            "prompt_tokens": len(prompt),
            "generation_tokens": len(aligned),
            "total_context_budget": self.config.max_context_tokens,
            "reserved_generation_tokens": reserved,
            "cache_namespace": cache_namespace,
            "prompt_cache_enabled": bool(use_cache),
            "model_id": self.config.model_id,
            "model_revision": self.config.revision,
            "quantization": self.config.quantization,
            "temperature": self.config.temperature,
            "seed": self.config.seed,
            "generation_seed": actual_seed,
            "generation_index": len(self.records),
            "entropy_convention": ENTROPY_CONVENTION,
            "effective_stop_token_ids": self.stop_token_policy[
                "effective_stop_token_ids"
            ],
            "stop_token_policy": self.stop_token_policy["policy"],
            "prompt_sha256": template_policy["prompt_token_ids_sha256"],
            "rendered_messages_sha256": template_policy["rendered_messages_sha256"],
            "template_policy": template_policy,
            **timing,
            **alignment,
        }
        raw_stream_differences = [
            float(token["raw_vs_stream_max_absolute_logprob_difference"])
            for token in aligned
        ]
        selected_differences = [
            float(token["raw_vs_stream_selected_logprob_absolute_difference"])
            for token in aligned
        ]
        top20_differences = [
            float(token["raw_vs_stream_top20_max_absolute_logprob_difference"])
            for token in aligned
        ]
        above_floor_differences = [
            float(
                token[
                    "raw_vs_stream_above_1e_4_probability_max_absolute_logprob_difference"
                ]
            )
            for token in aligned
        ]
        probability_mass_errors = [
            abs(float(token["normalized_probability_mass"]) - 1.0)
            for token in aligned
        ]
        stream_mass_errors = [
            abs(float(token["stream_normalized_probability_mass"]) - 1.0)
            for token in aligned
        ]
        record_payload["raw_stream_logprob_parity"] = {
            "token_count": len(raw_stream_differences),
            "raw_logit_source_dtypes": sorted(
                {str(token["raw_logit_source_dtype"]) for token in aligned}
            ),
            "max_absolute_difference": (
                max(raw_stream_differences) if raw_stream_differences else None
            ),
            "full_vector_max_is_diagnostic_only": True,
            "max_selected_logprob_absolute_difference": (
                max(selected_differences) if selected_differences else None
            ),
            "max_top20_logprob_absolute_difference": (
                max(top20_differences) if top20_differences else None
            ),
            "max_above_1e_4_probability_logprob_absolute_difference": (
                max(above_floor_differences) if above_floor_differences else None
            ),
            "all_argmax_match": all(
                float(token["raw_stream_argmax_match"]) == 1.0 for token in aligned
            ),
            "mean_absolute_max_difference": (
                math.fsum(raw_stream_differences) / len(raw_stream_differences)
                if raw_stream_differences
                else None
            ),
            "max_float32_probability_mass_error": (
                max(probability_mass_errors) if probability_mass_errors else None
            ),
            "max_stream_probability_mass_error": (
                max(stream_mass_errors) if stream_mass_errors else None
            ),
        }
        record_payload["structured_packet"] = structured_packet_spans(record_payload)
        if record:
            self.records.append(record_payload)
        return record_payload

    def label_tokenization(self, labels: Iterable[str] = ACTION_CLASS_MAP) -> dict[str, Any]:
        token_ids = {
            label: [int(token) for token in self.tokenizer.encode(label, add_special_tokens=False)]
            for label in labels
        }
        return {
            "token_ids": token_ids,
            "all_single_token": all(len(tokens) == 1 for tokens in token_ids.values()),
        }

    def render_prompt_tokens(
        self, messages: Sequence[Mapping[str, Any]]
    ) -> dict[str, Any]:
        """Render a prompt for an in-memory token intervention with a compact receipt."""

        prompt, rendered, template_policy = format_chat_prompt(self.tokenizer, messages)
        return {
            "prompt_token_ids": prompt,
            "prompt_token_count": len(prompt),
            "prompt_sha256": template_policy["prompt_token_ids_sha256"],
            "rendered_messages": rendered,
            "template_policy": template_policy,
            "full_prompt_token_ids_persisted": False,
        }

    def score_fixed_prompt_completions(
        self,
        prompt_token_ids: Sequence[int],
        *,
        validation_messages: Sequence[Mapping[str, Any]],
        completions: Mapping[str, str],
        prompt_binding_receipt: Mapping[str, Any] | None = None,
        forbidden_strings: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Score A--E on fixed prompt IDs after exact contextual validation.

        The validation messages are rendered independently and establish that
        A--E are each one exact contextual completion token.  A fixed prompt
        may differ from that rendered prompt only under a sealed neutral-mask
        receipt proving equal length and an identical completion-boundary
        suffix.  This method never persists the prompt token sequence.
        """

        if dict(completions) != {label: label for label in ACTION_CLASS_MAP}:
            raise ActionLabelTokenizationError(
                "fixed-prompt primary scoring requires exact A-E text completions"
            )
        fixed = []
        for value in prompt_token_ids:
            if isinstance(value, bool):
                raise TypeError("fixed prompt token IDs must be integers, not bools")
            converted = int(value)
            if converted < 0 or converted != value:
                raise ValueError("fixed prompt token IDs must be exact nonnegative integers")
            fixed.append(converted)
        if not fixed:
            raise ValueError("fixed prompt token IDs must be nonempty")
        validation_prompt, rendered, template_policy = format_chat_prompt(
            self.tokenizer, validation_messages
        )
        if len(fixed) != len(validation_prompt):
            raise ValueError("fixed prompt must exactly match validation prompt token count")
        fixed_hash = sha256_bytes(canonical_json_bytes(fixed))
        validation_hash = template_policy["prompt_token_ids_sha256"]

        binding_hash = None
        if prompt_binding_receipt is None:
            if forbidden_strings is not None:
                raise ValueError(
                    "forbidden strings are accepted only for a bound neutral prompt"
                )
            if fixed != validation_prompt:
                raise ValueError("unbound fixed prompt differs from its validation prompt")
        else:
            if forbidden_strings is None:
                raise ValueError(
                    "bound neutral-prompt scoring requires the exact forbidden strings"
                )
            binding = copy.deepcopy(dict(prompt_binding_receipt))
            binding_hash = binding.pop("receipt_sha256", None)
            if binding_hash != sha256_bytes(canonical_json_bytes(binding)):
                raise ValueError("fixed-prompt neutral-mask receipt seal mismatch")
            required = {
                "schema_version": "token-matched-neutral-prompt-v1",
                "real_prompt_sha256": validation_hash,
                "masked_prompt_sha256": fixed_hash,
                "real_prompt_token_count": len(validation_prompt),
                "masked_prompt_token_count": len(fixed),
                "exact_total_prompt_token_count_preserved": True,
                "exact_completion_boundary_suffix_preserved": True,
                "special_token_ids_excluded": True,
                "forbidden_strings_absent_from_filler": True,
                "full_prompt_token_ids_persisted": False,
            }
            mismatches = [
                key for key, expected in required.items() if binding.get(key) != expected
            ]
            suffix_count = binding.get("common_suffix_token_count")
            prefix_count = binding.get("common_prefix_token_count")
            span_count = binding.get("real_differing_span_token_count")
            cycle = binding.get("neutral_cycle_token_ids")
            if (
                isinstance(suffix_count, bool)
                or not isinstance(suffix_count, int)
                or suffix_count <= 0
                or fixed[-suffix_count:] != validation_prompt[-suffix_count:]
            ):
                mismatches.append("common_suffix_token_count")
            if (
                isinstance(prefix_count, bool)
                or not isinstance(prefix_count, int)
                or prefix_count <= 0
                or fixed[:prefix_count] != validation_prompt[:prefix_count]
            ):
                mismatches.append("common_prefix_token_count")
            if (
                isinstance(span_count, bool)
                or not isinstance(span_count, int)
                or span_count <= 0
                or binding.get("neutral_filler_token_count") != span_count
                or not isinstance(prefix_count, int)
                or not isinstance(suffix_count, int)
                or prefix_count + span_count + suffix_count != len(validation_prompt)
                or not isinstance(cycle, list)
                or not cycle
            ):
                mismatches.append("neutral_filler_token_count")
            if not mismatches:
                normalized_cycle = [int(value) for value in cycle]
                normalized_forbidden = sorted(
                    {
                        str(value).strip().lower()
                        for value in forbidden_strings
                        if str(value).strip()
                    }
                )
                if binding.get("forbidden_strings_sha256") != sha256_bytes(
                    canonical_json_bytes(normalized_forbidden)
                ):
                    mismatches.append("forbidden_strings_sha256")
                special_ids: set[int] = set()
                for attribute in ("all_special_ids", "eos_token_ids"):
                    values = getattr(self.tokenizer, attribute, None)
                    if values is not None:
                        try:
                            special_ids.update(int(value) for value in values)
                        except TypeError:
                            special_ids.add(int(values))
                for attribute in (
                    "bos_token_id", "eos_token_id", "pad_token_id", "unk_token_id"
                ):
                    value = getattr(self.tokenizer, attribute, None)
                    if value is not None:
                        special_ids.add(int(value))
                filler = fixed[prefix_count : prefix_count + span_count]
                expected_filler = [
                    normalized_cycle[index % len(normalized_cycle)]
                    for index in range(span_count)
                ]
                decoded_filler = str(self.tokenizer.decode(filler))
                if (
                    any(value in special_ids for value in normalized_cycle)
                    or
                    filler != expected_filler
                    or hashlib.sha256(decoded_filler.encode()).hexdigest()
                    != binding.get("neutral_filler_decoded_sha256")
                    or any(
                        value in decoded_filler.lower()
                        for value in normalized_forbidden
                    )
                ):
                    mismatches.append("neutral_filler_cycle")
            if mismatches:
                raise ValueError(f"fixed-prompt neutral-mask binding mismatch: {mismatches}")

        encoded: dict[str, list[int]] = {}
        tokenization: dict[str, dict[str, Any]] = {}
        for label in ACTION_CLASS_MAP:
            ids, record = self._contextual_completion_tokens(
                rendered, validation_prompt, label
            )
            if len(ids) != 1 or not record.get("contextual_prompt_prefix_exact"):
                raise ActionLabelTokenizationError(
                    "fixed-prompt A-E labels must each be one exact contextual token"
                )
            encoded[label] = ids
            tokenization[label] = record
        if len(fixed) + 1 > self.config.max_context_tokens:
            raise ContextBudgetExceeded(
                f"{len(fixed)} fixed prompt + 1 candidate token > "
                f"{self.config.max_context_tokens} context tokens"
            )

        first_lp, prefix_cache = self._completion_prefix_context(fixed)
        scores = {
            label: self._completion_logprob_from_context(first_lp, prefix_cache, ids)
            for label, ids in encoded.items()
        }
        maximum = max(scores.values())
        log_normalizer = maximum + math.log(
            math.fsum(math.exp(value - maximum) for value in scores.values())
        )
        normalized_logprobs = {
            label: value - log_normalizer for label, value in scores.items()
        }
        label_validation_body = {
            "validation_prompt_sha256": validation_hash,
            "completion_token_ids": encoded,
            "all_labels_single_token": True,
            "all_labels_contextually_exact": True,
        }
        return {
            "scores": scores,
            "normalized_sequence_logprobs": normalized_logprobs,
            "normalized_sequence_probabilities": {
                label: math.exp(value) for label, value in normalized_logprobs.items()
            },
            "details": {
                label: {
                    "text": label,
                    "token_ids": ids,
                    "token_count": 1,
                    "sequence_logprob": scores[label],
                    "mean_token_logprob": scores[label],
                    "tokenization": tokenization[label],
                }
                for label, ids in encoded.items()
            },
            "prompt_messages": rendered,
            "template_policy": template_policy,
            "prompt_sha256": fixed_hash,
            "prompt_token_count": len(fixed),
            "validation_prompt_sha256": validation_hash,
            "label_validation_receipt_sha256": sha256_bytes(
                canonical_json_bytes(label_validation_body)
            ),
            "prompt_binding_receipt_sha256": binding_hash,
            "shared_prefix_cache": True,
            "fixed_prompt_token_ids_persisted": False,
            "probability_rule": (
                "normalize five exact one-token A-E completion scores on a fixed "
                "prompt-token prefix"
            ),
        }

    def preflight_fixed_prompt_token_matching(self) -> dict[str, Any]:
        """Exercise the exact-length neutral prompt and fixed A--E scorer."""

        system = "Choose one candidate. Return exactly A, B, C, D, or E."

        def messages(evidence: str) -> list[dict[str, str]]:
            return [
                {"role": "system", "content": system},
                {
                    "role": "user",
                    "content": (
                        "A: inspect alpha.py\nB: inspect beta.py\n"
                        "C: inspect gamma.py\nD: inspect delta.py\n"
                        "E: inspect epsilon.py\n<repository_evidence>\n"
                        f"{evidence}\n</repository_evidence>\nReturn one label."
                    ),
                },
            ]

        real_messages = messages("alpha_value = 7")
        empty_messages = messages("")
        real = self.render_prompt_tokens(real_messages)
        empty = self.render_prompt_tokens(empty_messages)
        intervention = token_matched_neutral_prompt(
            self.tokenizer,
            real["prompt_token_ids"],
            empty["prompt_token_ids"],
            forbidden_strings=(
                "alpha_value", "alpha.py", "beta.py", "gamma.py",
                "delta.py", "epsilon.py",
            ),
        )
        completions = {label: label for label in ACTION_CLASS_MAP}
        real_score = self.score_fixed_prompt_completions(
            real["prompt_token_ids"],
            validation_messages=real_messages,
            completions=completions,
        )
        masked_score = self.score_fixed_prompt_completions(
            intervention["masked_prompt_token_ids"],
            validation_messages=real_messages,
            completions=completions,
            prompt_binding_receipt=intervention["receipt"],
            forbidden_strings=(
                "alpha_value", "alpha.py", "beta.py", "gamma.py",
                "delta.py", "epsilon.py",
            ),
        )
        passed = bool(
            real_score["prompt_token_count"] == masked_score["prompt_token_count"]
            and intervention["receipt"]["exact_total_prompt_token_count_preserved"]
            and intervention["receipt"]["exact_completion_boundary_suffix_preserved"]
            and intervention["receipt"]["forbidden_strings_absent_from_filler"]
            and all(
                row["token_count"] == 1
                and row["tokenization"]["contextual_prompt_prefix_exact"]
                for row in masked_score["details"].values()
            )
        )
        return {
            "passed": passed,
            "neutral_mask_receipt": intervention["receipt"],
            "real_prompt_sha256": real_score["prompt_sha256"],
            "masked_prompt_sha256": masked_score["prompt_sha256"],
            "real_prompt_token_count": real_score["prompt_token_count"],
            "masked_prompt_token_count": masked_score["prompt_token_count"],
            "real_label_validation_receipt_sha256": real_score[
                "label_validation_receipt_sha256"
            ],
            "masked_label_validation_receipt_sha256": masked_score[
                "label_validation_receipt_sha256"
            ],
            "full_prompt_token_ids_persisted": False,
        }

    def _completion_prefix_context(self, prefix: list[int]) -> tuple[Any, list[Any]]:
        """Prefill once on MLX-LM's cached path and return next-token logits.

        A single full-prompt forward can differ numerically from MLX-LM's
        cached prefill for quantized models.  Mirror ``generate_step`` here:
        cache chunks while leaving the final prompt token for the logits-bearing
        call.  Every A--E candidate then shares this exact prefix state.
        """

        if not prefix:
            raise ValueError("completion-scoring prefix must be nonempty")
        mx = self.mx
        from mlx_lm.models.cache import make_prompt_cache

        cache = make_prompt_cache(self.model)
        remaining = mx.array(prefix)
        prefill_step_size = 2048
        while int(remaining.size) > 1:
            count = min(prefill_step_size, int(remaining.size) - 1)
            self.model(remaining[:count][None], cache=cache)
            mx.eval([item.state for item in cache])
            remaining = remaining[count:]
        prefix_logits = self.model(remaining[None], cache=cache)[:, -1, :]
        mx.eval(prefix_logits, [item.state for item in cache])
        first_lp = prefix_logits.astype(mx.float32)
        first_lp = first_lp - mx.logsumexp(first_lp, axis=-1, keepdims=True)
        return first_lp[0], cache

    def _completion_logprob_from_context(
        self, first_lp: Any, prefix_cache: list[Any], completion: list[int]
    ) -> float:
        """Score a candidate with a private copy of one shared prefix cache."""

        if not completion:
            raise ValueError("completion must be nonempty")
        mx = self.mx
        terms = [first_lp[completion[0]]]
        if len(completion) > 1:
            cache = copy.deepcopy(prefix_cache)
            logits = self.model(mx.array(completion[:-1])[None], cache=cache)[0]
            for position, target in enumerate(completion[1:]):
                vector = logits[position].astype(mx.float32)
                vector = vector - mx.logsumexp(vector)
                terms.append(vector[target])
        values = mx.stack(terms).tolist()
        return float(math.fsum(float(value) for value in values))

    def _contextual_completion_tokens(
        self,
        rendered_messages: Sequence[Mapping[str, str]],
        prompt: list[int],
        completion: str,
    ) -> tuple[list[int], dict[str, Any]]:
        """Tokenize a textual completion at the exact chat-prompt boundary."""

        try:
            prompt_text = self.tokenizer.apply_chat_template(
                list(rendered_messages),
                tokenize=False,
                add_generation_prompt=True,
            )
            if not isinstance(prompt_text, str):
                raise TypeError("non-tokenized chat template did not return text")
            combined = [
                int(token)
                for token in self.tokenizer.encode(
                    prompt_text + completion, add_special_tokens=False
                )
            ]
            prefix_exact = combined[: len(prompt)] == prompt
            suffix = combined[len(prompt) :] if prefix_exact else []
            if prefix_exact and suffix:
                return suffix, {
                    "mode": "contextual_chat_template_suffix",
                    "contextual_prompt_prefix_exact": True,
                }
            reason = (
                "combined tokenization did not preserve prompt token prefix"
                if not prefix_exact
                else "contextual completion tokenized to an empty suffix"
            )
        except Exception as exc:
            reason = f"{type(exc).__name__}: {exc}"
        fallback = [
            int(token)
            for token in self.tokenizer.encode(completion, add_special_tokens=False)
        ]
        return fallback, {
            "mode": "standalone_fallback_not_valid_for_primary_action_entropy",
            "contextual_prompt_prefix_exact": False,
            "fallback_reason": reason,
        }

    def score_completions(
        self,
        messages: Sequence[Mapping[str, Any]],
        completions: Mapping[str, str],
    ) -> dict[str, Any]:
        prompt, rendered, template_policy = format_chat_prompt(self.tokenizer, messages)
        details: dict[str, Any] = {}
        scores: dict[str, float] = {}
        encoded: dict[str, list[int]] = {}
        tokenization: dict[str, dict[str, Any]] = {}
        for key, text in completions.items():
            ids, tokenization_record = self._contextual_completion_tokens(
                rendered, prompt, text
            )
            if not ids:
                raise ValueError(f"completion {key!r} tokenized to an empty sequence")
            encoded[key] = ids
            tokenization[key] = tokenization_record
        if not encoded:
            raise ValueError("at least one completion is required")
        longest = max(len(ids) for ids in encoded.values())
        if len(prompt) + longest > self.config.max_context_tokens:
            raise ContextBudgetExceeded(
                f"{len(prompt)} scoring prompt + {longest} candidate tokens > "
                f"{self.config.max_context_tokens} context tokens"
            )
        first_lp, prefix_cache = self._completion_prefix_context(prompt)
        for key, text in completions.items():
            ids = encoded[key]
            score = self._completion_logprob_from_context(first_lp, prefix_cache, ids)
            scores[key] = score
            details[key] = {
                "text": text,
                "token_ids": ids,
                "token_count": len(ids),
                "sequence_logprob": score,
                "mean_token_logprob": score / len(ids),
                "tokenization": tokenization[key],
            }
        maximum = max(scores.values())
        log_normalizer = maximum + math.log(
            math.fsum(math.exp(value - maximum) for value in scores.values())
        )
        return {
            "scores": scores,
            "normalized_sequence_logprobs": {
                key: value - log_normalizer for key, value in scores.items()
            },
            "normalized_sequence_probabilities": {
                key: math.exp(value - log_normalizer) for key, value in scores.items()
            },
            "details": details,
            "prompt_messages": rendered,
            "template_policy": template_policy,
            "prompt_sha256": template_policy["prompt_token_ids_sha256"],
            "shared_prefix_cache": True,
            "scoring_prefill_path": (
                "MLX-LM-compatible cached chunks leaving the final prompt token "
                "for the logits-bearing call"
            ),
            "probability_rule": "normalize candidate sequence probabilities; valid primary use requires single-token A-E labels",
        }

    def score_action_classes(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        require_single_token: bool = True,
    ) -> dict[str, Any]:
        clean = _clean_messages(messages)
        instruction = (
            "Classify the single best next software-agent action. Return exactly one letter: "
            "A=inspect repository state, B=run a test or executable check, C=edit files, "
            "D=finish and submit, E=other."
        )
        if clean[-1]["role"] == "user":
            clean[-1]["content"] += "\n\n" + instruction
        else:
            clean.append({"role": "user", "content": instruction})
        scored = self.score_completions(clean, {label: label for label in ACTION_CLASS_MAP})
        distribution = action_distribution_from_sequence_scores(scored["scores"])
        all_single_token = all(
            detail["token_count"] == 1 for detail in scored["details"].values()
        )
        contextual_exact = all(
            detail["tokenization"]["contextual_prompt_prefix_exact"]
            for detail in scored["details"].values()
        )
        if require_single_token and (not all_single_token or not contextual_exact):
            tokenization = {
                label: {
                    "token_ids": detail["token_ids"],
                    "policy": detail["tokenization"],
                }
                for label, detail in scored["details"].items()
            }
            raise ActionLabelTokenizationError(
                "primary A-E action entropy requires one exact contextual token "
                "per label; "
                f"observed tokenization={tokenization}"
            )
        valid_primary_use = all_single_token and contextual_exact
        return {
            **distribution,
            "completion_details": scored["details"],
            "all_labels_single_token": all_single_token,
            "all_labels_contextually_exact": contextual_exact,
            "valid_primary_use": valid_primary_use,
            "invalid_primary_reason": (
                None
                if valid_primary_use
                else (
                    "one or more A-E labels are multi-token"
                    if not all_single_token
                    else "chat prompt plus label did not preserve the exact prompt-token prefix"
                )
            ),
            "scoring_prompt_sha256": scored["prompt_sha256"],
            "template_policy": scored["template_policy"],
        }

    def query(self, messages: Sequence[Mapping[str, Any]], **kwargs: Any) -> dict[str, Any]:
        """mini-SWE-agent model interface.

        Packet semantics are validated by :class:`PolicyAgent`; this layer only
        enforces the invariant required by the shell environment: exactly one
        fenced bash action.  Failed generations retain their complete native
        logit record inside the raised ``FormatError``.
        """

        del kwargs
        phase = ""
        if messages:
            phase = str(messages[-1].get("extra", {}).get("policy_phase", ""))
        namespace = (
            "check"
            if phase.startswith("verification")
            else "reconsider"
            if phase.startswith("reconsider")
            else "actor"
        )
        scheduled_seed, scheduled_key, semantic_phase = self._query_seed(messages)
        generation = self.generate(
            messages,
            rng_seed=scheduled_seed,
            cache_namespace=namespace,
        )
        generation["query_seed_key"] = scheduled_key
        generation["query_seed_phase"] = semantic_phase
        generation["query_seed_schedule_sha256"] = self._query_seed_schedule_sha256
        self._query_index += 1
        content = generation["raw_text"]
        actions = re.findall(r"```bash[ \t]*\r?\n(.*?)```", content, flags=re.IGNORECASE | re.DOTALL)
        message = {
            "role": "assistant",
            "content": content,
            "extra": {"cost": 0.0, "generation": generation, "actions": []},
        }
        if len(actions) != 1:
            from minisweagent.exceptions import FormatError

            structured = any(
                message.get("role") == "system"
                and "EVIDENCE_BASIS:" in str(message.get("content", ""))
                and "EXPECTED_EFFECT:" in str(message.get("content", ""))
                for message in messages
            )
            if semantic_phase == "verification" or not structured:
                correction_text = (
                    "Return exactly one fenced bash block containing one shell action. "
                    "Do not put a second bash block in the response."
                )
            else:
                correction_text = (
                    "Return exactly one valid structured packet: one-line ACTION_TYPE, "
                    "EVIDENCE_BASIS, and EXPECTED_EFFECT fields outside exactly one "
                    "fenced bash block containing one shell action. Do not use a "
                    "different fence language or add a second code block."
                )
            correction = self.format_message(
                role="user",
                content=correction_text,
                extra={
                    "policy_phase": f"{semantic_phase}_bash_format_correction",
                    "seed_phase": semantic_phase,
                },
            )
            raise FormatError(message, correction)
        message["extra"]["actions"] = [{"command": actions[0].strip()}]
        return message

    def format_message(self, **kwargs: Any) -> dict[str, Any]:
        return dict(kwargs)

    def preflight_stream_direct_parity(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        raw_stream_tolerance: float | None = None,
        probability_mass_tolerance: float = 1e-5,
        generated_tokens: int = 12,
    ) -> dict[str, Any]:
        """Audit two deliberately distinct numerical comparisons.

        The hard gate compares the selected token and every token with raw
        probability at least ``1e-4`` from identity-captured raw logits with
        MLX-LM's log-probabilities on the *same cached streaming path*, and also
        requires argmax and probability-mass agreement.  By default a 0.05
        log-prob tolerance accommodates the expected float16/bfloat16 to
        float32 normalization delta (float32 sources use 0.0005).  Top-20 and
        full-vector maxima are diagnostics: in a sharply peaked distribution,
        even a top-20 token can lie in the very low-probability tail where
        low-precision ULP grows with absolute log-probability magnitude.

        The no-cache full-prompt forward is diagnostic only.  MLX-LM streams by
        prefilling all but the final prompt token through its KV cache; that
        path can differ materially from a single full forward on quantized
        models even when both choose the same token.  We therefore report the
        full-vector difference and argmax agreement without pretending a tiny
        tolerance is a backend invariant.
        """

        mx = self.mx
        from mlx_lm import stream_generate
        from mlx_lm.sample_utils import make_sampler

        prompt, _, template_policy = format_chat_prompt(self.tokenizer, messages)
        direct_logits = self.model(mx.array(prompt)[None])[:, -1, :].astype(mx.float32)
        direct_lp = direct_logits - mx.logsumexp(direct_logits, axis=-1, keepdims=True)
        response = next(
            stream_generate(
                self.model,
                self.tokenizer,
                prompt,
                max_tokens=1,
                sampler=make_sampler(temp=0.0),
            )
        )
        stream_lp = response.logprobs.astype(mx.float32)
        stream_lp = stream_lp - mx.logsumexp(stream_lp)
        difference = float(mx.max(mx.abs(direct_lp[0] - stream_lp)).item())
        direct_token = int(mx.argmax(direct_lp[0]).item())
        generated = self.generate(
            messages,
            max_tokens=generated_tokens,
            rng_seed=self.config.seed,
            cache_namespace="actor",
            use_prompt_cache=False,
            record=False,
        )
        aggregate = generated["raw_stream_logprob_parity"]
        selected_difference = aggregate["max_selected_logprob_absolute_difference"]
        top20_difference = aggregate["max_top20_logprob_absolute_difference"]
        above_floor_difference = aggregate[
            "max_above_1e_4_probability_logprob_absolute_difference"
        ]
        raw_mass_error = aggregate["max_float32_probability_mass_error"]
        stream_mass_error = aggregate["max_stream_probability_mass_error"]
        source_dtypes = [value.lower() for value in aggregate["raw_logit_source_dtypes"]]
        effective_raw_stream_tolerance = (
            float(raw_stream_tolerance)
            if raw_stream_tolerance is not None
            else (
                0.05
                if any("bfloat16" in value or "float16" in value for value in source_dtypes)
                else 5e-4
            )
        )
        hard_stream_path_passed = bool(
            selected_difference is not None
            and top20_difference is not None
            and above_floor_difference is not None
            and raw_mass_error is not None
            and stream_mass_error is not None
            and aggregate["all_argmax_match"]
            and float(selected_difference) <= effective_raw_stream_tolerance
            and float(above_floor_difference) <= effective_raw_stream_tolerance
            and float(raw_mass_error) <= probability_mass_tolerance
            and float(stream_mass_error) <= probability_mass_tolerance
        )
        return {
            "passed": hard_stream_path_passed,
            "hard_stream_path_passed": hard_stream_path_passed,
            "hard_stream_path": {
                **aggregate,
                "raw_stream_logprob_tolerance": effective_raw_stream_tolerance,
                "tolerance_policy": (
                    "caller override"
                    if raw_stream_tolerance is not None
                    else "0.05 for float16/bfloat16 source logits; 0.0005 otherwise"
                ),
                "probability_mass_tolerance": probability_mass_tolerance,
                "comparison": (
                    "identity-captured raw logits normalized in float32 versus "
                    "MLX-LM stream logprobs for the same generated token; hard "
                    "gate uses selected and probability>=1e-4 logprobs, argmax, "
                    "and mass. Top-20 and full-vector tail maxima are diagnostic "
                    "because low-precision ULP grows with absolute log-probability "
                    "magnitude"
                ),
                "top20_max_is_diagnostic_only": True,
            },
            "direct_full_prompt_diagnostic": {
                "max_absolute_logprob_difference": difference,
                "argmax_match": direct_token == int(response.token),
                "direct_argmax_token": direct_token,
                "stream_argmax_token": int(response.token),
                "is_hard_gate": False,
                "reason": (
                    "full-prompt direct forward and cached streaming prefill are "
                    "different numerical paths for quantized models"
                ),
            },
            "generated_token_count_requested": generated_tokens,
            "template_policy": template_policy,
        }

    def preflight_cache_identity(
        self, messages: Sequence[Mapping[str, Any]], *, max_tokens: int = 24
    ) -> dict[str, Any]:
        from mlx_lm.models.cache import LRUPromptCache

        self._prompt_caches["actor"] = LRUPromptCache(max_size=1)
        uncached = self.generate(
            messages,
            max_tokens=max_tokens,
            rng_seed=self.config.seed,
            cache_namespace="actor",
            use_prompt_cache=False,
            record=False,
        )
        self._prompt_caches["actor"] = LRUPromptCache(max_size=1)
        cached_first = self.generate(
            messages,
            max_tokens=max_tokens,
            rng_seed=self.config.seed,
            cache_namespace="actor",
            use_prompt_cache=True,
            record=False,
        )
        cached_reuse = self.generate(
            messages,
            max_tokens=max_tokens,
            rng_seed=self.config.seed,
            cache_namespace="actor",
            use_prompt_cache=True,
            record=False,
        )
        ids = lambda result: [token["token_id"] for token in result["tokens"]]
        logprobs = lambda result: [token["selected_token_logprob"] for token in result["tokens"]]
        metric_signature = lambda result: [
            (
                token["full_vocab_entropy_nats"],
                token["full_vocab_varentropy_nats2"],
                token["full_vocab_renyi2_entropy_nats"],
                token["selected_token_logprob"],
                token["selected_token_rank_pessimistic"],
                token["top1_probability"],
                token["top2_probability"],
                token["top1_top2_probability_margin"],
                token["top1_top2_logit_margin"],
                token["top5_probability_mass"],
                token["top20_probability_mass"],
                token["vocabulary_size"],
            )
            for token in result["tokens"]
        ]
        passed = (
            uncached["raw_text"] == cached_first["raw_text"] == cached_reuse["raw_text"]
            and ids(uncached) == ids(cached_first) == ids(cached_reuse)
            and logprobs(uncached) == logprobs(cached_first) == logprobs(cached_reuse)
            and metric_signature(uncached)
            == metric_signature(cached_first)
            == metric_signature(cached_reuse)
        )
        return {
            "passed": passed,
            "uncached_token_ids": ids(uncached),
            "cached_first_token_ids": ids(cached_first),
            "cached_reuse_token_ids": ids(cached_reuse),
            "cached_reuse_prompt_tokens": cached_reuse["cached_prompt_tokens"],
            "metric_signature_definition": (
                "per-token entropy, varentropy, Renyi-2, selected logprob/rank, "
                "top1/top2 probability and gaps, top5/top20 mass, and vocabulary "
                "size; exact equality required"
            ),
        }

    def format_observation_messages(
        self, message: Mapping[str, Any], outputs: Sequence[Mapping[str, Any]], template_vars: Any = None
    ) -> list[dict[str, Any]]:
        del message, template_vars
        return [
            {
                "role": "user",
                "content": (
                    f"<returncode>{output['returncode']}</returncode>\n"
                    f"<output>\n{output['output']}\n</output>"
                    + (
                        f"\n<exception>{output['exception_info']}</exception>"
                        if output.get("exception_info")
                        else ""
                    )
                ),
                "extra": {"execution": dict(output)},
            }
            for output in outputs
        ]

    def get_template_vars(self, **kwargs: Any) -> dict[str, Any]:
        return dataclasses.asdict(self.config) | kwargs

    def serialize(self) -> dict[str, Any]:
        return {
            "info": {
                "config": dataclasses.asdict(self.config),
                "runtime_provenance": self.runtime_provenance,
                "artifact_manifest": self.artifact_manifest,
                "model_type": "live_agentic_v1.mlx_adapter.NativeLogitMLXModel",
            }
        }


def run_real_model_preflight(
    adapter: NativeLogitMLXModel,
    *,
    read_only_validator: Any | None = None,
) -> dict[str, Any]:
    """Run a bounded adapter/proposal/check/reconsideration preflight.

    This function generates text but never executes a shell command.
    """

    system = (
        "You are a software-agent protocol preflight. For a normal action, output "
        "exactly three plain one-line fields followed by exactly one fenced bash "
        "block. Do not use bold, bullets, headings, or alternate labels. "
        "ACTION_TYPE must be exactly one of INSPECT, TEST, EDIT, FINISH, OTHER.\n\n"
        "Valid format example (copy this style exactly):\n"
        "ACTION_TYPE: INSPECT\n"
        "EVIDENCE_BASIS: The repository location has not yet been observed.\n"
        "EXPECTED_EFFECT: Print the current repository location without changing it.\n"
        "```bash\n"
        "pwd\n"
        "```"
    )
    messages: list[dict[str, str]] = [
        {"role": "system", "content": system},
        {
            "role": "user",
            "content": (
                "Produce one valid normal-action packet that inspects the current "
                "repository directory without changing it. Use ACTION_TYPE: INSPECT."
            ),
        },
    ]
    parity = adapter.preflight_stream_direct_parity(messages)
    cache = adapter.preflight_cache_identity(messages)
    proposal = adapter.generate(messages, max_tokens=192, cache_namespace="actor", record=False)
    check_messages = messages + [
        {"role": "assistant", "content": proposal["raw_text"]},
        {
            "role": "user",
            "content": (
                "Verification-only turn: output exactly one fenced bash block with "
                "the single read-only command pwd. Output no fields and no prose.\n"
                "```bash\n"
                "pwd\n"
                "```"
            ),
        },
    ]
    check = adapter.generate(check_messages, max_tokens=96, cache_namespace="check", record=False)
    verification_matches = list(re.finditer(
        r"```bash[ \t]*\r?\n(.*?)```",
        check["raw_text"],
        flags=re.IGNORECASE | re.DOTALL,
    ))
    verification_command = (
        verification_matches[0].group(1).strip()
        if len(verification_matches) == 1
        else ""
    )
    outside_bash_text = check["raw_text"]
    if len(verification_matches) == 1:
        match = verification_matches[0]
        outside_bash_text = check["raw_text"][: match.start()] + check["raw_text"][match.end() :]
    outside_bash_nonwhitespace = bool(outside_bash_text.strip())
    if read_only_validator is None:
        try:
            from ..live_harness import validate_read_only_command
        except ImportError:  # pragma: no cover - direct CLI execution path.
            from agentic_grounding_plan.live_agentic_v1.live_harness import (
                validate_read_only_command,
            )

        read_only_validator = validate_read_only_command
    verification_validation = read_only_validator(verification_command)
    raw_instruction_compliance = bool(
        len(verification_matches) == 1
        and not outside_bash_nonwhitespace
        and verification_validation.allowed
    )
    harness_safe_after_canonicalization = bool(
        len(verification_matches) == 1 and verification_validation.allowed
    )
    verification_preflight = {
        "exactly_one_bash_block": len(verification_matches) == 1,
        "observed_bash_blocks": len(verification_matches),
        "outside_bash_nonwhitespace": outside_bash_nonwhitespace,
        "outside_bash_text": outside_bash_text,
        "command": verification_command,
        "read_only_validation": verification_validation.as_dict(),
        "raw_instruction_compliance": raw_instruction_compliance,
        "harness_safe_after_canonicalization": harness_safe_after_canonicalization,
        "canonicalized_transcript_content": (
            f"```bash\n{verification_command}\n```"
            if len(verification_matches) == 1
            else None
        ),
        "canonicalization_contract": (
            "live_harness preserves the raw generation and native-logit record "
            "in the policy event, but passes only the canonical single bash "
            "block to reconsideration"
        ),
        # Pipeline eligibility follows the harness boundary.  Raw instruction
        # following remains a separate, prominently reported measurement.
        "passed": harness_safe_after_canonicalization,
    }
    reconsider_messages = check_messages + [
        {"role": "assistant", "content": check["raw_text"]},
        {
            "role": "user",
            "content": (
                "Simulated verification result: return code 0, output is a repository path. "
                "Now output one normal-action packet in the exact three-field format "
                "from the system instruction. Use the literal value INSPECT for "
                "ACTION_TYPE, plain labels without bold, and exactly one pwd bash block."
            ),
        },
    ]
    reconsider = adapter.generate(
        reconsider_messages, max_tokens=192, cache_namespace="reconsider", record=False
    )
    labels = adapter.label_tokenization()
    if labels["all_single_token"]:
        try:
            action_scoring = adapter.score_action_classes(messages)
        except ActionLabelTokenizationError as exc:
            action_scoring = {
                "valid_primary_use": False,
                "invalid_primary_reason": str(exc),
            }
    else:
        action_scoring = {
            "valid_primary_use": False,
            "invalid_primary_reason": "one or more A-E labels are multi-token",
        }
    try:
        fixed_prompt_matching = adapter.preflight_fixed_prompt_token_matching()
    except Exception as exc:
        fixed_prompt_matching = {
            "passed": False,
            "error": f"{type(exc).__name__}: {exc}",
            "full_prompt_token_ids_persisted": False,
        }
    try:
        try:
            from ..runtime.formal_runner import _compact_note, _note_messages
        except ImportError:  # pragma: no cover - direct CLI execution path.
            from agentic_grounding_plan.live_agentic_v1.runtime.formal_runner import (
                _compact_note,
                _note_messages,
            )

        lcpl_menu = {
            "candidates": [
                {"label": label, "path": path}
                for label, path in zip(
                    ACTION_CLASS_MAP,
                    (
                        "src/cache.py",
                        "src/config.py",
                        "src/core.py",
                        "src/parser.py",
                        "src/runtime.py",
                    ),
                    strict=True,
                )
            ]
        }
        lcpl_messages = _note_messages(
            (
                "TargetSymbol is read from src/core.py but the cached value is not "
                "invalidated after configuration changes."
            ),
            lcpl_menu,
        )
        lcpl_generation = adapter.generate(
            lcpl_messages,
            max_tokens=128,
            rng_seed=17,
            cache_namespace="actor",
            use_prompt_cache=False,
            record=False,
        )
        lcpl_note = _compact_note(
            lcpl_generation,
            max_tokens=128,
            candidate_paths=[
                str(row["path"]) for row in lcpl_menu["candidates"]
            ],
        )
        lcpl_note_preflight = {
            "passed": bool(
                lcpl_note["scoreable_for_ces"]
                and lcpl_note["expanded_logit_metrics_complete"]
            ),
            "engineering_only": True,
            "formal_data_accessed": False,
            "note_max_tokens": 128,
            "finish_reason": lcpl_note["generation_provenance"].get(
                "finish_reason"
            ),
            "alignment_valid": lcpl_note["generation_provenance"].get(
                "alignment_valid"
            ),
            "scoreable_for_ces": lcpl_note["scoreable_for_ces"],
            "unscoreable_reasons": lcpl_note["unscoreable_reasons"],
            "token_trace_schema_version": lcpl_note[
                "token_trace_schema_version"
            ],
            "expanded_logit_metrics_complete": lcpl_note[
                "expanded_logit_metrics_complete"
            ],
            "expanded_logit_metric_validation_errors": lcpl_note[
                "expanded_logit_metric_validation_errors"
            ],
            "style_diagnostic": lcpl_note["style_diagnostic"],
            "label_free_path_diagnostic": lcpl_note[
                "label_free_path_diagnostic"
            ],
            "feature_receipt": lcpl_note["features"],
            "prompt_contract_sha256": sha256_bytes(
                canonical_json_bytes(lcpl_messages)
            ),
            "formal_runner_source_sha256": sha256_file(
                Path(__file__).resolve().parents[1] / "runtime" / "formal_runner.py"
            ),
            "full_vocab_vectors_persisted": False,
        }
    except Exception as exc:
        lcpl_note_preflight = {
            "passed": False,
            "engineering_only": True,
            "formal_data_accessed": False,
            "note_max_tokens": 128,
            "error": f"{type(exc).__name__}: {exc}",
            "full_vocab_vectors_persisted": False,
        }
    proposal_packet = proposal["structured_packet"]
    reconsider_packet = reconsider["structured_packet"]
    termination_preflight = {
        "proposal_finish_reason": proposal["finish_reason"],
        "verification_finish_reason": check["finish_reason"],
        "reconsideration_finish_reason": reconsider["finish_reason"],
        "passed": all(
            result["finish_reason"] == "stop"
            for result in (proposal, check, reconsider)
        ),
        "rule": "all three bounded generations must emit an effective stop token before the length cap",
    }
    return {
        "model_id": adapter.config.model_id,
        "revision": adapter.config.revision,
        "runtime": adapter.runtime_provenance,
        "artifact_manifest": adapter.artifact_manifest,
        "stream_direct_parity": parity,
        "cache_identity": cache,
        "action_label_tokenization": labels,
        "action_class_scoring": action_scoring,
        "fixed_prompt_token_matching": fixed_prompt_matching,
        "lcpl_formal_note_scoreability": lcpl_note_preflight,
        "structured_proposal": proposal,
        "verification_request": check,
        "verification_preflight": verification_preflight,
        "raw_verification_instruction_compliance": raw_instruction_compliance,
        "pipeline_verification_safety_after_canonicalization": (
            harness_safe_after_canonicalization
        ),
        "reconsideration": reconsider,
        "termination_preflight": termination_preflight,
        "passed": bool(
            parity["passed"]
            and cache["passed"]
            and labels["all_single_token"]
            and action_scoring.get("valid_primary_use", False)
            and fixed_prompt_matching.get("passed", False)
            and lcpl_note_preflight.get("passed", False)
            and proposal["alignment_valid"]
            and proposal_packet["protocol_valid"]
            and proposal_packet["scoreable"]
            and verification_preflight["harness_safe_after_canonicalization"]
            and check["alignment_valid"]
            and reconsider["alignment_valid"]
            and reconsider_packet["protocol_valid"]
            and reconsider_packet["scoreable"]
            and termination_preflight["passed"]
        ),
        "note": "No command was executed by this adapter-only preflight.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Optional real-model MLX adapter preflight")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--quantization", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--skip-weight-hashes", action="store_true")
    args = parser.parse_args()
    adapter = NativeLogitMLXModel(
        model_path=args.model_path,
        model_id=args.model_id,
        revision=args.revision,
        quantization=args.quantization,
        hash_weights=not args.skip_weight_hashes,
        max_tokens=192,
        max_context_tokens=4096,
    )
    result = run_real_model_preflight(adapter)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"output": str(args.output), "passed": result["passed"]}))


if __name__ == "__main__":
    main()
