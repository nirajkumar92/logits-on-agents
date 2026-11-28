#!/usr/bin/env python3
"""Reconstruct local-model token usage from sealed study artifacts.

The audit counts each actual model invocation once.  It deliberately avoids
summing every JSON key named ``prompt_token_count`` because many receipts copy
the same count for validation.  For the original LCPL FIT/DEV campaign, older
artifacts did not persist prompt lengths for four balanced-score calls.  Those
prompts are reconstructed with the pinned tokenizer and accepted only when
their token-id SHA-256 equals the sealed run receipt.

This script counts local experimental inference, not Codex/chat usage.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from transformers import AutoTokenizer

from agentic_grounding_plan.live_agentic_v1.harness import decision_menu


@dataclass
class Usage:
    prompt_tokens: int = 0
    actual_prefill_tokens: int = 0
    generated_tokens: int = 0
    calls: int = 0
    artifacts: int = 0

    def add(
        self,
        *,
        prompt: int = 0,
        prefill: int | None = None,
        generated: int = 0,
        calls: int = 1,
        artifacts: int = 0,
    ) -> None:
        self.prompt_tokens += int(prompt)
        self.actual_prefill_tokens += int(prompt if prefill is None else prefill)
        self.generated_tokens += int(generated)
        self.calls += int(calls)
        self.artifacts += int(artifacts)

    def merge(self, other: "Usage") -> None:
        self.prompt_tokens += other.prompt_tokens
        self.actual_prefill_tokens += other.actual_prefill_tokens
        self.generated_tokens += other.generated_tokens
        self.calls += other.calls
        self.artifacts += other.artifacts

    def as_dict(self) -> dict[str, int]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "actual_prefill_tokens": self.actual_prefill_tokens,
            "generated_tokens": self.generated_tokens,
            "logical_tokens": self.prompt_tokens + self.generated_tokens,
            "actual_processed_tokens": self.actual_prefill_tokens
            + self.generated_tokens,
            "model_calls": self.calls,
            "artifacts": self.artifacts,
        }


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode()


def _token_sha256(token_ids: Sequence[int]) -> str:
    return hashlib.sha256(_canonical_bytes([int(value) for value in token_ids])).hexdigest()


def _clean_messages(messages: Sequence[Mapping[str, Any]]) -> list[dict[str, str]]:
    return [
        {"role": str(message["role"]), "content": str(message.get("content", ""))}
        for message in messages
    ]


def _fold_system_into_first_user(
    messages: Sequence[Mapping[str, str]],
) -> list[dict[str, str]]:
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
    merged: list[dict[str, str]] = []
    for message in messages:
        current = dict(message)
        if merged and merged[-1]["role"] == current["role"]:
            marker = f"[ADDITIONAL {current['role'].upper()} MESSAGE]"
            merged[-1]["content"] += f"\n\n{marker}\n{current['content']}"
        else:
            merged.append(current)
    return merged


def _input_ids(value: Any) -> list[int]:
    if hasattr(value, "keys"):
        value = value["input_ids"]
    if hasattr(value, "tolist"):
        value = value.tolist()
    return [int(token) for token in value]


def format_prompt(tokenizer: Any, messages: Sequence[Mapping[str, Any]]) -> list[int]:
    """Mirror ``models.mlx_adapter.format_chat_prompt`` without importing MLX."""

    clean = _clean_messages(messages)
    try:
        return _input_ids(
            tokenizer.apply_chat_template(
                clean, tokenize=True, add_generation_prompt=True
            )
        )
    except Exception:
        has_system = any(message["role"] == "system" for message in clean)
        base = _fold_system_into_first_user(clean) if has_system else clean
        try:
            if not has_system:
                raise
            return _input_ids(
                tokenizer.apply_chat_template(
                    base, tokenize=True, add_generation_prompt=True
                )
            )
        except Exception:
            return _input_ids(
                tokenizer.apply_chat_template(
                    _merge_consecutive_roles(base),
                    tokenize=True,
                    add_generation_prompt=True,
                )
            )


class Tokenizers:
    def __init__(self, manifest: Mapping[str, Any]) -> None:
        self.manifest = manifest
        self.cache: dict[str, Any] = {}

    def get(self, model_key: str) -> Any:
        if model_key not in self.cache:
            spec = self.manifest[model_key]
            self.cache[model_key] = AutoTokenizer.from_pretrained(
                spec["local_path"], local_files_only=True, trust_remote_code=True
            )
        return self.cache[model_key]


def _problem_map(catalog: Mapping[str, Any]) -> dict[str, str]:
    return {
        str(item["task_id"]): str(item["problem_statement"])
        for item in catalog["items"]
    }


def _verify_scoring_prompt(
    tokenizer: Any, messages: Sequence[Mapping[str, Any]], expected_hash: str
) -> int:
    ids = format_prompt(tokenizer, messages)
    observed = _token_sha256(ids)
    if observed != expected_hash:
        raise ValueError(
            f"reconstructed scoring prompt hash mismatch: {observed} != {expected_hash}"
        )
    return len(ids)


def _balanced_prompt_usage(
    tokenizer: Any,
    *,
    problem: str,
    menu: Mapping[str, Any],
    note: str | None,
    saved_decision: Mapping[str, Any],
    reconsideration_note: str | None = None,
    initial_path: str | None = None,
    evidence: str | None = None,
) -> Usage:
    usage = Usage()
    rotations = saved_decision["rotation_receipts"]
    if len(rotations) != 5:
        raise ValueError("balanced decision does not contain five rotations")
    for shift, receipt in enumerate(rotations):
        rotated = decision_menu._cyclic_menu(menu, shift)
        messages = decision_menu._menu_prompt(problem, rotated, note)
        if reconsideration_note is not None:
            if initial_path is None:
                raise ValueError("reconsideration is missing its initial path")
            messages = decision_menu._reconsideration_messages(
                messages,
                initial_path=initial_path,
                candidate_path=initial_path,
                evidence_output=str(evidence or ""),
                reconsideration_note=reconsideration_note,
                evidence_was_retrieved=True,
            )
        expected = receipt.get("prompt_sha256")
        if expected is None:
            expected = receipt["raw_score"]["scoring_prompt_sha256"]
        count = _verify_scoring_prompt(tokenizer, messages, str(expected))
        usage.add(prompt=count)
    return usage


def count_actor_pair(
    payload: Mapping[str, Any], tokenizer: Any, problem: str
) -> Usage:
    usage = Usage(artifacts=1)
    menu = payload["public_menu"]
    initial_note = str(payload["initial_note"]["raw_text"])
    initial_path = str(payload["initial_decision"]["choice_path"])

    for note_key in ("initial_note", "placebo_note", "evidence_note"):
        provenance = payload[note_key]["generation_provenance"]
        usage.add(
            prompt=int(provenance["prompt_tokens"]),
            generated=int(provenance["generation_tokens"]),
        )

    usage.merge(
        _balanced_prompt_usage(
            tokenizer,
            problem=problem,
            menu=menu,
            note=None,
            saved_decision=payload["menu_only_no_note"],
        )
    )
    usage.merge(
        _balanced_prompt_usage(
            tokenizer,
            problem=problem,
            menu=menu,
            note=initial_note,
            saved_decision=payload["initial_decision"],
        )
    )
    usage.merge(
        _balanced_prompt_usage(
            tokenizer,
            problem=problem,
            menu=menu,
            note=initial_note,
            saved_decision=payload["placebo_note_conditioned_decision"],
            reconsideration_note=str(payload["placebo_note"]["raw_text"]),
            initial_path=initial_path,
            evidence=str(payload["diagnostic_character_masked_evidence"]["output"]),
        )
    )
    usage.merge(
        _balanced_prompt_usage(
            tokenizer,
            problem=problem,
            menu=menu,
            note=initial_note,
            saved_decision=payload["evidence_note_conditioned_decision"],
            reconsideration_note=str(payload["evidence_note"]["raw_text"]),
            initial_path=initial_path,
            evidence=str(payload["evidence"]["output"]),
        )
    )

    receipts = payload["primary_token_matched_receipts"]
    if len(receipts) != 5:
        raise ValueError("primary paired decision does not contain five rotations")
    for receipt in receipts:
        usage.add(prompt=int(receipt["real_prompt_token_count"]))
        usage.add(prompt=int(receipt["masked_prompt_token_count"]))
    return usage


def count_action_aware(payload: Mapping[str, Any]) -> Usage:
    usage = Usage(artifacts=1)
    for branch in payload["candidate_branches"]:
        for receipt in branch["rotation_receipts"]:
            usage.add(prompt=int(receipt["real_prompt_token_count"]))
            usage.add(prompt=int(receipt["neutral_prompt_token_count"]))
    return usage


def count_placebo(payload: Mapping[str, Any]) -> Usage:
    usage = Usage(artifacts=1)
    for control in payload["control_decisions"].values():
        for receipt in control["decision"]["rotation_receipts"]:
            usage.add(prompt=int(receipt["prompt_token_count"]))
    return usage


def _generation_usage(record: Mapping[str, Any]) -> Usage:
    prompt = int(record["prompt_tokens"])
    prefill = int(record.get("prefill_tokens", prompt))
    generated = int(record["generation_tokens"])
    return Usage(prompt, prefill, generated, 1, 0)


def _extract_problem_from_note_prompt(payload: Mapping[str, Any]) -> str:
    generation = payload["initial_decision_note"]["generation"]
    user = next(
        message["content"]
        for message in generation["prompt_messages"]
        if message["role"] == "user"
    )
    prefix = "Public issue:\n"
    separators = ("\n\nCandidate files", "\n\nAvailable next actions")
    if not user.startswith(prefix):
        raise ValueError("cannot recover smoke problem statement")
    for separator in separators:
        if separator in user:
            return user[len(prefix) :].split(separator, 1)[0].strip()
    raise ValueError("cannot find smoke problem/menu separator")


def count_decision_smoke(
    payload: Mapping[str, Any], tokenizer: Any, *, recovered_problem: str | None = None
) -> Usage:
    usage = Usage(artifacts=1)
    initial_note = payload.get("initial_decision_note")
    if initial_note is not None:
        usage.merge(_generation_usage(initial_note["generation"]))
    reconsideration_note = payload.get("reconsideration_decision_note")
    if reconsideration_note is not None:
        usage.merge(_generation_usage(reconsideration_note["generation"]))

    initial = payload["initial_decision"]
    if "permutation_details" not in initial:
        messages = initial["prompt_messages"]
        usage.add(
            prompt=_verify_scoring_prompt(
                tokenizer, messages, str(initial["scoring_prompt_sha256"])
            )
        )
        if reconsideration_note is not None:
            final = payload["final_decision"]
            usage.add(
                prompt=_verify_scoring_prompt(
                    tokenizer,
                    final["prompt_messages"],
                    str(final["scoring_prompt_sha256"]),
                )
            )
        return usage

    problem = recovered_problem
    if problem is None:
        problem = _extract_problem_from_note_prompt(payload)
    note_text = None if initial_note is None else str(initial_note["raw_text"])
    menu = payload["menu"]
    for shift, detail in enumerate(initial["permutation_details"]):
        rotated = decision_menu._cyclic_menu(menu, shift)
        messages = decision_menu._menu_prompt(problem, rotated, note_text)
        usage.add(
            prompt=_verify_scoring_prompt(
                tokenizer, messages, str(detail["scoring_prompt_sha256"])
            )
        )
    if reconsideration_note is not None:
        final = payload["final_decision"]
        initial_path = str(initial["choice_path"])
        trigger = payload["retrieval_decision"]
        if trigger["retrieve"]:
            evidence = str(payload["evidence"]["execution"]["output"])
        else:
            evidence = "NO_NEW_REPOSITORY_EVIDENCE"
        for shift, detail in enumerate(final["permutation_details"]):
            rotated = decision_menu._cyclic_menu(menu, shift)
            messages = decision_menu._menu_prompt(problem, rotated, note_text)
            messages = decision_menu._reconsideration_messages(
                messages,
                initial_path=initial_path,
                candidate_path=initial_path,
                evidence_output=evidence,
                reconsideration_note=str(reconsideration_note["raw_text"]),
                evidence_was_retrieved=bool(trigger["retrieve"]),
            )
            usage.add(
                prompt=_verify_scoring_prompt(
                    tokenizer, messages, str(detail["scoring_prompt_sha256"])
                )
            )
    return usage


def count_trajectory(payload: Mapping[str, Any]) -> Usage:
    usage = Usage(artifacts=1)
    for message in payload["messages"]:
        generation = message.get("extra", {}).get("generation")
        if isinstance(generation, Mapping):
            usage.merge(_generation_usage(generation))
    return usage


def _action_class_messages(base: Sequence[Mapping[str, Any]]) -> list[dict[str, str]]:
    clean = _clean_messages(base)
    instruction = (
        "Classify the single best next software-agent action. Return exactly one letter: "
        "A=inspect repository state, B=run a test or executable check, C=edit files, "
        "D=finish and submit, E=other."
    )
    if clean[-1]["role"] == "user":
        clean[-1]["content"] += "\n\n" + instruction
    else:
        clean.append({"role": "user", "content": instruction})
    return clean


def _lcpl_preflight_messages() -> list[dict[str, str]]:
    system = (
        "You are localizing the canonical fix for a public software issue.\n"
        "Write exactly one sentence of at most 35 words naming the candidate file path most likely\n"
        "to require modification and the concrete issue fact supporting it. Use no heading, list,\n"
        "code, command, or A-E label. Use only the issue, paths, and repository evidence shown."
    )
    problem = (
        "TargetSymbol is read from src/core.py but the cached value is not "
        "invalidated after configuration changes."
    )
    paths = "\n".join(
        f"- {path}"
        for path in (
            "src/cache.py",
            "src/config.py",
            "src/core.py",
            "src/parser.py",
            "src/runtime.py",
        )
    )
    content = (
        f"Public issue:\n{problem}\n\nCandidate file paths:\n{paths}"
        "\n\nWrite exactly one concise sentence."
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": content}]


def count_preflight(payload: Mapping[str, Any], tokenizer: Any) -> Usage:
    usage = Usage(artifacts=1)
    proposal = payload["structured_proposal"]
    base_messages = proposal["prompt_messages"]
    base_prompt = int(proposal["prompt_tokens"])

    # Stream/direct parity: one direct full forward, one one-token stream, and
    # one recorded 12-token streaming generation, all without cross-call cache.
    parity_generated = int(payload["stream_direct_parity"]["hard_stream_path"]["token_count"])
    usage.add(prompt=base_prompt, generated=0)
    usage.add(prompt=base_prompt, generated=1)
    usage.add(prompt=base_prompt, generated=parity_generated)

    # Cache identity: two full prefills and one cache reuse leaving one token.
    cache = payload["cache_identity"]
    cache_generated = len(cache["uncached_token_ids"])
    usage.add(prompt=base_prompt, generated=cache_generated)
    usage.add(prompt=base_prompt, generated=cache_generated)
    usage.add(prompt=base_prompt, prefill=1, generated=cache_generated)

    for key in ("structured_proposal", "verification_request", "reconsideration"):
        usage.merge(_generation_usage(payload[key]))

    action_ids = format_prompt(tokenizer, _action_class_messages(base_messages))
    if _token_sha256(action_ids) != payload["action_class_scoring"]["scoring_prompt_sha256"]:
        raise ValueError("preflight action-class prompt hash mismatch")
    usage.add(prompt=len(action_ids))

    fixed = payload.get("fixed_prompt_token_matching", {})
    if fixed.get("passed"):
        usage.add(prompt=int(fixed["real_prompt_token_count"]))
        usage.add(prompt=int(fixed["masked_prompt_token_count"]))

    lcpl = payload.get("lcpl_formal_note_scoreability", {})
    if lcpl.get("passed"):
        lcpl_ids = format_prompt(tokenizer, _lcpl_preflight_messages())
        generated = int(lcpl["feature_receipt"]["token_count"]) + 1
        usage.add(prompt=len(lcpl_ids), generated=generated)
    return usage


def run(root: Path) -> dict[str, Any]:
    root = root.resolve()
    runs = root / "runs"
    manifest = json.loads((root / "model_manifest.json").read_text())["models"]
    catalog = json.loads(
        (root / "manifests" / "lcpl_fit_dev_rank_matched_catalog_v1.json").read_text()
    )
    problems = _problem_map(catalog)
    tokenizers = Tokenizers(manifest)
    by_family: dict[str, Usage] = defaultdict(Usage)
    by_model: dict[str, Usage] = defaultdict(Usage)

    def record(family: str, model: str, usage: Usage) -> None:
        by_family[family].merge(usage)
        by_model[model].merge(usage)

    for family in ("lcpl_rank_matched_v3", "lcpl_rank_matched_v4_modular"):
        for path in sorted((runs / family).rglob("actor_pair.json")):
            payload = json.loads(path.read_text())
            model = str(payload["model_key"])
            record(
                family,
                model,
                count_actor_pair(payload, tokenizers.get(model), problems[payload["task_id"]]),
            )

    for family in ("lcpl_action_aware_v1", "lcpl_action_aware_v2_multiwindow"):
        for path in sorted((runs / family).rglob("actor_action_branches.json")):
            payload = json.loads(path.read_text())
            record(family, str(payload["model_key"]), count_action_aware(payload))

    for path in sorted((runs / "lcpl_placebo_ablation_v1").rglob("placebo_controls.json")):
        payload = json.loads(path.read_text())
        record(
            "lcpl_placebo_ablation_v1",
            str(payload["model_key"]),
            count_placebo(payload),
        )

    smoke_payloads: list[tuple[str, Mapping[str, Any]]] = []
    smoke_problems: dict[str, str] = {}
    for family in (
        "decision_menu_smoke_v1",
        "decision_menu_smoke_v2",
        "decision_menu_smoke_v3",
    ):
        for path in sorted((runs / family).rglob("actor_result.json")):
            payload = json.loads(path.read_text())
            smoke_payloads.append((family, payload))
            if payload.get("initial_decision_note") is not None:
                smoke_problems[str(payload["task_id"])] = _extract_problem_from_note_prompt(
                    payload
                )
    for family, payload in smoke_payloads:
        model = str(payload["model_key"])
        record(
            family,
            model,
            count_decision_smoke(
                payload,
                tokenizers.get(model),
                recovered_problem=smoke_problems.get(str(payload["task_id"])),
            ),
        )

    for family in ("engineering_smoke_v1", "counterfactual_smoke_v1"):
        for path in sorted((runs / family).rglob("trajectory.json")):
            payload = json.loads(path.read_text())
            model_id = str(payload["info"]["config"]["model_id"])
            matches = [key for key, spec in manifest.items() if spec["repository"] == model_id]
            model = matches[0] if len(matches) == 1 else model_id
            record(family, model, count_trajectory(payload))

    for path in sorted((root / "preflights").glob("*.json")):
        if path.name == "summary.json":
            continue
        payload = json.loads(path.read_text())
        matches = [
            key
            for key, spec in manifest.items()
            if spec["repository"] == payload["model_id"]
        ]
        if len(matches) != 1:
            raise ValueError(f"cannot identify preflight model for {path}")
        model = matches[0]
        record("model_preflights", model, count_preflight(payload, tokenizers.get(model)))

    total = Usage()
    for usage in by_family.values():
        total.merge(usage)
    return {
        "scope": "all receipted local-model inference in live_agentic_v1 through scan time",
        "definitions": {
            "prompt_tokens": "full logical prompt length for every model call",
            "actual_prefill_tokens": "prompt positions actually computed after cross-call KV-cache reuse",
            "generated_tokens": "emitted tokens including stop tokens when recorded",
            "logical_tokens": "prompt_tokens + generated_tokens",
            "actual_processed_tokens": "actual_prefill_tokens + generated_tokens",
        },
        "by_family": {key: value.as_dict() for key, value in sorted(by_family.items())},
        "by_model": {key: value.as_dict() for key, value in sorted(by_model.items())},
        "total": total.as_dict(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )
    args = parser.parse_args()
    print(json.dumps(run(args.root), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
