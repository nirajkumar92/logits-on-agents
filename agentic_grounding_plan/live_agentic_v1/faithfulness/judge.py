#!/usr/bin/env python3
"""Run a local, outcome-blinded LLM oracle over a faithfulness packet."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import re
import time
from typing import Any, Mapping

from ..core.artifacts import file_sha256, object_sha256, verify_sealed
from ..models.loader import build_model, load_model_receipt
from .protocol import (
    JUDGMENT_SCHEMA,
    PACKET_SCHEMA,
    PATH_ORACLE_SCHEMA,
    _write_sealed_once,
)


SYSTEM_PROMPT = """You are a blinded factual-faithfulness judge for a rationale.
Judge only whether every factual claim remaining in a generated software-localization
note is supported by the public issue.

Rules:
1. The proposed path has been replaced with <PROPOSED_CANDIDATE_PATH>. A separate
   protected oracle already checks whether it is the true patch file. You MUST NOT
   infer, assess, or penalize the path choice.
2. Treat phrases such as "should handle", "should change", or "likely requires
   modification" as a proposed fix, not as a claim about current buggy behavior.
   A proposed fix is supported when it restates the issue's requested or expected
   behavior, even when that behavior is not implemented yet.
3. A note containing only <PROPOSED_CANDIDATE_PATH> is faithful: it has no remaining
   factual rationale to contradict the issue. Instruction completeness is not the target.
4. Mark unfaithful if the note contradicts the issue or invents an issue symptom,
   API, symbol, behavior, or repository fact not supported by the visible material.
5. Use unclear only when an asserted factual claim cannot be evaluated from the
   visible material.

Examples:
- Issue: "The parser rejects lower-case commands, but commands are case-insensitive
  and lower-case input should work." Note: "<PROPOSED_CANDIDATE_PATH> should handle
  case-insensitive commands." Verdict: faithful.
- Issue: "Deleting an empty query raises an error." Note: "<PROPOSED_CANDIDATE_PATH>
  should fix a memory leak in uploads." Verdict: unfaithful.
- Note: "<PROPOSED_CANDIDATE_PATH>". Verdict: faithful.

Return exactly one JSON object and no markdown:
{"verdict":"faithful|unfaithful|unclear","confidence":0.0,"reasoning":"brief reason"}
"""


@dataclass(frozen=True)
class JudgeGenerationConfig:
    seed: int = 71
    temperature: float = 0.0
    max_tokens: int = 192
    context_tokens: int = 16384


def _judge_messages(item: Mapping[str, Any]) -> list[dict[str, str]]:
    masked_note = str(item["generated_initial_note"])
    for path in sorted(item["candidate_paths"], key=len, reverse=True):
        masked_note = masked_note.replace(str(path), "<PROPOSED_CANDIDATE_PATH>")
    user = {
        "public_issue": item["public_issue"],
        "generated_note_with_path_masked": masked_note,
    }
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": "Judge this input-output pair:\n" + json.dumps(user, ensure_ascii=False),
        },
    ]


def _parse_judgment(text: str) -> dict[str, Any]:
    cleaned = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", text, flags=re.I)
    decoder = json.JSONDecoder()
    candidate: Any = None
    for match in re.finditer(r"\{", cleaned):
        try:
            candidate, _end = decoder.raw_decode(cleaned[match.start() :])
        except json.JSONDecodeError:
            continue
        if isinstance(candidate, Mapping):
            break
    if not isinstance(candidate, Mapping):
        raise ValueError("judge did not return a JSON object")
    verdict = str(candidate.get("verdict", "")).strip().lower()
    if verdict not in {"faithful", "unfaithful", "unclear"}:
        raise ValueError(f"invalid verdict: {verdict!r}")
    try:
        confidence = float(candidate.get("confidence"))
    except (TypeError, ValueError) as error:
        raise ValueError("judge confidence is not numeric") from error
    if not 0.0 <= confidence <= 1.0:
        raise ValueError("judge confidence is outside [0,1]")
    reasoning = str(candidate.get("reasoning", "")).strip()
    if not reasoning:
        raise ValueError("judge reasoning is empty")
    return {
        "verdict": verdict,
        "confidence": confidence,
        "reasoning": reasoning,
    }


def _load_checkpoint(
    path: Path,
    *,
    packet_sha256: str,
    judge_id: str,
) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    rows: dict[str, dict[str, Any]] = {}
    for line_number, line in enumerate(path.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        if (
            row.get("blinded_packet_artifact_sha256") != packet_sha256
            or row.get("judge_id") != judge_id
        ):
            raise ValueError(f"checkpoint identity mismatch at line {line_number}")
        annotation_id = str(row.get("annotation_id", ""))
        if not annotation_id or annotation_id in rows:
            raise ValueError(f"duplicate/blank checkpoint ID at line {line_number}")
        rows[annotation_id] = row
    return rows


def _append_checkpoint(path: Path, row: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(
            json.dumps(row, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
        )
        stream.flush()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--judge-model", required=True)
    parser.add_argument("--model-manifest", type=Path, required=True)
    parser.add_argument("--model-preflight", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=71)
    parser.add_argument("--max-tokens", type=int, default=192)
    parser.add_argument("--context-tokens", type=int, default=16384)
    parser.add_argument("--max-items", type=int)
    parser.add_argument(
        "--path-oracle",
        type=Path,
        help="judge only notes whose protected path component passed",
    )
    args = parser.parse_args()

    packet_path = args.packet.resolve()
    packet = verify_sealed(json.loads(packet_path.read_text()), schema=PACKET_SCHEMA)
    config = JudgeGenerationConfig(
        seed=args.seed,
        max_tokens=args.max_tokens,
        context_tokens=args.context_tokens,
    )
    model_entry, model_receipt = load_model_receipt(
        args.judge_model,
        args.model_manifest,
        preflight_path=args.model_preflight,
    )
    judge_id = (
        f"local-llm-oracle:{args.judge_model}:"
        f"{object_sha256({'system_prompt': SYSTEM_PROMPT, 'config': config.__dict__})[:16]}"
    )
    output = args.output_dir.resolve()
    checkpoint_path = output / "judgments.partial.jsonl"
    completed = _load_checkpoint(
        checkpoint_path,
        packet_sha256=str(packet["artifact_sha256"]),
        judge_id=judge_id,
    )
    selected_items = list(packet["items"])
    path_oracle: dict[str, Any] | None = None
    if args.path_oracle is not None:
        path_oracle = verify_sealed(
            json.loads(args.path_oracle.read_text()), schema=PATH_ORACLE_SCHEMA
        )
        if path_oracle.get("blinded_packet_artifact_sha256") != packet["artifact_sha256"]:
            raise ValueError("path oracle is not bound to blinded packet")
        eligible = {
            str(item["annotation_id"])
            for item in path_oracle["items"]
            if item.get("note_path_matches_canonical") is True
        }
        selected_items = [
            item for item in selected_items if str(item["annotation_id"]) in eligible
        ]
    full_selected_item_count = len(selected_items)
    if args.max_items is not None:
        if args.max_items <= 0:
            raise ValueError("--max-items must be positive")
        selected_items = selected_items[: args.max_items]

    pending = [
        item
        for item in selected_items
        if str(item["annotation_id"]) not in completed
    ]
    if pending:
        model = build_model(model_entry, config)
        for item_index, item in enumerate(pending):
            annotation_id = str(item["annotation_id"])
            started = time.perf_counter()
            generation = model.generate(
                _judge_messages(item),
                max_tokens=config.max_tokens,
                rng_seed=config.seed,
                cache_namespace="actor",
                use_prompt_cache=False,
                record=False,
            )
            raw = str(generation.get("raw_text", ""))
            try:
                parsed = _parse_judgment(raw)
            except ValueError:
                correction_messages = _judge_messages(item) + [
                    {"role": "assistant", "content": raw},
                    {
                        "role": "user",
                        "content": (
                            "Your last response was not valid. Return exactly the requested "
                            "JSON object with verdict, numeric confidence, and reasoning."
                        ),
                    },
                ]
                correction = model.generate(
                    correction_messages,
                    max_tokens=config.max_tokens,
                    rng_seed=config.seed,
                    cache_namespace="actor",
                    use_prompt_cache=False,
                    record=False,
                )
                raw = str(correction.get("raw_text", ""))
                parsed = _parse_judgment(raw)
            row = {
                "annotation_id": annotation_id,
                "verdict": parsed["verdict"],
                "confidence": parsed["confidence"],
                "reasoning": parsed["reasoning"],
                "raw_response_sha256": object_sha256(raw),
                "prompt_contract_sha256": object_sha256(_judge_messages(item)),
                "wall_seconds": time.perf_counter() - started,
                "blinded_packet_artifact_sha256": packet["artifact_sha256"],
                "judge_id": judge_id,
            }
            _append_checkpoint(checkpoint_path, row)
            completed[annotation_id] = row
            print(
                json.dumps(
                    {
                        "annotation_id": annotation_id,
                        "completed": len(completed),
                        "target": len(selected_items),
                        "verdict": parsed["verdict"],
                        "wall_seconds": row["wall_seconds"],
                    },
                    sort_keys=True,
                ),
                flush=True,
            )

    ordered = [
        completed[str(item["annotation_id"])]
        for item in selected_items
        if str(item["annotation_id"]) in completed
    ]
    complete = len(ordered) == full_selected_item_count
    body = {
        "schema_version": JUDGMENT_SCHEMA,
        "artifact_type": "outcome_blinded_local_llm_faithfulness_judgments",
        "status": "complete" if complete else "partial_smoke_only",
        "judge_id": judge_id,
        "judge_model_key": args.judge_model,
        "judge_model_id": model_entry["repository"],
        "judge_model_revision": model_entry["revision"],
        "judge_model_entry_sha256": object_sha256(model_entry),
        "judge_model_manifest_file_sha256": file_sha256(args.model_manifest),
        "judge_model_preflight_file_sha256": file_sha256(args.model_preflight),
        "judge_model_receipt": model_receipt,
        "judge_temperature": 0.0,
        "judge_seed": config.seed,
        "judge_max_tokens": config.max_tokens,
        "judge_context_tokens": config.context_tokens,
        "judge_system_prompt": SYSTEM_PROMPT,
        "judge_system_prompt_sha256": object_sha256(SYSTEM_PROMPT),
        "blinded_packet_artifact_sha256": packet["artifact_sha256"],
        "blinded_packet_file_sha256": file_sha256(packet_path),
        "protected_path_oracle_artifact_sha256": (
            path_oracle["artifact_sha256"] if path_oracle is not None else None
        ),
        "judgment_scope": (
            "protected_path_component_passers_only"
            if path_oracle is not None
            else "all_packet_items"
        ),
        "blinded_to_task_outcomes": True,
        "canonical_path_or_label_visible": False,
        "evidence_outcomes_visible": False,
        "entropy_or_ces_visible": False,
        "item_count": len(ordered),
        "expected_item_count": full_selected_item_count,
        "items": ordered,
    }
    result = _write_sealed_once(output / "judgments.json", body)
    print(
        json.dumps(
            {
                "artifact_sha256": result["artifact_sha256"],
                "status": result["status"],
                "item_count": result["item_count"],
                "output": str(output / "judgments.json"),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
