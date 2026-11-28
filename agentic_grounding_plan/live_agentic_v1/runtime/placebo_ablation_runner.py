#!/usr/bin/env python3
"""Run exact-token-count placebo ablations from sealed LCPL actor states.

This runner is deliberately separate from the formal FIT/DEV pipeline.  It
reconstructs each completed actor's real-evidence choice prompt, verifies the
original prompt receipt, substitutes multiple deterministic control spans,
and scores the same five cyclic label rotations.  It never opens evaluator
labels and cannot modify calibration, selection, or TEST artifacts.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import re
import time
from typing import Any, Mapping, Sequence

from ..controls.placebo import (
    ControlSpec,
    DEFAULT_CONTROL_SPECS,
    build_compatible_control_prompt,
    construct_control_span,
    replacement_span,
)
from ..core.artifacts import (
    file_sha256,
    object_sha256,
    slug,
    verify_sealed,
    write_sealed,
)
from ..models.loader import build_model, load_model_receipt
from .formal_runner import (
    MENU_LABELS,
    PAIR_SCHEMA,
    FormalRunConfig,
    _cyclic_menu,
    _direct_evidence_choice_messages,
    _pooled_fixed_decision,
    verify_catalog,
)


PACKAGE_ROOT = Path(__file__).resolve().parent.parent
SCHEMA_VERSION = "lcpl-placebo-ablation-actor-v1"
DEFAULT_GENERATION = "lcpl_rank_matched_v4_modular"
DEFAULT_CATALOG = (
    PACKAGE_ROOT / "manifests" / "lcpl_fit_dev_rank_matched_catalog_v1.json"
)
DEFAULT_ACTOR_ROOT = PACKAGE_ROOT / "runs" / DEFAULT_GENERATION
DEFAULT_OUTPUT_ROOT = PACKAGE_ROOT / "runs" / "lcpl_placebo_ablation_v1"
SOURCE_FILES = (
    "controls/placebo.py",
    "runtime/placebo_ablation_runner.py",
    "runtime/formal_runner.py",
    "models/mlx_adapter.py",
    "models/loader.py",
    "core/artifacts.py",
)


def _source_receipts() -> dict[str, str]:
    return {name: file_sha256(PACKAGE_ROOT / name) for name in SOURCE_FILES}


def _load_actor_pairs(
    actor_root: Path,
    *,
    model_key: str,
    split: str | None = None,
) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    for path in sorted(Path(actor_root).rglob("actor_pair.json")):
        raw = json.loads(path.read_text())
        if raw.get("model_key") != model_key or (split and raw.get("split") != split):
            continue
        payload = verify_sealed(raw, schema=PAIR_SCHEMA)
        task_id = str(payload.get("task_id", ""))
        if not task_id or task_id in rows:
            raise ValueError(f"blank or duplicate actor task: {task_id}")
        rows[task_id] = {
            "path": str(path.resolve()),
            "file_sha256": file_sha256(path),
            "artifact": payload,
        }
    if not rows:
        raise FileNotFoundError(
            f"no sealed {model_key} actor pairs found under {actor_root}"
        )
    return rows


def _select_donor(
    target: Mapping[str, Any],
    actors: Mapping[str, Mapping[str, Any]],
    spec: ControlSpec,
) -> dict[str, Any]:
    target_task = str(target["task_id"])
    target_repo = str(target["repo"])
    candidates: list[tuple[str, Mapping[str, Any]]] = []
    for task_id, record in actors.items():
        actor = record["artifact"]
        output = str(actor.get("evidence", {}).get("output", ""))
        if task_id == target_task or not output.strip():
            continue
        same_repo = str(actor.get("repo")) == target_repo
        if spec.donor_scope == "same_repository_other_issue" and not same_repo:
            continue
        if spec.donor_scope == "different_repository" and same_repo:
            continue
        rank = hashlib.sha256(
            f"{spec.seed}:{target_task}:{task_id}:{record['file_sha256']}".encode()
        ).hexdigest()
        candidates.append((rank, record))
    if not candidates:
        raise ValueError(
            f"no {spec.donor_scope} realistic-code donor for {target_task}"
        )
    _, selected = min(candidates, key=lambda item: item[0])
    actor = selected["artifact"]
    return {
        "text": str(actor["evidence"]["output"]),
        "receipt": {
            "donor_scope": spec.donor_scope,
            "donor_task_id": actor["task_id"],
            "donor_repo": actor["repo"],
            "donor_split": actor["split"],
            "donor_actor_artifact_sha256": actor["artifact_sha256"],
            "donor_actor_file_sha256": selected["file_sha256"],
            "donor_selected_path": actor["evidence"]["window"]["path"],
            "donor_evidence_output_sha256": hashlib.sha256(
                str(actor["evidence"]["output"]).encode()
            ).hexdigest(),
            "donor_contains_no_target_private_label_by_construction": True,
        },
    }


def _forbidden_strings(
    problem: str,
    menu: Mapping[str, Any],
    *,
    initial_note: str,
    initial_path: str,
) -> list[str]:
    values = {
        problem.strip(),
        initial_note.strip(),
        initial_path,
        *(str(row["path"]) for row in menu["candidates"]),
        *(str(value) for value in menu.get("query_terms", [])),
        *re.findall(r"[A-Za-z0-9_./-]{3,}", problem),
    }
    return sorted(str(value) for value in values if str(value).strip())


def _expected_real_prompt_receipts(actor: Mapping[str, Any]) -> dict[int, Mapping[str, Any]]:
    receipts = actor.get("primary_token_matched_receipts", [])
    if not isinstance(receipts, list) or len(receipts) != len(MENU_LABELS):
        raise ValueError("actor lacks five primary token-matched receipts")
    result = {int(row["shift"]): row for row in receipts}
    if set(result) != set(range(len(MENU_LABELS))):
        raise ValueError("actor primary receipts do not cover all cyclic shifts")
    return result


def _identity(
    *,
    actor: Mapping[str, Any],
    actor_file_sha256: str,
    model_key: str,
    model_entry: Mapping[str, Any],
    model_receipt: Mapping[str, Any],
    catalog: Mapping[str, Any],
    specs: Sequence[ControlSpec],
    source_receipts: Mapping[str, str],
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "model_key": model_key,
        "model_entry_sha256": object_sha256(dict(model_entry)),
        "model_receipt_sha256": object_sha256(dict(model_receipt)),
        "catalog_artifact_sha256": catalog["artifact_sha256"],
        "source_actor_artifact_sha256": actor["artifact_sha256"],
        "source_actor_file_sha256": actor_file_sha256,
        "task_id": actor["task_id"],
        "split": actor["split"],
        "control_specs": [spec.receipt() for spec in specs],
        "runtime_source_receipts": dict(source_receipts),
    }


def run_one(
    *,
    model: Any,
    model_key: str,
    model_entry: Mapping[str, Any],
    model_receipt: Mapping[str, Any],
    catalog: Mapping[str, Any],
    catalog_item: Mapping[str, Any],
    actor_record: Mapping[str, Any],
    donor_actors: Mapping[str, Mapping[str, Any]],
    output_root: Path,
    specs: Sequence[ControlSpec],
    config: FormalRunConfig,
    resume: bool,
) -> dict[str, Any]:
    actor = actor_record["artifact"]
    if actor["task_id"] != catalog_item["task_id"]:
        raise ValueError("actor and catalog task identities differ")
    source_receipts = _source_receipts()
    identity = _identity(
        actor=actor,
        actor_file_sha256=actor_record["file_sha256"],
        model_key=model_key,
        model_entry=model_entry,
        model_receipt=model_receipt,
        catalog=catalog,
        specs=specs,
        source_receipts=source_receipts,
    )
    run_id = object_sha256(identity)
    directory = (
        Path(output_root)
        / slug(model_key)
        / slug(str(actor["task_id"]))
        / f"controls-{run_id[:12]}"
    )
    path = directory / "placebo_controls.json"
    if directory.exists():
        if not resume or not path.is_file() or sorted(p.name for p in directory.iterdir()) != [
            path.name
        ]:
            raise RuntimeError(f"unexpected existing placebo-ablation directory: {directory}")
        existing = verify_sealed(json.loads(path.read_text()), schema=SCHEMA_VERSION)
        if existing.get("run_id") != run_id or existing.get("identity") != identity:
            raise RuntimeError("existing placebo ablation has a different identity")
        print(
            json.dumps(
                {
                    "task_id": actor["task_id"],
                    "status": "skipped_verified_complete",
                    "output": str(path),
                    "artifact_sha256": existing["artifact_sha256"],
                },
                sort_keys=True,
            ),
            flush=True,
        )
        return existing

    started = time.perf_counter()
    problem = str(catalog_item["problem_statement"])
    menu = dict(actor["public_menu"])
    initial_note = str(actor["initial_note"]["raw_text"])
    initial_path = str(actor["initial_decision"]["choice_path"])
    evidence = str(actor["evidence"]["output"])
    forbidden = _forbidden_strings(
        problem,
        menu,
        initial_note=initial_note,
        initial_path=initial_path,
    )
    original_receipts = _expected_real_prompt_receipts(actor)
    donors = {
        spec.control_id: _select_donor(actor, donor_actors, spec)
        for spec in specs
        if spec.family == "realistic_code"
    }
    rotations: dict[str, list[dict[str, Any]]] = {
        spec.control_id: [] for spec in specs
    }
    compact_receipts: dict[str, list[dict[str, Any]]] = {
        spec.control_id: [] for spec in specs
    }
    completions = {label: label for label in MENU_LABELS}
    model.reset(seed=config.seed, temperature=config.temperature)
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
        expected = original_receipts[shift]
        if (
            real_render.get("prompt_sha256") != expected.get("real_prompt_sha256")
            or len(real_render["prompt_token_ids"])
            != expected.get("real_prompt_token_count")
        ):
            raise ValueError("reconstructed real-evidence prompt differs from sealed actor")
        span = replacement_span(
            real_render["prompt_token_ids"], empty_render["prompt_token_ids"]
        )
        label_to_path = {
            str(row["label"]): str(row["path"])
            for row in rotated["candidates"]
        }
        for spec in specs:
            donor = donors.get(spec.control_id)
            constructed = construct_control_span(
                spec,
                model.tokenizer,
                real_span_token_ids=span["real_span_token_ids"],
                namespace=f"{actor['task_id']}:{spec.control_id}",
                forbidden_strings=forbidden,
                donor_text=(None if donor is None else donor["text"]),
                donor_receipt=(None if donor is None else donor["receipt"]),
            )
            bound = build_compatible_control_prompt(
                model.tokenizer,
                real_render["prompt_token_ids"],
                empty_render["prompt_token_ids"],
                constructed["control_span_token_ids"],
                spec=spec,
                compact_construction_receipt=constructed[
                    "compact_construction_receipt"
                ],
            )
            score = model.score_fixed_prompt_completions(
                bound["control_prompt_token_ids"],
                validation_messages=real_messages,
                completions=completions,
                prompt_binding_receipt=bound["scorer_compatibility_receipt"],
                forbidden_strings=[],
            )
            if score["prompt_sha256"] != bound["compact_receipt"]["control_prompt_sha256"]:
                raise ValueError("control score is not bound to constructed prompt")
            rotations[spec.control_id].append(
                {
                    "shift": shift,
                    "label_to_path": label_to_path,
                    "control_score": score,
                }
            )
            compact_receipts[spec.control_id].append(
                {"shift": shift} | bound["compact_receipt"]
            )
    decisions: dict[str, Any] = {}
    for spec in specs:
        decision = _pooled_fixed_decision(
            menu,
            rotations[spec.control_id],
            score_key="control_score",
            condition=f"diagnostic_placebo_ablation:{spec.control_id}",
        )
        decisions[spec.control_id] = {
            "control_spec": spec.receipt(),
            "decision": decision,
            "rotation_receipts": compact_receipts[spec.control_id],
            "all_total_token_counts_match_real": all(
                row["real_prompt_token_count"] == row["control_prompt_token_count"]
                for row in compact_receipts[spec.control_id]
            ),
        }
    directory.mkdir(parents=True, exist_ok=False)
    body = {
        "schema_version": SCHEMA_VERSION,
        "artifact_type": "diagnostic_exact_token_placebo_ablation_actor",
        "status": "completed",
        "diagnostic_only": True,
        "formal_fit_dev_artifacts_modified": False,
        "may_authorize_test": False,
        "test_accessed": False,
        "run_id": run_id,
        "identity": identity,
        "model_key": model_key,
        "task_id": actor["task_id"],
        "split": actor["split"],
        "repo": actor["repo"],
        "configuration": asdict(config),
        "source_actor_artifact_sha256": actor["artifact_sha256"],
        "source_actor_file_sha256": actor_record["file_sha256"],
        "real_evidence_decision_sha256": object_sha256(actor["evidence_decision"]),
        "original_placebo_decision_sha256": object_sha256(actor["placebo_decision"]),
        "real_prompt_reconstruction_verified_for_all_rotations": True,
        "private_label_available_to_runner": False,
        "control_decisions": decisions,
        "full_prompt_token_ids_persisted": False,
        "wall_seconds": time.perf_counter() - started,
    }
    result = write_sealed(path, body)
    print(
        json.dumps(
            {
                "task_id": actor["task_id"],
                "status": "completed",
                "output": str(path),
                "artifact_sha256": result["artifact_sha256"],
                "wall_seconds": result["wall_seconds"],
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="gemma3-1b")
    parser.add_argument("--split", choices=("fit", "dev"), default="dev")
    parser.add_argument("--task-id", action="append")
    parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    parser.add_argument("--actor-root", type=Path, default=DEFAULT_ACTOR_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument(
        "--model-manifest", type=Path, default=PACKAGE_ROOT / "model_manifest.json"
    )
    parser.add_argument("--model-preflight", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    catalog = verify_catalog(args.catalog)
    catalog_items = {
        str(item["task_id"]): item
        for item in catalog["items"]
        if item["split"] == args.split
    }
    split_actors = _load_actor_pairs(
        args.actor_root, model_key=args.model, split=args.split
    )
    donor_actors = _load_actor_pairs(args.actor_root, model_key=args.model)
    task_ids = sorted(split_actors)
    if args.task_id:
        requested = set(args.task_id)
        task_ids = [task_id for task_id in task_ids if task_id in requested]
        if set(task_ids) != requested:
            raise PermissionError(
                f"unknown or incomplete actor tasks: {sorted(requested-set(task_ids))}"
            )
    if set(task_ids) - set(catalog_items):
        raise ValueError("actor tasks are absent from the frozen catalog split")

    model_entry, model_receipt = load_model_receipt(
        args.model,
        args.model_manifest,
        preflight_path=args.model_preflight,
    )
    config = FormalRunConfig()
    model = build_model(model_entry, config)
    for task_id in task_ids:
        run_one(
            model=model,
            model_key=args.model,
            model_entry=model_entry,
            model_receipt=model_receipt,
            catalog=catalog,
            catalog_item=catalog_items[task_id],
            actor_record=split_actors[task_id],
            donor_actors=donor_actors,
            output_root=args.output_root,
            specs=DEFAULT_CONTROL_SPECS,
            config=config,
            resume=args.resume,
        )


if __name__ == "__main__":
    main()
