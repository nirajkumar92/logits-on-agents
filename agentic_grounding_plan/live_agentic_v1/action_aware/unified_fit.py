#!/usr/bin/env python3
"""Collect one unified initial-state + all-candidate FIT pass per issue.

This runner exists for models that have not already been through the legacy
selected-file FIT campaign.  It deliberately avoids collecting the legacy
single-window evidence and generated reconsideration-note branches.  Those
branches are not inputs to the action-aware study: the selected-file result is
already the branch whose inspected path equals the initial top-ranked path.

For every issue the runner loads the model once and collects, in order:

* the note-free balanced A--E decision;
* one initial decision note with its complete compact native-logit trace;
* the note-conditioned balanced A--E decision; and
* real and exact-token-count neutral evidence branches for all five files.

The small initial-state artifact intentionally uses the existing formal-pair
schema identifier because the frozen action-aware runner accepts that schema
as its actor-safe source interface.  Its distinct artifact type and explicit
``formal_paired_evaluation_eligible = False`` field prevent it from being
mistaken for the older paired selected-file experiment.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

from ..core.artifacts import (
    file_sha256,
    object_sha256,
    slug,
    verify_sealed,
    write_sealed,
)
from ..core.branches import exact_tree_snapshot
from ..data.source_materialization import source_tree_receipt
from ..harness.decision_menu import load_public_menu
from ..models.loader import build_model, load_model_receipt
from ..runtime.formal_runner import (
    PAIR_SCHEMA,
    FormalPairRunner,
    FormalRunConfig,
    _generate_note,
    _note_messages,
    _runtime_source_receipts,
    balanced_score,
    verify_catalog,
)
from .runner import ActionAwareConfig, ActionAwareRunner
from .typed_decisions import typed_need_source_decisions


HERE = Path(__file__).resolve().parent
PACKAGE_ROOT = HERE.parent
WORKSPACE_ROOT = PACKAGE_ROOT.parents[1]
DEFAULT_CATALOG = (
    PACKAGE_ROOT / "manifests" / "lcpl_fit_dev_rank_matched_catalog_v1.json"
)
DEFAULT_INITIAL_ROOT = PACKAGE_ROOT / "runs" / "lcpl_unified_initial_v1"
DEFAULT_ACTION_ROOT = (
    PACKAGE_ROOT / "runs" / "lcpl_action_aware_v2_multiwindow"
)
UNIFIED_SOURCE_NAME = "action_aware/unified_fit.py"
TYPED_SOURCE_NAME = "action_aware/typed_decisions.py"
ALLOWED_SPLITS = ("fit", "dev")


def _source_receipts() -> dict[str, str]:
    receipts = _runtime_source_receipts()
    receipts[UNIFIED_SOURCE_NAME] = file_sha256(Path(__file__))
    receipts[TYPED_SOURCE_NAME] = file_sha256(HERE / "typed_decisions.py")
    return receipts


def _initial_actor_path(
    root: Path,
    *,
    construction_selector: str,
    model_key: str,
    task_id: str,
) -> Path | None:
    parent = (
        Path(root)
        / construction_selector
        / slug(model_key)
        / slug(task_id)
    )
    paths = sorted(parent.glob("initial-seed-*/actor_pair.json"))
    if not paths:
        return None
    if len(paths) != 1:
        raise RuntimeError(f"ambiguous unified initial artifact for {task_id}")
    return paths[0].resolve()


def _collect_initial_state(
    validator: FormalPairRunner,
    item: Mapping[str, Any],
    config: FormalRunConfig,
    *,
    output_root: Path,
    resume: bool,
) -> Path:
    """Collect only the state needed by every action-aware analysis."""

    config.validate()
    task_id = str(item.get("task_id", ""))
    catalog_item = validator._catalog_items.get(task_id)
    if catalog_item is None or object_sha256(dict(item)) != object_sha256(catalog_item):
        raise PermissionError("unified FIT item is not an exact sealed-catalog member")
    if item.get("split") not in ALLOWED_SPLITS:
        raise PermissionError("unified runner accepts FIT/DEV only")

    source = Path(item["source_path"]).resolve()
    before = exact_tree_snapshot(source)
    if before["sha256"] != item["source_exact_sha256"]:
        raise ValueError("source tree differs from the frozen catalog")
    if (
        source_tree_receipt(source).get("source_tree_sha256")
        != item["source_receipt"]["source_tree_sha256"]
    ):
        raise ValueError("source tree differs from its independent clean receipt")
    menu_path = Path(item["public_menu_path"])
    if file_sha256(menu_path) != item["public_menu_file_sha256"]:
        raise ValueError("public menu bytes differ from the catalog receipt")
    menu = load_public_menu(
        menu_path,
        task_id=task_id,
        repo=item["repo"],
        base_commit=item["base_commit"],
        source_exact_sha256=before["sha256"],
        expected_construction=validator.catalog["menu_construction_stratum"],
    )
    if menu["artifact_sha256"] != item["public_menu_artifact_sha256"]:
        raise ValueError("public menu differs from the sealed catalog")

    receipts_before = _source_receipts()
    identity = {
        "schema": PAIR_SCHEMA,
        "collection_mode": "unified_initial_state_for_action_aware_v1",
        "catalog_artifact_sha256": validator.catalog["artifact_sha256"],
        "public_menu_artifact_sha256": menu["artifact_sha256"],
        "source_exact_sha256": before["sha256"],
        "task_id": task_id,
        "split": item["split"],
        "model_key": validator.model_key,
        "model_entry_sha256": object_sha256(validator.model_entry),
        "model_receipt_sha256": object_sha256(validator.model_receipt),
        "configuration": asdict(config),
        "runtime_source_receipts": receipts_before,
    }
    run_id = object_sha256(identity)
    directory = (
        Path(output_root).resolve()
        / validator.catalog["construction_selector"]
        / slug(validator.model_key)
        / slug(task_id)
        / f"initial-seed-{config.seed}-{run_id[:12]}"
    )
    output_path = directory / "actor_pair.json"
    if directory.exists():
        if not resume:
            raise FileExistsError(directory)
        if sorted(path.name for path in directory.iterdir()) != [output_path.name]:
            raise RuntimeError(f"partial unified initial directory: {directory}")
        existing = verify_sealed(json.loads(output_path.read_text()), schema=PAIR_SCHEMA)
        expected = {
            "status": "completed",
            "run_id": run_id,
            "task_id": task_id,
            "split": item["split"],
            "model_key": validator.model_key,
            "formal_paired_evaluation_eligible": False,
        }
        mismatches = [
            key for key, value in expected.items() if existing.get(key) != value
        ]
        if mismatches:
            raise RuntimeError(
                f"existing unified initial artifact differs: {mismatches}"
            )
        print(
            json.dumps(
                {
                    "task_id": task_id,
                    "model": validator.model_key,
                    "status": "skipped_verified_initial_state",
                    "output": str(output_path),
                },
                sort_keys=True,
            ),
            flush=True,
        )
        return output_path.resolve()

    directory.mkdir(parents=True)
    problem = str(item["problem_statement"])
    candidate_paths = [str(row["path"]) for row in menu["candidates"]]
    started = time.perf_counter()

    validator.model.reset(seed=config.seed, temperature=config.temperature)
    note_free = balanced_score(validator.model, problem, menu, None)
    note_free["note_context_protocol_valid"] = True

    validator.model.reset(seed=config.seed, temperature=config.temperature)
    initial_note = _generate_note(
        validator.model,
        _note_messages(problem, menu),
        seed=config.seed,
        max_tokens=config.note_max_tokens,
        namespace="actor",
        candidate_paths=candidate_paths,
    )
    initial = balanced_score(
        validator.model,
        problem,
        menu,
        initial_note["raw_text"],
    )
    initial["note_context_protocol_valid"] = bool(
        initial_note["label_free_path_diagnostic"]["valid"]
    )
    validator.model.reset(seed=config.seed, temperature=config.temperature)
    typed = typed_need_source_decisions(
        validator.model,
        problem,
        menu,
        initial_note=initial_note["raw_text"],
        source_decision=initial,
    )

    after = exact_tree_snapshot(source)
    if after["sha256"] != before["sha256"]:
        raise RuntimeError("unified FIT changed the frozen source tree")
    if _source_receipts() != receipts_before:
        raise RuntimeError("unified FIT implementation changed during execution")
    preflight_path = Path(str(validator.model_receipt["preflight_path"]))
    if file_sha256(preflight_path) != validator.model_receipt.get(
        "preflight_file_sha256"
    ):
        raise RuntimeError("model preflight changed during unified FIT")

    prefix = {
        "problem_sha256": hashlib.sha256(problem.encode()).hexdigest(),
        "menu_artifact_sha256": menu["artifact_sha256"],
        "source_exact_sha256": before["sha256"],
        "initial_note_sha256": object_sha256(initial_note),
        "initial_score_sha256": object_sha256(initial),
    }
    prefix["projection_sha256"] = object_sha256(prefix)
    body = {
        "schema_version": PAIR_SCHEMA,
        "artifact_type": "actor_only_lcpl_unified_initial_state",
        "status": "completed",
        "run_id": run_id,
        "task_id": task_id,
        "split": item["split"],
        "repo": item["repo"],
        "base_commit": item["base_commit"],
        "model_key": validator.model_key,
        "model_id": validator.model_entry["repository"],
        "model_revision": validator.model_entry["revision"],
        "model_entry_sha256": object_sha256(validator.model_entry),
        "model_weights_sha256": validator.model_entry.get("weights_sha256", {}),
        "model_receipt_sha256": object_sha256(validator.model_receipt),
        "fixed_prompt_preflight_sha256": object_sha256(
            validator.fixed_prompt_preflight
        ),
        "lcpl_note_preflight_sha256": object_sha256(
            validator.lcpl_note_preflight
        ),
        "loaded_model_artifact_manifest_sha256": object_sha256(
            validator.loaded_model_artifact_manifest
        ),
        "runtime_source_receipts": receipts_before,
        "configuration": asdict(config),
        "public_catalog_artifact_sha256": validator.catalog["artifact_sha256"],
        "menu_construction_stratum": validator.catalog[
            "menu_construction_stratum"
        ],
        "construction_selector": validator.catalog["construction_selector"],
        "strata_combined": False,
        "public_menu": menu,
        "shared_prefix": prefix,
        "menu_only_no_note": note_free,
        "initial_note": initial_note,
        "initial_decision": initial,
        "no_retrieval_decision": initial,
        **typed,
        "formal_paired_evaluation_eligible": False,
        "legacy_selected_file_evidence_collected": False,
        "legacy_reconsideration_notes_collected": False,
        "unified_fit_contract": {
            "initial_note_and_native_logit_trace_collected_once": True,
            "note_free_choice_logits_collected_once": True,
            "note_conditioned_choice_logits_collected_once": True,
            "typed_need_source_and_combined_probabilities_collected_once": True,
            "all_candidate_real_and_neutral_branches_in_companion_artifact": True,
            "selected_file_fixed_action_is_top1_companion_branch": True,
            "legacy_narrow_evidence_treatment_required": False,
            "turn_specific_multiturn_calibration_claimed": False,
        },
        "source_exact_sha256_before": before["sha256"],
        "source_exact_sha256_after": after["sha256"],
        "source_workspace_unchanged": True,
        "workspace_clone_created": False,
        "full_vocab_vectors_persisted": False,
        "model_receipt": validator.model_receipt,
        "wall_seconds": time.perf_counter() - started,
        "protected_evaluation": {
            "invoked": False,
            "private_material_available_to_actor": False,
        },
    }
    result = write_sealed(output_path, body)
    print(
        json.dumps(
            {
                "task_id": task_id,
                "split": item["split"],
                "model": validator.model_key,
                "status": result["status"],
                "output": str(output_path),
                "artifact_sha256": result["artifact_sha256"],
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return output_path.resolve()


def _select_items(
    catalog: Mapping[str, Any],
    *,
    split: str,
    requested: Sequence[str] | None,
    limit: int | None,
) -> list[dict[str, Any]]:
    items = [dict(item) for item in catalog["items"] if item["split"] == split]
    if requested:
        requested_set = set(requested)
        items = [item for item in items if item["task_id"] in requested_set]
        observed = {item["task_id"] for item in items}
        if observed != requested_set:
            raise PermissionError(
                f"unknown or unavailable tasks: {sorted(requested_set-observed)}"
            )
    items.sort(key=lambda item: item["task_id"])
    if limit is not None:
        if limit <= 0:
            raise ValueError("--limit must be positive")
        items = items[:limit]
    if not items:
        raise ValueError("no unified FIT/DEV items selected")
    return items


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--split", choices=ALLOWED_SPLITS, default="fit")
    parser.add_argument("--task-id", action="append")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    parser.add_argument("--initial-root", type=Path, default=DEFAULT_INITIAL_ROOT)
    parser.add_argument("--action-root", type=Path, default=DEFAULT_ACTION_ROOT)
    parser.add_argument(
        "--model-manifest", type=Path, default=PACKAGE_ROOT / "model_manifest.json"
    )
    parser.add_argument("--model-preflight", type=Path)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--context-tokens", type=int, default=8192)
    parser.add_argument("--note-max-tokens", type=int, default=128)
    parser.add_argument("--max-evidence-chars", type=int, default=12_000)
    parser.add_argument("--evidence-windows", type=int, default=3)
    parser.add_argument("--evidence-radius", type=int, default=40)
    parser.add_argument("--random-policy-seed", type=int, default=20261123)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--plan-only",
        action="store_true",
        help="verify identities and print the task plan without loading the model",
    )
    args = parser.parse_args()

    catalog = verify_catalog(args.catalog)
    items = _select_items(
        catalog,
        split=args.split,
        requested=args.task_id,
        limit=args.limit,
    )
    preflight = args.model_preflight or PACKAGE_ROOT / "preflights" / f"{args.model}.json"
    model_entry, model_receipt = load_model_receipt(
        args.model,
        args.model_manifest,
        preflight_path=preflight,
    )
    plan = {
        "status": "validated_plan" if args.plan_only else "starting",
        "model": args.model,
        "split": args.split,
        "task_count": len(items),
        "task_ids_sha256": object_sha256([item["task_id"] for item in items]),
        "catalog_artifact_sha256": catalog["artifact_sha256"],
        "model_manifest_artifact_sha256": model_receipt[
            "model_manifest_artifact_sha256"
        ],
        "preflight_file_sha256": model_receipt["preflight_file_sha256"],
        "initial_root": str(args.initial_root.resolve()),
        "action_root": str(args.action_root.resolve()),
        "test_accessed": False,
        "legacy_selected_file_fit_scheduled": False,
        "unified_initial_plus_all_candidates": True,
        "typed_need_source_combined_probabilities": True,
    }
    print(json.dumps(plan, sort_keys=True), flush=True)
    if args.plan_only:
        return

    formal_config = FormalRunConfig(
        seed=args.seed,
        note_max_tokens=args.note_max_tokens,
        context_tokens=args.context_tokens,
        max_evidence_chars=args.max_evidence_chars,
    )
    action_config = ActionAwareConfig(
        seed=args.seed,
        context_tokens=args.context_tokens,
        max_evidence_chars=args.max_evidence_chars,
        evidence_windows=args.evidence_windows,
        evidence_radius=args.evidence_radius,
        random_policy_seed=args.random_policy_seed,
    )
    formal_config.validate()
    action_config.validate()
    if (
        formal_config.seed != action_config.seed
        or formal_config.temperature != action_config.temperature
        or formal_config.max_tokens != action_config.max_tokens
        or formal_config.context_tokens != action_config.context_tokens
    ):
        raise ValueError("initial and branch configurations do not share one model regime")

    model = build_model(model_entry, formal_config)
    validator = FormalPairRunner(
        model=model,
        model_key=args.model,
        model_entry=model_entry,
        catalog=catalog,
        output_root=args.initial_root,
        model_receipt=model_receipt,
    )
    action_runner = ActionAwareRunner(
        model=model,
        model_key=args.model,
        model_entry=model_entry,
        model_receipt=model_receipt,
        catalog=catalog,
        output_root=args.action_root,
    )
    for item in items:
        actor_path = _collect_initial_state(
            validator,
            item,
            formal_config,
            output_root=args.initial_root,
            resume=args.resume,
        )
        action_runner.run_actor(actor_path, action_config, resume=args.resume)


if __name__ == "__main__":
    main()
