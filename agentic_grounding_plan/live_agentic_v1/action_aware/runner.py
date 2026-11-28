#!/usr/bin/env python3
"""Run sealed all-candidate factual-acquisition branches from saved LCPL states.

This actor-only runner never reads protected labels.  For every saved initial
decision it inspects each of the five public candidate files in turn, scores a
final choice after the real excerpt, and scores an exact-token-count neutral
control.  The initial trajectory is reused byte-for-byte rather than rerun.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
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
from ..runtime.formal_runner import PAIR_SCHEMA, verify_catalog
from .policies import frozen_policy_paths
from .retrieval import read_candidate_evidence
from .scoring import score_token_matched_evidence_pair


HERE = Path(__file__).resolve().parent
PACKAGE_ROOT = HERE.parent
SCHEMA = "lcpl-action-aware-actor-v1"
DEFAULT_CATALOG = PACKAGE_ROOT / "manifests" / "lcpl_fit_dev_rank_matched_catalog_v1.json"
DEFAULT_ACTOR_ROOT = PACKAGE_ROOT / "runs" / "lcpl_rank_matched_v4_modular"
DEFAULT_OUTPUT_ROOT = PACKAGE_ROOT / "runs" / "lcpl_action_aware_v1"
ALLOWED_SPLITS = ("fit", "dev")
SOURCE_FILES = (
    "action_aware/runner.py",
    "action_aware/prompts.py",
    "action_aware/policies.py",
    "action_aware/retrieval.py",
    "action_aware/scoring.py",
    "runtime/formal_runner.py",
    "harness/decision_menu.py",
    "models/mlx_adapter.py",
    "models/loader.py",
    "core/artifacts.py",
    "core/branches.py",
    "data/source_materialization.py",
)


@dataclass(frozen=True)
class ActionAwareConfig:
    seed: int = 17
    temperature: float = 0.0
    max_tokens: int = 8
    context_tokens: int = 8192
    max_evidence_chars: int = 12_000
    evidence_windows: int = 3
    evidence_radius: int = 40
    random_policy_seed: int = 20261123

    def validate(self) -> None:
        if self.temperature != 0.0:
            raise ValueError("action-aware primary execution is greedy")
        for name in (
            "max_tokens",
            "context_tokens",
            "max_evidence_chars",
            "evidence_windows",
        ):
            if int(getattr(self, name)) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.evidence_radius < 0:
            raise ValueError("evidence_radius must be nonnegative")


def _source_receipts() -> dict[str, str]:
    return {name: file_sha256(PACKAGE_ROOT / name) for name in SOURCE_FILES}


def _contains_private_key(value: Any) -> bool:
    forbidden = {
        "canonical_gold_path",
        "canonical_gold_label",
        "correct_path",
        "correct_label",
        "gold_modified_paths",
        "all_gold_modified_paths",
        "patch",
        "test_patch",
        "FAIL_TO_PASS",
        "PASS_TO_PASS",
    }
    if isinstance(value, Mapping):
        return bool(forbidden.intersection(value)) or any(
            _contains_private_key(child) for child in value.values()
        )
    if isinstance(value, list):
        return any(_contains_private_key(child) for child in value)
    return False


def discover_actor_artifacts(
    actor_root: Path,
    *,
    model_key: str,
    split: str,
) -> dict[str, Path]:
    """Index exact completed source actors for one model and split."""

    found: dict[str, Path] = {}
    for path in sorted(Path(actor_root).rglob("actor_pair.json")):
        try:
            payload = verify_sealed(json.loads(path.read_text()), schema=PAIR_SCHEMA)
        except (OSError, ValueError, json.JSONDecodeError):
            continue
        if payload.get("model_key") != model_key or payload.get("split") != split:
            continue
        task_id = str(payload.get("task_id", ""))
        if not task_id or task_id in found:
            raise ValueError(f"duplicate or blank source actor for {task_id!r}")
        found[task_id] = path.resolve()
    return found


class ActionAwareRunner:
    """Counterfactual factual-acquisition runner with no label access."""

    def __init__(
        self,
        *,
        model: Any,
        model_key: str,
        model_entry: Mapping[str, Any],
        model_receipt: Mapping[str, Any],
        catalog: Mapping[str, Any],
        output_root: Path,
    ) -> None:
        self.model = model
        self.model_key = model_key
        self.model_entry = dict(model_entry)
        self.model_receipt = dict(model_receipt)
        self.catalog = dict(catalog)
        self.catalog_items = {
            str(item["task_id"]): dict(item) for item in catalog["items"]
        }
        self.output_root = Path(output_root).resolve()

    def run_actor(
        self,
        actor_path: Path,
        config: ActionAwareConfig,
        *,
        resume: bool,
    ) -> dict[str, Any]:
        config.validate()
        actor_path = Path(actor_path).resolve()
        actor = verify_sealed(json.loads(actor_path.read_text()), schema=PAIR_SCHEMA)
        if _contains_private_key(actor):
            raise PermissionError("source actor contains protected localization material")
        task_id = str(actor["task_id"])
        item = self.catalog_items.get(task_id)
        if item is None:
            raise PermissionError(f"source actor is not in the sealed catalog: {task_id}")
        if (
            actor.get("status") != "completed"
            or actor.get("model_key") != self.model_key
            or actor.get("split") not in ALLOWED_SPLITS
            or actor.get("split") != item.get("split")
            or actor.get("public_catalog_artifact_sha256")
            != self.catalog.get("artifact_sha256")
            or actor.get("public_menu", {}).get("artifact_sha256")
            != item.get("public_menu_artifact_sha256")
        ):
            raise ValueError("source actor identity does not match model/catalog item")
        source = Path(item["source_path"]).resolve()
        before = exact_tree_snapshot(source)
        if before["sha256"] != item["source_exact_sha256"]:
            raise ValueError("source tree differs from the frozen catalog")
        clean_receipt = source_tree_receipt(source)
        if (
            clean_receipt.get("source_tree_sha256")
            != item["source_receipt"]["source_tree_sha256"]
        ):
            raise ValueError("independent clean-source receipt does not match")
        menu_path = Path(item["public_menu_path"])
        if file_sha256(menu_path) != item["public_menu_file_sha256"]:
            raise ValueError("public menu bytes differ from the catalog receipt")
        menu = load_public_menu(
            menu_path,
            task_id=task_id,
            repo=item["repo"],
            base_commit=item["base_commit"],
            source_exact_sha256=before["sha256"],
            expected_construction=self.catalog["menu_construction_stratum"],
        )
        if object_sha256(menu) != object_sha256(actor["public_menu"]):
            raise ValueError("saved actor menu differs from the sealed public menu")
        initial = actor["initial_decision"]
        initial_note = str(actor["initial_note"]["raw_text"])
        initial_path = str(initial["choice_path"])
        paths = [str(row["path"]) for row in menu["candidates"]]
        if initial_path not in paths or set(initial["path_probabilities"]) != set(paths):
            raise ValueError("saved initial choice is not a complete public-menu decision")
        receipts_before = _source_receipts()
        identity = {
            "schema": SCHEMA,
            "source_actor_artifact_sha256": actor["artifact_sha256"],
            "source_actor_file_sha256": file_sha256(actor_path),
            "catalog_artifact_sha256": self.catalog["artifact_sha256"],
            "task_id": task_id,
            "split": actor["split"],
            "model_key": self.model_key,
            "model_entry_sha256": object_sha256(self.model_entry),
            "configuration": asdict(config),
            "runtime_source_receipts": receipts_before,
        }
        run_id = object_sha256(identity)
        directory = (
            self.output_root
            / slug(self.model_key)
            / slug(task_id)
            / f"all-candidates-seed-{config.seed}-{run_id[:12]}"
        )
        output_path = directory / "actor_action_branches.json"
        if directory.exists():
            if not resume:
                raise FileExistsError(directory)
            if sorted(path.name for path in directory.iterdir()) != [output_path.name]:
                raise RuntimeError(f"partial action-aware directory: {directory}")
            existing = verify_sealed(json.loads(output_path.read_text()), schema=SCHEMA)
            if existing.get("run_id") != run_id or existing.get("status") != "completed":
                raise RuntimeError("existing action-aware artifact has a different identity")
            print(
                json.dumps(
                    {
                        "task_id": task_id,
                        "model": self.model_key,
                        "status": "skipped_verified_complete",
                        "output": str(output_path),
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
            return existing
        directory.mkdir(parents=True)
        started = time.perf_counter()
        branches: list[dict[str, Any]] = []
        problem = str(item["problem_statement"])
        for index, inspected_path in enumerate(paths):
            evidence = read_candidate_evidence(
                source,
                inspected_path,
                menu["query_terms"],
                max_chars=config.max_evidence_chars,
                max_windows=config.evidence_windows,
                radius=config.evidence_radius,
            )
            self.model.reset(seed=config.seed, temperature=config.temperature)
            pair = score_token_matched_evidence_pair(
                self.model,
                problem,
                menu,
                initial_note=initial_note,
                initial_path=initial_path,
                inspected_path=inspected_path,
                evidence=evidence["output"],
            )
            if not pair["all_prompt_token_counts_exactly_matched"]:
                raise AssertionError("action-aware real/control prompt counts differ")
            branches.append(
                {
                    "candidate_index": index,
                    "inspected_path": inspected_path,
                    "evidence": evidence,
                    **pair,
                }
            )
        after = exact_tree_snapshot(source)
        if after["sha256"] != before["sha256"]:
            raise RuntimeError("action-aware runner changed the clean source tree")
        if _source_receipts() != receipts_before:
            raise RuntimeError("action-aware implementation changed during execution")
        body = {
            "schema_version": SCHEMA,
            "artifact_type": "actor_only_all_candidate_file_inspection_branches",
            "status": "completed",
            "run_id": run_id,
            "task_id": task_id,
            "split": actor["split"],
            "repo": actor["repo"],
            "base_commit": actor["base_commit"],
            "model_key": self.model_key,
            "model_id": self.model_entry["repository"],
            "model_revision": self.model_entry["revision"],
            "configuration": asdict(config),
            "runtime_source_receipts": receipts_before,
            "source_actor_path": str(actor_path),
            "source_actor_artifact_sha256": actor["artifact_sha256"],
            "source_actor_file_sha256": file_sha256(actor_path),
            "public_catalog_artifact_sha256": self.catalog["artifact_sha256"],
            "public_menu": menu,
            "initial_note": actor["initial_note"],
            "initial_decision": initial,
            "acquisition_policies": frozen_policy_paths(
                initial,
                task_id=task_id,
                model_key=self.model_key,
                random_seed=config.random_policy_seed,
            ),
            "candidate_branches": branches,
            "branch_contract": {
                "all_five_public_candidates_inspected": len(branches) == 5,
                "same_saved_initial_state_for_every_branch": True,
                "inspected_path_explicit_in_final_prompt": True,
                "bounded_multi_window_fact_extraction": True,
                "real_vs_neutral_exact_prompt_token_count": True,
                "neutral_control_keeps_inspected_path_visible": True,
                "private_labels_available_to_actor": False,
                "branch_outcomes_used_to_select_actor_policy": False,
            },
            "source_exact_sha256_before": before["sha256"],
            "source_exact_sha256_after": after["sha256"],
            "source_workspace_unchanged": True,
            "full_prompt_token_ids_persisted": False,
            "model_receipt": self.model_receipt,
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
                    "model": self.model_key,
                    "status": "completed",
                    "branches": len(branches),
                    "wall_seconds": result["wall_seconds"],
                    "output": str(output_path),
                    "artifact_sha256": result["artifact_sha256"],
                },
                sort_keys=True,
            ),
            flush=True,
        )
        return result


def _select_tasks(
    actors: Mapping[str, Path],
    requested: Sequence[str] | None,
    limit: int | None,
) -> list[str]:
    if requested:
        missing = sorted(set(requested) - set(actors))
        if missing:
            raise PermissionError(f"no completed source actor for tasks: {missing}")
        tasks = sorted(set(requested))
    else:
        tasks = sorted(actors)
    if limit is not None:
        if limit <= 0:
            raise ValueError("--limit must be positive")
        tasks = tasks[:limit]
    if not tasks:
        raise ValueError("no completed source actors selected")
    return tasks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--split", required=True, choices=ALLOWED_SPLITS)
    parser.add_argument("--task-id", action="append")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--actor-root", type=Path, default=DEFAULT_ACTOR_ROOT)
    parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument(
        "--model-manifest", type=Path, default=PACKAGE_ROOT / "model_manifest.json"
    )
    parser.add_argument("--model-preflight", type=Path)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--context-tokens", type=int, default=8192)
    parser.add_argument("--max-evidence-chars", type=int, default=12_000)
    parser.add_argument("--evidence-windows", type=int, default=3)
    parser.add_argument("--evidence-radius", type=int, default=40)
    parser.add_argument("--random-policy-seed", type=int, default=20261123)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    catalog = verify_catalog(args.catalog)
    actors = discover_actor_artifacts(
        args.actor_root,
        model_key=args.model,
        split=args.split,
    )
    tasks = _select_tasks(actors, args.task_id, args.limit)
    model_entry, model_receipt = load_model_receipt(
        args.model,
        args.model_manifest,
        preflight_path=args.model_preflight,
    )
    config = ActionAwareConfig(
        seed=args.seed,
        context_tokens=args.context_tokens,
        max_evidence_chars=args.max_evidence_chars,
        evidence_windows=args.evidence_windows,
        evidence_radius=args.evidence_radius,
        random_policy_seed=args.random_policy_seed,
    )
    model = build_model(model_entry, config)
    runner = ActionAwareRunner(
        model=model,
        model_key=args.model,
        model_entry=model_entry,
        model_receipt=model_receipt,
        catalog=catalog,
        output_root=args.output_root,
    )
    for task_id in tasks:
        runner.run_actor(actors[task_id], config, resume=args.resume)


if __name__ == "__main__":
    main()
