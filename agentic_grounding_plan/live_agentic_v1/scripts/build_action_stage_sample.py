#!/usr/bin/env python3
"""Freeze a small cross-repository action-aware FIT stage sample."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from ..action_aware.runner import SCHEMA as ACTOR_SCHEMA
from ..core.artifacts import file_sha256, verify_sealed, write_sealed
from ..runtime.formal_runner import verify_catalog


SCHEMA = "lcpl-action-aware-stage-sample-v1"
SEED = "action-aware-stage30-v1"
QUOTAS = {
    "astropy/astropy": 1,
    "django/django": 5,
    "matplotlib/matplotlib": 4,
    "psf/requests": 1,
    "pydata/xarray": 1,
    "pytest-dev/pytest": 4,
    "scikit-learn/scikit-learn": 4,
    "sphinx-doc/sphinx": 4,
    "sympy/sympy": 6,
}


def _rank(task_id: str) -> str:
    return hashlib.sha256(f"{SEED}|{task_id}".encode()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--completed-root", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    catalog = verify_catalog(args.catalog)
    items = {
        str(item["task_id"]): dict(item)
        for item in catalog["items"]
        if item["split"] == "fit"
    }
    completed: dict[str, dict[str, Any]] = {}
    for path in sorted(args.completed_root.rglob("actor_action_branches.json")):
        actor = verify_sealed(json.loads(path.read_text()), schema=ACTOR_SCHEMA)
        if actor.get("model_key") != args.model or actor.get("split") != "fit":
            continue
        task_id = str(actor["task_id"])
        completed[task_id] = {
            "actor_artifact_sha256": str(actor["artifact_sha256"]),
            "actor_file_sha256": file_sha256(path),
        }

    by_repo: dict[str, list[str]] = {repo: [] for repo in QUOTAS}
    for task_id, item in items.items():
        repo = str(item["repo"])
        if repo in by_repo:
            by_repo[repo].append(task_id)
    selected: list[dict[str, Any]] = []
    for repo, quota in QUOTAS.items():
        pool = by_repo[repo]
        selection_pool = (
            [task_id for task_id in pool if task_id in completed]
            if repo == "django/django"
            else pool
        )
        if len(selection_pool) < quota:
            raise ValueError(f"insufficient tasks for {repo}: {len(selection_pool)}<{quota}")
        chosen = sorted(selection_pool, key=lambda task_id: (_rank(task_id), task_id))[
            :quota
        ]
        for task_id in chosen:
            item = items[task_id]
            selected.append(
                {
                    "task_id": task_id,
                    "repo": repo,
                    "public_problem_sha256": item["public_problem_sha256"],
                    "public_menu_artifact_sha256": item[
                        "public_menu_artifact_sha256"
                    ],
                    "already_completed_at_freeze": task_id in completed,
                    "existing_actor_receipt": completed.get(task_id),
                    "selection_hash": _rank(task_id),
                }
            )
    selected.sort(key=lambda row: (row["repo"], row["task_id"]))
    if len(selected) != 30 or len({row["task_id"] for row in selected}) != 30:
        raise AssertionError("stage sample must contain exactly 30 distinct tasks")
    body = {
        "schema_version": SCHEMA,
        "artifact_type": "outcome_blind_cross_repository_action_aware_fit_sample",
        "status": "frozen_before_additional_stage_runs",
        "model_key": args.model,
        "split": "fit",
        "catalog_artifact_sha256": catalog["artifact_sha256"],
        "selection_seed": SEED,
        "selection_rule": (
            "fixed per-repository quotas; SHA-256 rank within each repository; "
            "Django pool restricted to already completed tasks to reuse computation; "
            "completion status and public IDs only, never actor or protected outcomes"
        ),
        "repo_quotas": QUOTAS,
        "task_count": len(selected),
        "repository_count": len(QUOTAS),
        "completed_at_freeze_count": sum(
            bool(row["already_completed_at_freeze"]) for row in selected
        ),
        "additional_run_count": sum(
            not bool(row["already_completed_at_freeze"]) for row in selected
        ),
        "tasks": selected,
        "private_outcomes_used_for_selection": False,
        "test_accessed": False,
    }
    result = write_sealed(args.output, body)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
