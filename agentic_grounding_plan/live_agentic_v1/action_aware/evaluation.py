#!/usr/bin/env python3
"""Protected evaluation and aggregation for action-aware LCPL branches."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import mean
from typing import Any, Mapping, Sequence

from ..core.artifacts import file_sha256, object_sha256, slug, verify_sealed, write_sealed
from .runner import SCHEMA as ACTOR_SCHEMA


PACKAGE_ROOT = Path(__file__).resolve().parent.parent
EVALUATION_SCHEMA = "lcpl-action-aware-protected-evaluation-v1"
SUMMARY_SCHEMA = "lcpl-action-aware-summary-v1"
PRIVATE_SCHEMA = "private-decision-menu-localization-v2"
DEFAULT_PRIVATE_ROOT = (
    PACKAGE_ROOT / "protected_evaluator" / "lcpl_fit_dev_rank_matched_v1"
)
DEFAULT_OUTPUT_ROOT = (
    PACKAGE_ROOT / "protected_evaluator" / "lcpl_action_aware_v1" / "evaluations"
)


def _correct(decision: Mapping[str, Any], canonical_path: str) -> bool:
    return str(decision["choice_path"]) == canonical_path


def _mass(decision: Mapping[str, Any], canonical_path: str) -> float:
    value = float(decision["path_probabilities"][canonical_path])
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError("canonical probability mass is invalid")
    return value


def evaluate_actor(
    actor_path: Path,
    *,
    private_root: Path,
    output_root: Path,
    resume: bool,
) -> dict[str, Any]:
    """Evaluate one sealed actor only after all counterfactual branches exist."""

    actor_path = Path(actor_path).resolve()
    actor = verify_sealed(json.loads(actor_path.read_text()), schema=ACTOR_SCHEMA)
    if actor.get("status") != "completed" or len(actor.get("candidate_branches", [])) != 5:
        raise ValueError("action-aware actor is incomplete")
    task_id = str(actor["task_id"])
    private_path = Path(private_root) / task_id / "private_localization.json"
    private = verify_sealed(json.loads(private_path.read_text()), schema=PRIVATE_SCHEMA)
    if (
        private.get("task_id") != task_id
        or private.get("repo") != actor.get("repo")
        or private.get("base_commit") != actor.get("base_commit")
        or private.get("public_menu_artifact_sha256")
        != actor.get("public_menu", {}).get("artifact_sha256")
        or private.get("coverage_gate_passed") is not True
    ):
        raise ValueError("private localization receipt does not match actor")
    canonical_path = str(private["canonical_gold_path"])
    public_paths = [str(row["path"]) for row in actor["public_menu"]["candidates"]]
    if canonical_path not in public_paths:
        raise ValueError("canonical path is absent from the five-candidate menu")
    branch_by_path: dict[str, Mapping[str, Any]] = {}
    branch_evaluations: list[dict[str, Any]] = []
    initial = actor["initial_decision"]
    initial_correct = _correct(initial, canonical_path)
    initial_mass = _mass(initial, canonical_path)
    for branch in actor["candidate_branches"]:
        inspected_path = str(branch["inspected_path"])
        candidate_index = int(branch["candidate_index"])
        if (
            inspected_path in branch_by_path
            or inspected_path not in public_paths
            or candidate_index != public_paths.index(inspected_path)
        ):
            raise ValueError("actor branches duplicate or leave the public menu")
        branch_by_path[inspected_path] = branch
        real = branch["real_evidence_decision"]
        neutral = branch["neutral_control_decision"]
        branch_evaluations.append(
            {
                "candidate_index": candidate_index,
                "inspected_path_sha256": object_sha256(inspected_path),
                "inspected_canonical_path": inspected_path == canonical_path,
                "initial_path_probability": float(
                    initial["path_probabilities"][inspected_path]
                ),
                "real": {
                    "correct": _correct(real, canonical_path),
                    "canonical_probability_mass": _mass(real, canonical_path),
                    "decision_changed": real["choice_path"] != initial["choice_path"],
                },
                "neutral": {
                    "correct": _correct(neutral, canonical_path),
                    "canonical_probability_mass": _mass(neutral, canonical_path),
                    "decision_changed": neutral["choice_path"] != initial["choice_path"],
                },
            }
        )
    if set(branch_by_path) != set(public_paths):
        raise ValueError("actor did not branch over exactly all public candidates")

    policies: dict[str, Any] = {}
    branch_eval_by_index = {
        row["candidate_index"]: row for row in branch_evaluations
    }
    path_index = {path: index for index, path in enumerate(public_paths)}
    for name, selected_path in actor["acquisition_policies"].items():
        if selected_path not in branch_by_path:
            raise ValueError(f"policy {name} selected a non-menu path")
        outcome = branch_eval_by_index[path_index[selected_path]]
        policies[name] = {
            "selected_candidate_index": path_index[selected_path],
            "selected_path_sha256": object_sha256(selected_path),
            "real": dict(outcome["real"]),
            "neutral": dict(outcome["neutral"]),
        }

    best_real_mass = max(
        row["real"]["canonical_probability_mass"] for row in branch_evaluations
    )
    best_neutral_mass = max(
        row["neutral"]["canonical_probability_mass"] for row in branch_evaluations
    )
    body = {
        "schema_version": EVALUATION_SCHEMA,
        "artifact_type": "protected_action_aware_candidate_branch_evaluation",
        "status": "completed",
        "task_id": task_id,
        "split": actor["split"],
        "repo": actor["repo"],
        "model_key": actor["model_key"],
        "actor_artifact_sha256": actor["artifact_sha256"],
        "actor_file_sha256": file_sha256(actor_path),
        "private_label_artifact_sha256": private["artifact_sha256"],
        "private_label_file_sha256": file_sha256(private_path),
        "initial": {
            "correct": initial_correct,
            "canonical_probability_mass": initial_mass,
        },
        "candidate_branches": branch_evaluations,
        "policies": policies,
        "oracle_diagnostics": {
            "any_real_single_file_branch_correct": any(
                row["real"]["correct"] for row in branch_evaluations
            ),
            "any_neutral_single_file_branch_correct": any(
                row["neutral"]["correct"] for row in branch_evaluations
            ),
            "best_real_canonical_probability_mass": best_real_mass,
            "best_neutral_canonical_probability_mass": best_neutral_mass,
            "real_minus_neutral_best_mass": best_real_mass - best_neutral_mass,
        },
        "canonical_path_disclosed_in_evaluation": False,
        "private_label_disclosed_to_actor": False,
        "test_accessed": False,
        "may_authorize_test": False,
    }
    directory = Path(output_root) / slug(str(actor["model_key"])) / slug(task_id)
    output_path = directory / "evaluation.json"
    if output_path.exists():
        if not resume:
            raise FileExistsError(output_path)
        existing = verify_sealed(json.loads(output_path.read_text()), schema=EVALUATION_SCHEMA)
        if (
            existing.get("actor_artifact_sha256") != actor["artifact_sha256"]
            or existing.get("private_label_artifact_sha256") != private["artifact_sha256"]
        ):
            raise RuntimeError("existing evaluation has a different sealed input")
        return existing
    result = write_sealed(output_path, body)
    print(
        json.dumps(
            {
                "task_id": task_id,
                "model": actor["model_key"],
                "initial_correct": initial_correct,
                "any_real_branch_correct": result["oracle_diagnostics"][
                    "any_real_single_file_branch_correct"
                ],
                "output": str(output_path),
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return result


def _accuracy(values: Sequence[bool]) -> float:
    return sum(bool(value) for value in values) / len(values) if values else math.nan


def _pearson(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    if len(xs) != len(ys) or len(xs) < 2:
        return None
    x_mean, y_mean = mean(xs), mean(ys)
    numerator = math.fsum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys))
    x_scale = math.sqrt(math.fsum((x - x_mean) ** 2 for x in xs))
    y_scale = math.sqrt(math.fsum((y - y_mean) ** 2 for y in ys))
    if x_scale == 0 or y_scale == 0:
        return None
    return numerator / (x_scale * y_scale)


def summarize(evaluations: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not evaluations:
        raise ValueError("no action-aware evaluations to summarize")
    model_keys = {str(row["model_key"]) for row in evaluations}
    splits = {str(row["split"]) for row in evaluations}
    if len(model_keys) != 1 or len(splits) != 1:
        raise ValueError("one summary must contain exactly one model and split")
    baseline = [bool(row["initial"]["correct"]) for row in evaluations]
    baseline_accuracy = _accuracy(baseline)
    policy_names = sorted(set.intersection(*(set(row["policies"]) for row in evaluations)))
    policies: dict[str, Any] = {}
    for name in policy_names:
        real = [bool(row["policies"][name]["real"]["correct"]) for row in evaluations]
        neutral = [
            bool(row["policies"][name]["neutral"]["correct"]) for row in evaluations
        ]
        policies[name] = {
            "n": len(evaluations),
            "baseline_accuracy": baseline_accuracy,
            "real_accuracy": _accuracy(real),
            "neutral_accuracy": _accuracy(neutral),
            "real_minus_baseline": _accuracy(real) - baseline_accuracy,
            "real_minus_neutral": _accuracy(real) - _accuracy(neutral),
            "recoveries_from_baseline_error": sum(
                (not before) and after for before, after in zip(baseline, real)
            ),
            "harms_from_baseline_correct": sum(
                before and (not after) for before, after in zip(baseline, real)
            ),
        }
    all_branches = [
        branch for row in evaluations for branch in row["candidate_branches"]
    ]
    initial_probabilities = [
        float(branch["initial_path_probability"]) for branch in all_branches
    ]
    real_values = [
        float(branch["real"]["canonical_probability_mass"])
        - float(branch["neutral"]["canonical_probability_mass"])
        for branch in all_branches
    ]
    gold_branches = [
        branch for branch in all_branches if branch["inspected_canonical_path"]
    ]
    distractor_branches = [
        branch for branch in all_branches if not branch["inspected_canonical_path"]
    ]
    oracle_real = [
        bool(row["oracle_diagnostics"]["any_real_single_file_branch_correct"])
        for row in evaluations
    ]
    oracle_neutral = [
        bool(row["oracle_diagnostics"]["any_neutral_single_file_branch_correct"])
        for row in evaluations
    ]
    return {
        "schema_version": SUMMARY_SCHEMA,
        "artifact_type": "action_aware_protected_aggregate",
        "status": "completed",
        "model_key": next(iter(model_keys)),
        "split": next(iter(splits)),
        "n_tasks": len(evaluations),
        "n_candidate_branches": len(all_branches),
        "baseline_accuracy": baseline_accuracy,
        "policies": policies,
        "oracle_single_file": {
            "real_any_correct_accuracy": _accuracy(oracle_real),
            "neutral_any_correct_accuracy": _accuracy(oracle_neutral),
            "real_minus_baseline_headroom": _accuracy(oracle_real) - baseline_accuracy,
            "real_minus_neutral_any_correct": _accuracy(oracle_real)
            - _accuracy(oracle_neutral),
        },
        "evidence_source_diagnostic": {
            "canonical_file_branch_real_accuracy": _accuracy(
                [bool(row["real"]["correct"]) for row in gold_branches]
            ),
            "canonical_file_branch_neutral_accuracy": _accuracy(
                [bool(row["neutral"]["correct"]) for row in gold_branches]
            ),
            "distractor_branch_real_accuracy": _accuracy(
                [bool(row["real"]["correct"]) for row in distractor_branches]
            ),
            "distractor_branch_neutral_accuracy": _accuracy(
                [bool(row["neutral"]["correct"]) for row in distractor_branches]
            ),
        },
        "initial_logit_probability_vs_real_evidence_value_pearson": _pearson(
            initial_probabilities, real_values
        ),
        "evaluation_artifact_sha256s": sorted(
            str(row["artifact_sha256"]) for row in evaluations
        ),
        "test_accessed": False,
    }


def _load_evaluations(
    root: Path,
    *,
    model: str | None,
    split: str | None,
    task_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(Path(root).rglob("evaluation.json")):
        try:
            payload = verify_sealed(json.loads(path.read_text()), schema=EVALUATION_SCHEMA)
        except (OSError, ValueError, json.JSONDecodeError):
            continue
        if model is not None and payload.get("model_key") != model:
            continue
        if split is not None and payload.get("split") != split:
            continue
        if task_ids is not None and payload.get("task_id") not in task_ids:
            continue
        rows.append(payload)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    evaluate = subparsers.add_parser("evaluate")
    evaluate.add_argument("--actor-path", type=Path, action="append")
    evaluate.add_argument("--actor-root", type=Path)
    evaluate.add_argument("--private-root", type=Path, default=DEFAULT_PRIVATE_ROOT)
    evaluate.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    evaluate.add_argument("--resume", action="store_true")
    aggregate = subparsers.add_parser("summarize")
    aggregate.add_argument("--evaluation-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    aggregate.add_argument("--model", required=True)
    aggregate.add_argument("--split", required=True, choices=("fit", "dev"))
    aggregate.add_argument("--task-id", action="append")
    aggregate.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if args.command == "evaluate":
        paths = list(args.actor_path or [])
        if args.actor_root is not None:
            paths.extend(sorted(args.actor_root.rglob("actor_action_branches.json")))
        unique_paths = sorted({Path(path).resolve() for path in paths})
        if not unique_paths:
            raise ValueError("no action-aware actor artifacts supplied")
        for path in unique_paths:
            evaluate_actor(
                path,
                private_root=args.private_root,
                output_root=args.output_root,
                resume=args.resume,
            )
        return
    rows = _load_evaluations(
        args.evaluation_root,
        model=args.model,
        split=args.split,
        task_ids=set(args.task_id) if args.task_id else None,
    )
    body = summarize(rows)
    result = write_sealed(args.output, body)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
