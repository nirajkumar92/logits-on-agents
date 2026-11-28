#!/usr/bin/env python3
"""Audit an apparently flat LCPL paired-branch result.

The formal selector reports binary correctness.  A completely flat selector
can therefore hide either (a) a genuine absence of model movement, (b) changes
between two wrong paths, or (c) probability shifts that do not cross the
top-choice boundary.  This module reads the sealed actor/evaluator pairs and
reports all three levels without modifying any formal artifact.

The evaluator intentionally does not disclose the canonical path.  For this
DEV-only audit we recover it by matching the evaluator's canonical probability
mass against the actor's independently stored path probabilities in the
initial, evidence, and placebo branches.  The recovered path is used only for
the explicitly diagnostic generated-note branches, which were not part of the
frozen primary endpoint.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, median
from typing import Any, Iterable, Mapping, Sequence


def _read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return payload


def _l1(left: Mapping[str, float], right: Mapping[str, float]) -> float:
    if set(left) != set(right):
        raise ValueError("probability vectors have different path supports")
    return sum(abs(float(left[key]) - float(right[key])) for key in left)


def _summary(values: Sequence[float]) -> dict[str, float | None]:
    if not values:
        return {"minimum": None, "median": None, "mean": None, "maximum": None}
    return {
        "minimum": min(values),
        "median": median(values),
        "mean": mean(values),
        "maximum": max(values),
    }


def _canonical_path(actor: Mapping[str, Any], evaluation: Mapping[str, Any]) -> tuple[str, float, float]:
    """Recover the undisclosed canonical path from three probability receipts."""

    actor_keys = {
        "initial_no_retrieval": "initial_decision",
        "evidence": "evidence_decision",
        "placebo": "placebo_decision",
    }
    supports = [
        set(actor[actor_key]["path_probabilities"])
        for actor_key in actor_keys.values()
    ]
    if not supports or any(support != supports[0] for support in supports[1:]):
        raise ValueError("branch path supports differ")

    errors: list[tuple[float, str]] = []
    for path in supports[0]:
        error = 0.0
        for evaluator_key, actor_key in actor_keys.items():
            expected = float(
                evaluation["branches"][evaluator_key]["canonical_probability_mass"]
            )
            observed = float(actor[actor_key]["path_probabilities"][path])
            error += abs(expected - observed)
        errors.append((error, path))
    errors.sort()
    best_error, best_path = errors[0]
    runner_up_error = errors[1][0] if len(errors) > 1 else math.inf
    if best_error > 1e-9 or runner_up_error - best_error < 1e-12:
        raise ValueError(
            "canonical probability receipts do not identify one path: "
            f"best={best_error}, runner_up={runner_up_error}"
        )
    return best_path, best_error, runner_up_error


def _correct(decision: Mapping[str, Any], canonical_path: str) -> int:
    return int(str(decision["choice_path"]) == canonical_path)


def _iter_pairs(run_root: Path, evaluation_root: Path) -> Iterable[tuple[Path, Path]]:
    actors = sorted(run_root.rglob("actor_pair.json"))
    if not actors:
        raise FileNotFoundError(f"no actor_pair.json files below {run_root}")
    for actor_path in actors:
        relative = actor_path.relative_to(run_root)
        evaluation_path = evaluation_root / relative.parent / "evaluation.json"
        if not evaluation_path.is_file():
            raise FileNotFoundError(f"missing evaluator pair for {actor_path}")
        yield actor_path, evaluation_path


def audit(run_root: Path, evaluation_root: Path, *, split: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    for actor_path, evaluation_path in _iter_pairs(run_root, evaluation_root):
        actor = _read_json(actor_path)
        evaluation = _read_json(evaluation_path)
        if actor.get("split") != split or evaluation.get("split") != split:
            continue
        if actor.get("task_id") != evaluation.get("task_id"):
            raise ValueError(f"task mismatch: {actor_path}")
        if actor.get("artifact_sha256") != evaluation.get("actor_pair_artifact_sha256"):
            raise ValueError(f"actor/evaluator artifact mismatch: {actor_path}")

        canonical_path, canonical_error, runner_up_error = _canonical_path(actor, evaluation)
        initial = actor["initial_decision"]
        evidence = actor["evidence_decision"]
        placebo = actor["placebo_decision"]
        evidence_note = actor["evidence_note_conditioned_decision"]
        placebo_note = actor["placebo_note_conditioned_decision"]

        initial_correct = _correct(initial, canonical_path)
        evidence_correct = _correct(evidence, canonical_path)
        placebo_correct = _correct(placebo, canonical_path)
        if initial_correct != int(evaluation["branches"]["initial_no_retrieval"]["correct"]):
            raise ValueError(f"initial correctness mismatch: {actor_path}")
        if evidence_correct != int(evaluation["branches"]["evidence"]["correct"]):
            raise ValueError(f"evidence correctness mismatch: {actor_path}")
        if placebo_correct != int(evaluation["branches"]["placebo"]["correct"]):
            raise ValueError(f"placebo correctness mismatch: {actor_path}")

        receipts = actor["primary_token_matched_receipts"]
        counts_matched = all(
            int(receipt["real_prompt_token_count"])
            == int(receipt["masked_prompt_token_count"])
            for receipt in receipts
        )
        prompts_distinct = all(
            receipt["real_prompt_sha256"] != receipt["masked_prompt_sha256"]
            for receipt in receipts
        )
        evidence_text = str(actor["evidence"]["output"])
        initial_path = str(initial["choice_path"])
        initial_note_text = str(actor["initial_note"]["raw_text"])
        diagnostic_prompt_compute = actor["paired_contract"][
            "diagnostic_character_mask_note_prompt_compute"
        ]

        row = {
            "task_id": actor["task_id"],
            "repo": actor["repo"],
            "canonical_path": canonical_path,
            "canonical_match_error": canonical_error,
            "canonical_runner_up_error": runner_up_error,
            "initial_path": initial_path,
            "evidence_path": str(evidence["choice_path"]),
            "placebo_path": str(placebo["choice_path"]),
            "evidence_note_path": str(evidence_note["choice_path"]),
            "placebo_note_path": str(placebo_note["choice_path"]),
            "initial_correct": initial_correct,
            "evidence_correct": evidence_correct,
            "placebo_correct": placebo_correct,
            "evidence_note_correct": _correct(evidence_note, canonical_path),
            "placebo_note_correct": _correct(placebo_note, canonical_path),
            "evidence_choice_changed": int(evidence["choice_path"] != initial["choice_path"]),
            "placebo_choice_changed": int(placebo["choice_path"] != initial["choice_path"]),
            "evidence_placebo_choices_differ": int(evidence["choice_path"] != placebo["choice_path"]),
            "evidence_note_choice_changed": int(evidence_note["choice_path"] != initial["choice_path"]),
            "placebo_note_choice_changed": int(placebo_note["choice_path"] != initial["choice_path"]),
            "evidence_note_placebo_note_choices_differ": int(evidence_note["choice_path"] != placebo_note["choice_path"]),
            "evidence_placebo_notes_identical": int(
                str(actor["evidence_note"]["raw_text"])
                == str(actor["placebo_note"]["raw_text"])
            ),
            "l1_evidence_vs_initial": _l1(evidence["path_probabilities"], initial["path_probabilities"]),
            "l1_placebo_vs_initial": _l1(placebo["path_probabilities"], initial["path_probabilities"]),
            "l1_evidence_vs_placebo": _l1(evidence["path_probabilities"], placebo["path_probabilities"]),
            "initial_max_probability": float(initial["max_candidate_probability"]),
            "initial_top1_top2_margin": float(initial["top1_top2_probability_margin"]),
            "evidence_gold_mass_delta": float(evaluation["evidence_gold_mass_delta_vs_initial"]),
            "evidence_gold_mass_increment_over_placebo": float(evaluation["evidence_gold_mass_increment_over_placebo"]),
            "initial_note_names_initial_path": int(initial_path in initial_note_text),
            "evidence_window_matches_initial_path": int(str(actor["evidence"]["window"]["path"]) == initial_path),
            "evidence_character_count": len(evidence_text),
            "real_differing_span_token_count": int(receipts[0]["neutral_mask_receipt"]["real_differing_span_token_count"]),
            "primary_prompt_counts_matched": int(counts_matched),
            "primary_prompts_distinct": int(prompts_distinct),
            "primary_branch_note_generation_used": int(bool(actor["paired_contract"]["primary_branch_note_generation_used"])),
            "diagnostic_note_prompt_token_difference": int(
                diagnostic_prompt_compute["absolute_prompt_token_difference"]
            ),
            "diagnostic_note_prompt_smaller_to_larger_ratio": float(
                diagnostic_prompt_compute["smaller_to_larger_prompt_token_ratio"]
            ),
            "actor_path": str(actor_path),
            "evaluation_path": str(evaluation_path),
        }
        rows.append(row)

    if not rows:
        raise ValueError(f"no {split} pairs found")

    def total(key: str) -> int:
        return sum(int(row[key]) for row in rows)

    initial_correct_count = total("initial_correct")
    evidence_correct_count = total("evidence_correct")
    placebo_correct_count = total("placebo_correct")
    evidence_note_correct_count = total("evidence_note_correct")
    placebo_note_correct_count = total("placebo_note_correct")
    summary: dict[str, Any] = {
        "artifact_type": "diagnostic_flat_paired_branch_audit",
        "formal_artifacts_modified": False,
        "split": split,
        "issue_count": len(rows),
        "primary_direct_rescoring": {
            "initial_correct_count": initial_correct_count,
            "evidence_correct_count": evidence_correct_count,
            "placebo_correct_count": placebo_correct_count,
            "evidence_recovery_count": sum(
                row["initial_correct"] == 0 and row["evidence_correct"] == 1
                for row in rows
            ),
            "evidence_harm_count": sum(
                row["initial_correct"] == 1 and row["evidence_correct"] == 0
                for row in rows
            ),
            "evidence_choice_changed_count": total("evidence_choice_changed"),
            "placebo_choice_changed_count": total("placebo_choice_changed"),
            "evidence_placebo_choices_differ_count": total("evidence_placebo_choices_differ"),
            "l1_evidence_vs_initial": _summary([row["l1_evidence_vs_initial"] for row in rows]),
            "l1_placebo_vs_initial": _summary([row["l1_placebo_vs_initial"] for row in rows]),
            "l1_evidence_vs_placebo": _summary([row["l1_evidence_vs_placebo"] for row in rows]),
            "evidence_gold_mass_delta": _summary([row["evidence_gold_mass_delta"] for row in rows]),
            "evidence_gold_mass_delta_sum": sum(row["evidence_gold_mass_delta"] for row in rows),
            "evidence_gold_mass_increment_over_placebo": _summary(
                [row["evidence_gold_mass_increment_over_placebo"] for row in rows]
            ),
            "evidence_gold_mass_increment_over_placebo_sum": sum(
                row["evidence_gold_mass_increment_over_placebo"] for row in rows
            ),
        },
        "generated_reconsideration_note_diagnostic": {
            "not_the_frozen_primary_endpoint": True,
            "real_evidence_correct_count": evidence_note_correct_count,
            "masked_placebo_correct_count": placebo_note_correct_count,
            "real_evidence_recovery_count": sum(
                row["initial_correct"] == 0 and row["evidence_note_correct"] == 1
                for row in rows
            ),
            "real_evidence_harm_count": sum(
                row["initial_correct"] == 1 and row["evidence_note_correct"] == 0
                for row in rows
            ),
            "real_evidence_choice_changed_count": total("evidence_note_choice_changed"),
            "masked_placebo_choice_changed_count": total("placebo_note_choice_changed"),
            "real_and_placebo_choices_differ_count": total(
                "evidence_note_placebo_note_choices_differ"
            ),
            "real_and_placebo_notes_identical_count": total(
                "evidence_placebo_notes_identical"
            ),
            "prompt_token_difference": _summary(
                [float(row["diagnostic_note_prompt_token_difference"]) for row in rows]
            ),
            "smaller_to_larger_prompt_token_ratio": _summary(
                [row["diagnostic_note_prompt_smaller_to_larger_ratio"] for row in rows]
            ),
        },
        "integrity_and_anchoring": {
            "all_real_evidence_nonempty": all(row["evidence_character_count"] > 0 for row in rows),
            "all_real_masked_prompts_distinct": all(row["primary_prompts_distinct"] for row in rows),
            "all_primary_prompt_token_counts_matched": all(row["primary_prompt_counts_matched"] for row in rows),
            "all_evidence_windows_match_initial_choice": all(row["evidence_window_matches_initial_path"] for row in rows),
            "initial_note_names_initial_path_count": total("initial_note_names_initial_path"),
            "primary_branch_note_generation_used_count": total("primary_branch_note_generation_used"),
            "initial_max_probability": _summary([row["initial_max_probability"] for row in rows]),
            "initial_top1_top2_margin": _summary([row["initial_top1_top2_margin"] for row in rows]),
            "evidence_character_count": _summary([float(row["evidence_character_count"]) for row in rows]),
            "real_differing_span_token_count": _summary([float(row["real_differing_span_token_count"]) for row in rows]),
        },
    }
    return summary, rows


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--evaluation-root", type=Path, required=True)
    parser.add_argument("--split", choices=("fit", "dev"), default="dev")
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    args = parser.parse_args()

    summary, rows = audit(args.run_root, args.evaluation_root, split=args.split)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    _write_csv(args.output_csv, rows)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
