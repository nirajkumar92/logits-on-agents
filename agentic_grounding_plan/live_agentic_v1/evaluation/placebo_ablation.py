#!/usr/bin/env python3
"""Protected scoring for diagnostic placebo-ablation actor artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping

from ..core.artifacts import file_sha256, object_sha256, slug, verify_sealed, write_sealed
from ..runtime.formal_runner import PAIR_SCHEMA
from ..runtime.placebo_ablation_runner import SCHEMA_VERSION as ACTOR_SCHEMA


PACKAGE_ROOT = Path(__file__).resolve().parent.parent
SCHEMA_VERSION = "lcpl-placebo-ablation-evaluation-v1"
PRIVATE_LABEL_SCHEMA = "private-decision-menu-localization-v2"
DEFAULT_ACTOR_ROOT = PACKAGE_ROOT / "runs" / "lcpl_rank_matched_v4_modular"
DEFAULT_ABLATION_ROOT = PACKAGE_ROOT / "runs" / "lcpl_placebo_ablation_v1"
DEFAULT_PRIVATE_ROOT = (
    PACKAGE_ROOT / "protected_evaluator" / "lcpl_fit_dev_rank_matched_v1"
)
DEFAULT_OUTPUT_ROOT = (
    PACKAGE_ROOT
    / "protected_evaluator"
    / "lcpl_placebo_ablation_v1"
    / "evaluations"
)


def _index_actors(root: Path) -> dict[str, dict[str, Any]]:
    indexed: dict[str, dict[str, Any]] = {}
    for path in sorted(Path(root).rglob("actor_pair.json")):
        raw = json.loads(path.read_text())
        payload = verify_sealed(raw, schema=PAIR_SCHEMA)
        artifact = str(payload["artifact_sha256"])
        if artifact in indexed:
            raise ValueError("duplicate actor artifact hash")
        indexed[artifact] = {
            "path": str(path.resolve()),
            "file_sha256": file_sha256(path),
            "artifact": payload,
        }
    return indexed


def _score_decision(
    decision: Mapping[str, Any],
    *,
    canonical_path: str,
    candidate_paths: set[str],
) -> dict[str, Any]:
    choice = str(decision.get("choice_path", ""))
    probabilities = decision.get("path_probabilities")
    if (
        choice not in candidate_paths
        or not isinstance(probabilities, Mapping)
        or set(str(path) for path in probabilities) != candidate_paths
    ):
        raise ValueError("ablation decision does not score the sealed candidate set")
    mass = float(probabilities[canonical_path])
    if not 0.0 <= mass <= 1.0:
        raise ValueError("canonical probability mass is outside [0,1]")
    return {
        "correct": choice == canonical_path,
        "canonical_probability_mass": mass,
    }


def evaluate_one(
    *,
    ablation_path: Path,
    actors: Mapping[str, Mapping[str, Any]],
    private_root: Path,
    output_root: Path,
    resume: bool,
) -> dict[str, Any]:
    ablation = verify_sealed(
        json.loads(Path(ablation_path).read_text()), schema=ACTOR_SCHEMA
    )
    actor_hash = str(ablation["source_actor_artifact_sha256"])
    if actor_hash not in actors:
        raise ValueError("placebo ablation references an unknown actor")
    actor_record = actors[actor_hash]
    actor = actor_record["artifact"]
    expected = {
        "task_id": actor["task_id"],
        "split": actor["split"],
        "repo": actor["repo"],
        "model_key": actor["model_key"],
        "source_actor_file_sha256": actor_record["file_sha256"],
    }
    mismatches = [
        key for key, value in expected.items() if ablation.get(key) != value
    ]
    if mismatches:
        raise ValueError(f"ablation/actor mismatch: {mismatches}")
    label_path = Path(private_root) / actor["task_id"] / "private_localization.json"
    label = verify_sealed(
        json.loads(label_path.read_text()), schema=PRIVATE_LABEL_SCHEMA
    )
    if (
        label.get("task_id") != actor["task_id"]
        or label.get("public_menu_artifact_sha256")
        != actor["public_menu"]["artifact_sha256"]
    ):
        raise ValueError("private localization does not match the actor menu")
    canonical = str(label["canonical_gold_path"])
    candidate_paths = {
        str(row["path"]) for row in actor["public_menu"]["candidates"]
    }
    if canonical not in candidate_paths:
        raise ValueError("canonical path is absent from actor candidate set")
    branches = {
        "initial_no_retrieval": _score_decision(
            actor["initial_decision"],
            canonical_path=canonical,
            candidate_paths=candidate_paths,
        ),
        "real_evidence": _score_decision(
            actor["evidence_decision"],
            canonical_path=canonical,
            candidate_paths=candidate_paths,
        ),
        "original_neutral_placebo": _score_decision(
            actor["placebo_decision"],
            canonical_path=canonical,
            candidate_paths=candidate_paths,
        ),
    }
    controls: dict[str, Any] = {}
    for control_id, row in sorted(ablation["control_decisions"].items()):
        controls[control_id] = {
            "control_spec": row["control_spec"],
            "outcome": _score_decision(
                row["decision"],
                canonical_path=canonical,
                candidate_paths=candidate_paths,
            ),
        }
    body = {
        "schema_version": SCHEMA_VERSION,
        "artifact_type": "protected_placebo_ablation_evaluation",
        "status": "completed",
        "diagnostic_only": True,
        "task_id": actor["task_id"],
        "split": actor["split"],
        "repo": actor["repo"],
        "model_key": actor["model_key"],
        "source_actor_artifact_sha256": actor_hash,
        "source_actor_file_sha256": actor_record["file_sha256"],
        "ablation_actor_artifact_sha256": ablation["artifact_sha256"],
        "ablation_actor_file_sha256": file_sha256(ablation_path),
        "private_label_artifact_sha256": label["artifact_sha256"],
        "canonical_path_disclosed_in_evaluation": False,
        "private_label_disclosed_to_actor": False,
        "branches": branches,
        "controls": controls,
        "test_accessed": False,
        "may_authorize_test": False,
    }
    output = (
        Path(output_root)
        / slug(str(actor["model_key"]))
        / slug(str(actor["task_id"]))
        / "evaluation.json"
    )
    if output.exists():
        if not resume:
            raise FileExistsError(output)
        existing = verify_sealed(json.loads(output.read_text()), schema=SCHEMA_VERSION)
        expected_identity = {
            "source_actor_artifact_sha256": actor_hash,
            "ablation_actor_artifact_sha256": ablation["artifact_sha256"],
            "private_label_artifact_sha256": label["artifact_sha256"],
        }
        if any(existing.get(key) != value for key, value in expected_identity.items()):
            raise RuntimeError("existing ablation evaluation has different inputs")
        return existing
    return write_sealed(output, body)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ablation-root", type=Path, default=DEFAULT_ABLATION_ROOT)
    parser.add_argument("--actor-root", type=Path, default=DEFAULT_ACTOR_ROOT)
    parser.add_argument("--private-root", type=Path, default=DEFAULT_PRIVATE_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--model", default="gemma3-1b")
    parser.add_argument("--split", choices=("fit", "dev"), default="dev")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    actors = _index_actors(args.actor_root)
    paths = []
    for path in sorted(Path(args.ablation_root).rglob("placebo_controls.json")):
        raw = json.loads(path.read_text())
        if raw.get("model_key") == args.model and raw.get("split") == args.split:
            paths.append(path)
    if not paths:
        raise FileNotFoundError("no completed placebo-ablation actor artifacts")
    for path in paths:
        result = evaluate_one(
            ablation_path=path,
            actors=actors,
            private_root=args.private_root,
            output_root=args.output_root,
            resume=args.resume,
        )
        print(
            json.dumps(
                {
                    "task_id": result["task_id"],
                    "status": result["status"],
                    "artifact_sha256": result["artifact_sha256"],
                },
                sort_keys=True,
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
