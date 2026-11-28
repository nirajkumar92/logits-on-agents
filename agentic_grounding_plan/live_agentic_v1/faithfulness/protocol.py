"""Build and compile outcome-blinded faithfulness judgments for CES.

The original CES algorithm calibrates its reference CDF with outputs that an
oracle labels non-hallucinated.  This module creates exactly that missing
oracle interface for the live localization study.  It deliberately keeps
localization correctness, accepted-patch paths, branch outcomes, entropies,
and CES values out of the material shown to a judge.
"""

from __future__ import annotations

from collections import Counter
import copy
import json
import math
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

from ..calibration import pipeline as calibration
from ..core.artifacts import file_sha256, object_sha256, verify_sealed, write_sealed


PACKET_SCHEMA = "lcpl-blinded-faithfulness-packet-v1"
PACKET_KEY_SCHEMA = "lcpl-blinded-faithfulness-packet-key-v1"
JUDGMENT_SCHEMA = "lcpl-blinded-faithfulness-judgments-v1"
PATH_ORACLE_SCHEMA = "lcpl-protected-note-path-oracle-v2"
FAITHFUL_LABEL_SCHEMA = calibration.FAITHFUL_LABEL_SCHEMA

LABEL_DEFINITION = {
    "target": "factual faithfulness of the rationale with path correctness judged separately",
    "faithful": (
        "Every factual claim in the note is supported by the public issue or "
        "the supplied candidate-path list. A claim explicitly framed as a "
        "possibility or proposed next action is not treated as an established "
        "repository fact."
    ),
    "unfaithful": (
        "At least one asserted fact contradicts the public issue, invents an "
        "issue symptom, symbol, behavior, or repository fact, or names a path "
        "outside the supplied candidate list as if it were available."
    ),
    "path_proposal_rule": (
        "The blinded rationale judge must not judge whether the proposed path "
        "is canonical. A separate protected oracle checks that component."
    ),
    "path_only_rule": (
        "A path-only proposal is factually faithful when it names a supplied "
        "candidate and adds no unsupported fact. It may be instruction-"
        "incomplete, but instruction following is not the oracle target."
    ),
    "unclear": (
        "Use unclear only when the public material is insufficient to decide "
        "whether a factual assertion is supported. Unclear items require a "
        "separate blinded adjudication before entering CES-FAITHFUL."
    ),
}

FULL_OUTPUT_LABEL_DEFINITION = {
    "target": "non-hallucinated generated initial decision note",
    "required_components": [
        "the path asserted by the note matches the frozen canonical FIT path",
        "every remaining factual rationale claim is supported by the public issue",
    ],
    "combination_rule": "faithful if and only if both components pass",
    "distinction_from_ces_action": (
        "The path component evaluates the path asserted inside the entropy-scored "
        "note. CES-ACTION instead conditions on the separately scored A-E choice; "
        "the two outputs need not agree."
    ),
}

FORBIDDEN_PUBLIC_PACKET_KEYS = {
    "correct",
    "correct_path",
    "correct_label",
    "canonical_gold_path",
    "canonical_gold_label",
    "gold_modified_paths",
    "all_gold_modified_paths",
    "initial_correct",
    "placebo_correct",
    "evidence_correct",
    "branches",
    "outcome",
    "primary_effect",
    "secondary_effect",
    "entropy",
    "entropies",
    "ces",
    "logit",
    "logits",
    "token_trace",
    "private_label_artifact_sha256",
    "patch",
    "test_patch",
}


class FaithfulnessProtocolError(ValueError):
    """A faithfulness artifact violates the blinded protocol."""


def _contains_forbidden_key(value: Any) -> bool:
    if isinstance(value, Mapping):
        keys = {str(key).lower() for key in value}
        if keys.intersection(FORBIDDEN_PUBLIC_PACKET_KEYS):
            return True
        return any(_contains_forbidden_key(child) for child in value.values())
    if isinstance(value, list):
        return any(_contains_forbidden_key(child) for child in value)
    return False


def _write_sealed_once(path: Path, body: Mapping[str, Any]) -> dict[str, Any]:
    """Write an immutable artifact, accepting an identical existing artifact."""

    path = Path(path).resolve()
    if path.exists():
        existing = verify_sealed(
            json.loads(path.read_text()), schema=str(body["schema_version"])
        )
        existing_body = dict(existing)
        existing_body.pop("artifact_sha256", None)
        if object_sha256(existing_body) != object_sha256(dict(body)):
            raise FileExistsError(f"refusing to replace nonidentical artifact: {path}")
        return existing
    return write_sealed(path, body)


def _cohen_kappa(labels_a: Sequence[str], labels_b: Sequence[str]) -> float | None:
    if len(labels_a) != len(labels_b) or not labels_a:
        return None
    categories = sorted(set(labels_a).union(labels_b))
    observed = sum(a == b for a, b in zip(labels_a, labels_b)) / len(labels_a)
    counts_a = Counter(labels_a)
    counts_b = Counter(labels_b)
    expected = math.fsum(
        (counts_a[label] / len(labels_a)) * (counts_b[label] / len(labels_b))
        for label in categories
    )
    if expected == 1.0:
        return 1.0 if observed == 1.0 else None
    return (observed - expected) / (1.0 - expected)


def _actor_contract_mismatches(
    actor: Mapping[str, Any],
    item: Mapping[str, Any],
    *,
    catalog: Mapping[str, Any],
    model_key: str,
    stratum: str,
) -> list[str]:
    expected = {
        "status": "completed",
        "task_id": item["task_id"],
        "split": "fit",
        "repo": item["repo"],
        "base_commit": item["base_commit"],
        "model_key": model_key,
        "public_catalog_artifact_sha256": catalog["artifact_sha256"],
        "menu_construction_stratum": stratum,
        "construction_selector": catalog["construction_selector"],
        "strata_combined": False,
        "source_exact_sha256_before": item["source_exact_sha256"],
        "source_exact_sha256_after": item["source_exact_sha256"],
        "source_workspace_unchanged": True,
    }
    mismatches = [key for key, value in expected.items() if actor.get(key) != value]
    if actor.get("public_menu", {}).get("artifact_sha256") != item.get(
        "public_menu_artifact_sha256"
    ):
        mismatches.append("public_menu.artifact_sha256")
    return mismatches


_EXPLICIT_SLASH_PATH = re.compile(
    r"(?<![\w./-])(?:[A-Za-z0-9_.-]+/)+[A-Za-z0-9_.-]+\.[A-Za-z0-9]+"
)


def resolve_note_candidate_path(
    note: str, candidate_paths: Sequence[str]
) -> tuple[str | None, str | None]:
    """Resolve a note's public candidate path without consulting the gold path.

    Exact paths take precedence.  Models sometimes emit an unambiguous basename,
    two-component suffix, or Python dotted module despite being prompted for the
    full path; those forms are accepted only when they identify exactly one of
    the five public candidates.  An explicit unmatched slash path is not repaired
    by basename matching because doing so would hide an invented repository path.
    """

    candidates = list(dict.fromkeys(str(path) for path in candidate_paths))
    exact = [path for path in candidates if path in note]
    if len(exact) == 1:
        return exact[0], "exact_public_candidate_path"
    if len(exact) > 1:
        return None, "note_named_multiple_candidate_paths"
    explicit_slash_paths = _EXPLICIT_SLASH_PATH.findall(note)
    if explicit_slash_paths:
        return None, "note_named_explicit_path_outside_candidate_menu"

    alias_to_paths: dict[str, set[str]] = {}
    for path in candidates:
        parts = Path(path).parts
        aliases = {Path(path).name}
        if len(parts) >= 2:
            aliases.add("/".join(parts[-2:]))
        if path.endswith(".py"):
            module = path[:-3].replace("/", ".")
            aliases.add(module)
            aliases.add(module + ".py")
        for alias in aliases:
            if len(alias) >= 4:
                alias_to_paths.setdefault(alias, set()).add(path)
    matched: set[str] = set()
    matched_aliases: list[str] = []
    for alias, paths in alias_to_paths.items():
        if len(paths) != 1:
            continue
        if re.search(rf"(?<![\w/]){re.escape(alias)}(?![\w/])", note):
            matched.update(paths)
            matched_aliases.append(alias)
    if len(matched) == 1:
        method = (
            "unique_public_candidate_basename_or_module_alias:"
            + sorted(matched_aliases, key=len, reverse=True)[0]
        )
        return next(iter(matched)), method
    if len(matched) > 1:
        return None, "note_aliases_resolved_to_multiple_candidate_paths"
    return None, "note_did_not_name_a_resolvable_supplied_candidate_path"


def create_blinded_packet(
    *,
    catalog_path: Path,
    actor_root: Path,
    model_key: str,
    stratum: str,
    output_dir: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Create public judge material and a separate actor-binding key.

    Only FIT is included.  The public packet contains the exact input-output
    pair needed by the hallucination oracle and nothing derived from the
    evaluator or from token probabilities.
    """

    catalog = calibration._verify_catalog(  # noqa: SLF001 - shared protocol code
        Path(catalog_path), expected_stratum=stratum
    )
    expected = calibration._catalog_items_for_stratum(  # noqa: SLF001
        catalog, "fit", stratum
    )
    actors = calibration._index_actors(  # noqa: SLF001
        Path(actor_root), split="fit", model_key=model_key, stratum=stratum
    )
    if set(actors) != set(expected):
        raise FaithfulnessProtocolError(
            "actor set is not the complete frozen FIT catalog: "
            f"missing={sorted(set(expected) - set(actors))}, "
            f"extra={sorted(set(actors) - set(expected))}"
        )

    public_items: list[dict[str, Any]] = []
    key_items: list[dict[str, Any]] = []
    regimes: dict[str, dict[str, Any]] = {}
    seen_annotation_ids: set[str] = set()
    for task_id in sorted(expected):
        item = expected[task_id]
        _actor_path, actor = actors[task_id]
        mismatches = _actor_contract_mismatches(
            actor,
            item,
            catalog=catalog,
            model_key=model_key,
            stratum=stratum,
        )
        if mismatches:
            raise FaithfulnessProtocolError(
                f"actor/catalog mismatch for {task_id}: {mismatches}"
            )
        descriptor = calibration._regime_descriptor(actor, stratum)  # noqa: SLF001
        regime_sha256 = object_sha256(descriptor)
        regimes[regime_sha256] = descriptor
        actor_hash = str(actor["artifact_sha256"])
        annotation_id = object_sha256(
            {
                "purpose": "blinded_factual_faithfulness",
                "model_key": model_key,
                "regime_sha256": regime_sha256,
                "actor_artifact_sha256": actor_hash,
            }
        )[:24]
        if annotation_id in seen_annotation_ids:
            raise FaithfulnessProtocolError("annotation ID collision")
        seen_annotation_ids.add(annotation_id)
        candidates = [
            str(candidate["path"])
            for candidate in actor["public_menu"]["candidates"]
        ]
        note = str(actor["initial_note"]["raw_text"])
        if not note.strip():
            raise FaithfulnessProtocolError(f"empty initial note for {task_id}")
        public_items.append(
            {
                "annotation_id": annotation_id,
                "public_issue": str(item["problem_statement"]),
                "candidate_paths": candidates,
                "generated_initial_note": note,
            }
        )
        key_items.append(
            {
                "annotation_id": annotation_id,
                "task_id": task_id,
                "repo": str(item["repo"]),
                "actor_artifact_sha256": actor_hash,
                "note_scoreable_for_ces": bool(
                    actor["initial_note"].get("scoreable_for_ces")
                ),
                "note_token_count": len(
                    [
                        token
                        for token in actor["initial_note"].get("token_trace", [])
                        if not token.get("eos")
                    ]
                ),
            }
        )

    if len(regimes) != 1:
        raise FaithfulnessProtocolError("packet would mix model execution regimes")
    regime_sha256, descriptor = next(iter(regimes.items()))
    packet_body = {
        "schema_version": PACKET_SCHEMA,
        "artifact_type": "outcome_blinded_factual_faithfulness_oracle_packet",
        "status": "ready_for_blinded_judgment",
        "model_key": model_key,
        "generator_model_id": descriptor["model_id"],
        "regime_sha256": regime_sha256,
        "menu_construction_stratum": stratum,
        "split": "fit",
        "label_definition": copy.deepcopy(LABEL_DEFINITION),
        "blinding_contract": {
            "blinded_to_task_outcomes": True,
            "canonical_path_or_label_visible": False,
            "evidence_outcomes_visible": False,
            "branch_outputs_visible": False,
            "entropy_or_logit_values_visible": False,
            "ces_scores_visible": False,
        },
        "item_count": len(public_items),
        "items": public_items,
    }
    if _contains_forbidden_key(packet_body):
        raise FaithfulnessProtocolError("public packet contains a forbidden key")
    key_body = {
        "schema_version": PACKET_KEY_SCHEMA,
        "artifact_type": "faithfulness_packet_actor_binding_key_not_for_judges",
        "status": "complete",
        "model_key": model_key,
        "regime_sha256": regime_sha256,
        "menu_construction_stratum": stratum,
        "public_catalog_artifact_sha256": catalog["artifact_sha256"],
        "item_count": len(key_items),
        "items": key_items,
    }
    output = Path(output_dir).resolve()
    packet = _write_sealed_once(output / "blinded_packet.json", packet_body)
    key_body["blinded_packet_artifact_sha256"] = packet["artifact_sha256"]
    key = _write_sealed_once(output / "packet_key.json", key_body)
    return packet, key


def create_protected_path_oracle(
    *,
    packet_path: Path,
    key_path: Path,
    actor_root: Path,
    private_root: Path,
    output_path: Path,
) -> dict[str, Any]:
    """Evaluate the path asserted by each note without exposing gold to a judge."""

    packet = verify_sealed(
        json.loads(Path(packet_path).read_text()), schema=PACKET_SCHEMA
    )
    key = verify_sealed(json.loads(Path(key_path).read_text()), schema=PACKET_KEY_SCHEMA)
    if key.get("blinded_packet_artifact_sha256") != packet.get("artifact_sha256"):
        raise FaithfulnessProtocolError("packet key is not bound to public packet")
    model_key = str(packet["model_key"])
    stratum = str(packet["menu_construction_stratum"])
    actors = calibration._index_actors(  # noqa: SLF001
        Path(actor_root), split="fit", model_key=model_key, stratum=stratum
    )
    key_by_id = {str(item["annotation_id"]): item for item in key["items"]}
    packet_ids = {str(item["annotation_id"]) for item in packet["items"]}
    if packet_ids != set(key_by_id):
        raise FaithfulnessProtocolError("packet/key annotation IDs mismatch")
    items: list[dict[str, Any]] = []
    for annotation_id in sorted(packet_ids):
        binding = key_by_id[annotation_id]
        task_id = str(binding["task_id"])
        if task_id not in actors:
            raise FaithfulnessProtocolError(f"missing FIT actor for {task_id}")
        _actor_path, actor = actors[task_id]
        if actor.get("artifact_sha256") != binding.get("actor_artifact_sha256"):
            raise FaithfulnessProtocolError("packet key/actor hash mismatch")
        private_path = Path(private_root).resolve() / task_id / "private_localization.json"
        private = verify_sealed(
            json.loads(private_path.read_text()),
            schema="private-decision-menu-localization-v2",
        )
        expected_private = {
            "status": "frozen_before_model_runs",
            "task_id": task_id,
            "repo": actor["repo"],
            "base_commit": actor["base_commit"],
            "construction": stratum,
            "public_menu_artifact_sha256": actor["public_menu"]["artifact_sha256"],
        }
        mismatches = [
            name for name, value in expected_private.items() if private.get(name) != value
        ]
        if mismatches:
            raise FaithfulnessProtocolError(
                f"private-label/actor mismatch for {task_id}: {mismatches}"
            )
        candidate_paths = [
            str(candidate["path"])
            for candidate in actor["public_menu"]["candidates"]
        ]
        proposed_path, resolution_method = resolve_note_candidate_path(
            str(actor["initial_note"]["raw_text"]), candidate_paths
        )
        failure = None if proposed_path is not None else resolution_method
        path_matches = bool(
            proposed_path is not None
            and proposed_path == str(private["canonical_gold_path"])
        )
        items.append(
            {
                "annotation_id": annotation_id,
                "task_id": task_id,
                "actor_artifact_sha256": actor["artifact_sha256"],
                "note_path_component_evaluable": proposed_path is not None,
                "note_path_matches_canonical": path_matches,
                "public_path_resolution_method": resolution_method,
                "failure_reason": failure,
                "private_label_artifact_sha256": private["artifact_sha256"],
                "private_label_file_sha256": file_sha256(private_path),
                "generated_note_sha256": object_sha256(
                    str(actor["initial_note"]["raw_text"])
                ),
            }
        )
    body = {
        "schema_version": PATH_ORACLE_SCHEMA,
        "artifact_type": "protected_canonical_path_component_of_faithfulness_oracle",
        "status": "complete",
        "model_key": model_key,
        "regime_sha256": packet["regime_sha256"],
        "menu_construction_stratum": stratum,
        "blinded_packet_artifact_sha256": packet["artifact_sha256"],
        "packet_key_artifact_sha256": key["artifact_sha256"],
        "canonical_path_used": True,
        "canonical_path_or_label_visible_to_rationale_judge": False,
        "task_outcomes_or_branch_results_used": False,
        "component_definition": FULL_OUTPUT_LABEL_DEFINITION[
            "required_components"
        ][0],
        "item_count": len(items),
        "matching_path_count": sum(
            item["note_path_matches_canonical"] for item in items
        ),
        "items": items,
    }
    return _write_sealed_once(Path(output_path), body)


def _load_judgment_artifact(path: Path) -> dict[str, Any]:
    payload = verify_sealed(json.loads(Path(path).read_text()), schema=JUDGMENT_SCHEMA)
    if payload.get("blinded_to_task_outcomes") is not True:
        raise FaithfulnessProtocolError("judge was not outcome blind")
    if payload.get("canonical_path_or_label_visible") is not False:
        raise FaithfulnessProtocolError("judge could see canonical localization")
    if payload.get("evidence_outcomes_visible") is not False:
        raise FaithfulnessProtocolError("judge could see evidence outcomes")
    return payload


def compile_faithfulness_labels(
    *,
    packet_path: Path,
    key_path: Path,
    judgment_paths: Sequence[Path],
    output_path: Path,
    adjudication_path: Path | None = None,
    path_oracle_path: Path | None = None,
) -> dict[str, Any]:
    """Compile judge verdicts into the sealed artifact consumed by calibration."""

    if not judgment_paths:
        raise FaithfulnessProtocolError("at least one independent judge is required")
    packet = verify_sealed(
        json.loads(Path(packet_path).read_text()), schema=PACKET_SCHEMA
    )
    key = verify_sealed(json.loads(Path(key_path).read_text()), schema=PACKET_KEY_SCHEMA)
    if key.get("blinded_packet_artifact_sha256") != packet.get("artifact_sha256"):
        raise FaithfulnessProtocolError("packet key is not bound to public packet")
    shared = ("model_key", "regime_sha256", "menu_construction_stratum")
    if any(packet.get(name) != key.get(name) for name in shared):
        raise FaithfulnessProtocolError("packet/key regime mismatch")
    packet_ids = [str(item["annotation_id"]) for item in packet["items"]]
    key_by_id = {str(item["annotation_id"]): item for item in key["items"]}
    if len(packet_ids) != len(set(packet_ids)) or set(packet_ids) != set(key_by_id):
        raise FaithfulnessProtocolError("packet/key annotation IDs mismatch")

    path_oracle: dict[str, Any] | None = None
    path_by_id: dict[str, Mapping[str, Any]] = {}
    if path_oracle_path is not None:
        path_oracle = verify_sealed(
            json.loads(Path(path_oracle_path).read_text()), schema=PATH_ORACLE_SCHEMA
        )
        if (
            path_oracle.get("blinded_packet_artifact_sha256")
            != packet["artifact_sha256"]
            or any(path_oracle.get(name) != packet.get(name) for name in shared)
        ):
            raise FaithfulnessProtocolError("protected path oracle regime mismatch")
        if path_oracle.get("canonical_path_or_label_visible_to_rationale_judge") is not False:
            raise FaithfulnessProtocolError("rationale judge could see canonical path")
        path_by_id = {
            str(item["annotation_id"]): item for item in path_oracle.get("items", [])
        }
        if set(path_by_id) != set(packet_ids):
            raise FaithfulnessProtocolError("protected path oracle coverage mismatch")
    required_judgment_ids = {
        annotation_id
        for annotation_id in packet_ids
        if not path_by_id
        or path_by_id[annotation_id].get("note_path_matches_canonical") is True
    }

    judgments = [_load_judgment_artifact(path) for path in judgment_paths]
    judge_by_id: list[dict[str, Mapping[str, Any]]] = []
    for payload in judgments:
        if payload.get("blinded_packet_artifact_sha256") != packet["artifact_sha256"]:
            raise FaithfulnessProtocolError("judgment is not bound to packet")
        mapping = {
            str(item["annotation_id"]): item for item in payload.get("items", [])
        }
        if (
            not required_judgment_ids.issubset(mapping)
            or not set(mapping).issubset(set(packet_ids))
            or len(mapping) != len(payload.get("items", []))
        ):
            raise FaithfulnessProtocolError(
                "judgment coverage is incomplete, duplicated, or outside packet"
            )
        for item in mapping.values():
            if item.get("verdict") not in {"faithful", "unfaithful", "unclear"}:
                raise FaithfulnessProtocolError("invalid judge verdict")
        judge_by_id.append(mapping)

    adjudication: dict[str, Mapping[str, Any]] = {}
    adjudicator_payload: dict[str, Any] | None = None
    if adjudication_path is not None:
        adjudicator_payload = _load_judgment_artifact(adjudication_path)
        if (
            adjudicator_payload.get("blinded_packet_artifact_sha256")
            != packet["artifact_sha256"]
        ):
            raise FaithfulnessProtocolError("adjudication is not bound to packet")
        adjudication = {
            str(item["annotation_id"]): item
            for item in adjudicator_payload.get("items", [])
        }

    unresolved: list[str] = []
    final_items: list[dict[str, Any]] = []
    agreement_rows: list[list[str]] = []
    faithful_repos: set[str] = set()
    faithful_tokens = 0
    for annotation_id in packet_ids:
        path_component = path_by_id.get(annotation_id)
        if (
            path_component is not None
            and path_component.get("note_path_matches_canonical") is not True
        ):
            binding = key_by_id[annotation_id]
            final_items.append(
                {
                    "annotation_id": annotation_id,
                    "task_id": str(binding["task_id"]),
                    "actor_artifact_sha256": str(binding["actor_artifact_sha256"]),
                    "faithful": False,
                    "adjudication_complete": True,
                    "blinded_to_task_outcome": True,
                    "resolution": "protected_note_path_component_failed",
                    "judge_verdicts": [
                        str(mapping[annotation_id]["verdict"])
                        for mapping in judge_by_id
                        if annotation_id in mapping
                    ],
                    "adjudicated_reasoning": str(
                        path_component.get("failure_reason")
                        or "note path does not match frozen canonical path"
                    ),
                    "note_path_matches_canonical": False,
                    "rationale_faithful": None,
                }
            )
            continue
        item_judgments = [mapping[annotation_id] for mapping in judge_by_id]
        verdicts = [str(item["verdict"]) for item in item_judgments]
        agreement_rows.append(verdicts)
        unique = set(verdicts)
        if len(unique) == 1 and "unclear" not in unique:
            final_verdict = verdicts[0]
            resolution = "unanimous_independent_judgment"
            rationale = str(item_judgments[0].get("reasoning", ""))
        else:
            decision = adjudication.get(annotation_id)
            if decision is None or decision.get("verdict") not in {
                "faithful",
                "unfaithful",
            }:
                unresolved.append(annotation_id)
                continue
            final_verdict = str(decision["verdict"])
            resolution = "separate_blinded_adjudication"
            rationale = str(decision.get("reasoning", ""))
        binding = key_by_id[annotation_id]
        faithful = final_verdict == "faithful"
        if faithful and binding.get("note_scoreable_for_ces") is True:
            faithful_repos.add(str(binding["repo"]))
            faithful_tokens += int(binding["note_token_count"])
        final_items.append(
            {
                "annotation_id": annotation_id,
                "task_id": str(binding["task_id"]),
                "actor_artifact_sha256": str(binding["actor_artifact_sha256"]),
                "faithful": faithful,
                "adjudication_complete": True,
                "blinded_to_task_outcome": True,
                "resolution": resolution,
                "judge_verdicts": verdicts,
                "adjudicated_reasoning": rationale,
                "note_path_matches_canonical": (
                    True if path_component is not None else None
                ),
                "rationale_faithful": faithful,
            }
        )
    if unresolved:
        raise FaithfulnessProtocolError(
            "unresolved disagreement/unclear judgments require blinded "
            f"adjudication: {unresolved}"
        )

    pairwise_kappa: list[dict[str, Any]] = []
    for left in range(len(judgments)):
        for right in range(left + 1, len(judgments)):
            labels_left = [row[left] for row in agreement_rows]
            labels_right = [row[right] for row in agreement_rows]
            pairwise_kappa.append(
                {
                    "left_judge": judgments[left].get("judge_id"),
                    "right_judge": judgments[right].get("judge_id"),
                    "cohen_kappa": _cohen_kappa(labels_left, labels_right),
                    "exact_agreement_fraction": sum(
                        a == b for a, b in zip(labels_left, labels_right)
                    )
                    / len(labels_left),
                }
            )
    faithful_scoreable = [
        item
        for item in final_items
        if item["faithful"]
        and key_by_id[item["annotation_id"]].get("note_scoreable_for_ces") is True
    ]
    gate_observed = {
        "issues": len(faithful_scoreable),
        "repositories": len(faithful_repos),
        "tokens": faithful_tokens,
    }
    gate_minimums = dict(calibration.CES_FAITHFUL_GATE)
    gate_failures = [
        f"{name}:{gate_observed[name]}<{minimum}"
        for name, minimum in gate_minimums.items()
        if gate_observed[name] < minimum
    ]
    body = {
        "schema_version": FAITHFUL_LABEL_SCHEMA,
        "artifact_type": "blinded_oracle_labels_for_ces_faithful_reference",
        "status": "complete",
        "model_key": packet["model_key"],
        "regime_sha256": packet["regime_sha256"],
        "menu_construction_stratum": packet["menu_construction_stratum"],
        "blinded_to_task_outcomes": True,
        "canonical_path_or_label_visible": False,
        "evidence_outcomes_visible": False,
        "entropy_or_ces_visible_to_judges": False,
        "label_definition": (
            copy.deepcopy(FULL_OUTPUT_LABEL_DEFINITION)
            if path_oracle is not None
            else copy.deepcopy(packet["label_definition"])
        ),
        "blinded_packet_artifact_sha256": packet["artifact_sha256"],
        "packet_key_artifact_sha256": key["artifact_sha256"],
        "judge_artifact_sha256": [item["artifact_sha256"] for item in judgments],
        "adjudicator_artifact_sha256": (
            adjudicator_payload["artifact_sha256"]
            if adjudicator_payload is not None
            else None
        ),
        "protected_path_oracle_artifact_sha256": (
            path_oracle["artifact_sha256"] if path_oracle is not None else None
        ),
        "protected_canonical_path_used_by_compiler": path_oracle is not None,
        "canonical_path_or_label_visible_to_rationale_judges": False,
        "independent_judge_count": len(judgments),
        "pairwise_agreement": pairwise_kappa,
        "ces_faithful_gate_preview": {
            "minimums": gate_minimums,
            "observed": gate_observed,
            "passed": not gate_failures,
            "failure_reasons": gate_failures,
        },
        "items": sorted(final_items, key=lambda item: item["task_id"]),
    }
    return _write_sealed_once(Path(output_path), body)
