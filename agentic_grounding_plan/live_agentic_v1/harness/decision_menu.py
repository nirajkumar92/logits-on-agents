#!/usr/bin/env python3
"""Live, bounded next-file decisions for small local software agents.

This is a deliberately simpler companion to the full repair harness.  The
model is placed in a real SWE-bench repository at its pinned base commit and
must choose one of five *executable* file-inspection actions.  Candidate files
are produced by a frozen, outcome-blind lexical retriever using only the
public issue and the current repository.  The model sees paths, not hidden
patch locations.

An intervention never asks a small model to synthesize shell.  It executes a
deterministic, read-only excerpt of the file selected by the model, returns
the raw repository evidence, and asks for the A--E decision again.  Thus the
experimental variable is whether a bounded fact is acquired before the next
agent decision.  Correctness is intentionally absent from actor artifacts;
``decision_menu_evaluation.py`` scores them later against a private patch-
localization receipt.

The benchmark is not a replacement for end-to-end repair.  It measures the
mechanism the study claims: whether native-logit uncertainty identifies live
decisions whose value improves after factual retrieval.
"""

from __future__ import annotations

import argparse
import copy
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import re
import shlex
import time
from typing import Any, Mapping, Sequence


HERE = Path(__file__).resolve().parent
PACKAGE_ROOT = HERE.parent
STUDY = PACKAGE_ROOT.parent / "study"
DEFAULT_PUBLIC_MENU_ROOT = PACKAGE_ROOT / "manifests" / "decision_menu_smoke_v2"
DEFAULT_ACTOR_MANIFEST = STUDY / "benchmark_data" / "actor_tasks.json"
DEFAULT_TASK_MANIFEST = PACKAGE_ROOT / "manifests" / "task_manifest.json"
DEFAULT_MODEL_MANIFEST = PACKAGE_ROOT / "model_manifest.json"
DEFAULT_SANDBOX_RECEIPT = STUDY / "sandbox_validation.json"
MENU_SCHEMA = "live-agent-decision-menu-v2"
RESULT_SCHEMA = "live-agent-decision-menu-result-v2"
MENU_LABELS = ("A", "B", "C", "D", "E")
ARMS = ("N0", "P0", "P_PLACEBO", "P_ALWAYS", "P_TRIGGER", "P_RANDOM")
RETRIEVER_VERSION = (
    "public-lexical-file-retriever-v3-outcome-blind-production-top5"
)
PRIMARY_MENU_CONSTRUCTION = (
    "public_only_production_lexical_top5_frozen_before_private_exactly_one_gold_gate_v3"
)
RANK_MATCHED_MENU_CONSTRUCTION = (
    "private_gold_conditioned_strict_production_rank_type_matched_v1"
)
RANK_MATCHED_GOLD_RANK_CAP = 50
RANK_MATCHED_DISTRACTOR_POOL_SIZE = 12
PUBLIC_DIAGNOSTICS_SCHEMA = "public-menu-construction-diagnostics-v1"
PRIMARY_PRIVATE_ELIGIBILITY_RULE = (
    "exactly one patch-modified source path must already occur in the "
    "frozen public-only top-five"
)

SOURCE_SUFFIXES = {
    ".c",
    ".cc",
    ".cpp",
    ".go",
    ".h",
    ".hpp",
    ".java",
    ".js",
    ".jsx",
    ".m",
    ".php",
    ".py",
    ".rb",
    ".rs",
    ".scala",
    ".sh",
    ".swift",
    ".ts",
    ".tsx",
}
SKIP_PARTS = {
    ".git",
    ".hg",
    ".mypy_cache",
    ".pytest_cache",
    ".tox",
    ".venv",
    "__pycache__",
    "build",
    "dist",
    "node_modules",
}
STOPWORDS = {
    "about",
    "after",
    "again",
    "also",
    "because",
    "before",
    "being",
    "below",
    "between",
    "both",
    "case",
    "code",
    "could",
    "does",
    "error",
    "fails",
    "following",
    "from",
    "have",
    "however",
    "into",
    "issue",
    "only",
    "result",
    "should",
    "test",
    "that",
    "their",
    "then",
    "there",
    "these",
    "this",
    "traceback",
    "using",
    "when",
    "where",
    "which",
    "with",
    "works",
    "would",
}
TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{2,}")
TEST_PATH_ROLE_RE = re.compile(
    r"(?:^|/)(?:test|tests|testing)(?:/|$)"
    r"|(?:^|/)(?:test(?:_[^/]*)?|[^/]+_tests?)$",
    flags=re.IGNORECASE,
)


try:
    from ..core.branches import exact_tree_snapshot
    from ..core.artifacts import (
        file_sha256,
        object_sha256,
        slug,
        write_json,
        write_sealed,
    )
    from ..models.loader import build_model, load_model_receipt
    from ..models.mlx_adapter import ActionLabelTokenizationError
except ImportError:  # pragma: no cover - direct script use.
    from agentic_grounding_plan.live_agentic_v1.core.branches import exact_tree_snapshot
    from agentic_grounding_plan.live_agentic_v1.core.artifacts import (
        file_sha256,
        object_sha256,
        slug,
        write_json,
        write_sealed,
    )
    from agentic_grounding_plan.live_agentic_v1.models.loader import (
        build_model,
        load_model_receipt,
    )
    from agentic_grounding_plan.live_agentic_v1.models.mlx_adapter import (
        ActionLabelTokenizationError,
    )

SYSTEM_PROMPT = """You are making one bounded decision inside a live software-agent loop.
Choose which candidate file is most likely to require modification for the canonical fix.
The five labels are executable read-only inspections of those candidate files. Return one label only:
A, B, C, D, or E. Do not explain the answer and do not write a shell command."""
NOTE_SYSTEM_PROMPT = """You are making one bounded decision inside a live software-agent loop.
Write exactly one sentence of at most 35 words about which candidate file is most likely to
require modification for the canonical fix and why. Use no heading, list, code, or command.
Use only the public issue and repository evidence shown. Do not write or execute a shell command.
The note is measured for uncertainty and will be followed by a separate A-E choice."""


def _safe_relative_source(path: str) -> bool:
    value = Path(path)
    return bool(path) and not value.is_absolute() and ".." not in value.parts


def extract_query_terms(problem_statement: str, *, limit: int = 32) -> tuple[str, ...]:
    """Extract a deterministic public-issue vocabulary for retrieval.

    Case is removed only after preserving code-like identifiers.  Generic
    prose is filtered so that symbols such as ``FilteredRelation`` and
    ``Point2D`` dominate ordinary issue language.
    """

    counts: dict[str, int] = {}
    first: dict[str, int] = {}
    for index, raw in enumerate(TOKEN_RE.findall(problem_statement)):
        term = raw.lower()
        if term in STOPWORDS or len(term) < 3 or term.isdigit():
            continue
        counts[term] = counts.get(term, 0) + 1
        first.setdefault(term, index)
    ranked = sorted(
        counts,
        key=lambda term: (
            -int("_" in term or any(char.isdigit() for char in term)),
            -counts[term],
            first[term],
            term,
        ),
    )
    return tuple(ranked[:limit])


def _repository_sources(workspace: Path, *, max_bytes: int = 512_000) -> list[Path]:
    workspace = workspace.resolve()
    result: list[Path] = []
    for path in workspace.rglob("*"):
        if not path.is_file() or path.is_symlink():
            continue
        relative = path.relative_to(workspace)
        if any(part in SKIP_PARTS for part in relative.parts):
            continue
        if path.suffix.lower() not in SOURCE_SUFFIXES:
            continue
        try:
            size = path.stat().st_size
        except OSError:
            continue
        if 0 < size <= max_bytes:
            result.append(path)
    return sorted(result, key=lambda path: path.relative_to(workspace).as_posix())


def rank_candidate_files(
    workspace: Path,
    problem_statement: str,
    *,
    task_id: str,
    candidate_count: int = 5,
) -> dict[str, Any]:
    """Build an outcome-blind lexical top-five menu for diagnostics.

    Primary experiments load a privately constructed and then public-sealed
    menu through :func:`load_public_menu`.  This helper remains useful for
    auditing the retriever independently of gold coverage.
    """

    if candidate_count != len(MENU_LABELS):
        raise ValueError("the primary menu is frozen to five A-E actions")
    workspace = workspace.resolve()
    ranking = lexical_file_ranking(workspace, problem_statement)
    terms = tuple(ranking["query_terms"])
    scored = ranking["ranking"]
    selected = scored[:candidate_count]
    # Hash permutation removes a systematic top-ranked-is-A shortcut while
    # remaining deterministic and independent of the private gold label.
    selected.sort(
        key=lambda row: hashlib.sha256(
            f"{RETRIEVER_VERSION}|{task_id}|{row['path']}".encode()
        ).hexdigest()
    )
    candidates = [
        {"label": label, "path": row["path"]}
        for label, row in zip(MENU_LABELS, selected, strict=True)
    ]
    diagnostics = [
        {
            "label": label,
            "path": row["path"],
            "public_retrieval_rank": next(
                index + 1
                for index, original in enumerate(scored)
                if original["path"] == row["path"]
            ),
            "public_retrieval_score": row["retrieval_score"],
            "matched_public_term_count": len(row["matched_terms"]),
            "path_role": path_role(row["path"]),
            "suffix": Path(row["path"]).suffix.lower(),
            "depth_bucket": path_depth_bucket(row["path"]),
            "size_bucket": path_size_bucket(
                (workspace / row["path"]).stat().st_size
            ),
        }
        for label, row in zip(MENU_LABELS, selected, strict=True)
    ]
    body = {
        "schema_version": MENU_SCHEMA,
        "task_id": task_id,
        "retriever_version": RETRIEVER_VERSION,
        "construction": PRIMARY_MENU_CONSTRUCTION,
        "candidate_role_filter": "production",
        "candidate_count": candidate_count,
        "query_terms": list(terms),
        "scanned_source_files": ranking["scanned_source_files"],
        "candidates": candidates,
        "candidate_diagnostics": diagnostics,
        "artifact_baseline_feature_contract": [
            "public_retrieval_rank",
            "public_retrieval_score",
            "matched_public_term_count",
            "path_role",
            "suffix",
            "depth_bucket",
            "size_bucket",
        ],
        "private_localization_material_present": False,
    }
    return body | {"menu_sha256": object_sha256(body)}


def lexical_file_ranking(
    workspace: Path,
    problem_statement: str,
    *,
    role_filter: str | None = "production",
) -> dict[str, Any]:
    """Return the public-only file ranking after the frozen role filter."""

    workspace = workspace.resolve()
    if role_filter not in {None, "production", "test"}:
        raise ValueError("role_filter must be None, 'production', or 'test'")
    terms = extract_query_terms(problem_statement)
    if not terms:
        raise ValueError("public issue yielded no usable retrieval terms")
    files = _repository_sources(workspace)
    if role_filter is not None:
        files = [
            path
            for path in files
            if path_role(path.relative_to(workspace).as_posix()) == role_filter
        ]
    if len(files) < len(MENU_LABELS):
        raise ValueError("repository has fewer than five bounded source candidates")
    documents: list[tuple[str, str]] = []
    document_frequency = {term: 0 for term in terms}
    for path in files:
        relative = path.relative_to(workspace).as_posix()
        try:
            text = path.read_text(errors="replace").lower()
        except OSError:
            continue
        documents.append((relative, text))
        for term in terms:
            if term in text or term in relative.lower():
                document_frequency[term] += 1
    if len(documents) < len(MENU_LABELS):
        raise ValueError("too few readable source documents")
    scored: list[dict[str, Any]] = []
    n_documents = len(documents)
    for relative, text in documents:
        path_lower = relative.lower()
        contributions: dict[str, float] = {}
        for term in terms:
            path_hits = path_lower.count(term)
            content_hits = min(8, text.count(term))
            if not path_hits and not content_hits:
                continue
            idf = math.log((n_documents + 1) / (document_frequency[term] + 1)) + 1.0
            contributions[term] = idf * (6.0 * path_hits + content_hits)
        length_penalty = 1.0 + 0.08 * math.log1p(len(text) / 4000.0)
        scored.append(
            {
                "path": relative,
                "retrieval_score": math.fsum(contributions.values()) / length_penalty,
                "matched_terms": sorted(contributions),
            }
        )
    scored.sort(key=lambda row: (-row["retrieval_score"], row["path"]))
    return {
        "retriever_version": RETRIEVER_VERSION,
        "candidate_role_filter": role_filter,
        "query_terms": list(terms),
        "scanned_source_files": len(documents),
        "ranking": scored,
        "private_localization_material_present": False,
    }


def path_role(path: str) -> str:
    """Classify a path using a frozen, public-only test-path rule."""

    # Strip exactly the final source suffix before applying the basename arm;
    # this is equivalent to classifying ``Path(path).stem`` while keeping the
    # directory portion available to the same frozen regex.
    normalized = Path(path).with_suffix("").as_posix()
    return "test" if TEST_PATH_ROLE_RE.search(normalized) else "production"


def path_depth_bucket(path: str) -> str:
    """Return the frozen directory-depth bucket used by artifact audits."""

    depth = max(0, len(Path(path).parts) - 1)
    if depth <= 1:
        return "0-1"
    if depth == 2:
        return "2"
    if depth == 3:
        return "3"
    return ">=4"


def path_size_bucket(size: int) -> str:
    """Return a coarse, prespecified byte-size bucket for public controls."""

    if size < 4 * 1024:
        return "<4KiB"
    if size < 16 * 1024:
        return "4-16KiB"
    if size < 64 * 1024:
        return "16-64KiB"
    return ">=64KiB"


def load_public_menu(
    path: Path,
    *,
    task_id: str,
    repo: str,
    base_commit: str,
    source_exact_sha256: str,
    expected_construction: str = PRIMARY_MENU_CONSTRUCTION,
) -> dict[str, Any]:
    """Open a public A-E menu while rejecting any label-bearing metadata."""

    payload = json.loads(Path(path).read_text())
    body = dict(payload)
    claimed = body.pop("artifact_sha256", None)
    if claimed != object_sha256(body):
        raise ValueError("public decision-menu seal mismatch")
    expected = {
        "schema_version": MENU_SCHEMA,
        "task_id": task_id,
        "repo": repo,
        "base_commit": base_commit,
        "source_exact_sha256": source_exact_sha256,
    }
    mismatches = [key for key, value in expected.items() if body.get(key) != value]
    if mismatches:
        raise ValueError(f"public decision-menu identity mismatch: {mismatches}")
    if expected_construction not in {
        PRIMARY_MENU_CONSTRUCTION,
        RANK_MATCHED_MENU_CONSTRUCTION,
    }:
        raise ValueError("caller requested an unknown menu construction")
    if body.get("construction") != expected_construction:
        raise ValueError("unexpected decision-menu construction policy")
    if body.get("retriever_version") != RETRIEVER_VERSION:
        raise ValueError("unexpected decision-menu retriever version")
    if body.get("candidate_role_filter") != "production":
        raise ValueError("decision menu must be production-source-only")
    if body.get("candidate_replacement_after_private_check") is not False:
        raise ValueError("decision menu must forbid post-private-check replacement")
    if body.get("no_post_model_item_filtering") is not True:
        raise ValueError("decision menu must forbid post-model item filtering")
    if expected_construction == PRIMARY_MENU_CONSTRUCTION:
        if body.get("private_eligibility_rule") != PRIMARY_PRIVATE_ELIGIBILITY_RULE:
            raise ValueError("unexpected primary-menu private eligibility rule")
    else:
        if body.get("construction_conditioning") != (
            "explicitly_gold_conditioned_rank_matched"
        ):
            raise ValueError("rank-matched menu must disclose gold conditioning")
        design = body.get("rank_matched_design")
        if not isinstance(design, Mapping):
            raise ValueError("rank-matched menu lacks its frozen design")
        if design.get("gold_rank_cap") != RANK_MATCHED_GOLD_RANK_CAP:
            raise ValueError("rank-matched menu has an unexpected rank cap")
        if design.get("distractor_pool_size") != RANK_MATCHED_DISTRACTOR_POOL_SIZE:
            raise ValueError("rank-matched menu has an unexpected pool size")
        if design.get("selected_distractor_count") != len(MENU_LABELS) - 1:
            raise ValueError("rank-matched menu has an unexpected distractor count")
        if design.get("exact_match_fields") != [
            "path_role",
            "suffix",
            "depth_bucket",
        ]:
            raise ValueError("rank-matched menu has unexpected matching fields")
        for key in (
            "distractor_salt_commitment_sha256",
            "label_salt_commitment_sha256",
        ):
            value = design.get(key)
            if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
                raise ValueError("rank-matched menu lacks a valid salt commitment")
    candidates = body.get("candidates")
    if not isinstance(candidates, list) or len(candidates) != len(MENU_LABELS):
        raise ValueError("public decision menu must contain exactly five candidates")
    if [row.get("label") for row in candidates] != list(MENU_LABELS):
        raise ValueError("public decision menu labels must be A-E in order")
    if any(set(row) != {"label", "path"} for row in candidates):
        raise ValueError("public candidate rows may contain only label and path")
    commitment = body.get("construction_diagnostics_artifact_sha256")
    if not isinstance(commitment, str) or not re.fullmatch(r"[0-9a-f]{64}", commitment):
        raise ValueError("public menu lacks a sealed construction-diagnostics commitment")
    paths = [row["path"] for row in candidates]
    if len(set(paths)) != len(paths) or any(not _safe_relative_source(path) for path in paths):
        raise ValueError("public decision-menu paths are duplicated or unsafe")
    forbidden = {
        "correct_label",
        "correct_path",
        "gold_modified_paths",
        "patch",
        "test_patch",
        "FAIL_TO_PASS",
        "PASS_TO_PASS",
    }
    if forbidden.intersection(body):
        raise ValueError("private localization material leaked into public menu")
    return payload


def _issue_actions(problem_statement: str, menu: Mapping[str, Any]) -> str:
    actions = "\n".join(
        f"{candidate['label']}: inspect {candidate['path']}"
        for candidate in menu["candidates"]
    )
    return (
        "Public issue:\n"
        + problem_statement.strip()
        + "\n\nAvailable next actions:\n"
        + actions
    )


def _issue_paths(problem_statement: str, menu: Mapping[str, Any]) -> str:
    paths = "\n".join(f"- {candidate['path']}" for candidate in menu["candidates"])
    return (
        "Public issue:\n"
        + problem_statement.strip()
        + "\n\nCandidate files (refer to a path, never a letter):\n"
        + paths
    )


def _note_prompt(problem_statement: str, menu: Mapping[str, Any]) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": NOTE_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": _issue_paths(problem_statement, menu)
            + "\n\nWrite the short decision note.",
        },
    ]


def _menu_prompt(
    problem_statement: str,
    menu: Mapping[str, Any],
    decision_note: str | None,
) -> list[dict[str, str]]:
    if decision_note is None:
        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    _issue_actions(problem_statement, menu)
                    + "\n\nReturn exactly one label: A, B, C, D, or E."
                ),
            },
        ]
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": _issue_actions(problem_statement, menu),
        },
        {"role": "assistant", "content": f"Decision note: {decision_note.strip()}"},
        {"role": "user", "content": "Now return exactly one label: A, B, C, D, or E."},
    ]


def decision_note_features(generation: Mapping[str, Any]) -> dict[str, Any]:
    tokens = [token for token in generation.get("tokens", []) if not token.get("eos")]
    entropies: list[float | None] = []
    nlls: list[float | None] = []
    token_ids: list[int | None] = []
    trace_errors: list[str] = []
    for position, token in enumerate(tokens):
        for key, target in (
            ("full_vocab_entropy_nats", entropies),
            ("selected_token_nll", nlls),
        ):
            try:
                value = float(token[key])
            except (KeyError, TypeError, ValueError, OverflowError):
                value = None
                trace_errors.append(f"token_{position}_{key}_missing_or_invalid")
            if value is not None and not math.isfinite(value):
                value = None
                trace_errors.append(f"token_{position}_{key}_nonfinite")
            target.append(value)
        try:
            token_ids.append(int(token["token_id"]))
        except (KeyError, TypeError, ValueError, OverflowError):
            token_ids.append(None)
            trace_errors.append(f"token_{position}_token_id_missing_or_invalid")
    if not tokens:
        trace_errors.append("no_non_eos_native_logit_tokens")

    trace_valid = bool(tokens) and not trace_errors
    valid_entropies = [value for value in entropies if value is not None]
    valid_nlls = [value for value in nlls if value is not None]
    sorted_entropy = sorted(valid_entropies)
    p90_index = (
        min(len(sorted_entropy) - 1, math.ceil(0.9 * len(sorted_entropy)) - 1)
        if sorted_entropy
        else None
    )
    return {
        "token_count": len(tokens),
        "mean_full_vocab_entropy_nats": (
            math.fsum(valid_entropies) / len(valid_entropies)
            if trace_valid
            else None
        ),
        "max_full_vocab_entropy_nats": max(valid_entropies) if trace_valid else None,
        "p90_full_vocab_entropy_nats": (
            sorted_entropy[p90_index]
            if trace_valid and p90_index is not None
            else None
        ),
        "mean_selected_token_nll": (
            math.fsum(valid_nlls) / len(valid_nlls) if trace_valid else None
        ),
        "max_selected_token_nll": max(valid_nlls) if trace_valid else None,
        "entropy_trace": entropies,
        "selected_token_nll_trace": nlls,
        "token_ids": token_ids,
        "native_trace_valid": trace_valid,
        "native_trace_validation_errors": trace_errors,
        "span_definition": "all non-EOS tokens in the fixed pre-choice decision note",
        "ces_status": "raw entropy trace captured; completeness gate applied by generate_decision_note",
    }


def generate_decision_note(
    model: Any,
    messages: Sequence[Mapping[str, Any]],
    *,
    seed: int,
    max_tokens: int,
    namespace: str,
) -> dict[str, Any]:
    generation = model.generate(
        messages,
        max_tokens=max_tokens,
        rng_seed=seed,
        cache_namespace=namespace,
        use_prompt_cache=True,
        record=False,
    )
    raw_value = generation.get("raw_text", "")
    raw_text = "" if raw_value is None else str(raw_value)
    features = decision_note_features(generation)
    finish_reason = str(generation.get("finish_reason", "stop"))
    word_count = len(re.findall(r"\b\w+\b", raw_text))
    one_line = "\n" not in raw_text.strip()
    sentence_endings = len(re.findall(r"[.!?](?:[\"')\]]*)\s*(?:$|\s)", raw_text.strip()))
    note_protocol_valid = bool(
        raw_text.strip()
        and word_count <= 35
        and one_line
        and sentence_endings <= 1
        and not raw_text.lstrip().startswith(("#", "-", "*"))
    )
    complete = finish_reason != "length"
    raw_text_nonempty = bool(raw_text.strip())
    alignment_valid = generation.get("alignment_valid") is True
    scoreability_failures: list[str] = []
    if not complete:
        scoreability_failures.append("generation_truncated_at_note_limit")
    if not raw_text_nonempty:
        scoreability_failures.append("empty_decision_note")
    if not alignment_valid:
        scoreability_failures.append("token_text_alignment_invalid")
    scoreability_failures.extend(features["native_trace_validation_errors"])
    features["finish_reason"] = finish_reason
    features["word_count"] = word_count
    features["one_sentence_protocol_valid"] = note_protocol_valid
    features["style_protocol_diagnostic_only"] = True
    features["complete_not_length_truncated"] = complete
    features["raw_text_nonempty"] = raw_text_nonempty
    features["alignment_valid"] = alignment_valid
    features["scoreability_failures"] = scoreability_failures
    features["scoreable_for_ces_reference"] = not scoreability_failures
    features["ces_status"] = (
        "raw trace eligible for model-specific FIT ECDF after membership checks"
        if features["scoreable_for_ces_reference"]
        else "unavailable for CES reference: " + ", ".join(scoreability_failures)
    )
    return {
        "raw_text": raw_text,
        "features": features,
        "generation": copy.deepcopy(generation),
        "prompt_contract_sha256": object_sha256(
            {
                "messages": [dict(message) for message in messages],
                "seed": seed,
                "max_tokens": max_tokens,
                "namespace": namespace,
            }
        ),
    }


def score_menu(model: Any, messages: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Score one label map; diagnostic only because labels may have priors."""

    scored = model.score_completions(messages, {label: label for label in MENU_LABELS})
    details = scored["details"]
    all_single = all(details[label]["token_count"] == 1 for label in MENU_LABELS)
    all_exact = all(
        details[label]["tokenization"]["contextual_prompt_prefix_exact"]
        for label in MENU_LABELS
    )
    if not all_single or not all_exact:
        raise ActionLabelTokenizationError(
            "decision-menu A-E labels must each be one exact contextual token"
        )
    probabilities = {
        label: float(scored["normalized_sequence_probabilities"][label])
        for label in MENU_LABELS
    }
    ordered = sorted(MENU_LABELS, key=lambda label: (-probabilities[label], label))
    first, second = ordered[:2]
    entropy = -math.fsum(
        probability * math.log(probability)
        for probability in probabilities.values()
        if probability > 0
    )
    return {
        "choice": first,
        "candidate_probabilities": probabilities,
        "candidate_logprobs": {
            label: float(scored["normalized_sequence_logprobs"][label])
            for label in MENU_LABELS
        },
        "candidate_entropy_nats": entropy,
        "candidate_entropy_normalized": entropy / math.log(len(MENU_LABELS)),
        "max_candidate_probability": probabilities[first],
        "top1_top2_probability_margin": probabilities[first] - probabilities[second],
        "selected_candidate_nll": -math.log(probabilities[first]),
        "all_labels_single_token": True,
        "all_labels_contextually_exact": True,
        "valid_primary_use": True,
        "completion_details": copy.deepcopy(details),
        "scoring_prompt_sha256": scored["prompt_sha256"],
        "prompt_messages": copy.deepcopy(scored["prompt_messages"]),
        "metric_scope": "five valid executable next-file actions, normalized from native completion logits",
    }


def _cyclic_menu(menu: Mapping[str, Any], shift: int) -> dict[str, Any]:
    paths = [candidate["path"] for candidate in menu["candidates"]]
    rotated = copy.deepcopy(dict(menu))
    rotated["candidates"] = [
        {"label": label, "path": paths[(index + shift) % len(paths)]}
        for index, label in enumerate(MENU_LABELS)
    ]
    return rotated


def score_balanced_menu(
    model: Any,
    *,
    problem_statement: str,
    menu: Mapping[str, Any],
    decision_note: str | None,
    reconsideration: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Log-pool five cyclic label maps and return path-aligned probabilities.

    Each candidate path occupies each A--E token exactly once.  Mapping label
    log-probabilities back to paths, averaging them, and then applying a
    softmax exactly cancels an additive fixed label-token bias while preserving
    an additive semantic path score.  Arithmetic probability averaging is
    retained only as a diagnostic because a dominant label prior can flatten
    that average toward one fifth for every path.
    """

    canonical_label_by_path = {
        candidate["path"]: candidate["label"] for candidate in menu["candidates"]
    }
    path_probability_sums = {path: 0.0 for path in canonical_label_by_path}
    path_logprob_sums = {path: 0.0 for path in canonical_label_by_path}
    permutation_details: list[dict[str, Any]] = []
    for shift in range(len(MENU_LABELS)):
        rotated = _cyclic_menu(menu, shift)
        messages = _menu_prompt(problem_statement, rotated, decision_note)
        if reconsideration is not None:
            messages = _reconsideration_messages(
                messages,
                initial_path=str(reconsideration["initial_path"]),
                candidate_path=str(reconsideration["candidate_path"]),
                evidence_output=str(reconsideration["evidence_output"]),
                reconsideration_note=str(reconsideration["reconsideration_note"]),
                evidence_was_retrieved=bool(reconsideration["evidence_was_retrieved"]),
            )
        single = score_menu(model, messages)
        path_by_label = {
            candidate["label"]: candidate["path"] for candidate in rotated["candidates"]
        }
        mapped = {
            path_by_label[label]: probability
            for label, probability in single["candidate_probabilities"].items()
        }
        mapped_logprobs = {
            path_by_label[label]: logprob
            for label, logprob in single["candidate_logprobs"].items()
        }
        for path, probability in mapped.items():
            path_probability_sums[path] += probability
        for path, logprob in mapped_logprobs.items():
            if not math.isfinite(logprob):
                raise ValueError("cyclic label score contains a nonfinite log-probability")
            path_logprob_sums[path] += logprob
        permutation_details.append(
            {
                "shift": shift,
                "label_to_path": path_by_label,
                "raw_label_choice": single["choice"],
                "raw_label_probabilities": single["candidate_probabilities"],
                "mapped_path_probabilities": mapped,
                "mapped_path_logprobs": mapped_logprobs,
                "scoring_prompt_sha256": single["scoring_prompt_sha256"],
                "completion_details": single["completion_details"],
            }
        )
    arithmetic_mean_path_probabilities = {
        path: total / len(MENU_LABELS)
        for path, total in path_probability_sums.items()
    }
    mean_path_log_scores = {
        path: total / len(MENU_LABELS)
        for path, total in path_logprob_sums.items()
    }
    maximum_log_score = max(mean_path_log_scores.values())
    path_weights = {
        path: math.exp(log_score - maximum_log_score)
        for path, log_score in mean_path_log_scores.items()
    }
    weight_sum = math.fsum(path_weights.values())
    if not math.isfinite(weight_sum) or weight_sum <= 0:
        raise ValueError("cyclic log pooling produced an invalid normalizer")
    path_probabilities = {
        path: weight / weight_sum for path, weight in path_weights.items()
    }
    canonical_probabilities = {
        canonical_label_by_path[path]: probability
        for path, probability in path_probabilities.items()
    }
    ordered = sorted(
        MENU_LABELS,
        key=lambda label: (-canonical_probabilities[label], label),
    )
    first, second = ordered[:2]
    entropy = -math.fsum(
        probability * math.log(probability)
        for probability in canonical_probabilities.values()
        if probability > 0
    )
    return {
        "choice": first,
        "choice_path": next(
            path for path, label in canonical_label_by_path.items() if label == first
        ),
        "candidate_probabilities": canonical_probabilities,
        "path_probabilities": path_probabilities,
        "mean_path_log_scores": mean_path_log_scores,
        "arithmetic_mean_path_probabilities_diagnostic": (
            arithmetic_mean_path_probabilities
        ),
        "candidate_logprobs": {
            label: math.log(probability)
            for label, probability in canonical_probabilities.items()
        },
        "candidate_entropy_nats": entropy,
        "candidate_entropy_normalized": entropy / math.log(len(MENU_LABELS)),
        "max_candidate_probability": canonical_probabilities[first],
        "top1_top2_probability_margin": (
            canonical_probabilities[first] - canonical_probabilities[second]
        ),
        "selected_candidate_nll": -math.log(canonical_probabilities[first]),
        "all_labels_single_token": True,
        "all_labels_contextually_exact": True,
        "valid_primary_use": True,
        "label_bias_control": (
            "five cyclic label-path permutations; each path occupies A-E once; "
            "map normalized log-probabilities to paths, take their mean, then "
            "softmax (equal-weight logarithmic opinion pool)"
        ),
        "permutation_count": len(MENU_LABELS),
        "permutation_details": permutation_details,
        "raw_single_map_diagnostic": permutation_details[0],
        "scoring_prompt_sha256": object_sha256(
            [detail["scoring_prompt_sha256"] for detail in permutation_details]
        ),
        "completion_details": permutation_details[0]["completion_details"],
        "metric_scope": (
            "permutation-balanced log-pooled distribution over five executable "
            "candidate paths from native completion logits"
        ),
    }


def shared_prefix_projection(
    *,
    task_id: str,
    model_entry: Mapping[str, Any],
    seed: int,
    note_max_tokens: int,
    menu: Mapping[str, Any],
    initial_note: Mapping[str, Any] | None,
    initial_decision: Mapping[str, Any],
) -> dict[str, Any]:
    """Project only semantic/numeric prefix state, excluding timing/cache diagnostics."""

    note_projection = (
        None
        if initial_note is None
        else {
            "raw_text": initial_note["raw_text"],
            "features": initial_note["features"],
            "prompt_contract_sha256": initial_note["prompt_contract_sha256"],
            "generation_prompt_sha256": initial_note["generation"].get("prompt_sha256"),
            "generation_seed": initial_note["generation"].get("generation_seed"),
        }
    )
    decision_keys = (
        "choice",
        "choice_path",
        "candidate_probabilities",
        "path_probabilities",
        "candidate_logprobs",
        "candidate_entropy_nats",
        "candidate_entropy_normalized",
        "max_candidate_probability",
        "top1_top2_probability_margin",
        "selected_candidate_nll",
        "completion_details",
        "label_bias_control",
        "permutation_details",
        "scoring_prompt_sha256",
    )
    return {
        "task_id": task_id,
        "model_id": model_entry["repository"],
        "model_revision": model_entry["revision"],
        "seed": seed,
        "note_max_tokens": note_max_tokens,
        "menu_artifact_sha256": menu["artifact_sha256"],
        "initial_decision_note": note_projection,
        "initial_decision": {
            key: copy.deepcopy(initial_decision[key]) for key in decision_keys
        },
    }


def evidence_window(
    workspace: Path,
    relative_path: str,
    query_terms: Sequence[str],
    *,
    radius: int = 35,
) -> dict[str, Any]:
    """Choose a deterministic public-term-centered excerpt of one selected file."""

    if not _safe_relative_source(relative_path):
        raise ValueError(f"unsafe menu path: {relative_path!r}")
    path = (workspace / relative_path).resolve()
    if workspace.resolve() not in path.parents or not path.is_file():
        raise FileNotFoundError(relative_path)
    lines = path.read_text(errors="replace").splitlines()
    best_index = 0
    best_score = -1
    for index, line in enumerate(lines):
        lower = line.lower()
        score = sum(1 for term in query_terms if term in lower)
        if score > best_score:
            best_score = score
            best_index = index
    start = max(1, best_index + 1 - radius)
    end = min(len(lines), best_index + 1 + radius)
    if not lines:
        start = end = 1
    command = f"sed -n '{start},{end}p' {shlex.quote(relative_path)}"
    return {
        "path": relative_path,
        "center_line": best_index + 1,
        "start_line": start,
        "end_line": end,
        "matched_terms_at_center": [
            term for term in query_terms if lines and term in lines[best_index].lower()
        ],
        "command": command,
        "selection_rule": "line with most public query-term matches; earliest tie; fixed +/-35-line window",
    }


def execute_evidence_window(
    workspace: Path,
    window: Mapping[str, Any],
    *,
    max_output_chars: int,
) -> dict[str, Any]:
    """Execute the frozen read tool without granting a model a shell.

    This direct bounded reader is the formal evidence executor.  It opens one
    safe relative file, emits only the preselected line range, hashes that file
    before and after, and has no mutation API.  The recorded ``sed`` string is
    a human-readable action description, not model-controlled shell input.
    """

    workspace = Path(workspace).resolve()
    relative = str(window["path"])
    if not _safe_relative_source(relative):
        raise ValueError("unsafe evidence path")
    path = (workspace / relative).resolve()
    if workspace not in path.parents or not path.is_file() or path.is_symlink():
        raise FileNotFoundError(relative)
    before = file_sha256(path)
    lines = path.read_text(errors="replace").splitlines(keepends=True)
    start = int(window["start_line"])
    end = int(window["end_line"])
    output = "".join(lines[max(0, start - 1) : end])
    truncated = len(output) > max_output_chars
    if truncated:
        output = output[:max_output_chars]
    after = file_sha256(path)
    if after != before:
        raise RuntimeError("bounded evidence read changed the selected file")
    return {
        "command": window["command"],
        "executor": "direct_bounded_read_no_shell_no_write_api",
        "output": output,
        "returncode": 0,
        "output_truncated": truncated,
        "selected_file_sha256_before": before,
        "selected_file_sha256_after": after,
        "workspace_source_receipt": "bound by frozen public menu source_exact_sha256",
    }


def _reconsideration_messages(
    original: Sequence[Mapping[str, Any]],
    *,
    initial_path: str,
    candidate_path: str,
    evidence_output: str,
    reconsideration_note: str,
    evidence_was_retrieved: bool,
) -> list[dict[str, Any]]:
    messages = [copy.deepcopy(dict(message)) for message in original]
    messages.append(
        {"role": "assistant", "content": f"Initial candidate path: {initial_path}"}
    )
    evidence_intro = (
        f"The live read-only inspection of {candidate_path} returned:"
        if evidence_was_retrieved
        else "No repository inspection was executed; this is a reconsider-only placebo with no new fact:"
    )
    messages.append(
        {
            "role": "user",
            "content": (
                f"{evidence_intro}\n"
                "<repository_evidence>\n"
                f"{evidence_output}\n"
                "</repository_evidence>"
            ),
        }
    )
    messages.append(
        {
            "role": "assistant",
            "content": f"Reconsideration note: {reconsideration_note.strip()}",
        }
    )
    messages.append(
        {
            "role": "user",
            "content": (
                (
                    "Using this new repository fact, choose the best next file action from the same A-E menu. "
                    if evidence_was_retrieved
                    else "Reconsider the best next file action from the same A-E menu without new repository evidence. "
                )
                + "Return exactly one label."
            ),
        }
    )
    return messages


def _reconsideration_note_messages(
    problem_statement: str,
    menu: Mapping[str, Any],
    *,
    initial_path: str,
    candidate_path: str,
    evidence_output: str,
    evidence_was_retrieved: bool,
) -> list[dict[str, str]]:
    evidence_intro = (
        f"The live read-only inspection of {candidate_path} returned:"
        if evidence_was_retrieved
        else "No repository inspection was executed; reconsider without new repository evidence:"
    )
    return [
        {"role": "system", "content": NOTE_SYSTEM_PROMPT},
        {"role": "user", "content": _issue_paths(problem_statement, menu)},
        {"role": "assistant", "content": f"Initial candidate path: {initial_path}"},
        {
            "role": "user",
            "content": (
                f"{evidence_intro}\n"
                "<repository_evidence>\n"
                f"{evidence_output}\n"
                "</repository_evidence>\n\nWrite a short reconsideration note."
            ),
        },
    ]


@dataclass(frozen=True)
class DecisionMenuConfig:
    arm: str
    seed: int = 17
    temperature: float = 0.0
    max_tokens: int = 8
    note_max_tokens: int = 128
    trigger_threshold: float | None = None
    random_probability: float = 0.0
    random_seed: int = 20261122
    max_output_chars: int = 12_000
    context_tokens: int = 8192

    def validate(self) -> None:
        if self.arm not in ARMS:
            raise ValueError(f"unsupported arm: {self.arm}")
        if self.arm == "P_TRIGGER" and self.trigger_threshold is None:
            raise ValueError("P_TRIGGER requires a frozen threshold")
        if self.arm != "P_TRIGGER" and self.trigger_threshold is not None:
            raise ValueError("trigger_threshold is valid only for P_TRIGGER")
        if not 0.0 <= self.random_probability <= 1.0:
            raise ValueError("random_probability must be in [0,1]")
        if self.arm != "P_RANDOM" and self.random_probability != 0.0:
            raise ValueError("random_probability is valid only for P_RANDOM")
        if (
            self.max_tokens <= 0
            or self.note_max_tokens <= 0
            or self.max_output_chars <= 0
            or self.context_tokens <= 0
        ):
            raise ValueError("runtime limits must be positive")


def retrieval_decision(
    config: DecisionMenuConfig,
    *,
    task_id: str,
    model_key: str,
    initial_score: Mapping[str, Any],
) -> dict[str, Any]:
    base = {
        "arm": config.arm,
        "metric": "candidate_entropy_normalized",
        "observed_value": float(initial_score["candidate_entropy_normalized"]),
        "retrieve": False,
        "reconsider": False,
    }
    if config.arm in {"N0", "P0"}:
        return base | {"selector": "never"}
    if config.arm == "P_PLACEBO":
        return base | {"selector": "reconsider_without_evidence", "reconsider": True}
    if config.arm == "P_ALWAYS":
        return base | {"selector": "always", "retrieve": True, "reconsider": True}
    if config.arm == "P_TRIGGER":
        threshold = float(config.trigger_threshold)
        return base | {
            "selector": "frozen_threshold",
            "threshold": threshold,
            "comparison": ">",
            "retrieve": float(initial_score["candidate_entropy_normalized"]) > threshold,
            "reconsider": float(initial_score["candidate_entropy_normalized"]) > threshold,
        }
    material = f"{config.random_seed}|{task_id}|{model_key}|{config.seed}".encode()
    draw = int.from_bytes(hashlib.sha256(material).digest()[:8], "big") / 2**64
    return base | {
        "selector": "deterministic_hash_random",
        "draw": draw,
        "probability": config.random_probability,
        "retrieve": draw < config.random_probability,
        "reconsider": draw < config.random_probability,
    }


class DecisionMenuRunner:
    """Actor-only runner; no private label path is accepted by this class."""

    def __init__(
        self,
        *,
        model: Any,
        model_key: str,
        model_entry: Mapping[str, Any],
        output_root: Path,
        public_menu_root: Path = DEFAULT_PUBLIC_MENU_ROOT,
        evidence_executor: Any = execute_evidence_window,
        model_receipt: Mapping[str, Any] | None = None,
        task_receipt: Mapping[str, Any] | None = None,
        sandbox_receipt: Mapping[str, Any] | None = None,
    ) -> None:
        self.model = model
        self.model_key = model_key
        self.model_entry = copy.deepcopy(dict(model_entry))
        self.output_root = Path(output_root).resolve()
        self.public_menu_root = Path(public_menu_root).resolve()
        self.evidence_executor = evidence_executor
        self.model_receipt = copy.deepcopy(dict(model_receipt or {}))
        self.task_receipt = copy.deepcopy(dict(task_receipt or {}))
        self.sandbox_receipt = copy.deepcopy(dict(sandbox_receipt or {}))

    def run(self, task: Any, config: DecisionMenuConfig) -> dict[str, Any]:
        config.validate()
        actor = copy.deepcopy(task.actor)
        source = Path(actor["workspace_source"]).resolve()
        source_before = exact_tree_snapshot(source)
        menu_path = self.public_menu_root / f"{actor['task_id']}.json"
        menu = load_public_menu(
            menu_path,
            task_id=actor["task_id"],
            repo=actor["repo"],
            base_commit=actor["base_commit"],
            source_exact_sha256=source_before["sha256"],
        )
        identity = {
            "schema": RESULT_SCHEMA,
            "task_id": actor["task_id"],
            "model_key": self.model_key,
            "model_id": self.model_entry["repository"],
            "model_revision": self.model_entry["revision"],
            "source_exact_sha256": source_before["sha256"],
            "configuration": asdict(config),
            "retriever_version": RETRIEVER_VERSION,
            "public_menu_artifact_sha256": menu["artifact_sha256"],
            "runner_sha256": file_sha256(Path(__file__)),
        }
        run_id = object_sha256(identity)
        directory = (
            self.output_root
            / slug(self.model_key)
            / slug(actor["task_id"])
            / f"{config.arm.lower()}-seed-{config.seed}-{run_id[:12]}"
        )
        if directory.exists():
            raise FileExistsError(directory)
        directory.mkdir(parents=True)
        # This benchmark is read-only.  Reuse the sealed source tree rather
        # than copying gigabytes once per model/arm.  The only retrieval tool
        # is ``execute_evidence_window``, which has no write or shell surface.
        workspace = source

        write_json(directory / "public_menu.json", menu)
        if hasattr(self.model, "reset"):
            self.model.reset(seed=config.seed, temperature=0.0)
        if hasattr(self.model, "config"):
            self.model.config.max_context_tokens = config.context_tokens
        started = time.perf_counter()
        initial_note = (
            None
            if config.arm == "N0"
            else generate_decision_note(
                self.model,
                _note_prompt(actor["problem_statement"], menu),
                seed=config.seed,
                max_tokens=config.note_max_tokens,
            namespace="actor",
            )
        )
        initial = score_balanced_menu(
            self.model,
            problem_statement=actor["problem_statement"],
            menu=menu,
            decision_note=(
                initial_note["raw_text"] if initial_note is not None else None
            ),
        )
        trigger = retrieval_decision(
            config,
            task_id=actor["task_id"],
            model_key=self.model_key,
            initial_score=initial,
        )
        evidence: dict[str, Any] | None = None
        reconsideration_note: dict[str, Any] | None = None
        final = initial
        selected_path = initial["choice_path"]
        evidence_output = "NO_NEW_REPOSITORY_EVIDENCE"
        if trigger["retrieve"]:
            window = evidence_window(
                workspace,
                selected_path,
                menu["query_terms"],
            )
            execution = self.evidence_executor(
                workspace,
                window,
                max_output_chars=config.max_output_chars,
            )
            evidence = {
                "selected_label": initial["choice"],
                "selected_path": selected_path,
                "window": window,
                "execution": copy.deepcopy(execution),
                "workspace_unchanged": True,
            }
            evidence_output = str(execution.get("output", ""))
        if trigger["reconsider"]:
            reconsideration_note = generate_decision_note(
                self.model,
                _reconsideration_note_messages(
                    actor["problem_statement"],
                    menu,
                    initial_path=selected_path,
                    candidate_path=selected_path,
                    evidence_output=evidence_output,
                    evidence_was_retrieved=bool(trigger["retrieve"]),
                ),
                seed=config.seed + 1_000_003,
                max_tokens=config.note_max_tokens,
                namespace="reconsider",
            )
            final = score_balanced_menu(
                self.model,
                problem_statement=actor["problem_statement"],
                menu=menu,
                decision_note=(
                    initial_note["raw_text"] if initial_note is not None else None
                ),
                reconsideration={
                    "initial_path": selected_path,
                    "candidate_path": selected_path,
                    "evidence_output": evidence_output,
                    "reconsideration_note": reconsideration_note["raw_text"],
                    "evidence_was_retrieved": bool(trigger["retrieve"]),
                },
            )
        wall_seconds = time.perf_counter() - started
        source_unchanged = exact_tree_snapshot(source) == source_before
        if not source_unchanged:
            raise RuntimeError("decision-menu actor changed a source tree")

        actor_artifact = {
            "schema_version": RESULT_SCHEMA,
            "artifact_type": "actor_only_next_file_decision",
            "run_id": run_id,
            "status": "completed",
            "formal_evidence_eligible": False,
            "task_id": actor["task_id"],
            "repo": actor["repo"],
            "base_commit": actor["base_commit"],
            "public_problem_sha256": hashlib.sha256(
                actor["problem_statement"].encode()
            ).hexdigest(),
            "model_key": self.model_key,
            "model_id": self.model_entry["repository"],
            "model_revision": self.model_entry["revision"],
            "configuration": asdict(config),
            "menu": menu,
            "initial_decision_note": initial_note,
            "initial_decision": initial,
            "retrieval_decision": trigger,
            "evidence": evidence,
            "reconsideration_decision_note": reconsideration_note,
            "final_decision": final,
            "decision_changed": initial["choice"] != final["choice"],
            "shared_prefix_sha256": object_sha256(
                shared_prefix_projection(
                    task_id=actor["task_id"],
                    model_entry=self.model_entry,
                    seed=config.seed,
                    note_max_tokens=config.note_max_tokens,
                    menu=menu,
                    initial_note=initial_note,
                    initial_decision=initial,
                )
            ),
            "wall_seconds": wall_seconds,
            "source_workspace_unchanged": source_unchanged,
            "episode_workspace_unchanged": source_unchanged,
            "repository_copy_persisted": False,
            "model_receipt": self.model_receipt,
            "task_receipt": self.task_receipt,
            "sandbox_receipt": self.sandbox_receipt,
            "protected_evaluation": {
                "invoked": False,
                "private_material_available_to_actor": False,
                "outcome": "not_evaluated_by_actor_runner",
            },
        }
        result = write_sealed(directory / "actor_result.json", actor_artifact)
        print(
            json.dumps(
                {
                    "task_id": actor["task_id"],
                    "model": self.model_key,
                    "arm": config.arm,
                    "initial_choice": initial["choice"],
                    "final_choice": final["choice"],
                    "retrieved": trigger["retrieve"],
                    "output": str(directory),
                    "artifact_sha256": result["artifact_sha256"],
                },
                sort_keys=True,
            ),
            flush=True,
        )
        return result


def _has_opaque_handle(task_id: str) -> bool:
    directory = (
        PACKAGE_ROOT
        / "manifests"
        / "evaluator_handles"
        / "engineering_smoke"
        / task_id
    )
    handles = list(directory.glob("*.json")) if directory.is_dir() else []
    if len(handles) != 1:
        return False
    payload = json.loads(handles[0].read_text())
    return set(payload) == {"schema_version", "evaluator_id", "evaluator_receipt_sha256"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--task-id", action="append", required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=PACKAGE_ROOT / "runs" / "decision_menu_smoke_v2",
    )
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--max-tokens", type=int, default=8)
    parser.add_argument("--note-max-tokens", type=int, default=128)
    parser.add_argument("--trigger-threshold", type=float)
    parser.add_argument("--random-probability", type=float, default=0.0)
    parser.add_argument("--random-seed", type=int, default=20261122)
    parser.add_argument("--max-output-chars", type=int, default=12_000)
    parser.add_argument("--context-tokens", type=int, default=8192)
    parser.add_argument("--task-manifest", type=Path, default=DEFAULT_TASK_MANIFEST)
    parser.add_argument("--actor-manifest", type=Path, default=DEFAULT_ACTOR_MANIFEST)
    parser.add_argument("--model-manifest", type=Path, default=DEFAULT_MODEL_MANIFEST)
    parser.add_argument("--model-preflight", type=Path)
    parser.add_argument("--sandbox-receipt", type=Path, default=DEFAULT_SANDBOX_RECEIPT)
    parser.add_argument("--public-menu-root", type=Path, default=DEFAULT_PUBLIC_MENU_ROOT)
    args = parser.parse_args()

    # Only the optional engineering-smoke CLI needs the legacy full-agent
    # catalog and sandbox receipt. Importing the LCPL decision primitives does
    # not pull in that external harness.
    try:
        from ..core.episode import (
            load_engineering_smoke_catalog,
            sandbox_validation_receipt,
        )
    except ImportError:  # pragma: no cover
        from agentic_grounding_plan.live_agentic_v1.core.episode import (
            load_engineering_smoke_catalog,
            sandbox_validation_receipt,
        )

    catalog, task_receipt = load_engineering_smoke_catalog(
        args.task_manifest, args.actor_manifest
    )
    unknown = sorted(set(args.task_id) - set(catalog))
    if unknown:
        raise PermissionError(f"unqualified engineering-smoke tasks: {unknown}")
    without_private_boundary = sorted(
        task_id for task_id in set(args.task_id) if not _has_opaque_handle(task_id)
    )
    if without_private_boundary:
        raise PermissionError(
            "decision-menu smoke requires one qualified opaque evaluator handle: "
            f"{without_private_boundary}"
        )
    model_entry, model_receipt = load_model_receipt(
        args.model,
        args.model_manifest,
        preflight_path=args.model_preflight,
    )
    config = DecisionMenuConfig(
        arm=args.arm,
        seed=args.seed,
        max_tokens=args.max_tokens,
        note_max_tokens=args.note_max_tokens,
        trigger_threshold=args.trigger_threshold,
        random_probability=args.random_probability,
        random_seed=args.random_seed,
        max_output_chars=args.max_output_chars,
        context_tokens=args.context_tokens,
    )
    config.validate()
    model = build_model(model_entry, config)  # compatible config fields only
    runner = DecisionMenuRunner(
        model=model,
        model_key=args.model,
        model_entry=model_entry,
        output_root=args.output_root,
        public_menu_root=args.public_menu_root,
        model_receipt=model_receipt,
        task_receipt=task_receipt,
        sandbox_receipt=sandbox_validation_receipt(args.sandbox_receipt),
    )
    for task_id in sorted(set(args.task_id)):
        runner.run(catalog[task_id], config)


if __name__ == "__main__":
    main()
