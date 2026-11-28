"""Deterministic multi-window reads for an explicitly chosen candidate file."""

from __future__ import annotations

from collections import Counter
import math
from pathlib import Path
from typing import Any, Sequence

from ..core.artifacts import file_sha256, object_sha256


def _safe_relative_path(value: str) -> bool:
    path = Path(value)
    return bool(value) and not path.is_absolute() and ".." not in path.parts


def read_candidate_evidence(
    source: Path,
    relative_path: str,
    query_terms: Sequence[str],
    *,
    max_chars: int,
    max_windows: int = 3,
    radius: int = 40,
) -> dict[str, Any]:
    """Return several non-overlapping public-query-matched excerpts.

    A single highest-scoring line can land in a long docstring even when the
    useful implementation is elsewhere in the correct file.  This reader
    ranks lines with rarity-weighted public query terms, selects up to three
    non-overlapping windows, then emits them in source order.  It remains a
    fixed read-only action: no model output or private label affects selection.
    """

    if max_chars <= 0 or max_windows <= 0 or radius < 0:
        raise ValueError("retrieval limits must be positive")
    if not _safe_relative_path(relative_path):
        raise ValueError(f"unsafe candidate path: {relative_path!r}")
    source = Path(source).resolve()
    unresolved = source / relative_path
    if unresolved.is_symlink():
        raise ValueError("candidate evidence may not follow a symlink")
    path = unresolved.resolve()
    if source not in path.parents or not path.is_file():
        raise FileNotFoundError(relative_path)
    before = file_sha256(path)
    lines = path.read_text(errors="replace").splitlines()
    terms = tuple(
        dict.fromkeys(str(term).strip().lower() for term in query_terms if str(term).strip())
    )
    frequency = Counter()
    lowered = [line.lower() for line in lines]
    for term in terms:
        frequency[term] = sum(term in line for line in lowered)
    ranked: list[tuple[float, int, tuple[str, ...]]] = []
    for index, line in enumerate(lowered):
        hits = tuple(term for term in terms if term in line)
        if not hits:
            continue
        score = math.fsum(
            (1.0 + math.log1p(len(term))) / math.sqrt(max(1, frequency[term]))
            for term in hits
        )
        ranked.append((score, index, hits))
    ranked.sort(key=lambda row: (-row[0], row[1]))
    selected: list[tuple[float, int, tuple[str, ...]]] = []
    for row in ranked:
        _, index, _ = row
        if any(abs(index - prior[1]) <= 2 * radius for prior in selected):
            continue
        selected.append(row)
        if len(selected) == max_windows:
            break
    if not selected:
        selected = [(0.0, 0, ())]

    windows: list[dict[str, Any]] = []
    chunks: list[str] = []
    for score, index, hits in sorted(selected, key=lambda row: row[1]):
        start = max(1, index + 1 - radius)
        end = min(len(lines), index + 1 + radius)
        if not lines:
            start = end = 1
        header = f"--- {relative_path}: lines {start}-{end} ---\n"
        chunk = "\n".join(lines[start - 1 : end])
        if chunk:
            chunk += "\n"
        chunks.append(header + chunk)
        windows.append(
            {
                "center_line": index + 1,
                "start_line": start,
                "end_line": end,
                "weighted_public_term_score": score,
                "matched_terms_at_center": list(hits),
            }
        )
    raw_output = "\n".join(chunks)
    output = raw_output[:max_chars]
    after = file_sha256(path)
    if before != after:
        raise RuntimeError("multi-window evidence read changed the source file")
    return {
        "path": relative_path,
        "execution_backend": "fixed in-process read-only multi-window extractor; no shell",
        "selection_rule": (
            "rarity-weighted public query-term line ranking; up to three non-overlapping "
            "fixed-radius windows; emitted in source order"
        ),
        "max_windows": max_windows,
        "radius": radius,
        "windows": windows,
        "window_selection_sha256": object_sha256(windows),
        "query_terms_sha256": object_sha256(list(terms)),
        "output": output,
        "raw_output_character_count": len(raw_output),
        "output_character_count": len(output),
        "output_truncated": len(output) < len(raw_output),
        "selected_file_sha256_before": before,
        "selected_file_sha256_after": after,
        "returncode": 0,
    }
