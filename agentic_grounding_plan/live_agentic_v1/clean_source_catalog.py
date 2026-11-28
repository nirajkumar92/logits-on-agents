#!/usr/bin/env python3
"""Audit and non-destructively rematerialize pristine LCPL FIT/DEV sources.

The current v2 allocation contains 160 authorized FIT/DEV task IDs: 100
archive-backed v2 additions and 60 inherited v1 report-pool rows.  Existing
source trees are treated as untrusted runtime products because Python/pytest
may have written ``__pycache__`` and ``.pyc`` files into them.  This module
never deletes, edits, chmods, or otherwise repairs those trees in place.

Instead it verifies the frozen public manifests, original receipts, and local
archive hashes, safely extracts every authorized source into one fresh staging
root, computes exact tree receipts, recursively makes the published sources
owner-read-only, and atomically publishes a sealed unified catalog.  TEST and
reserve IDs are structurally excluded before any extraction.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
from typing import Any, Mapping, Sequence

try:
    from .build_task_manifest import object_sha256
    from .build_task_manifest_v2 import validate_v2
    from .fetch_v2_sources import (
        EXPECTED_V2_MANIFEST_SHA256,
        SourceFetchError,
        cache_paths,
        file_sha256,
        receipt_path,
        safe_extract_archive,
        select_fetch_rows,
        source_tree_receipt,
    )
except ImportError:  # pragma: no cover - direct CLI use
    from build_task_manifest import object_sha256
    from build_task_manifest_v2 import validate_v2
    from fetch_v2_sources import (
        EXPECTED_V2_MANIFEST_SHA256,
        SourceFetchError,
        cache_paths,
        file_sha256,
        receipt_path,
        safe_extract_archive,
        select_fetch_rows,
        source_tree_receipt,
    )


HERE = Path(__file__).resolve().parent
STUDY = HERE.parent / "study"
DEFAULT_V2_MANIFEST = HERE / "manifests" / "task_manifest_v2.json"
DEFAULT_V1_MANIFEST = HERE / "manifests" / "task_manifest.json"
DEFAULT_V2_CACHE = HERE / "source_cache_v2"
DEFAULT_V1_ROOT = STUDY / "recalibration_v2"
DEFAULT_V1_CANDIDATES = DEFAULT_V1_ROOT / "candidate_manifest.json"
DEFAULT_CLEAN_ROOT = HERE / "clean_source_cache_v2"
DEFAULT_CATALOG = DEFAULT_CLEAN_ROOT / "catalog.json"

CATALOG_SCHEMA = "lcpl-clean-source-catalog-v2"
AUDIT_SCHEMA = "lcpl-source-contamination-audit-v1"
SMOKE_SCHEMA = "lcpl-clean-source-smoke-v1"
V1_CANDIDATE_FILE_SHA256 = (
    "623dc3328856076b3a881316433ed3df8bcb09e9274f8900432c2c714eaa1484"
)
ALLOWED_SPLITS = ("fit", "dev")
TASK_RE = re.compile(r"[A-Za-z0-9_.-]+\Z")
SHA_RE = re.compile(r"[0-9a-f]{64}\Z")


class CleanSourceError(RuntimeError):
    """Raised when provenance, extraction, publication, or catalog checks fail."""


@dataclass(frozen=True)
class SourceSpec:
    task_id: str
    split: str
    repo: str
    version: str
    base_commit: str
    allocation_generation: str
    archive_path: Path
    archive_sha256: str
    archive_bytes: int
    original_source_path: Path
    original_receipt_path: Path
    original_receipt_file_sha256: str
    original_receipt_id: str
    original_receipt_kind: str
    expected_clean_tree_sha256: str | None = None

    @property
    def clean_directory_name(self) -> str:
        return f"{self.task_id}--{self.base_commit[:12]}"


def _sealed(body: Mapping[str, Any]) -> dict[str, Any]:
    payload = dict(body)
    return payload | {"artifact_sha256": object_sha256(payload)}


def _verify_sealed(payload: Mapping[str, Any], schema: str) -> dict[str, Any]:
    body = dict(payload)
    seal = body.pop("artifact_sha256", None)
    if body.get("schema_version") != schema or seal != object_sha256(body):
        raise CleanSourceError(f"invalid {schema} seal")
    return dict(payload)


def _write_new_json(path: Path, payload: Mapping[str, Any]) -> None:
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"refusing to overwrite artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    if temporary.exists() or temporary.is_symlink():
        raise FileExistsError(f"temporary artifact path already exists: {temporary}")
    data = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode()
    with temporary.open("xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    try:
        # A hard-link publication is atomic and, unlike Path.replace(), cannot
        # overwrite a path created by a concurrent process after the checks
        # above.  The temporary file and destination share a parent/filesystem.
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _under(path: Path, root: Path, label: str) -> Path:
    resolved = Path(path).resolve()
    try:
        resolved.relative_to(Path(root).resolve())
    except ValueError as exc:
        raise CleanSourceError(f"{label} escapes its authorized root: {resolved}") from exc
    return resolved


def _validate_sha(value: Any, label: str) -> str:
    text = str(value)
    if not SHA_RE.fullmatch(text):
        raise CleanSourceError(f"{label} is not a lowercase SHA-256 digest")
    return text


def _read_json(path: Path, label: str) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise CleanSourceError(f"{label} is absent or a symlink: {path}")
    try:
        value = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise CleanSourceError(f"{label} is unreadable: {path}") from exc
    if not isinstance(value, dict):
        raise CleanSourceError(f"{label} must contain a JSON object")
    return value


def _v2_spec(
    entry: Mapping[str, Any],
    fetch_row: Any,
    *,
    cache_root: Path,
    manifest_sha256: str,
    verify_archive: bool,
) -> SourceSpec:
    task_id = str(entry["task_id"])
    paths = cache_paths(cache_root, fetch_row)
    receipt_file = receipt_path(cache_root, task_id)
    receipt = _read_json(receipt_file, "v2 source receipt")
    body = dict(receipt)
    claimed = body.pop("receipt_sha256", None)
    if not isinstance(claimed, str) or object_sha256(body) != claimed:
        raise CleanSourceError(f"v2 source receipt seal mismatch: {task_id}")
    expected = {
        "manifest_artifact_sha256": manifest_sha256,
        "manifest_row_sha256": fetch_row.row_sha256,
        "split": entry["partition"],
        "task_id": task_id,
        "repo": entry["repo"],
        "version": entry["version"],
        "base_commit": entry["base_commit"],
        "source_archive_url": entry["source_archive_url"],
        "allocation_generation": "v2_fresh_reserve_reallocation",
        "archive_relpath": paths.archive.resolve().relative_to(
            cache_root.resolve()
        ).as_posix(),
        "source_relpath": paths.source.resolve().relative_to(
            cache_root.resolve()
        ).as_posix(),
    }
    if any(receipt.get(key) != value for key, value in expected.items()):
        raise CleanSourceError(f"v2 source receipt identity mismatch: {task_id}")
    archive = _under(paths.archive, cache_root / "archives", "v2 archive")
    if archive.is_symlink() or not archive.is_file():
        raise CleanSourceError(f"v2 archive is absent or unsafe: {archive}")
    archive_sha = _validate_sha(receipt.get("archive_sha256"), "v2 archive hash")
    archive_bytes = int(receipt.get("archive_bytes", -1))
    if archive_bytes != archive.stat().st_size:
        raise CleanSourceError(f"v2 archive size mismatch: {task_id}")
    if verify_archive and file_sha256(archive) != archive_sha:
        raise CleanSourceError(f"v2 archive hash mismatch: {task_id}")
    return SourceSpec(
        task_id=task_id,
        split=str(entry["partition"]),
        repo=str(entry["repo"]),
        version=str(entry["version"]),
        base_commit=str(entry["base_commit"]),
        allocation_generation="v2_fresh_reserve_reallocation",
        archive_path=archive,
        archive_sha256=archive_sha,
        archive_bytes=archive_bytes,
        original_source_path=_under(paths.source, cache_root / "sources", "v2 source"),
        original_receipt_path=receipt_file.resolve(),
        original_receipt_file_sha256=file_sha256(receipt_file),
        original_receipt_id=claimed,
        original_receipt_kind="sealed_v2_source_receipt",
        expected_clean_tree_sha256=_validate_sha(
            receipt.get("source_tree_sha256"), "v2 clean tree hash"
        ),
    )


def _v1_spec(
    entry: Mapping[str, Any],
    candidate: Mapping[str, Any],
    *,
    v1_root: Path,
    candidate_file_sha256: str,
    verify_archive: bool,
) -> SourceSpec:
    task_id = str(entry["task_id"])
    expected_identity = {
        "task_id": task_id,
        "repo": str(entry["repo"]),
        "base_commit": str(entry["base_commit"]),
    }
    observed_identity = {
        "task_id": str(candidate.get("task_id")),
        "repo": str(candidate.get("repo")),
        "base_commit": str(candidate.get("base_commit")),
    }
    if observed_identity != expected_identity:
        raise CleanSourceError(f"v1 candidate/v2 identity mismatch: {task_id}")
    receipt_file = _under(
        v1_root / "source_receipts" / f"{task_id}.json",
        v1_root / "source_receipts",
        "v1 source receipt",
    )
    receipt = _read_json(receipt_file, "v1 source receipt")
    for field, value in (
        ("task_id", task_id),
        ("repo", entry["repo"]),
        ("base_commit", entry["base_commit"]),
        ("candidate_manifest_sha256", candidate_file_sha256),
        ("status", "public_source_downloaded_and_safely_extracted"),
    ):
        if receipt.get(field) != value:
            raise CleanSourceError(f"v1 source receipt {field} mismatch: {task_id}")
    expected_archive = _under(
        v1_root / "archives" / f"{task_id}.tar.gz",
        v1_root / "archives",
        "v1 archive",
    )
    if Path(str(receipt.get("archive", ""))).resolve() != expected_archive:
        raise CleanSourceError(f"v1 receipt archive path mismatch: {task_id}")
    expected_source = _under(
        v1_root / "sources" / task_id,
        v1_root / "sources",
        "v1 source",
    )
    if Path(str(receipt.get("workspace_source", ""))).resolve() != expected_source:
        raise CleanSourceError(f"v1 receipt source path mismatch: {task_id}")
    if expected_archive.is_symlink() or not expected_archive.is_file():
        raise CleanSourceError(f"v1 archive is absent or unsafe: {expected_archive}")
    archive_sha = _validate_sha(receipt.get("archive_sha256"), "v1 archive hash")
    archive_bytes = int(receipt.get("archive_bytes", -1))
    if archive_bytes != expected_archive.stat().st_size:
        raise CleanSourceError(f"v1 archive size mismatch: {task_id}")
    if verify_archive and file_sha256(expected_archive) != archive_sha:
        raise CleanSourceError(f"v1 archive hash mismatch: {task_id}")
    return SourceSpec(
        task_id=task_id,
        split=str(entry["partition"]),
        repo=str(entry["repo"]),
        version=str(entry["version"]),
        base_commit=str(entry["base_commit"]),
        allocation_generation="v1_prior_report_pool",
        archive_path=expected_archive,
        archive_sha256=archive_sha,
        archive_bytes=archive_bytes,
        original_source_path=expected_source,
        original_receipt_path=receipt_file,
        original_receipt_file_sha256=file_sha256(receipt_file),
        original_receipt_id=file_sha256(receipt_file),
        original_receipt_kind="legacy_v1_receipt_file_sha256",
        expected_clean_tree_sha256=None,
    )


def load_source_specs(
    *,
    v2_manifest_path: Path = DEFAULT_V2_MANIFEST,
    v1_manifest_path: Path = DEFAULT_V1_MANIFEST,
    v2_cache_root: Path = DEFAULT_V2_CACHE,
    v1_root: Path = DEFAULT_V1_ROOT,
    v1_candidate_path: Path = DEFAULT_V1_CANDIDATES,
    verify_archives: bool = True,
) -> tuple[list[SourceSpec], dict[str, Any]]:
    """Load exactly the current 160 FIT/DEV specs and verify local provenance."""

    v2 = _read_json(Path(v2_manifest_path), "v2 task manifest")
    v1 = _read_json(Path(v1_manifest_path), "v1 task manifest")
    validate_v2(v2, v1)
    if v2.get("artifact_sha256") != EXPECTED_V2_MANIFEST_SHA256:
        raise CleanSourceError("unexpected v2 task manifest artifact")
    candidate_path = Path(v1_candidate_path).resolve()
    candidate_sha = file_sha256(candidate_path)
    if candidate_sha != V1_CANDIDATE_FILE_SHA256:
        raise CleanSourceError("legacy v1 candidate manifest file hash changed")
    candidates_payload = _read_json(candidate_path, "v1 candidate manifest")
    candidates = {
        str(row["task_id"]): row for row in candidates_payload.get("candidates", [])
    }
    if len(candidates) != 60:
        raise CleanSourceError("legacy v1 candidate manifest must contain 60 unique tasks")

    fit_dev_entries = [
        dict(entry)
        for split in ALLOWED_SPLITS
        for entry in v2["partitions"][split]
    ]
    fit_dev_ids = {str(entry["task_id"]) for entry in fit_dev_entries}
    protected_ids = {
        str(entry["task_id"])
        for split in ("test_id_locked", "test_ood_locked", "test_reserves_locked_v2")
        for entry in v2["partitions"][split]
    }
    if len(fit_dev_entries) != 160 or len(fit_dev_ids) != 160:
        raise CleanSourceError("current v2 FIT/DEV allocation must contain 160 unique tasks")
    if fit_dev_ids & protected_ids:
        raise CleanSourceError("current v2 FIT/DEV allocation intersects TEST/reserves")
    fetch_rows = {
        row.task_id: row for row in select_fetch_rows(v2, scope="added")
    }
    generations = {
        str(entry["task_id"]): str(entry.get("allocation_generation", ""))
        for entry in fit_dev_entries
    }
    v2_ids = {task_id for task_id, value in generations.items() if value == "v2_fresh_reserve_reallocation"}
    v1_ids = {task_id for task_id, value in generations.items() if value == "v1_prior_report_pool"}
    if len(v2_ids) != 100 or len(v1_ids) != 60 or v1_ids != set(candidates):
        raise CleanSourceError("v1/v2 FIT/DEV provenance partition is not 60/100")

    specs: list[SourceSpec] = []
    for entry in sorted(fit_dev_entries, key=lambda row: (row["partition"], row["task_id"])):
        task_id = str(entry["task_id"])
        if task_id in v2_ids:
            row = fetch_rows.get(task_id)
            if row is None:
                raise CleanSourceError(f"v2 fetch row is absent: {task_id}")
            specs.append(
                _v2_spec(
                    entry,
                    row,
                    cache_root=Path(v2_cache_root).resolve(),
                    manifest_sha256=str(v2["artifact_sha256"]),
                    verify_archive=verify_archives,
                )
            )
        else:
            specs.append(
                _v1_spec(
                    entry,
                    candidates[task_id],
                    v1_root=Path(v1_root).resolve(),
                    candidate_file_sha256=candidate_sha,
                    verify_archive=verify_archives,
                )
            )
    provenance = {
        "v2_manifest_path": str(Path(v2_manifest_path).resolve()),
        "v2_manifest_file_sha256": file_sha256(Path(v2_manifest_path)),
        "v2_manifest_artifact_sha256": v2["artifact_sha256"],
        "v1_manifest_path": str(Path(v1_manifest_path).resolve()),
        "v1_manifest_file_sha256": file_sha256(Path(v1_manifest_path)),
        "v1_manifest_artifact_sha256": v1["artifact_sha256"],
        "v1_candidate_manifest_path": str(candidate_path),
        "v1_candidate_manifest_file_sha256": candidate_sha,
        "authorized_fit_dev_ids_sha256": object_sha256(sorted(fit_dev_ids)),
        "protected_ids_sha256": object_sha256(sorted(protected_ids)),
        "protected_id_count": len(protected_ids),
    }
    return specs, provenance


def _contamination_record(spec: SourceSpec) -> dict[str, Any]:
    root = spec.original_source_path
    record: dict[str, Any] = {
        "task_id": spec.task_id,
        "split": spec.split,
        "allocation_generation": spec.allocation_generation,
        "original_source_path": str(root),
        "source_present": root.is_dir() and not root.is_symlink(),
        "pycache_directories": 0,
        "pyc_files": 0,
        "writable_regular_files": 0,
        "tree_matches_original_receipt": None,
    }
    if not record["source_present"]:
        record["contaminated"] = True
        return record
    for base, names, files in os.walk(root, topdown=True, followlinks=False):
        record["pycache_directories"] += sum(name == "__pycache__" for name in names)
        for name in files:
            path = Path(base) / name
            if name.endswith(".pyc"):
                record["pyc_files"] += 1
            if not path.is_symlink() and path.is_file() and path.stat().st_mode & 0o222:
                record["writable_regular_files"] += 1
    if spec.expected_clean_tree_sha256 is not None:
        observed = source_tree_receipt(root)
        record["current_source_tree_sha256"] = observed["source_tree_sha256"]
        record["tree_matches_original_receipt"] = (
            observed["source_tree_sha256"] == spec.expected_clean_tree_sha256
        )
    record["contaminated"] = bool(
        record["pycache_directories"]
        or record["pyc_files"]
        or record["tree_matches_original_receipt"] is False
    )
    return record


def audit_existing_sources(
    specs: Sequence[SourceSpec], provenance: Mapping[str, Any]
) -> dict[str, Any]:
    records = [_contamination_record(spec) for spec in specs]
    body = {
        "schema_version": AUDIT_SCHEMA,
        "artifact_type": "read_only_existing_source_integrity_audit",
        "status": "audit_only_no_source_mutation",
        "provenance": dict(provenance),
        "authorized_splits": list(ALLOWED_SPLITS),
        "task_count": len(records),
        "v1_task_count": sum(row["allocation_generation"] == "v1_prior_report_pool" for row in records),
        "v2_task_count": sum(row["allocation_generation"] == "v2_fresh_reserve_reallocation" for row in records),
        "test_or_reserve_intersection": [],
        "missing_source_count": sum(not row["source_present"] for row in records),
        "tasks_with_pycache": sum(row["pycache_directories"] > 0 for row in records),
        "tasks_with_pyc": sum(row["pyc_files"] > 0 for row in records),
        "v2_tree_mismatch_count": sum(row["tree_matches_original_receipt"] is False for row in records),
        "contaminated_task_count": sum(bool(row.get("contaminated")) for row in records),
        "records": records,
        "interpretation": (
            "Existing trees are runtime products only. Local verified archives are the "
            "authority for non-destructive rematerialization. Legacy v1 receipts did not "
            "record a tree hash, so their pristine tree hash is established only from a "
            "fresh safe extraction."
        ),
    }
    return _sealed(body)


def make_owner_read_only(root: Path) -> None:
    """Remove all group/other access and owner write bits without following links."""

    root = Path(root).resolve()
    directories: list[Path] = []
    for base, names, files in os.walk(root, topdown=True, followlinks=False):
        base_path = Path(base)
        directories.append(base_path)
        kept = []
        for name in names:
            path = base_path / name
            if path.is_symlink():
                continue
            kept.append(name)
        names[:] = kept
        for name in files:
            path = base_path / name
            if path.is_symlink():
                continue
            mode = path.stat().st_mode
            path.chmod(0o500 if mode & 0o111 else 0o400)
    for directory in reversed(directories):
        directory.chmod(0o500)


def verify_owner_read_only(root: Path) -> dict[str, int]:
    regular_files = directories = symlinks = 0
    for base, names, files in os.walk(root, topdown=True, followlinks=False):
        base_path = Path(base)
        if base_path.stat().st_mode & 0o277:
            raise CleanSourceError(f"clean source directory is not owner-read-only: {base_path}")
        directories += 1
        kept = []
        for name in names:
            path = base_path / name
            if path.is_symlink():
                symlinks += 1
                continue
            kept.append(name)
        names[:] = kept
        for name in files:
            path = base_path / name
            if path.is_symlink():
                symlinks += 1
                continue
            regular_files += 1
            if path.stat().st_mode & 0o277:
                raise CleanSourceError(f"clean source file is not owner-read-only: {path}")
    return {"regular_files": regular_files, "directories": directories, "symlinks": symlinks}


def materialize_clean_catalog(
    specs: Sequence[SourceSpec],
    provenance: Mapping[str, Any],
    *,
    destination_root: Path = DEFAULT_CLEAN_ROOT,
    max_extracted_bytes: int = 4 * 1024**3,
) -> dict[str, Any]:
    """Publish one new immutable-style source root; never overwrite a path."""

    destination = Path(destination_root).resolve()
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"clean source destination already exists: {destination}")
    if len(specs) != 160 or len({spec.task_id for spec in specs}) != 160:
        raise CleanSourceError("clean catalog publication requires all 160 unique tasks")
    if {spec.split for spec in specs} - set(ALLOWED_SPLITS):
        raise PermissionError("clean catalog publication accepts FIT/DEV only")
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=f".{destination.name}.staging-", dir=destination.parent)
    )
    read_only_applied = False
    try:
        staging_sources = staging / "sources"
        staging_sources.mkdir()
        final_sources = destination / "sources"
        entries: list[dict[str, Any]] = []
        staged_roots: list[Path] = []
        for spec in sorted(specs, key=lambda item: (item.split, item.task_id)):
            staged_source = staging_sources / spec.clean_directory_name
            extraction = safe_extract_archive(
                spec.archive_path,
                staged_source,
                repo=spec.repo,
                base_commit=spec.base_commit,
                max_extracted_bytes=max_extracted_bytes,
            )
            tree = source_tree_receipt(staged_source)
            if (
                spec.expected_clean_tree_sha256 is not None
                and tree["source_tree_sha256"] != spec.expected_clean_tree_sha256
            ):
                raise CleanSourceError(
                    f"fresh v2 extraction differs from its original tree receipt: {spec.task_id}"
                )
            final_source = final_sources / spec.clean_directory_name
            entries.append(
                {
                    "task_id": spec.task_id,
                    "split": spec.split,
                    "repo": spec.repo,
                    "version": spec.version,
                    "base_commit": spec.base_commit,
                    "allocation_generation": spec.allocation_generation,
                    "source_path": str(final_source),
                    **tree,
                    "archive_path": str(spec.archive_path),
                    "archive_sha256": spec.archive_sha256,
                    "archive_bytes": spec.archive_bytes,
                    "original_source_path_not_used": str(spec.original_source_path),
                    "original_receipt_path": str(spec.original_receipt_path),
                    "original_receipt_file_sha256": spec.original_receipt_file_sha256,
                    "original_receipt_id": spec.original_receipt_id,
                    "original_receipt_kind": spec.original_receipt_kind,
                    "extraction": extraction,
                    "owner_read_only": True,
                }
            )
            staged_roots.append(staged_source)

        body = {
            "schema_version": CATALOG_SCHEMA,
            "artifact_type": "unified_pristine_fit_dev_source_catalog",
            "status": "sealed_fresh_extraction_owner_read_only",
            "authorized_splits": list(ALLOWED_SPLITS),
            "task_count": len(entries),
            "v1_task_count": sum(row["allocation_generation"] == "v1_prior_report_pool" for row in entries),
            "v2_task_count": sum(row["allocation_generation"] == "v2_fresh_reserve_reallocation" for row in entries),
            "test_or_reserve_intersection": [],
            "destination_root": str(destination),
            "source_root": str(final_sources),
            "provenance": dict(provenance),
            "restorer_source_sha256": file_sha256(Path(__file__)),
            "safe_extractor_source_sha256": file_sha256(HERE / "fetch_v2_sources.py"),
            "entries": entries,
            "entries_sha256": object_sha256(entries),
            "immutability_contract": (
                "fresh extraction only; destination must not exist; every regular file is "
                "owner-read-only and every directory owner-read/execute-only; original caches "
                "are never modified"
            ),
        }
        catalog = _sealed(body)
        staged_catalog = staging / "catalog.json"
        _write_new_json(staged_catalog, catalog)
        # From this point a failed staging tree is intentionally retained for
        # inspection: recursive deletion of a partially chmod'ed tree is both
        # error-prone and contrary to the append-only failure contract.
        read_only_applied = True
        for source in staged_roots:
            make_owner_read_only(source)
            verify_owner_read_only(source)
        staged_catalog.chmod(0o400)
        staging_sources.chmod(0o500)
        staging.chmod(0o500)
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(
                f"clean source destination appeared during publication: {destination}"
            )
        # os.rename is an atomic same-filesystem publication.  The immediately
        # preceding recheck and unique staging name prevent ordinary accidental
        # replacement; callers must still serialize publishers to one root.
        os.rename(staging, destination)
        return validate_clean_source_catalog(
            destination / "catalog.json", verify_files=True
        )
    except Exception:
        # Before chmod, the staging root is ordinary disposable output.  Once
        # read-only publication has begun, retain a failed staging tree for
        # explicit inspection rather than silently forcing deletion.
        if staging.exists() and not read_only_applied:
            shutil.rmtree(staging)
        raise


def materialize_source_smoke(
    spec: SourceSpec,
    *,
    destination_root: Path,
    max_extracted_bytes: int = 4 * 1024**3,
) -> dict[str, Any]:
    """Exercise one real archive through the publication path without a formal catalog."""

    destination = Path(destination_root).resolve()
    if spec.split not in ALLOWED_SPLITS:
        raise PermissionError("clean source smoke accepts current FIT/DEV tasks only")
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"clean source smoke destination exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=f".{destination.name}.staging-", dir=destination.parent)
    )
    read_only_applied = False
    try:
        source = staging / "source"
        extraction = safe_extract_archive(
            spec.archive_path,
            source,
            repo=spec.repo,
            base_commit=spec.base_commit,
            max_extracted_bytes=max_extracted_bytes,
        )
        tree = source_tree_receipt(source)
        if (
            spec.expected_clean_tree_sha256 is not None
            and tree["source_tree_sha256"] != spec.expected_clean_tree_sha256
        ):
            raise CleanSourceError("smoke extraction differs from the original clean receipt")
        body = {
            "schema_version": SMOKE_SCHEMA,
            "artifact_type": "single_task_nonformal_clean_source_smoke",
            "status": "sealed_fresh_extraction_owner_read_only",
            "formal_catalog_eligible": False,
            "task_id": spec.task_id,
            "split": spec.split,
            "repo": spec.repo,
            "base_commit": spec.base_commit,
            "source_path": str(destination / "source"),
            **tree,
            "archive_path": str(spec.archive_path),
            "archive_sha256": spec.archive_sha256,
            "archive_bytes": spec.archive_bytes,
            "original_receipt_path": str(spec.original_receipt_path),
            "original_receipt_file_sha256": spec.original_receipt_file_sha256,
            "extraction": extraction,
            "test_or_reserve_material_opened": False,
        }
        receipt = _sealed(body)
        staged_receipt = staging / "smoke_receipt.json"
        _write_new_json(staged_receipt, receipt)
        read_only_applied = True
        make_owner_read_only(source)
        verify_owner_read_only(source)
        staged_receipt.chmod(0o400)
        staging.chmod(0o500)
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(
                f"clean source smoke destination appeared during publication: {destination}"
            )
        os.rename(staging, destination)
        reopened = _verify_sealed(
            _read_json(destination / "smoke_receipt.json", "smoke receipt"),
            SMOKE_SCHEMA,
        )
        if source_tree_receipt(destination / "source") != tree:
            raise CleanSourceError("published smoke source differs from staged extraction")
        verify_owner_read_only(destination / "source")
        return reopened
    except Exception:
        if staging.exists() and not read_only_applied:
            shutil.rmtree(staging)
        raise


def validate_clean_source_catalog(
    catalog_path: Path = DEFAULT_CATALOG,
    *,
    verify_files: bool = True,
    v2_manifest_path: Path = DEFAULT_V2_MANIFEST,
    v1_manifest_path: Path = DEFAULT_V1_MANIFEST,
    v2_cache_root: Path = DEFAULT_V2_CACHE,
    v1_root: Path = DEFAULT_V1_ROOT,
    v1_candidate_path: Path = DEFAULT_V1_CANDIDATES,
) -> dict[str, Any]:
    """Verify the sealed catalog and optionally every archive/source hash."""

    path = Path(catalog_path).resolve()
    catalog = _verify_sealed(_read_json(path, "clean source catalog"), CATALOG_SCHEMA)
    if catalog.get("status") != "sealed_fresh_extraction_owner_read_only":
        raise CleanSourceError("clean source catalog status is invalid")
    # Reload the exact authorized source plan, including v1/v2 manifest seals,
    # receipt identities, and archive paths.  A JSON artifact hash is an
    # integrity checksum rather than a signature; validation must bind the
    # catalog to the independently frozen inputs rather than trust fields that
    # a newly constructed catalog merely repeats.
    specs, expected_provenance = load_source_specs(
        v2_manifest_path=Path(v2_manifest_path),
        v1_manifest_path=Path(v1_manifest_path),
        v2_cache_root=Path(v2_cache_root),
        v1_root=Path(v1_root),
        v1_candidate_path=Path(v1_candidate_path),
        verify_archives=False,
    )
    specs_by_id = {spec.task_id: spec for spec in specs}
    v2 = _read_json(Path(v2_manifest_path), "v2 task manifest")
    for field, value in expected_provenance.items():
        if catalog.get("provenance", {}).get(field) != value:
            raise CleanSourceError(f"clean source catalog provenance mismatch: {field}")
    expected_rows = {
        str(entry["task_id"]): entry
        for split in ALLOWED_SPLITS
        for entry in v2["partitions"][split]
    }
    protected_ids = {
        str(entry["task_id"])
        for split in ("test_id_locked", "test_ood_locked", "test_reserves_locked_v2")
        for entry in v2["partitions"][split]
    }
    entries = catalog.get("entries")
    if not isinstance(entries, list) or len(entries) != 160:
        raise CleanSourceError("clean source catalog must contain 160 entries")
    by_id = {str(entry.get("task_id")): entry for entry in entries}
    if len(by_id) != 160 or set(by_id) != set(expected_rows):
        raise CleanSourceError("clean source catalog IDs differ from v2 FIT/DEV")
    if set(by_id) & protected_ids or catalog.get("test_or_reserve_intersection") != []:
        raise PermissionError("clean source catalog intersects TEST/reserves")
    if catalog.get("entries_sha256") != object_sha256(entries):
        raise CleanSourceError("clean source catalog entries hash mismatch")
    root = path.parent
    if Path(str(catalog.get("destination_root"))).resolve() != root:
        raise CleanSourceError("clean source catalog destination moved")
    source_root = _under(
        Path(str(catalog.get("source_root"))), root, "clean source container"
    )
    if source_root != root / "sources":
        raise CleanSourceError("clean source catalog source root changed")
    for immutable_path, expected_mode in (
        (root, 0o500),
        (source_root, 0o500),
        (path, 0o400),
    ):
        if immutable_path.stat().st_mode & 0o777 != expected_mode:
            raise CleanSourceError(
                f"clean source catalog container mode changed: {immutable_path}"
            )
    for task_id, entry in by_id.items():
        expected = expected_rows[task_id]
        spec = specs_by_id[task_id]
        for field in ("repo", "version", "base_commit", "allocation_generation"):
            if entry.get(field) != expected.get(field):
                raise CleanSourceError(f"clean source {field} mismatch: {task_id}")
        if entry.get("split") != expected.get("partition"):
            raise CleanSourceError(f"clean source split mismatch: {task_id}")
        provenance_fields = {
            "archive_path": str(spec.archive_path),
            "archive_sha256": spec.archive_sha256,
            "archive_bytes": spec.archive_bytes,
            "original_source_path_not_used": str(spec.original_source_path),
            "original_receipt_path": str(spec.original_receipt_path),
            "original_receipt_file_sha256": spec.original_receipt_file_sha256,
            "original_receipt_id": spec.original_receipt_id,
            "original_receipt_kind": spec.original_receipt_kind,
            "owner_read_only": True,
        }
        if any(entry.get(field) != value for field, value in provenance_fields.items()):
            raise CleanSourceError(f"clean source provenance mismatch: {task_id}")
        if (
            spec.expected_clean_tree_sha256 is not None
            and entry.get("source_tree_sha256") != spec.expected_clean_tree_sha256
        ):
            raise CleanSourceError(f"clean source original tree mismatch: {task_id}")
        source = _under(Path(str(entry["source_path"])), root / "sources", "clean source")
        if source.name != f"{task_id}--{str(entry['base_commit'])[:12]}":
            raise CleanSourceError(f"clean source directory name mismatch: {task_id}")
        if verify_files:
            observed = source_tree_receipt(source)
            for field, value in observed.items():
                if entry.get(field) != value:
                    raise CleanSourceError(f"clean source tree mismatch: {task_id}")
            verify_owner_read_only(source)
            archive = Path(str(entry["archive_path"]))
            if archive.is_symlink() or not archive.is_file():
                raise CleanSourceError(f"catalog archive missing or unsafe: {task_id}")
            if archive.stat().st_size != entry.get("archive_bytes"):
                raise CleanSourceError(f"catalog archive size mismatch: {task_id}")
            if file_sha256(archive) != entry.get("archive_sha256"):
                raise CleanSourceError(f"catalog archive hash mismatch: {task_id}")
            receipt = Path(str(entry["original_receipt_path"]))
            if receipt.is_symlink() or not receipt.is_file():
                raise CleanSourceError(f"catalog provenance receipt missing: {task_id}")
            if file_sha256(receipt) != entry.get("original_receipt_file_sha256"):
                raise CleanSourceError(f"catalog provenance receipt changed: {task_id}")
    return catalog


def catalog_index(catalog: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(entry["task_id"]): dict(entry) for entry in catalog["entries"]}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode", choices=("audit", "smoke", "materialize", "verify"), default="audit"
    )
    parser.add_argument("--v2-manifest", type=Path, default=DEFAULT_V2_MANIFEST)
    parser.add_argument("--v1-manifest", type=Path, default=DEFAULT_V1_MANIFEST)
    parser.add_argument("--v2-cache-root", type=Path, default=DEFAULT_V2_CACHE)
    parser.add_argument("--v1-root", type=Path, default=DEFAULT_V1_ROOT)
    parser.add_argument("--v1-candidates", type=Path, default=DEFAULT_V1_CANDIDATES)
    parser.add_argument("--destination-root", type=Path, default=DEFAULT_CLEAN_ROOT)
    parser.add_argument("--audit-output", type=Path)
    parser.add_argument("--task-id")
    parser.add_argument("--max-extracted-mib", type=int, default=4096)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.max_extracted_mib <= 0:
        raise ValueError("--max-extracted-mib must be positive")
    if args.task_id and args.mode != "smoke":
        raise ValueError("--task-id is accepted only in smoke mode")
    if args.mode == "verify":
        catalog = validate_clean_source_catalog(
            args.destination_root / "catalog.json", verify_files=True,
            v2_manifest_path=args.v2_manifest,
        )
        print(json.dumps({
            "status": "verified",
            "task_count": catalog["task_count"],
            "artifact_sha256": catalog["artifact_sha256"],
            "catalog": str((args.destination_root / "catalog.json").resolve()),
        }, sort_keys=True))
        return 0
    specs, provenance = load_source_specs(
        v2_manifest_path=args.v2_manifest,
        v1_manifest_path=args.v1_manifest,
        v2_cache_root=args.v2_cache_root,
        v1_root=args.v1_root,
        v1_candidate_path=args.v1_candidates,
        verify_archives=True,
    )
    if args.mode == "smoke":
        if not args.task_id:
            raise ValueError("--task-id is required for smoke mode")
        selected = [spec for spec in specs if spec.task_id == args.task_id]
        if len(selected) != 1:
            raise PermissionError("smoke task must be one current FIT/DEV ID")
        receipt = materialize_source_smoke(
            selected[0],
            destination_root=args.destination_root,
            max_extracted_bytes=args.max_extracted_mib * 1024**2,
        )
        print(json.dumps({
            "status": receipt["status"],
            "task_id": receipt["task_id"],
            "artifact_sha256": receipt["artifact_sha256"],
            "destination": str(args.destination_root.resolve()),
        }, sort_keys=True))
        return 0
    if args.mode == "audit":
        audit = audit_existing_sources(specs, provenance)
        if args.audit_output is not None:
            _write_new_json(args.audit_output.resolve(), audit)
        print(json.dumps({
            "status": audit["status"],
            "task_count": audit["task_count"],
            "contaminated_task_count": audit["contaminated_task_count"],
            "tasks_with_pycache": audit["tasks_with_pycache"],
            "tasks_with_pyc": audit["tasks_with_pyc"],
            "v2_tree_mismatch_count": audit["v2_tree_mismatch_count"],
            "artifact_sha256": audit["artifact_sha256"],
            "audit_output": str(args.audit_output.resolve()) if args.audit_output else None,
        }, sort_keys=True))
        return 0
    catalog = materialize_clean_catalog(
        specs,
        provenance,
        destination_root=args.destination_root,
        max_extracted_bytes=args.max_extracted_mib * 1024**2,
    )
    print(json.dumps({
        "status": catalog["status"],
        "task_count": catalog["task_count"],
        "artifact_sha256": catalog["artifact_sha256"],
        "catalog": str((args.destination_root / "catalog.json").resolve()),
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
