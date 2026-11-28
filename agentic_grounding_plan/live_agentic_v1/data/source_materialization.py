#!/usr/bin/env python3
"""Fetch hash-bound public sources for v2 FIT/DEV tasks only.

The default command is a network-free plan. Pass ``--fetch`` explicitly to
download the 100 v2-added calibration/selection sources. TEST and reserve rows
are never selectable. Downloads are restricted to exact HTTPS codeload URLs at
the 40-hex base commit recorded in the sealed manifest.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import posixpath
import re
import shutil
import stat
import tarfile
import tempfile
from typing import Iterable, Mapping, Sequence
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

try:  # Support direct CLI use and package-based tests.
    from ..build_task_manifest import object_sha256
    from ..build_task_manifest_v2 import DEFAULT_OUTPUT as DEFAULT_MANIFEST
    from ..build_task_manifest_v2 import DEFAULT_V1, validate_v2
except ImportError:  # pragma: no cover - exercised by direct CLI invocation
    from agentic_grounding_plan.live_agentic_v1.build_task_manifest import object_sha256
    from agentic_grounding_plan.live_agentic_v1.build_task_manifest_v2 import (
        DEFAULT_OUTPUT as DEFAULT_MANIFEST,
    )
    from agentic_grounding_plan.live_agentic_v1.build_task_manifest_v2 import (
        DEFAULT_V1,
        validate_v2,
    )


HERE = Path(__file__).resolve().parent
PACKAGE_ROOT = HERE.parent
DEFAULT_CACHE_ROOT = PACKAGE_ROOT / "source_cache_v2"
EXPECTED_V2_MANIFEST_SHA256 = "4303f948aa26b268c85ccf49747d1e964e6dee7348c146b1643052912124c5e1"
ALLOWED_SPLITS = ("fit", "dev")
COMMIT_RE = re.compile(r"[0-9a-f]{40}\Z")
NAME_RE = re.compile(r"[A-Za-z0-9_.-]+\Z")
RECEIPT_SCHEMA_VERSION = 1
BLOCK_BYTES = 1024 * 1024


class SourceFetchError(RuntimeError):
    """Raised when a manifest, download, archive, source, or receipt is unsafe."""


@dataclass(frozen=True)
class FetchRow:
    split: str
    task_id: str
    repo: str
    version: str
    base_commit: str
    url: str
    row_sha256: str
    allocation_generation: str

    @property
    def group_key(self) -> tuple[str, str]:
        return self.repo, self.base_commit


@dataclass(frozen=True)
class CachePaths:
    archive: Path
    partial_archive: Path
    source: Path


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(BLOCK_BYTES), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_bound_manifest(
    manifest_path: Path = DEFAULT_MANIFEST,
    *,
    v1_path: Path = DEFAULT_V1,
    expected_sha256: str = EXPECTED_V2_MANIFEST_SHA256,
) -> dict:
    manifest = json.loads(manifest_path.read_text())
    v1 = json.loads(v1_path.read_text())
    validate_v2(manifest, v1)
    if not re.fullmatch(r"[0-9a-f]{64}", expected_sha256):
        raise SourceFetchError("Expected manifest SHA256 must be 64 lowercase hex characters")
    if manifest["artifact_sha256"] != expected_sha256:
        raise SourceFetchError(
            "Refusing an unbound manifest: expected "
            f"{expected_sha256}, found {manifest['artifact_sha256']}"
        )
    return manifest


def _validate_component(value: str, *, label: str) -> None:
    if not NAME_RE.fullmatch(value) or value in {".", ".."}:
        raise SourceFetchError(f"Unsafe {label}: {value!r}")


def validate_codeload_url(*, url: str, repo: str, base_commit: str) -> str:
    if not COMMIT_RE.fullmatch(base_commit):
        raise SourceFetchError(f"Base commit is not 40 lowercase hex: {base_commit!r}")
    repo_parts = repo.split("/")
    if len(repo_parts) != 2:
        raise SourceFetchError(f"Repository must be owner/name: {repo!r}")
    for part in repo_parts:
        _validate_component(part, label="repository component")
    parsed = urlsplit(url)
    expected = f"https://codeload.github.com/{repo}/tar.gz/{base_commit}"
    if (
        parsed.scheme != "https"
        or parsed.netloc != "codeload.github.com"
        or parsed.query
        or parsed.fragment
        or parsed.username is not None
        or parsed.password is not None
        or parsed.port is not None
        or url != expected
    ):
        raise SourceFetchError(f"URL is not the exact pinned codeload URL: {url!r}")
    return expected


def select_fetch_rows(manifest: Mapping[str, object], *, scope: str = "added") -> list[FetchRow]:
    if scope not in {"added", "all"}:
        raise ValueError("scope must be 'added' or 'all'")
    test_ids = {
        str(entry["task_id"])
        for split in ("test_id_locked", "test_ood_locked", "test_reserves_locked_v2")
        for entry in manifest["partitions"][split]
    }
    selected: list[FetchRow] = []
    for split in ALLOWED_SPLITS:
        for entry in manifest["partitions"][split]:
            if entry.get("partition") != split:
                raise SourceFetchError(
                    f"Row {entry.get('task_id')} is stored in {split} but declares "
                    f"partition {entry.get('partition')!r}"
                )
            generation = str(entry.get("allocation_generation", ""))
            if scope == "added" and generation != "v2_fresh_reserve_reallocation":
                continue
            task_id = str(entry["task_id"])
            _validate_component(task_id, label="task ID")
            if task_id in test_ids:
                raise SourceFetchError(f"FIT/DEV row overlaps protected TEST/reserve ID: {task_id}")
            repo = str(entry["repo"])
            commit = str(entry["base_commit"])
            url = str(entry["source_archive_url"])
            validate_codeload_url(url=url, repo=repo, base_commit=commit)
            selected.append(
                FetchRow(
                    split=split,
                    task_id=task_id,
                    repo=repo,
                    version=str(entry["version"]),
                    base_commit=commit,
                    url=url,
                    row_sha256=object_sha256(entry),
                    allocation_generation=generation,
                )
            )
    selected.sort(key=lambda row: (row.split, row.repo, row.version, row.task_id))
    if len({row.task_id for row in selected}) != len(selected):
        raise SourceFetchError("Selected FIT/DEV task IDs are not unique")
    return selected


def build_fetch_plan(manifest: Mapping[str, object], *, scope: str = "added") -> dict:
    rows = select_fetch_rows(manifest, scope=scope)
    protected_ids = {
        str(entry["task_id"])
        for split in ("test_id_locked", "test_ood_locked", "test_reserves_locked_v2")
        for entry in manifest["partitions"][split]
    }
    if protected_ids.intersection(row.task_id for row in rows):
        raise SourceFetchError("Fetch plan intersects TEST/reserve rows")
    records = [
        {
            "split": row.split,
            "task_id": row.task_id,
            "repo": row.repo,
            "version": row.version,
            "base_commit": row.base_commit,
            "url": row.url,
            "manifest_row_sha256": row.row_sha256,
            "allocation_generation": row.allocation_generation,
        }
        for row in rows
    ]
    return {
        "schema_version": 1,
        "manifest_artifact_sha256": manifest["artifact_sha256"],
        "scope": scope,
        "allowed_partitions": list(ALLOWED_SPLITS),
        "test_and_reserve_rows_included": False,
        "task_count": len(records),
        "unique_source_count": len({(row.repo, row.base_commit) for row in rows}),
        "rows": records,
        "rows_sha256": object_sha256(records),
    }


def cache_paths(cache_root: Path, row: FetchRow) -> CachePaths:
    owner, name = row.repo.split("/")
    stem = f"{owner}__{name}--{row.base_commit}"
    return CachePaths(
        archive=cache_root / "archives" / f"{stem}.tar.gz",
        partial_archive=cache_root / "archives" / f"{stem}.tar.gz.part",
        source=cache_root / "sources" / stem,
    )


def receipt_path(cache_root: Path, task_id: str) -> Path:
    _validate_component(task_id, label="task ID")
    return cache_root / "receipts" / f"{task_id}.json"


def download_archive(
    row: FetchRow,
    paths: CachePaths,
    *,
    max_archive_bytes: int,
    timeout_seconds: int,
) -> dict:
    """Download to a persistent .part file, using HTTP Range when possible."""
    validate_codeload_url(url=row.url, repo=row.repo, base_commit=row.base_commit)
    paths.archive.parent.mkdir(parents=True, exist_ok=True)
    if paths.archive.is_symlink() or paths.partial_archive.is_symlink():
        raise SourceFetchError("Archive and partial-archive paths must not be symlinks")
    if paths.archive.exists():
        size = paths.archive.stat().st_size
        if not 0 < size <= max_archive_bytes:
            raise SourceFetchError(f"Existing archive has invalid size: {paths.archive}")
        return {"downloaded": False, "resumed_from_bytes": None, "http": None}
    start = paths.partial_archive.stat().st_size if paths.partial_archive.exists() else 0
    if start > max_archive_bytes:
        raise SourceFetchError(f"Partial archive exceeds limit: {paths.partial_archive}")
    headers = {
        "Accept-Encoding": "identity",
        "User-Agent": "live-agentic-v2-source-fetcher/1",
    }
    if start:
        headers["Range"] = f"bytes={start}-"
    request = Request(row.url, headers=headers, method="GET")
    with urlopen(request, timeout=timeout_seconds) as response:  # nosec B310: URL is pinned above
        final_url = response.geturl()
        validate_codeload_url(url=final_url, repo=row.repo, base_commit=row.base_commit)
        status = getattr(response, "status", response.getcode())
        append = bool(start and status == 206)
        if start and status == 206:
            content_range = response.headers.get("Content-Range", "")
            if not content_range.startswith(f"bytes {start}-"):
                raise SourceFetchError(f"Invalid Content-Range for resumed download: {content_range!r}")
        elif status != 200:
            raise SourceFetchError(f"Unexpected HTTP status {status} for {row.url}")
        mode = "ab" if append else "wb"
        current = start if append else 0
        declared = response.headers.get("Content-Length")
        if declared is not None:
            try:
                declared_bytes = int(declared)
            except ValueError as error:
                raise SourceFetchError(f"Invalid Content-Length: {declared!r}") from error
            if declared_bytes < 0 or current + declared_bytes > max_archive_bytes:
                raise SourceFetchError("Declared archive size exceeds safety limit")
        with paths.partial_archive.open(mode) as stream:
            while True:
                block = response.read(BLOCK_BYTES)
                if not block:
                    break
                current += len(block)
                if current > max_archive_bytes:
                    raise SourceFetchError("Downloaded archive exceeds safety limit")
                stream.write(block)
            stream.flush()
            os.fsync(stream.fileno())
        if current <= 0:
            raise SourceFetchError("Downloaded archive is empty")
        os.replace(paths.partial_archive, paths.archive)
        return {
            "downloaded": True,
            "resumed_from_bytes": start if append else 0,
            "http": {
                "status": status,
                "etag": response.headers.get("ETag"),
                "last_modified": response.headers.get("Last-Modified"),
            },
        }


def _normalise_tar_name(name: str, *, expected_root: str) -> tuple[str, str | None]:
    if not name or "\\" in name or name.startswith("/") or len(name) > 4096:
        raise SourceFetchError(f"Unsafe tar member name: {name!r}")
    stripped = name.rstrip("/")
    normalised = posixpath.normpath(stripped)
    if normalised != stripped or normalised in {".", ".."}:
        raise SourceFetchError(f"Non-canonical tar member name: {name!r}")
    parts = PurePosixPath(normalised).parts
    if not parts or parts[0] != expected_root or any(part in {"", ".", ".."} for part in parts):
        raise SourceFetchError(f"Tar member escapes expected root {expected_root!r}: {name!r}")
    relative = "/".join(parts[1:]) or None
    return normalised, relative


def _validate_link_target(member_name: str, link_name: str, *, expected_root: str) -> str:
    if not link_name or "\\" in link_name or posixpath.isabs(link_name):
        raise SourceFetchError(f"Unsafe tar link target: {link_name!r}")
    target = posixpath.normpath(posixpath.join(posixpath.dirname(member_name), link_name))
    if target != expected_root and not target.startswith(expected_root + "/"):
        raise SourceFetchError(f"Tar link escapes source root: {member_name!r} -> {link_name!r}")
    return target


def _validate_hardlink_target(link_name: str, *, expected_root: str) -> str:
    normalised, relative = _normalise_tar_name(link_name, expected_root=expected_root)
    if relative is None:
        raise SourceFetchError("Hardlink cannot target the archive root")
    return normalised


def safe_extract_archive(
    archive_path: Path,
    destination: Path,
    *,
    repo: str,
    base_commit: str,
    max_extracted_bytes: int,
    max_members: int = 500_000,
) -> dict:
    """Extract regular files/directories and internal links without tar.extractall."""
    if destination.exists() or destination.is_symlink():
        raise SourceFetchError(f"Refusing to overwrite existing source: {destination}")
    expected_root = f"{repo.split('/')[1]}-{base_commit}"
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{destination.name}.extract-", dir=destination.parent))
    try:
        records: list[tuple[tarfile.TarInfo, str | None, str]] = []
        seen: set[str] = set()
        link_paths: set[str] = set()
        regular_archive_names: set[str] = set()
        total_bytes = 0
        root_directory_seen = False
        with tarfile.open(archive_path, mode="r:gz") as archive:
            for index, member in enumerate(archive, start=1):
                if index > max_members:
                    raise SourceFetchError("Archive member count exceeds safety limit")
                normalised, relative = _normalise_tar_name(member.name, expected_root=expected_root)
                if normalised in seen:
                    raise SourceFetchError(f"Duplicate tar member: {normalised}")
                seen.add(normalised)
                if relative is None:
                    if not member.isdir():
                        raise SourceFetchError("The codeload archive root must be a directory")
                    root_directory_seen = True
                if member.isdir():
                    kind = "directory"
                elif member.isreg():
                    kind = "file"
                    total_bytes += member.size
                    if member.size < 0 or total_bytes > max_extracted_bytes:
                        raise SourceFetchError("Archive uncompressed size exceeds safety limit")
                    regular_archive_names.add(normalised)
                elif member.issym():
                    kind = "symlink"
                    _validate_link_target(normalised, member.linkname, expected_root=expected_root)
                    if relative is not None:
                        link_paths.add(relative)
                elif member.islnk():
                    kind = "hardlink"
                    _validate_hardlink_target(member.linkname, expected_root=expected_root)
                    if relative is not None:
                        link_paths.add(relative)
                else:
                    raise SourceFetchError(f"Forbidden tar member type for {member.name!r}")
                records.append((member, relative, kind))

            if not root_directory_seen:
                raise SourceFetchError("Archive omits its expected codeload root directory")

            for _, relative, _ in records:
                if relative is None:
                    continue
                parents = PurePosixPath(relative).parents
                if any(str(parent) in link_paths for parent in parents if str(parent) != "."):
                    raise SourceFetchError(f"Tar member is nested below a link: {relative!r}")

            # Create real directories first, then regular files, and links last.
            for _, relative, kind in records:
                if relative is not None and kind == "directory":
                    (temporary / relative).mkdir(parents=True, exist_ok=True)
            for member, relative, kind in records:
                if relative is None or kind != "file":
                    continue
                target = temporary / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                source = archive.extractfile(member)
                if source is None:
                    raise SourceFetchError(f"Cannot read regular tar member: {member.name}")
                written = 0
                with target.open("xb") as stream:
                    while True:
                        block = source.read(BLOCK_BYTES)
                        if not block:
                            break
                        written += len(block)
                        if written > member.size:
                            raise SourceFetchError(f"Tar member exceeds declared size: {member.name}")
                        stream.write(block)
                if written != member.size:
                    raise SourceFetchError(f"Tar member size mismatch: {member.name}")
                target.chmod(0o755 if member.mode & 0o111 else 0o644)
            for member, relative, kind in records:
                if relative is None or kind not in {"symlink", "hardlink"}:
                    continue
                target = temporary / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                archive_target = (
                    _validate_link_target(
                        posixpath.normpath(member.name.rstrip("/")),
                        member.linkname,
                        expected_root=expected_root,
                    )
                    if kind == "symlink"
                    else _validate_hardlink_target(member.linkname, expected_root=expected_root)
                )
                target_relative = "/".join(PurePosixPath(archive_target).parts[1:])
                if kind == "symlink":
                    os.symlink(member.linkname, target)
                else:
                    if archive_target not in regular_archive_names:
                        raise SourceFetchError(f"Hardlink target is not a regular member: {member.linkname}")
                    os.link(temporary / target_relative, target)
        os.replace(temporary, destination)
        return {
            "archive_member_count": len(records),
            "declared_regular_bytes": total_bytes,
            "expected_archive_root": expected_root,
        }
    except Exception:
        if temporary.exists():
            shutil.rmtree(temporary)
        raise


def source_tree_receipt(root: Path) -> dict:
    if not root.is_dir() or root.is_symlink():
        raise SourceFetchError(f"Source root is absent or unsafe: {root}")
    digest = hashlib.sha256()
    files = directories = symlinks = total_bytes = 0
    for directory, dirnames, filenames in os.walk(root, topdown=True, followlinks=False):
        dirnames.sort()
        filenames.sort()
        base = Path(directory)
        names = sorted(set(dirnames + filenames))
        for name in names:
            path = base / name
            relative = path.relative_to(root).as_posix()
            info = path.lstat()
            if stat.S_ISLNK(info.st_mode):
                symlinks += 1
                target = os.readlink(path)
                payload = f"L\0{relative}\0{target}\0".encode()
                if name in dirnames:
                    dirnames.remove(name)
            elif stat.S_ISDIR(info.st_mode):
                directories += 1
                payload = f"D\0{relative}\0".encode()
            elif stat.S_ISREG(info.st_mode):
                files += 1
                total_bytes += info.st_size
                executable = 1 if info.st_mode & 0o111 else 0
                payload = (
                    f"F\0{relative}\0{executable}\0{info.st_size}\0{file_sha256(path)}\0".encode()
                )
            else:
                raise SourceFetchError(f"Unexpected source filesystem object: {path}")
            digest.update(payload)
    return {
        "source_tree_sha256": digest.hexdigest(),
        "source_regular_files": files,
        "source_directories": directories,
        "source_symlinks": symlinks,
        "source_regular_bytes": total_bytes,
    }


def _relative_to_cache(path: Path, cache_root: Path) -> str:
    try:
        return path.resolve().relative_to(cache_root.resolve()).as_posix()
    except ValueError as error:
        raise SourceFetchError(f"Path escapes source cache: {path}") from error


def _receipt_payload(
    row: FetchRow,
    paths: CachePaths,
    *,
    cache_root: Path,
    manifest_sha256: str,
    archive_sha256: str,
    archive_bytes: int,
    tree: Mapping[str, object],
    download_metadata: Mapping[str, object] | None,
) -> dict:
    payload = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "status": "public_source_downloaded_and_safely_extracted",
        "manifest_artifact_sha256": manifest_sha256,
        "manifest_row_sha256": row.row_sha256,
        "split": row.split,
        "task_id": row.task_id,
        "repo": row.repo,
        "version": row.version,
        "base_commit": row.base_commit,
        "source_archive_url": row.url,
        "allocation_generation": row.allocation_generation,
        "archive_relpath": _relative_to_cache(paths.archive, cache_root),
        "archive_sha256": archive_sha256,
        "archive_bytes": archive_bytes,
        "source_relpath": _relative_to_cache(paths.source, cache_root),
        **dict(tree),
        "fetched_utc": datetime.now(timezone.utc).isoformat(),
        "download_metadata": download_metadata,
        "fetcher_sha256": file_sha256(Path(__file__)),
    }
    payload["receipt_sha256"] = object_sha256(payload)
    return payload


def _write_json_atomic(path: Path, payload: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w") as stream:
            stream.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def validate_task_receipt(
    receipt: Mapping[str, object],
    row: FetchRow,
    paths: CachePaths,
    *,
    cache_root: Path,
    manifest_sha256: str,
    tree_cache: dict[Path, dict] | None = None,
) -> bool:
    payload = dict(receipt)
    claimed = payload.pop("receipt_sha256", None)
    if not isinstance(claimed, str) or object_sha256(payload) != claimed:
        return False
    expected = {
        "manifest_artifact_sha256": manifest_sha256,
        "manifest_row_sha256": row.row_sha256,
        "split": row.split,
        "task_id": row.task_id,
        "repo": row.repo,
        "version": row.version,
        "base_commit": row.base_commit,
        "source_archive_url": row.url,
        "allocation_generation": row.allocation_generation,
        "archive_relpath": _relative_to_cache(paths.archive, cache_root),
        "source_relpath": _relative_to_cache(paths.source, cache_root),
    }
    if any(receipt.get(key) != value for key, value in expected.items()):
        return False
    if not paths.archive.is_file() or not paths.source.is_dir():
        return False
    if receipt.get("archive_bytes") != paths.archive.stat().st_size:
        return False
    if receipt.get("archive_sha256") != file_sha256(paths.archive):
        return False
    tree_cache = tree_cache if tree_cache is not None else {}
    if paths.source not in tree_cache:
        tree_cache[paths.source] = source_tree_receipt(paths.source)
    tree = tree_cache[paths.source]
    return all(receipt.get(key) == value for key, value in tree.items())


def materialize_group(
    rows: Sequence[FetchRow],
    *,
    cache_root: Path,
    manifest_sha256: str,
    allow_network: bool,
    max_archive_bytes: int,
    max_extracted_bytes: int,
    timeout_seconds: int,
) -> dict:
    if not rows:
        raise ValueError("Cannot materialize an empty source group")
    first = rows[0]
    if any(row.group_key != first.group_key or row.url != first.url for row in rows):
        raise SourceFetchError("Source group mixes repositories, commits, or URLs")
    paths = cache_paths(cache_root, first)
    cache_root.mkdir(parents=True, exist_ok=True)
    for candidate in (paths.archive, paths.partial_archive, paths.source):
        _relative_to_cache(candidate, cache_root)
        if candidate.is_symlink():
            raise SourceFetchError(f"Cache artifact path must not be a symlink: {candidate}")
    tree_cache: dict[Path, dict] = {}
    existing_valid: list[FetchRow] = []
    missing: list[FetchRow] = []
    for row in rows:
        receipt_file = receipt_path(cache_root, row.task_id)
        _relative_to_cache(receipt_file, cache_root)
        if receipt_file.is_symlink():
            raise SourceFetchError(f"Receipt path must not be a symlink: {receipt_file}")
        if receipt_file.exists():
            try:
                receipt = json.loads(receipt_file.read_text())
            except (json.JSONDecodeError, OSError) as error:
                raise SourceFetchError(f"Unreadable existing receipt: {receipt_file}") from error
            if not validate_task_receipt(
                receipt,
                row,
                paths,
                cache_root=cache_root,
                manifest_sha256=manifest_sha256,
                tree_cache=tree_cache,
            ):
                raise SourceFetchError(f"Existing receipt failed validation: {receipt_file}")
            existing_valid.append(row)
        else:
            missing.append(row)
    if not missing:
        return {"group": first.group_key, "status": "resumed_valid", "tasks": len(rows)}

    download_metadata = None
    if paths.source.exists():
        if not existing_valid:
            raise SourceFetchError(
                f"Unreceipted source already exists; refusing to trust or overwrite it: {paths.source}"
            )
        if paths.source not in tree_cache:
            tree_cache[paths.source] = source_tree_receipt(paths.source)
        tree = tree_cache[paths.source]
    else:
        if not paths.archive.exists() and not allow_network:
            raise SourceFetchError(f"Archive absent and network disabled: {paths.archive}")
        if allow_network or paths.archive.exists():
            download_metadata = download_archive(
                first,
                paths,
                max_archive_bytes=max_archive_bytes,
                timeout_seconds=timeout_seconds,
            )
        extraction = safe_extract_archive(
            paths.archive,
            paths.source,
            repo=first.repo,
            base_commit=first.base_commit,
            max_extracted_bytes=max_extracted_bytes,
        )
        tree = {**source_tree_receipt(paths.source), **extraction}
    archive_bytes = paths.archive.stat().st_size
    if not 0 < archive_bytes <= max_archive_bytes:
        raise SourceFetchError(f"Archive is empty or exceeds the bound: {paths.archive}")
    archive_sha = file_sha256(paths.archive)
    for row in missing:
        payload = _receipt_payload(
            row,
            paths,
            cache_root=cache_root,
            manifest_sha256=manifest_sha256,
            archive_sha256=archive_sha,
            archive_bytes=archive_bytes,
            tree=tree,
            download_metadata=download_metadata,
        )
        _write_json_atomic(receipt_path(cache_root, row.task_id), payload)
    return {
        "group": first.group_key,
        "status": "materialized",
        "tasks": len(rows),
        "new_receipts": len(missing),
        "archive_sha256": archive_sha,
        "source_tree_sha256": tree["source_tree_sha256"],
    }


def group_rows(rows: Iterable[FetchRow]) -> list[list[FetchRow]]:
    grouped: dict[tuple[str, str], list[FetchRow]] = {}
    for row in rows:
        grouped.setdefault(row.group_key, []).append(row)
    return [sorted(grouped[key], key=lambda row: row.task_id) for key in sorted(grouped)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--v1-manifest", type=Path, default=DEFAULT_V1)
    parser.add_argument("--cache-root", type=Path, default=DEFAULT_CACHE_ROOT)
    parser.add_argument("--scope", choices=("added", "all"), default="added")
    parser.add_argument("--task-id", action="append", default=[])
    parser.add_argument("--fetch", action="store_true", help="Enable network/download/extraction")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--timeout-seconds", type=int, default=120)
    parser.add_argument("--max-archive-mib", type=int, default=512)
    parser.add_argument("--max-extracted-mib", type=int, default=4096)
    args = parser.parse_args()
    if not 1 <= args.workers <= 16:
        parser.error("--workers must be between 1 and 16")
    manifest = validate_bound_manifest(
        args.manifest,
        v1_path=args.v1_manifest,
        expected_sha256=EXPECTED_V2_MANIFEST_SHA256,
    )
    plan = build_fetch_plan(manifest, scope=args.scope)
    rows = select_fetch_rows(manifest, scope=args.scope)
    if args.task_id:
        requested = set(args.task_id)
        available = {row.task_id for row in rows}
        unknown = sorted(requested - available)
        if unknown:
            parser.error(f"Task IDs are outside the selected FIT/DEV scope: {unknown}")
        rows = [row for row in rows if row.task_id in requested]
    summary = {
        "mode": "fetch" if args.fetch else "plan_only_no_network",
        "manifest_artifact_sha256": manifest["artifact_sha256"],
        "scope": args.scope,
        "selected_tasks": len(rows),
        "selected_unique_sources": len(group_rows(rows)),
        "full_plan_rows_sha256": plan["rows_sha256"],
        "test_and_reserve_rows_included": False,
        "cache_root": str(args.cache_root.resolve()),
    }
    if not args.fetch:
        print(json.dumps(summary, indent=2))
        return
    args.cache_root.mkdir(parents=True, exist_ok=True)
    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(
                materialize_group,
                group,
                cache_root=args.cache_root,
                manifest_sha256=manifest["artifact_sha256"],
                allow_network=True,
                max_archive_bytes=args.max_archive_mib * 1024 * 1024,
                max_extracted_bytes=args.max_extracted_mib * 1024 * 1024,
                timeout_seconds=args.timeout_seconds,
            ): group
            for group in group_rows(rows)
        }
        for future in as_completed(futures):
            results.append(future.result())
    summary["results"] = sorted(results, key=lambda item: item["group"])
    summary["status_counts"] = {
        status: sum(item["status"] == status for item in results)
        for status in sorted({item["status"] for item in results})
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
