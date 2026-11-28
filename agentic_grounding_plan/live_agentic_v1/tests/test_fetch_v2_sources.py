"""Tests for hash-bound source materialization."""

from __future__ import annotations

from email.message import Message
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch

try:  # Support pytest/package import from the tests subpackage.
    from ..fetch_v2_sources import (
        DEFAULT_MANIFEST,
        DEFAULT_V1,
        EXPECTED_V2_MANIFEST_SHA256,
        FetchRow,
        SourceFetchError,
        build_fetch_plan,
        cache_paths,
        download_archive,
        materialize_group,
        receipt_path,
        safe_extract_archive,
        select_fetch_rows,
        source_tree_receipt,
        validate_bound_manifest,
        validate_codeload_url,
    )
except ImportError:  # pragma: no cover - exercised by direct invocation
    from fetch_v2_sources import (
        DEFAULT_MANIFEST,
        DEFAULT_V1,
        EXPECTED_V2_MANIFEST_SHA256,
        FetchRow,
        SourceFetchError,
        build_fetch_plan,
        cache_paths,
        download_archive,
        materialize_group,
        receipt_path,
        safe_extract_archive,
        select_fetch_rows,
        source_tree_receipt,
        validate_bound_manifest,
        validate_codeload_url,
    )


COMMIT = "a" * 40
MANIFEST_SHA = "b" * 64


def fixture_row(task_id: str = "owner__repo-1") -> FetchRow:
    return FetchRow(
        split="fit",
        task_id=task_id,
        repo="owner/repo",
        version="1.0",
        base_commit=COMMIT,
        url=f"https://codeload.github.com/owner/repo/tar.gz/{COMMIT}",
        row_sha256="c" * 64,
        allocation_generation="v2_fresh_reserve_reallocation",
    )


def write_archive(path: Path, members: list[tuple[str, str, bytes | str]]) -> None:
    """Create a small tar.gz; member kind is file, symlink, hardlink, or fifo."""
    path.parent.mkdir(parents=True, exist_ok=True)
    root = f"repo-{COMMIT}"
    with tarfile.open(path, "w:gz") as archive:
        root_info = tarfile.TarInfo(root + "/")
        root_info.type = tarfile.DIRTYPE
        root_info.mode = 0o755
        archive.addfile(root_info)
        for kind, relative, payload in members:
            info = tarfile.TarInfo(f"{root}/{relative}")
            if kind == "file":
                assert isinstance(payload, bytes)
                info.size = len(payload)
                info.mode = 0o644
                archive.addfile(info, io.BytesIO(payload))
            elif kind == "symlink":
                assert isinstance(payload, str)
                info.type = tarfile.SYMTYPE
                info.linkname = payload
                archive.addfile(info)
            elif kind == "hardlink":
                assert isinstance(payload, str)
                info.type = tarfile.LNKTYPE
                info.linkname = payload
                archive.addfile(info)
            elif kind == "fifo":
                info.type = tarfile.FIFOTYPE
                archive.addfile(info)
            else:
                raise AssertionError(kind)


class ManifestScopeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = validate_bound_manifest(
            DEFAULT_MANIFEST,
            v1_path=DEFAULT_V1,
            expected_sha256=EXPECTED_V2_MANIFEST_SHA256,
        )

    def test_added_plan_is_exactly_100_fit_dev_rows(self):
        plan = build_fetch_plan(self.manifest, scope="added")
        self.assertEqual(plan["task_count"], 100)
        self.assertEqual(plan["unique_source_count"], 100)
        self.assertFalse(plan["test_and_reserve_rows_included"])
        self.assertEqual({row["split"] for row in plan["rows"]}, {"fit", "dev"})
        self.assertEqual(
            plan["rows_sha256"],
            "2b1a9db969b080ca5e947f72555c57513c8a0cf01d60b8d35e1ddc939e1a0146",
        )

    def test_all_scope_is_only_160_fit_dev_rows(self):
        rows = select_fetch_rows(self.manifest, scope="all")
        protected = {
            entry["task_id"]
            for split in ("test_id_locked", "test_ood_locked", "test_reserves_locked_v2")
            for entry in self.manifest["partitions"][split]
        }
        self.assertEqual(len(rows), 160)
        self.assertFalse(protected.intersection(row.task_id for row in rows))

    def test_manifest_hash_binding_rejects_another_hash(self):
        with self.assertRaises(SourceFetchError):
            validate_bound_manifest(
                DEFAULT_MANIFEST,
                v1_path=DEFAULT_V1,
                expected_sha256="0" * 64,
            )


class URLTests(unittest.TestCase):
    def test_accepts_exact_commit_url(self):
        row = fixture_row()
        self.assertEqual(
            validate_codeload_url(url=row.url, repo=row.repo, base_commit=row.base_commit),
            row.url,
        )

    def test_rejects_host_query_commit_and_branch_variants(self):
        row = fixture_row()
        invalid = (
            row.url.replace("codeload.github.com", "example.com"),
            row.url + "?download=1",
            row.url[:-1] + "b",
            "https://codeload.github.com/owner/repo/tar.gz/main",
        )
        for url in invalid:
            with self.subTest(url=url), self.assertRaises(SourceFetchError):
                validate_codeload_url(url=url, repo=row.repo, base_commit=row.base_commit)

    def test_partial_download_uses_validated_range_resume(self):
        row = fixture_row()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            paths = cache_paths(root, row)
            paths.partial_archive.parent.mkdir(parents=True)
            paths.partial_archive.write_bytes(b"abc")

            class FakeResponse(io.BytesIO):
                status = 206

                def __init__(self):
                    super().__init__(b"def")
                    self.headers = Message()
                    self.headers["Content-Range"] = "bytes 3-5/6"
                    self.headers["Content-Length"] = "3"

                def geturl(self):
                    return row.url

                def getcode(self):
                    return self.status

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    self.close()

            with patch(f"{download_archive.__module__}.urlopen", return_value=FakeResponse()):
                metadata = download_archive(
                    row,
                    paths,
                    max_archive_bytes=100,
                    timeout_seconds=1,
                )
            self.assertEqual(paths.archive.read_bytes(), b"abcdef")
            self.assertEqual(metadata["resumed_from_bytes"], 3)
            self.assertFalse(paths.partial_archive.exists())


class SafeExtractionTests(unittest.TestCase):
    def test_extracts_files_internal_symlinks_and_hardlinks(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive = root / "archive.tar.gz"
            write_archive(
                archive,
                [
                    ("file", "pkg/data.txt", b"grounded"),
                    ("symlink", "link.txt", "pkg/data.txt"),
                    ("hardlink", "hard.txt", f"repo-{COMMIT}/pkg/data.txt"),
                ],
            )
            destination = root / "source"
            result = safe_extract_archive(
                archive,
                destination,
                repo="owner/repo",
                base_commit=COMMIT,
                max_extracted_bytes=1024,
            )
            self.assertEqual((destination / "pkg/data.txt").read_text(), "grounded")
            self.assertTrue((destination / "link.txt").is_symlink())
            self.assertEqual((destination / "hard.txt").read_text(), "grounded")
            self.assertEqual(result["declared_regular_bytes"], 8)
            tree = source_tree_receipt(destination)
            self.assertEqual(tree["source_regular_files"], 2)
            self.assertEqual(tree["source_symlinks"], 1)

    def test_rejects_path_traversal(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive = root / "archive.tar.gz"
            write_archive(archive, [("file", "../escape", b"bad")])
            with self.assertRaises(SourceFetchError):
                safe_extract_archive(
                    archive,
                    root / "source",
                    repo="owner/repo",
                    base_commit=COMMIT,
                    max_extracted_bytes=1024,
                )
            self.assertFalse((root / "escape").exists())

    def test_rejects_escaping_symlink_and_special_file(self):
        for members in (
            [("symlink", "escape", "../../outside")],
            [("fifo", "pipe", b"")],
        ):
            with self.subTest(members=members), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                archive = root / "archive.tar.gz"
                write_archive(archive, members)
                with self.assertRaises(SourceFetchError):
                    safe_extract_archive(
                        archive,
                        root / "source",
                        repo="owner/repo",
                        base_commit=COMMIT,
                        max_extracted_bytes=1024,
                    )


class ReceiptResumeTests(unittest.TestCase):
    def test_materialization_writes_per_task_receipt_and_resumes(self):
        row = fixture_row()
        with tempfile.TemporaryDirectory() as temporary:
            cache_root = Path(temporary)
            paths = cache_paths(cache_root, row)
            write_archive(paths.archive, [("file", "README.md", b"source")])
            first = materialize_group(
                [row],
                cache_root=cache_root,
                manifest_sha256=MANIFEST_SHA,
                allow_network=False,
                max_archive_bytes=1024 * 1024,
                max_extracted_bytes=1024 * 1024,
                timeout_seconds=1,
            )
            receipt_file = receipt_path(cache_root, row.task_id)
            receipt_before = receipt_file.read_text()
            receipt = json.loads(receipt_before)
            self.assertEqual(first["status"], "materialized")
            self.assertEqual(receipt["archive_sha256"], first["archive_sha256"])
            self.assertEqual(receipt["source_tree_sha256"], first["source_tree_sha256"])
            self.assertEqual(receipt["manifest_artifact_sha256"], MANIFEST_SHA)
            self.assertFalse(Path(receipt["archive_relpath"]).is_absolute())
            second = materialize_group(
                [row],
                cache_root=cache_root,
                manifest_sha256=MANIFEST_SHA,
                allow_network=False,
                max_archive_bytes=1024 * 1024,
                max_extracted_bytes=1024 * 1024,
                timeout_seconds=1,
            )
            self.assertEqual(second["status"], "resumed_valid")
            self.assertEqual(receipt_file.read_text(), receipt_before)

    def test_refuses_unreceipted_existing_source(self):
        row = fixture_row()
        with tempfile.TemporaryDirectory() as temporary:
            cache_root = Path(temporary)
            paths = cache_paths(cache_root, row)
            write_archive(paths.archive, [("file", "README.md", b"source")])
            paths.source.mkdir(parents=True)
            with self.assertRaises(SourceFetchError):
                materialize_group(
                    [row],
                    cache_root=cache_root,
                    manifest_sha256=MANIFEST_SHA,
                    allow_network=False,
                    max_archive_bytes=1024 * 1024,
                    max_extracted_bytes=1024 * 1024,
                    timeout_seconds=1,
                )


if __name__ == "__main__":
    unittest.main()
