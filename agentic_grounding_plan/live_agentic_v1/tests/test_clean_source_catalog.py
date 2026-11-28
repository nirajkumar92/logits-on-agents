"""Tests for clean source catalog integrity."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest

from agentic_grounding_plan.live_agentic_v1.clean_source_catalog import (
    AUDIT_SCHEMA,
    SourceSpec,
    _verify_sealed,
    audit_existing_sources,
    load_source_specs,
    materialize_source_smoke,
    source_tree_receipt,
    verify_owner_read_only,
)
from agentic_grounding_plan.live_agentic_v1.lcpl_formal_builder import (
    CATALOG_SCHEMA as BUILDER_CATALOG_SCHEMA,
    DEFAULT_CATALOG as BUILDER_DEFAULT_CATALOG,
    DEFAULT_CLEAN_SOURCE_CATALOG as BUILDER_DEFAULT_CLEAN_SOURCE_CATALOG,
    DEFAULT_PRIVATE_ROOT as BUILDER_DEFAULT_PRIVATE_ROOT,
    DEFAULT_PUBLIC_MENUS as BUILDER_DEFAULT_PUBLIC_MENUS,
    REQUIRED_MENU_SCHEMA,
    resolve_public_source,
)


def sha_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_archive(path: Path, *, repo_name: str, commit: str) -> None:
    root = f"{repo_name}-{commit}"
    with tarfile.open(path, "w:gz") as archive:
        directory = tarfile.TarInfo(root)
        directory.type = tarfile.DIRTYPE
        directory.mode = 0o755
        archive.addfile(directory)
        package = tarfile.TarInfo(f"{root}/pkg")
        package.type = tarfile.DIRTYPE
        package.mode = 0o755
        archive.addfile(package)
        payload = b"print('clean')\n"
        source = tarfile.TarInfo(f"{root}/pkg/module.py")
        source.size = len(payload)
        source.mode = 0o644
        archive.addfile(source, io.BytesIO(payload))
        script_payload = b"#!/bin/sh\necho clean\n"
        script = tarfile.TarInfo(f"{root}/tool.sh")
        script.size = len(script_payload)
        script.mode = 0o755
        archive.addfile(script, io.BytesIO(script_payload))


class CleanSourceCatalogTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.commit = "1" * 40
        self.archive = self.root / "source.tar.gz"
        make_archive(self.archive, repo_name="repo", commit=self.commit)
        self.original = self.root / "original"
        self.original.mkdir()
        (self.original / "marker.txt").write_text("do not mutate\n")
        self.receipt = self.root / "original-receipt.json"
        self.receipt.write_text(json.dumps({"status": "synthetic"}) + "\n")
        self.spec = SourceSpec(
            task_id="owner__repo-1",
            split="fit",
            repo="owner/repo",
            version="1.0",
            base_commit=self.commit,
            allocation_generation="v1_prior_report_pool",
            archive_path=self.archive,
            archive_sha256=sha_file(self.archive),
            archive_bytes=self.archive.stat().st_size,
            original_source_path=self.original,
            original_receipt_path=self.receipt,
            original_receipt_file_sha256=sha_file(self.receipt),
            original_receipt_id=sha_file(self.receipt),
            original_receipt_kind="synthetic",
        )

    def test_real_plan_is_exactly_current_fit_dev_without_protected_ids(self):
        specs, provenance = load_source_specs(verify_archives=False)
        self.assertEqual(len(specs), 160)
        self.assertEqual(len({spec.task_id for spec in specs}), 160)
        self.assertEqual(sum(spec.split == "fit" for spec in specs), 100)
        self.assertEqual(sum(spec.split == "dev" for spec in specs), 60)
        self.assertEqual(
            sum(spec.allocation_generation == "v1_prior_report_pool" for spec in specs),
            60,
        )
        self.assertEqual(
            sum(
                spec.allocation_generation == "v2_fresh_reserve_reallocation"
                for spec in specs
            ),
            100,
        )
        self.assertEqual(
            provenance["v2_manifest_artifact_sha256"],
            "4303f948aa26b268c85ccf49747d1e964e6dee7348c146b1643052912124c5e1",
        )

    def test_smoke_extracts_fresh_read_only_tree_without_mutating_originals(self):
        before_archive = self.archive.read_bytes()
        before_original = (self.original / "marker.txt").read_bytes()
        destination = self.root / "fresh-smoke"
        receipt = materialize_source_smoke(
            self.spec, destination_root=destination, max_extracted_bytes=1024 * 1024
        )
        self.assertEqual(receipt["status"], "sealed_fresh_extraction_owner_read_only")
        self.assertFalse(receipt["formal_catalog_eligible"])
        self.assertEqual(self.archive.read_bytes(), before_archive)
        self.assertEqual((self.original / "marker.txt").read_bytes(), before_original)
        source = destination / "source"
        self.assertEqual(destination.stat().st_mode & 0o777, 0o500)
        self.assertEqual(
            (destination / "smoke_receipt.json").stat().st_mode & 0o777,
            0o400,
        )
        self.assertEqual((source / "pkg" / "module.py").read_text(), "print('clean')\n")
        self.assertEqual((source / "pkg" / "module.py").stat().st_mode & 0o777, 0o400)
        self.assertEqual((source / "tool.sh").stat().st_mode & 0o777, 0o500)
        verify_owner_read_only(source)
        observed = source_tree_receipt(source)
        self.assertEqual(observed["source_tree_sha256"], receipt["source_tree_sha256"])

    def test_smoke_refuses_overwrite_and_non_fit_dev(self):
        destination = self.root / "already-there"
        destination.mkdir()
        with self.assertRaises(FileExistsError):
            materialize_source_smoke(self.spec, destination_root=destination)
        forbidden = SourceSpec(**(self.spec.__dict__ | {"split": "test"}))
        with self.assertRaises(PermissionError):
            materialize_source_smoke(
                forbidden, destination_root=self.root / "forbidden"
            )

    def test_audit_seals_contamination_without_writing_source(self):
        pycache = self.original / "__pycache__"
        pycache.mkdir()
        (pycache / "module.cpython-312.pyc").write_bytes(b"bytecode")
        before = sorted(path.relative_to(self.original) for path in self.original.rglob("*"))
        audit = audit_existing_sources([self.spec], {"synthetic": True})
        _verify_sealed(audit, AUDIT_SCHEMA)
        self.assertEqual(audit["tasks_with_pycache"], 1)
        self.assertEqual(audit["tasks_with_pyc"], 1)
        after = sorted(path.relative_to(self.original) for path in self.original.rglob("*"))
        self.assertEqual(before, after)

    def test_builder_resolver_ignores_contaminated_v1_source_shortcut(self):
        contaminated = self.root / "contaminated"
        contaminated.mkdir()
        (contaminated / "bad.pyc").write_bytes(b"bad")
        clean = self.root / "clean"
        clean.mkdir()
        (clean / "module.py").write_text("clean\n")
        manifest_sha = "a" * 64
        entry = {
            "task_id": self.spec.task_id,
            "partition": "fit",
            "repo": self.spec.repo,
            "version": self.spec.version,
            "base_commit": self.spec.base_commit,
            "allocation_generation": self.spec.allocation_generation,
            "source_available": True,
            "source_path": str(contaminated),
        }
        clean_entry = {
            "task_id": self.spec.task_id,
            "split": "fit",
            "repo": self.spec.repo,
            "version": self.spec.version,
            "base_commit": self.spec.base_commit,
            "allocation_generation": self.spec.allocation_generation,
            "source_path": str(clean),
            "source_tree_sha256": "b" * 64,
            "archive_sha256": "c" * 64,
            "original_receipt_file_sha256": "d" * 64,
            "owner_read_only": True,
        }
        catalog = {
            "artifact_sha256": "e" * 64,
            "provenance": {"v2_manifest_artifact_sha256": manifest_sha},
        }
        source, receipt = resolve_public_source(
            entry,
            v2_manifest={"artifact_sha256": manifest_sha},
            clean_catalog=catalog,
            clean_sources_by_id={self.spec.task_id: clean_entry},
        )
        self.assertEqual(source, clean.resolve())
        self.assertNotEqual(source, contaminated.resolve())
        self.assertEqual(receipt["origin"], "unified_pristine_fit_dev_source_catalog")

    def test_builder_defaults_are_v2_and_require_v2_menus(self):
        self.assertEqual(BUILDER_CATALOG_SCHEMA, "lcpl-fit-dev-public-catalog-v2")
        self.assertEqual(REQUIRED_MENU_SCHEMA, "live-agent-decision-menu-v2")
        self.assertIn("lcpl_fit_dev_v2", str(BUILDER_DEFAULT_PUBLIC_MENUS))
        self.assertIn("lcpl_fit_dev_v2", str(BUILDER_DEFAULT_PRIVATE_ROOT))
        self.assertTrue(
            str(BUILDER_DEFAULT_CATALOG).endswith("lcpl_fit_dev_catalog_v2.json")
        )
        self.assertIn("clean_source_cache_v2", str(BUILDER_DEFAULT_CLEAN_SOURCE_CATALOG))


if __name__ == "__main__":
    unittest.main()
