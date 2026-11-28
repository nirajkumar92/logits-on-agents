"""Tests for the original frozen task manifest."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import tempfile
import unittest

from agentic_grounding_plan.live_agentic_v1.build_task_manifest import (
    DEFAULT_METADATA,
    DEFAULT_NATIVE,
    DEFAULT_NATIVE_CANDIDATES,
    DEFAULT_QUALIFICATION,
    DEFAULT_REPORT,
    PRIVATE_FIELDS,
    TEST_ID_REPO_QUOTAS,
    TEST_OOD_REPO_QUOTAS,
    allocate_version_quotas,
    build_manifest,
    save_manifest,
    test_lock_projection,
    validate_manifest,
)


class VersionAllocationTests(unittest.TestCase):
    def test_allocation_is_deterministic_and_capacity_bounded(self):
        rows = [
            {"version": "1.0"},
            {"version": "1.0"},
            {"version": "1.1"},
            {"version": "2.0"},
            {"version": "2.0"},
        ]
        first = allocate_version_quotas(rows, 4, repo="example/repo", role="test")
        second = allocate_version_quotas(reversed(rows), 4, repo="example/repo", role="test")
        self.assertEqual(first, second)
        self.assertEqual(sum(first.values()), 4)
        self.assertTrue(all(first[v] <= {"1.0": 2, "1.1": 1, "2.0": 2}[v] for v in first))
        self.assertTrue(all(first[v] >= 1 for v in first))

    def test_invalid_quota_fails(self):
        with self.assertRaises(ValueError):
            allocate_version_quotas([{"version": "1"}], 2, repo="x/y", role="test")


class RealRegistryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = build_manifest(
            DEFAULT_METADATA,
            DEFAULT_NATIVE,
            DEFAULT_NATIVE_CANDIDATES,
            DEFAULT_REPORT,
            DEFAULT_QUALIFICATION,
        )

    def test_expected_counts_and_no_overlap(self):
        validate_manifest(self.manifest)
        self.assertEqual(
            self.manifest["counts"],
            {
                "engineering_smoke": 22,
                "prior_native_exclusions": 2,
                "fit": 40,
                "dev": 20,
                "test_id_locked": 30,
                "test_ood_locked": 40,
                "test_reserves_locked": 146,
            },
        )
        partitions = self.manifest["partitions"]
        formal = [
            entry["task_id"]
            for name in ("fit", "dev", "test_id_locked", "test_ood_locked")
            for entry in partitions[name]
        ]
        self.assertEqual(len(formal), len(set(formal)))

    def test_fresh_test_excludes_both_prior_studies(self):
        native = json.loads(DEFAULT_NATIVE.read_text())
        native_candidates = json.loads(DEFAULT_NATIVE_CANDIDATES.read_text())["tasks"]
        report = json.loads(DEFAULT_REPORT.read_text())["candidates"]
        prior = (
            {x["instance_id"] for x in native}
            | {x["task_id"] for x in native_candidates}
            | {x["instance_id"] for x in report}
        )
        test = {
            entry["task_id"]
            for name in ("test_id_locked", "test_ood_locked", "test_reserves_locked")
            for entry in self.manifest["partitions"][name]
        }
        self.assertFalse(prior & test)

    def test_test_lock_contains_no_issue_or_evaluator_text(self):
        for name in ("test_id_locked", "test_ood_locked", "test_reserves_locked"):
            for entry in self.manifest["partitions"][name]:
                self.assertNotIn("problem_statement", entry)
                self.assertFalse(PRIVATE_FIELDS.intersection(entry))

    def test_lock_projection_excludes_mutable_qualification_fields(self):
        entry = self.manifest["partitions"]["test_id_locked"][0]
        projection = test_lock_projection(entry)
        self.assertNotIn("qualification_status", projection)
        self.assertNotIn("source_available", projection)
        self.assertNotIn("source_path", projection)
        self.assertNotIn("required_next_status", projection)

    def test_repository_quotas_are_exact(self):
        partitions = self.manifest["partitions"]
        id_counts = {}
        for entry in partitions["test_id_locked"]:
            id_counts[entry["repo"]] = id_counts.get(entry["repo"], 0) + 1
        ood_counts = {}
        for entry in partitions["test_ood_locked"]:
            ood_counts[entry["repo"]] = ood_counts.get(entry["repo"], 0) + 1
        self.assertEqual(id_counts, TEST_ID_REPO_QUOTAS)
        self.assertEqual(ood_counts, TEST_OOD_REPO_QUOTAS)

    def test_all_fit_dev_sources_exist_but_need_repair_preflight(self):
        entries = self.manifest["partitions"]["fit"] + self.manifest["partitions"]["dev"]
        self.assertTrue(all(entry["source_available"] for entry in entries))
        self.assertTrue(all(entry["public_runtime_qualified"] for entry in entries))
        self.assertFalse(any(entry["live_repair_qualified"] for entry in entries))

    def test_hash_seal_detects_tampering(self):
        tampered = copy.deepcopy(self.manifest)
        tampered["counts"]["fit"] += 1
        with self.assertRaises(ValueError):
            validate_manifest(tampered)

    def test_save_and_reload_preserves_seal(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "manifest.json"
            save_manifest(path, self.manifest)
            loaded = json.loads(path.read_text())
            validate_manifest(loaded)
            self.assertEqual(loaded["artifact_sha256"], self.manifest["artifact_sha256"])


if __name__ == "__main__":
    unittest.main()
