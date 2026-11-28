"""Tests for the v2 frozen task manifest."""

from __future__ import annotations

import copy
import json
import unittest

try:  # Support pytest/package import from the tests subpackage.
    from ..build_task_manifest_v2 import (
        DEFAULT_V1,
        V2_AUGMENTATION,
        allocate_versions,
        build_v2,
        calibration_reference_size_table,
        harm_denominator_table,
        required_zero_harm_exposures,
        task_requirements_for_zero_harm_planning,
        validate_v2,
    )
except ImportError:  # pragma: no cover - exercised by direct invocation
    from build_task_manifest_v2 import (
        DEFAULT_V1,
        V2_AUGMENTATION,
        allocate_versions,
        build_v2,
        calibration_reference_size_table,
        harm_denominator_table,
        required_zero_harm_exposures,
        task_requirements_for_zero_harm_planning,
        validate_v2,
    )


class AllocationHelpersTests(unittest.TestCase):
    def test_version_allocation_deterministic(self):
        entries = [
            {"version": "1.0"},
            {"version": "1.0"},
            {"version": "1.1"},
            {"version": "2.0"},
        ]
        first = allocate_versions(entries, 3, role="x")
        second = allocate_versions(list(reversed(entries)), 3, role="x")
        self.assertEqual(first, second)
        self.assertEqual(sum(first.values()), 3)

    def test_zero_harm_requirements(self):
        self.assertEqual(required_zero_harm_exposures(0.10), 29)
        self.assertEqual(required_zero_harm_exposures(0.05), 59)
        requirements = task_requirements_for_zero_harm_planning()
        self.assertEqual(
            requirements["0.1"]
            ["tasks_to_reach_required_exposures_in_expectation_only_by_baseline_success_rate"]
            ["0.2"],
            484,
        )

    def test_five_model_reference_resolution(self):
        row = next(
            item
            for item in calibration_reference_size_table()
            if item["independent_reference_tasks_per_model"] == 100
        )
        self.assertAlmostEqual(row["per_model_dkw_uniform_cdf_radius_95"], 0.1358, places=4)
        self.assertAlmostEqual(
            row["simultaneous_five_model_dkw_uniform_cdf_radius_95_bonferroni"],
            0.1628,
            places=4,
        )

    def test_v2_dev_trigger_denominator(self):
        rows = harm_denominator_table(task_sizes=(60,))
        self.assertEqual(rows[0]["expected_triggered_episodes_per_model"], 18)
        scenario = next(
            item for item in rows[0]["success_scenarios"] if item["baseline_success_rate"] == 0.2
        )
        self.assertAlmostEqual(scenario["expected_triggered_baseline_successes_per_model"], 3.6)
        self.assertGreater(scenario["nominal_zero_harm_upper_95_per_model_if_independent"], 0.10)


class V2ManifestTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.v1 = json.loads(DEFAULT_V1.read_text())
        cls.v2 = build_v2(cls.v1)

    def test_counts_and_seal(self):
        validate_v2(self.v2, self.v1)
        self.assertEqual(
            self.v2["counts"],
            {
                "engineering_smoke": 22,
                "prior_native_exclusions": 2,
                "fit": 100,
                "dev": 60,
                "test_id_locked": 30,
                "test_ood_locked": 40,
                "test_reserves_locked_v2": 46,
            },
        )

    def test_exact_primary_test_ids_preserved(self):
        for name in ("test_id_locked", "test_ood_locked"):
            self.assertEqual(
                [entry["task_id"] for entry in self.v2["partitions"][name]],
                [entry["task_id"] for entry in self.v1["partitions"][name]],
            )
        self.assertEqual(
            self.v2["test_primary_ids_sha256"], self.v1["test_primary_ids_sha256"]
        )

    def test_augmentation_uses_only_v1_reserves(self):
        v1_reserves = {entry["task_id"] for entry in self.v1["partitions"]["test_reserves_locked"]}
        added = {
            entry["task_id"]
            for name in ("fit", "dev")
            for entry in self.v2["partitions"][name]
            if entry.get("allocation_generation") == "v2_fresh_reserve_reallocation"
        }
        self.assertEqual(len(added), 100)
        self.assertTrue(added.issubset(v1_reserves))

    def test_each_repository_retains_a_reserve(self):
        remaining = self.v2["repo_counts"]["test_reserves_locked_v2"]
        self.assertEqual(set(remaining), set(V2_AUGMENTATION))
        self.assertTrue(all(count >= 1 for count in remaining.values()))

    def test_calibration_pool_repository_and_version_diversity(self):
        fit = self.v2["partitions"]["fit"]
        dev = self.v2["partitions"]["dev"]
        self.assertGreaterEqual(len({entry["repo"] for entry in fit}), 9)
        self.assertGreaterEqual(len({entry["repo"] for entry in dev}), 9)
        self.assertEqual({entry["repo"] for entry in fit + dev}, set(V2_AUGMENTATION))
        self.assertGreaterEqual(len({(entry["repo"], entry["version"]) for entry in fit}), 30)
        self.assertGreaterEqual(len({(entry["repo"], entry["version"]) for entry in dev}), 25)

    def test_every_formal_task_is_unique(self):
        ids = [
            entry["task_id"]
            for name in ("fit", "dev", "test_id_locked", "test_ood_locked")
            for entry in self.v2["partitions"][name]
        ]
        self.assertEqual(len(ids), len(set(ids)))

    def test_tampering_breaks_seal(self):
        tampered = copy.deepcopy(self.v2)
        tampered["counts"]["fit"] = 99
        with self.assertRaises(ValueError):
            validate_v2(tampered, self.v1)

    def test_no_outcome_fields_or_claim(self):
        encoded = json.dumps(self.v2).lower()
        self.assertNotIn('"observed_results"', encoded)
        self.assertIn("does not read model outputs", self.v2["outcome_blindness"])
        self.assertIn("not certification", encoded)


if __name__ == "__main__":
    unittest.main()
