from __future__ import annotations

from dataclasses import replace
import unittest

from agentic_grounding_plan.live_agentic_v1.calibration import stability as STAB
from agentic_grounding_plan.live_agentic_v1.calibration.pipeline import (
    build_reference_receipt,
    build_threshold_grid_receipt,
    build_value_model_receipt,
)
from agentic_grounding_plan.live_agentic_v1.core.artifacts import object_sha256
from agentic_grounding_plan.live_agentic_v1.tests.test_calibration_pipeline import (
    make_row,
)


def synthetic_rows():
    rows = []
    for index in range(90):
        if index < 30:
            placebo, evidence = 0, 1
        elif index < 60:
            placebo, evidence = 1, 0
        else:
            placebo = evidence = 0
        rows.append(
            make_row(
                index,
                initial=1 if index < 60 else 0,
                placebo=placebo,
                evidence=evidence,
            )
        )
    return rows


def synthetic_fit(rows):
    input_receipt = {"schema_version": "synthetic-fit-input-v1", "complete": True}
    references = build_reference_receipt(rows, input_receipt)
    models = build_value_model_receipt(rows, references)
    grids = build_threshold_grid_receipt(rows, references, models)
    return input_receipt, {
        "directory": "/synthetic/fit",
        "top": {
            "model_key": rows[0].model_key,
            "regime_sha256": rows[0].regime_sha256,
            "menu_construction_stratum": rows[0].stratum,
            "artifact_sha256": "f" * 64,
        },
        "references": references,
        "models": models,
        "grids": grids,
    }


class CalibrationStabilityTests(unittest.TestCase):
    def test_stratified_sample_is_deterministic_and_covers_repositories(self):
        rows = synthetic_rows()
        left = STAB.stratified_subsample_ids(rows, size=30, namespace="test")
        right = STAB.stratified_subsample_ids(rows, size=30, namespace="test")
        self.assertEqual(left, right)
        self.assertEqual(len(left), 30)
        by_id = {row.task_id: row for row in rows}
        self.assertEqual({by_id[task_id].repo for task_id in left}, {row.repo for row in rows})

    def test_complete_diagnostics_are_deterministic_and_full_point_is_exact(self):
        rows = synthetic_rows()
        input_receipt, fit = synthetic_fit(rows)
        original_replicates = STAB.REPLICATES
        original_sizes = STAB.REQUESTED_SIZES
        STAB.REPLICATES = 3
        STAB.REQUESTED_SIZES = (30, 60, 90)
        try:
            first = STAB.build_stability_receipt(rows, fit, input_receipt)
            second = STAB.build_stability_receipt(rows, fit, input_receipt)
        finally:
            STAB.REPLICATES = original_replicates
            STAB.REQUESTED_SIZES = original_sizes
        self.assertEqual(object_sha256(first), object_sha256(second))
        self.assertTrue(first["diagnostic_only"])
        self.assertFalse(first["dev_accessed"])
        self.assertFalse(first["test_accessed"])
        reference_full = first["reference_stability"]["points"]["90"]
        self.assertEqual(
            reference_full["token_ecdf_ks_distance_to_full"]["maximum"], 0.0
        )
        self.assertEqual(
            reference_full[
                "loo_ces_mean_absolute_difference_from_full_fit"
            ]["maximum"],
            0.0,
        )
        for model in first["ridge_coefficient_stability"]["models"].values():
            self.assertAlmostEqual(
                model["points"]["90"][
                    "full_record_prediction_rmse_from_full_fit"
                ]["maximum"],
                0.0,
                places=12,
            )

    def test_unscoreable_issue_reduces_only_reference_denominator(self):
        rows = synthetic_rows()
        rows[0] = replace(
            rows[0],
            note_scoreable=False,
            scoreability_failures=("synthetic_unscoreable",),
            entropy_trace=(),
            nll_trace=(),
        )
        reference = build_reference_receipt(rows, {"synthetic": True})
        self.assertEqual(reference["scoreable_issue_count"], 89)
        self.assertFalse(
            reference["references"]["ces_unsup"]["available_for_dev"]
        )
        models = build_value_model_receipt(rows, reference)
        grids = build_threshold_grid_receipt(rows, reference, models)
        fit = synthetic_fit(synthetic_rows())[1]
        fit["references"] = reference
        fit["models"] = models
        fit["grids"] = grids
        original_replicates = STAB.REPLICATES
        original_sizes = STAB.REQUESTED_SIZES
        STAB.REPLICATES = 1
        STAB.REQUESTED_SIZES = (30, 89)
        try:
            result = STAB.build_stability_receipt(rows, fit, {"synthetic": True})
        finally:
            STAB.REPLICATES = original_replicates
            STAB.REQUESTED_SIZES = original_sizes
        self.assertEqual(result["reference_stability"]["status"], "available")
        self.assertFalse(
            result["reference_stability"]["deployment_reference"][
                "available_for_dev"
            ]
        )
        self.assertFalse(
            result["reference_stability"][
                "full_scores_verified_against_frozen_fit_scores"
            ]
        )
        self.assertEqual(result["ridge_coefficient_stability"]["status"], "unavailable")

    def test_no_scoreable_notes_does_not_block_choice_controller_diagnostics(self):
        rows = [
            replace(
                row,
                note_scoreable=False,
                scoreability_failures=("synthetic_unscoreable",),
                entropy_trace=(),
                nll_trace=(),
            )
            for row in synthetic_rows()
        ]
        input_receipt = {"synthetic": True}
        references = build_reference_receipt(rows, input_receipt)
        models = build_value_model_receipt(rows, references)
        grids = build_threshold_grid_receipt(rows, references, models)
        fit = {
            "directory": "/synthetic/fit",
            "top": {
                "model_key": rows[0].model_key,
                "regime_sha256": rows[0].regime_sha256,
                "menu_construction_stratum": rows[0].stratum,
                "artifact_sha256": "f" * 64,
            },
            "references": references,
            "models": models,
            "grids": grids,
        }
        original_replicates = STAB.REPLICATES
        original_sizes = STAB.REQUESTED_SIZES
        STAB.REPLICATES = 1
        STAB.REQUESTED_SIZES = (30, 90)
        try:
            result = STAB.build_stability_receipt(rows, fit, input_receipt)
        finally:
            STAB.REPLICATES = original_replicates
            STAB.REQUESTED_SIZES = original_sizes
        self.assertEqual(result["reference_stability"]["status"], "unavailable")
        self.assertEqual(
            result["reference_stability"]["reason"],
            "fewer_than_two_scoreable_fit_issues",
        )
        self.assertEqual(
            result["frozen_score_threshold_stability"]["status"], "available"
        )
        self.assertTrue(
            result["frozen_score_threshold_stability"]["controllers"]
        )


if __name__ == "__main__":
    unittest.main()
