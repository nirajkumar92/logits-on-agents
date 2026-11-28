from __future__ import annotations

import unittest

from agentic_grounding_plan.live_agentic_v1.calibration import (
    small_sample_efficiency as SMALL,
)
from agentic_grounding_plan.live_agentic_v1.calibration import stability as STAB
from agentic_grounding_plan.live_agentic_v1.tests.test_calibration_stability import (
    synthetic_fit,
    synthetic_rows,
)


class SmallSampleEfficiencyTests(unittest.TestCase):
    def test_extension_is_separate_deterministic_and_fit_only(self):
        rows = synthetic_rows()
        input_receipt, fit = synthetic_fit(rows)
        prespecified = {
            "schema_version": STAB.SCHEMA_VERSION,
            "model_key": rows[0].model_key,
            "artifact_sha256": "a" * 64,
            "design": {"requested_issue_counts": [30, 45, 60, 75, 90]},
        }
        original_replicates = SMALL.REPLICATES
        SMALL.REPLICATES = 2
        try:
            first = SMALL.build_small_sample_receipt(
                rows, fit, input_receipt, prespecified
            )
            second = SMALL.build_small_sample_receipt(
                rows, fit, input_receipt, prespecified
            )
        finally:
            SMALL.REPLICATES = original_replicates

        self.assertEqual(first, second)
        self.assertEqual(first["added_issue_counts"], [10, 20])
        self.assertEqual(
            set(first["reference_stability"]["points"]), {"10", "20", "90"}
        )
        self.assertTrue(first["post_protocol_practical_extension"])
        self.assertFalse(first["dev_accessed"])
        self.assertFalse(first["test_accessed"])
        self.assertFalse(first["selection_or_test_authorization_permitted"])
        self.assertEqual(
            first["prespecified_stability_artifact_sha256"], "a" * 64
        )


if __name__ == "__main__":
    unittest.main()
