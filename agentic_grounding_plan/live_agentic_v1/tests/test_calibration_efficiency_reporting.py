from __future__ import annotations

import unittest

from agentic_grounding_plan.live_agentic_v1.analysis.calibration_efficiency_reporting import (
    _extract,
)


class CalibrationEfficiencyReportingTests(unittest.TestCase):
    def test_extract_uses_conservative_distribution_endpoints(self):
        point = {
            "token_count": {"mean": 123.4},
            "token_ecdf_ks_distance_to_full": {"p95": 0.12},
            "loo_ces_pearson_with_full_fit": {"p05": 0.98},
            "loo_ces_mean_absolute_difference_from_full_fit": {"p95": 0.04},
            "full_denominator_trigger_jaccard": {
                "0.75": {"p05": 0.55}
            },
        }
        result = _extract(point)
        self.assertEqual(result["mean_token_count"], 123.4)
        self.assertEqual(result["token_ecdf_ks_p95"], 0.12)
        self.assertEqual(result["ces_correlation_p05"], 0.98)
        self.assertEqual(result["ces_mae_p95"], 0.04)
        self.assertEqual(result["q75_trigger_jaccard_p05"], 0.55)


if __name__ == "__main__":
    unittest.main()
