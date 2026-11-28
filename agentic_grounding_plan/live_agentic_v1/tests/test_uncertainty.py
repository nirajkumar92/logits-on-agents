"""Tests for uncertainty and CES utilities."""

from __future__ import annotations

import json
import math
from pathlib import Path
import tempfile
import unittest

from agentic_grounding_plan.live_agentic_v1.uncertainty import (
    ReferenceBundle,
    RidgeValueMonitor,
    apply_strict_threshold,
    ces_from_entropies,
    empirical_cdf,
    extract_span_features,
    fit_reference_bundle,
    score_ces,
    select_dev_threshold,
    verify_dev_threshold_artifact,
)


def provenance(model_id="test-model"):
    return {
        "model_id": model_id,
        "revision": "abc123",
        "weights_sha256": "0" * 64,
        "quantization": "4-bit affine group-size 64",
        "runtime": "mlx-lm test",
        "prompt_template_sha256": "1" * 64,
        "action_grammar": "decision-packet-v1",
        "decoding": "greedy",
        "entropy_convention": "raw full-vocabulary temperature-1 logits, float32 normalized",
    }


def token(index, entropy, logprob=-1.0, *, eos=False, top1=None, top2=None):
    result = {
        "index": index,
        "full_vocab_entropy_nats": entropy,
        "selected_token_logprob": logprob,
        "eos": eos,
    }
    if top1 is not None:
        result["top1_probability"] = top1
    if top2 is not None:
        result["top2_probability"] = top2
    return result


def unit(identifier, family, entropies, *, faithful=True, complete=True, split="fit", model_id="test-model"):
    tokens = [token(index + 1, value, -0.1 * (index + 1), top1=.8 - .1 * index, top2=.1)
              for index, value in enumerate(entropies)]
    tokens.append(token(999, 99.0, eos=True))
    return {
        "unit_id": identifier,
        "family_id": family,
        "split": split,
        "model_id": model_id,
        "complete": complete,
        "faithful": faithful,
        "tokens": tokens,
        "span_token_indices": list(range(1, len(entropies) + 1)),
    }


class FeatureTests(unittest.TestCase):
    def test_fixed_span_excludes_eos_and_outside_tokens(self):
        tokens = [
            token(1, 1.0, -0.1, top1=.8, top2=.1),
            token(2, 2.0, -0.2, top1=.6, top2=.2),
            token(3, 100.0, -10.0),
            token(4, 200.0, -20.0, eos=True),
        ]
        result = extract_span_features(tokens, [1, 2, 4])
        self.assertEqual(result["entropy_mean"], 1.5)
        self.assertEqual(result["entropy_max"], 2.0)
        self.assertAlmostEqual(result["entropy_q90"], 1.9)
        self.assertAlmostEqual(result["selected_nll_mean"], .15)
        self.assertEqual(result["token_length"], 2.0)
        self.assertAlmostEqual(result["top1_probability_mean"], .7)
        self.assertAlmostEqual(result["top1_top2_margin_min"], .4)

    def test_partial_optional_logits_report_coverage_without_partial_aggregate(self):
        tokens = [token(1, 1.0, top1=.8, top2=.2), token(2, 2.0)]
        result = extract_span_features(tokens, [1, 2])
        self.assertEqual(result["top1_probability_coverage"], .5)
        self.assertNotIn("top1_probability_mean", result)
        self.assertEqual(result["top1_top2_margin_coverage"], .5)
        self.assertNotIn("top1_top2_margin_mean", result)

    def test_invalid_or_empty_fixed_spans_are_rejected(self):
        tokens = [token(1, 1.0)]
        with self.assertRaisesRegex(ValueError, "nonempty"):
            extract_span_features(tokens, [])
        with self.assertRaisesRegex(ValueError, "missing"):
            extract_span_features(tokens, [2])
        with self.assertRaisesRegex(ValueError, "duplicates"):
            extract_span_features(tokens, [1, 1])


class CESTests(unittest.TestCase):
    def test_inclusive_ecdf_ties_and_canonical_geometric_mean(self):
        reference = [1.0, 1.0, 2.0, 3.0]
        self.assertEqual(empirical_cdf(reference, 1.0), .5)
        result = ces_from_entropies([1.0, 2.0], reference)
        self.assertEqual(result["mean_cdf"], .5)
        self.assertEqual(result["max_cdf"], .75)
        self.assertAlmostEqual(result["score"], math.sqrt(.375))

    def test_strict_threshold_has_one_tie_convention(self):
        self.assertFalse(apply_strict_threshold(.7, .7))
        self.assertTrue(apply_strict_threshold(math.nextafter(.7, 1), .7))

    def test_supervised_and_unsupervised_references_have_exact_membership(self):
        rows = [
            unit("faithful-a", "a", [1.0, 2.0], faithful=True),
            unit("faithful-b", "b", [2.0, 3.0], faithful=True),
            unit("false-c", "c", [8.0], faithful=False),
            unit("incomplete-d", "d", [99.0], faithful=True, complete=False),
        ]
        bundle = fit_reference_bundle(
            rows,
            model_provenance=provenance(),
            span_definition="decision basis/effect tokens",
            min_reference_units=1,
            min_reference_families=1,
            min_reference_tokens=1,
        )
        self.assertEqual(bundle.supervised.values, (1.0, 2.0, 2.0, 3.0))
        self.assertEqual(bundle.supervised.unit_ids, ("faithful-a", "faithful-b"))
        self.assertEqual(bundle.unsupervised.values, (1.0, 2.0, 2.0, 3.0, 8.0))
        self.assertNotIn("incomplete-d", bundle.unsupervised.unit_ids)
        scored = score_ces({"entropy_mean": 2.0, "entropy_max": 3.0}, bundle, "supervised")
        self.assertAlmostEqual(scored["score"], math.sqrt(.75))

    def test_fit_only_and_model_identity_are_enforced(self):
        with self.assertRaisesRegex(ValueError, "FIT units only"):
            fit_reference_bundle(
                [unit("x", "a", [1.0], split="dev")],
                model_provenance=provenance(), span_definition="fixed",
                min_reference_units=1, min_reference_families=1, min_reference_tokens=1,
            )
        with self.assertRaisesRegex(ValueError, "different model"):
            fit_reference_bundle(
                [unit("x", "a", [1.0], model_id="other")],
                model_provenance=provenance(), span_definition="fixed",
                min_reference_units=1, min_reference_families=1, min_reference_tokens=1,
            )

    def test_adequacy_failure_is_unavailable_not_zero(self):
        bundle = fit_reference_bundle(
            [unit("x", "a", [1.0])], model_provenance=provenance(),
            span_definition="fixed", min_reference_units=2,
            min_reference_families=2, min_reference_tokens=2,
        )
        self.assertFalse(bundle.supervised.available)
        with self.assertRaisesRegex(ValueError, "unavailable"):
            score_ces({"entropy_mean": 1.0, "entropy_max": 1.0}, bundle, "supervised")

    def test_reference_artifact_roundtrip_and_tamper_rejection(self):
        bundle = fit_reference_bundle(
            [unit("x", "a", [1.0, 2.0])], model_provenance=provenance(),
            span_definition="fixed", min_reference_units=1,
            min_reference_families=1, min_reference_tokens=1,
        )
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "reference.json"
            bundle.write(path)
            restored = ReferenceBundle.read(path)
            self.assertEqual(restored.supervised.values, bundle.supervised.values)
            payload = json.loads(path.read_text())
            payload["supervised"]["reference_entropy_sorted_nats"][0] = 9.0
            path.write_text(json.dumps(payload))
            with self.assertRaisesRegex(ValueError, "seal mismatch"):
                ReferenceBundle.read(path)


class PolicyTests(unittest.TestCase):
    def test_dev_threshold_uses_online_first_crossing_and_budgets(self):
        rows = [
            {"episode_id": "a", "unit_id": "a1", "model_id": "test-model", "split": "dev", "step": 1, "score": .9,
             "uplift": 2.0, "harm": False, "harm_eligible": True},
            {"episode_id": "a", "unit_id": "a2", "model_id": "test-model", "split": "dev", "step": 2, "score": .95,
             "uplift": -5.0, "harm": True, "harm_eligible": True},
            {"episode_id": "b", "unit_id": "b1", "model_id": "test-model", "split": "dev", "step": 1, "score": .8,
             "uplift": -1.0, "harm": True, "harm_eligible": True},
            {"episode_id": "c", "unit_id": "c1", "model_id": "test-model", "split": "dev", "step": 1, "score": .7,
             "uplift": .5, "harm": False, "harm_eligible": True},
        ]
        result = select_dev_threshold(
            rows, score_name="ces_supervised", model_provenance=provenance(),
            fit_artifact_sha256="a" * 64,
            max_intervention_rate=1 / 3, max_harm_rate=0,
        )
        selected = result["selected"]
        self.assertEqual(selected["triggered_unit_ids"], ["a1"])
        self.assertEqual(selected["threshold"], .8)
        self.assertEqual(selected["total_uplift"], 2.0)
        self.assertTrue(all(row["alarm_rule"] == "score > threshold"
                            for row in result["candidates"]))
        self.assertEqual(verify_dev_threshold_artifact(result), result)
        corrupted = dict(result)
        corrupted["score_name"] = "changed"
        with self.assertRaisesRegex(ValueError, "seal mismatch"):
            verify_dev_threshold_artifact(corrupted)

    def test_negative_uplift_selects_no_intervention(self):
        rows = [{"episode_id": "a", "unit_id": "a1", "model_id": "test-model", "split": "dev", "step": 1, "score": .5,
                 "uplift": -1.0, "harm": True}]
        result = select_dev_threshold(
            rows, score_name="mean_entropy", model_provenance=provenance(),
            fit_artifact_sha256="b" * 64,
            max_intervention_rate=1, max_harm_rate=1,
        )
        self.assertEqual(result["selected"]["intervention_count"], 0)
        self.assertEqual(result["selected"]["threshold"], .5)


class ValueMonitorTests(unittest.TestCase):
    def test_ridge_monitor_roundtrip_handles_optional_missing_features(self):
        rows = [
            {"unit_id": "a", "model_id": "test-model", "split": "fit", "entropy_mean": 0.0, "entropy_max": 0.1},
            {"unit_id": "b", "model_id": "test-model", "split": "fit", "entropy_mean": 1.0, "entropy_max": 1.1},
            {"unit_id": "c", "model_id": "test-model", "split": "fit", "entropy_mean": 2.0, "entropy_max": 2.1},
            {"unit_id": "d", "model_id": "test-model", "split": "fit", "entropy_mean": 3.0, "entropy_max": 3.1, "top1_probability_mean": .2},
        ]
        targets = [1.0, 3.0, 5.0, 7.0]
        monitor = RidgeValueMonitor.fit(
            rows, targets, fit_unit_ids=["a", "b", "c", "d"],
            model_provenance=provenance(), target_definition="paired branch net utility",
            feature_names=("entropy_mean", "entropy_max", "top1_probability_mean"),
            penalty=1e-8,
        )
        predictions = monitor.predict(rows)
        self.assertLess(max(abs(left - right) for left, right in zip(predictions, targets)), 1e-4)
        restored = RidgeValueMonitor.from_dict(monitor.to_dict())
        self.assertEqual(restored.predict(rows), predictions)

    def test_monitor_rejects_non_fit_membership_ambiguity(self):
        with self.assertRaisesRegex(ValueError, "unique"):
            RidgeValueMonitor.fit(
                [
                    {"unit_id": "same", "model_id": "test-model", "split": "fit", "entropy_mean": 0},
                    {"unit_id": "same", "model_id": "test-model", "split": "fit", "entropy_mean": 1},
                ], [0, 1],
                fit_unit_ids=["same", "same"], model_provenance=provenance(),
                target_definition="paired utility", feature_names=("entropy_mean",),
            )

    def test_monitor_and_threshold_reject_split_leakage(self):
        with self.assertRaisesRegex(ValueError, "FIT rows only"):
            RidgeValueMonitor.fit(
                [
                    {"unit_id": "a", "model_id": "test-model", "split": "fit", "entropy_mean": 0},
                    {"unit_id": "b", "model_id": "test-model", "split": "dev", "entropy_mean": 1},
                ],
                [0, 1], fit_unit_ids=["a", "b"],
                model_provenance=provenance(), target_definition="paired utility",
                feature_names=("entropy_mean",),
            )
        with self.assertRaisesRegex(ValueError, "DEV rows only"):
            select_dev_threshold(
                [{"episode_id": "x", "unit_id": "x1", "model_id": "test-model",
                  "split": "test", "step": 0, "score": .2, "uplift": 1.0,
                  "harm": False}],
                score_name="test", model_provenance=provenance(),
                fit_artifact_sha256="c" * 64, max_intervention_rate=1,
                max_harm_rate=1,
            )


if __name__ == "__main__":
    unittest.main()
