from __future__ import annotations

import math
import importlib.util
from dataclasses import replace
import json
from pathlib import Path
import sys
import tempfile
import unittest


# Load the lightweight calibration file directly. The package __init__ imports
# the model-side numerical stack, which is intentionally unnecessary here.
MODULE_PATH = Path(__file__).resolve().parent.parent / "calibration" / "pipeline.py"
SPEC = importlib.util.spec_from_file_location("_lcpl_calibration_tests", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
CAL = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = CAL
SPEC.loader.exec_module(CAL)

BASE_LOGIT_FEATURES = CAL.BASE_LOGIT_FEATURES
CONTEXT_FEATURES = CAL.CONTEXT_FEATURES
CATALOG_SCHEMA = CAL.CATALOG_SCHEMA
CalibrationError = CAL.CalibrationError
IssueRow = CAL.IssueRow
PRIMARY_MENU_CONSTRUCTION = CAL.PRIMARY_MENU_CONSTRUCTION
_deterministic_random_tasks = CAL._deterministic_random_tasks
_policy_candidate = CAL._policy_candidate
_per_controller_selections = CAL._per_controller_selections
_threshold_grid = CAL._threshold_grid
_verify_catalog = CAL._verify_catalog
build_reference_receipt = CAL.build_reference_receipt
build_threshold_grid_receipt = CAL.build_threshold_grid_receipt
build_value_model_receipt = CAL.build_value_model_receipt
canonical_ces = CAL.canonical_ces
grouped_oof_predictions = CAL.grouped_oof_predictions
inclusive_ecdf = CAL.inclusive_ecdf
leave_one_issue_out_ces = CAL.leave_one_issue_out_ces
load_issue_rows = CAL.load_issue_rows
load_fit_calibration = CAL.load_fit_calibration
one_sided_binomial_upper_bound = CAL.one_sided_binomial_upper_bound
select_dev_controller = CAL.select_dev_controller
score_frozen_controller_actor = CAL.score_frozen_controller_actor
write_sealed = CAL.write_sealed
write_fit_calibration = CAL.write_fit_calibration
write_dev_selection = CAL.write_dev_selection


LABELS = ("A", "B", "C", "D", "E")


def make_balanced_decision(
    candidates: list[dict[str, str]],
    probabilities: tuple[float, float, float, float, float],
) -> dict:
    """Construct a schema-faithful five-rotation fixed-choice receipt."""

    paths = [row["path"] for row in candidates]
    path_probabilities = dict(zip(paths, probabilities))
    self_total = math.fsum(path_probabilities.values())
    if abs(self_total - 1.0) > 1e-12 or any(value <= 0 for value in probabilities):
        raise AssertionError("synthetic probabilities must be positive and sum to one")
    rotations = []
    for shift in range(5):
        label_to_path = {
            label: paths[(position + shift) % 5]
            for position, label in enumerate(LABELS)
        }
        rotations.append(
            {
                "shift": shift,
                "label_to_path": label_to_path,
                "raw_score": {
                    "candidate_probabilities": {
                        label: path_probabilities[path]
                        for label, path in label_to_path.items()
                    }
                },
            }
        )
    ordered = sorted(paths, key=lambda path: (-path_probabilities[path], path))
    selected, second = ordered[:2]
    entropy = -math.fsum(
        probability * math.log(probability)
        for probability in probabilities
    )
    base_mapping = rotations[0]["label_to_path"]
    label_by_path = {path: label for label, path in base_mapping.items()}
    return {
        "valid_primary_use": True,
        "choice": label_by_path[selected],
        "choice_path": selected,
        "candidate_probabilities": {
            label: path_probabilities[path] for label, path in base_mapping.items()
        },
        "path_probabilities": path_probabilities,
        "choice_h_nats": entropy,
        "candidate_entropy_nats": entropy,
        "candidate_entropy_normalized": entropy / math.log(5.0),
        "max_candidate_probability": path_probabilities[selected],
        "top1_top2_probability_margin": (
            path_probabilities[selected] - path_probabilities[second]
        ),
        "selected_candidate_nll": -math.log(path_probabilities[selected]),
        "pooling_rule": "cyclic_mean_log_probability_then_path_softmax",
        "metric_scope": "synthetic_fixed_five_action_choice",
        "rotation_receipts": rotations,
    }


def build_end_to_end_artifacts(root: Path) -> dict[str, Path]:
    menu_root = root / "menus"
    diagnostics_root = root / "diagnostics"
    actor_root = root / "actors"
    evaluation_root = root / "evaluations"
    for path in (menu_root, diagnostics_root, actor_root, evaluation_root):
        path.mkdir(parents=True)
    items = []
    task_specs = [
        ("fit", index, index) for index in range(90)
    ] + [("dev", index, index + 30) for index in range(58)]
    per_task: dict[str, dict] = {}
    for split, index, feature_index in task_specs:
        task_id = f"{split}-task-{index:03d}"
        repo = f"repo-{index % 10}"
        candidates = [
            {"label": label, "path": f"src/p{candidate}.py"}
            for candidate, label in enumerate(("A", "B", "C", "D", "E"))
        ]
        diagnostics_body = {
            "schema_version": CAL.PUBLIC_DIAGNOSTICS_SCHEMA,
            "artifact_type": "synthetic_public_only_diagnostics",
            "status": "frozen_before_model_inference",
            "task_id": task_id,
            "repo": repo,
            "base_commit": "base-commit",
            "source_exact_sha256": f"{index + (0 if split == 'fit' else 1000):064x}"[-64:],
            "construction": PRIMARY_MENU_CONSTRUCTION,
            "candidate_diagnostics": [
                {
                    "label": row["label"],
                    "path": row["path"],
                    "public_retrieval_rank": candidate + 1,
                    "public_retrieval_score": 5.0 - candidate + feature_index / 1000,
                    "matched_public_term_count": (candidate + feature_index) % 5,
                    "path_role": "production",
                    "suffix": ".py",
                    "depth_bucket": "2",
                    "size_bucket": "4-16KiB",
                }
                for candidate, row in enumerate(candidates)
            ],
            "artifact_baseline_feature_contract": list(
                CAL.DIAGNOSTIC_FEATURE_CONTRACT
            ),
            "candidate_set_sha256": CAL.object_sha256(candidates),
            "private_gold_marker_present": False,
            "actor_prompt_access": False,
            "scanned_source_files": 100,
        }
        task_diagnostics = diagnostics_root / task_id
        task_diagnostics.mkdir()
        diagnostics = write_sealed(
            task_diagnostics / "public_retrieval_diagnostics.json",
            diagnostics_body,
        )
        menu_body = {
            "schema_version": CAL.MENU_SCHEMA,
            "artifact_type": "synthetic_public_menu",
            "task_id": task_id,
            "repo": repo,
            "base_commit": "base-commit",
            "source_exact_sha256": diagnostics_body["source_exact_sha256"],
            "construction": PRIMARY_MENU_CONSTRUCTION,
            "construction_diagnostics_artifact_sha256": diagnostics[
                "artifact_sha256"
            ],
            "candidates": candidates,
        }
        menu_path = menu_root / f"{task_id}.json"
        menu = write_sealed(menu_path, menu_body)
        item = {
            "task_id": task_id,
            "split": split,
            "repo": repo,
            "base_commit": "base-commit",
            "source_exact_sha256": diagnostics_body["source_exact_sha256"],
            "public_menu_path": str(menu_path.resolve()),
            "public_menu_file_sha256": CAL.file_sha256(menu_path),
            "public_menu_artifact_sha256": menu["artifact_sha256"],
            "menu_construction_stratum": PRIMARY_MENU_CONSTRUCTION,
        }
        items.append(item)
        per_task[task_id] = {
            "split": split,
            "index": index,
            "feature_index": feature_index,
            "item": item,
            "menu": menu,
        }
    catalog_path = root / "catalog.json"
    catalog = write_sealed(
        catalog_path,
        {
            "schema_version": CATALOG_SCHEMA,
            "artifact_type": "synthetic_actor_safe_catalog",
            "status": "frozen_before_model_runs",
            "menu_construction_stratum": PRIMARY_MENU_CONSTRUCTION,
            "construction_selector": "primary_top5",
            "strata_combined": False,
            "authorized_splits": ["fit", "dev"],
            "test_or_reserve_rows_included": False,
            "required_public_menu_schema": CAL.MENU_SCHEMA,
            "private_patch_or_label_present": False,
            "no_post_model_item_filtering": True,
            "items": items,
        },
    )

    for task_id, detail in per_task.items():
        split = detail["split"]
        index = detail["index"]
        feature_index = detail["feature_index"]
        item = detail["item"]
        entropies = [
            0.1 + feature_index / 200.0 + offset / 10000.0
            for offset in range(40)
        ]
        trace = [
            {
                "index": offset,
                "token_id": 100 + offset,
                "token_text": f"t{offset}",
                "full_vocab_entropy_nats": entropy,
                "full_vocab_varentropy_nats2": 0.2 + entropy / 10.0,
                "full_vocab_renyi2_entropy_nats": entropy * 0.8,
                "selected_token_nll": 0.05 + offset / 1000.0,
                "selected_token_logprob": -(0.05 + offset / 1000.0),
                "top1_probability": math.exp(-(0.05 + offset / 1000.0)),
                "top1_top2_probability_margin": 0.45 - offset / 10000.0,
                "selected_token_rank_pessimistic": 1,
                "top5_probability_mass": 0.88,
                "top20_probability_mass": 0.97,
                "vocabulary_size": 32000,
            }
            for offset, entropy in enumerate(entropies)
        ]
        note_free_decision = make_balanced_decision(
            detail["menu"]["candidates"], (0.34, 0.24, 0.18, 0.14, 0.10)
        )
        decision = make_balanced_decision(
            detail["menu"]["candidates"], (0.62, 0.14, 0.10, 0.08, 0.06)
        )
        placebo_decision = make_balanced_decision(
            detail["menu"]["candidates"], (0.60, 0.15, 0.10, 0.08, 0.07)
        )
        evidence_decision = make_balanced_decision(
            detail["menu"]["candidates"], (0.70, 0.11, 0.08, 0.06, 0.05)
        )
        actor_body = {
            "schema_version": CAL.PAIR_SCHEMA,
            "artifact_type": "synthetic_formal_pair",
            "status": "completed",
            "task_id": task_id,
            "split": split,
            "repo": item["repo"],
            "base_commit": item["base_commit"],
            "model_key": "gemma-test",
            "model_id": "synthetic/gemma",
            "model_revision": "revision",
            "model_entry_sha256": "1" * 64,
            "model_weights_sha256": {"weights": "2" * 64},
            "model_receipt_sha256": "3" * 64,
            "fixed_prompt_preflight_sha256": "4" * 64,
            "loaded_model_artifact_manifest_sha256": "5" * 64,
            "runtime_source_receipts": {"runner": "6" * 64},
            "configuration": {"seed": 17, "temperature": 0.0},
            "public_catalog_artifact_sha256": catalog["artifact_sha256"],
            "menu_construction_stratum": PRIMARY_MENU_CONSTRUCTION,
            "construction_selector": "primary_top5",
            "strata_combined": False,
            "public_menu": detail["menu"],
            "initial_note": {
                "raw_text": "src/p0.py is supported by the public issue facts.",
                "scoreable_for_ces": True,
                "unscoreable_reasons": [],
                "token_trace": trace,
                "token_trace_schema_version": (
                    "lcpl-compact-native-logit-trace-v3-registry"
                ),
                "expanded_logit_metrics_complete": True,
                "expanded_logit_metric_validation_errors": [],
                "generation_provenance": {
                    "alignment_valid": True,
                    "finish_reason": "stop",
                    "entropy_convention": "native_full_vocab_float32_nats",
                    "effective_stop_token_ids": [1, 2],
                },
            },
            "menu_only_no_note": note_free_decision,
            "initial_decision": decision,
            "placebo_decision": placebo_decision,
            "evidence_decision": evidence_decision,
            "primary_token_matched_receipts": [
                {
                    "real_prompt_token_count": 200 + rotation,
                    "masked_prompt_token_count": 200 + rotation,
                }
                for rotation in range(5)
            ],
            "paired_contract": {
                "primary_branch_note_generation_used": False,
                "all_primary_prompt_token_counts_exactly_matched": True,
            },
            "evidence": {"output": "synthetic public repository evidence\n"},
            "source_exact_sha256_before": item["source_exact_sha256"],
            "source_exact_sha256_after": item["source_exact_sha256"],
            "source_workspace_unchanged": True,
        }
        actor_path = actor_root / split / task_id / "actor_pair.json"
        actor = write_sealed(actor_path, actor_body)

        if split == "fit":
            initial = int(index < 70)
            placebo = 0
            evidence = int(index < 30)
        else:
            high = feature_index >= 72
            initial = int(72 <= feature_index < 77)
            placebo = initial
            evidence = int(high)
        branches = {
            "initial_no_retrieval": {
                "correct": bool(initial),
                "canonical_probability_mass": 0.6 if initial else 0.2,
                "eligible_for_primary_choice_analysis": True,
            },
            "placebo": {
                "correct": bool(placebo),
                "canonical_probability_mass": 0.6 if placebo else 0.2,
                "eligible_for_primary_choice_analysis": True,
            },
            "evidence": {
                "correct": bool(evidence),
                "canonical_probability_mass": 0.7 if evidence else 0.1,
                "eligible_for_primary_choice_analysis": True,
            },
        }
        evaluation_body = {
            "schema_version": CAL.EVALUATION_SCHEMA,
            "artifact_type": "synthetic_private_post_inference_score",
            "task_id": task_id,
            "split": split,
            "repo": item["repo"],
            "model_key": "gemma-test",
            "menu_construction_stratum": PRIMARY_MENU_CONSTRUCTION,
            "strata_combined": False,
            "actor_pair_artifact_sha256": actor["artifact_sha256"],
            "actor_pair_file_sha256": CAL.file_sha256(actor_path),
            "private_label_artifact_sha256": "7" * 64,
            "private_label_path_disclosed_to_actor": False,
            "branches": branches,
            "evidence_increment_over_placebo": evidence - placebo,
            "evidence_correctness_delta_vs_initial": evidence - initial,
        }
        write_sealed(
            evaluation_root / split / task_id / "evaluation.json",
            evaluation_body,
        )
    return {
        "catalog": catalog_path,
        "actor_root": actor_root,
        "evaluation_root": evaluation_root,
        "diagnostics_root": diagnostics_root,
    }


def make_row(
    index: int,
    *,
    split: str = "fit",
    repo_count: int = 10,
    token_count: int = 40,
    initial: int = 0,
    placebo: int = 0,
    evidence: int = 0,
    note_length: float | None = None,
) -> IssueRow:
    entropies = tuple(0.1 + index / 200.0 + offset / 10000.0 for offset in range(token_count))
    nlls = tuple(0.05 + offset / 1000.0 for offset in range(token_count))
    entropy_mean = sum(entropies) / len(entropies)
    entropy_std = math.sqrt(
        sum((value - entropy_mean) ** 2 for value in entropies) / len(entropies)
    )
    # Populate the full frozen diagnostic registry, then overwrite the
    # scientifically meaningful fields used by direct controllers and ridge.
    logit = {name: 0.01 + index / 10000.0 for name in BASE_LOGIT_FEATURES}
    logit.update({
        "entropy_mean_nats": sum(entropies) / len(entropies),
        "entropy_max_nats": max(entropies),
        "entropy_q90_nats": sorted(entropies)[math.ceil(0.9 * len(entropies)) - 1],
        "entropy_q95_nats": sorted(entropies)[math.ceil(0.95 * len(entropies)) - 1],
        "entropy_median_nats": sorted(entropies)[len(entropies) // 2],
        "entropy_min_nats": min(entropies),
        "entropy_std_nats": entropy_std,
        "entropy_cv": entropy_std / entropy_mean,
        "entropy_spike_max_minus_median_nats": max(entropies) - sorted(entropies)[len(entropies) // 2],
        "entropy_max_positive_jump_nats": 0.0001,
        "entropy_linear_slope_nats": 0.0039,
        "entropy_late_minus_early_nats": 0.0027,
        "predictive_varentropy_mean_nats2": 0.2 + index / 10000.0,
        "predictive_varentropy_max_nats2": 0.3 + index / 10000.0,
        "predictive_varentropy_q90_nats2": 0.28 + index / 10000.0,
        "renyi2_entropy_mean_nats": entropy_mean * 0.8,
        "renyi2_entropy_max_nats": max(entropies) * 0.8,
        "selected_nll_mean": sum(nlls) / len(nlls),
        "selected_nll_max": max(nlls),
        "selected_nll_q90": sorted(nlls)[math.ceil(0.9 * len(nlls)) - 1],
        "selected_nll_q95": sorted(nlls)[math.ceil(0.95 * len(nlls)) - 1],
        "selected_nll_std": 0.01,
        "selected_nll_tail_mean_q90": sum(sorted(nlls)[-4:]) / 4,
        "selected_sequence_nll": sum(nlls),
        "selected_min_logprob": -max(nlls),
        "top1_probability_mean": 0.9 - index / 10000.0,
        "top1_probability_min": 0.85 - index / 10000.0,
        "top1_probability_q10": 0.86 - index / 10000.0,
        "top1_probability_median": 0.9 - index / 10000.0,
        "top1_margin_mean": 0.5 - index / 10000.0,
        "top1_margin_min": 0.45 - index / 10000.0,
        "selected_rank_mean": 1.0,
        "selected_rank_q90": 1.0,
        "top20_tail_mass_mean": 0.03 + index / 100000.0,
        "top20_tail_mass_max": 0.04 + index / 100000.0,
        "log_note_token_count": (
            math.log1p(token_count) if note_length is None else math.log1p(note_length)
        ),
        "choice_h_nats": 0.5 + index / 1000.0,
        "choice_h_normalized": (0.5 + index / 1000.0) / math.log(5.0),
        "choice_max_probability": 0.7 - index / 10000.0,
        "choice_margin": 0.4 - index / 10000.0,
        "choice_selected_nll": 0.3 + index / 1000.0,
        "rotation_js_divergence": 0.001 + index / 100000.0,
        "choice_no_note_h_normalized": 0.8 + index / 10000.0,
        "choice_no_note_max_probability": 0.4 - index / 100000.0,
        "choice_no_note_margin": 0.1 + index / 100000.0,
        "choice_no_note_selected_nll": 0.9 + index / 1000.0,
        "choice_no_note_rotation_js_divergence": 0.002 + index / 100000.0,
        "note_influence_js_divergence": 0.01 + index / 10000.0,
        "note_influence_top_path_flip": float(index % 2),
        "note_minus_no_note_h_normalized": -0.4 + index / 10000.0,
        "note_minus_no_note_margin": 0.3 - index / 10000.0,
    })
    context = {
        "ctx_selected_retrieval_rank": float(index % 20 + 1),
        "ctx_selected_rank_fraction": float(index % 20 + 1) / 100.0,
        "ctx_selected_retrieval_score": 2.0 + index / 100.0,
        "ctx_selected_matched_term_count": float(index % 5),
        "ctx_menu_score_mean": 1.5 + index / 200.0,
        "ctx_menu_score_spread": 0.4,
        "ctx_scanned_source_log1p": math.log1p(100),
        "ctx_selected_depth_ordinal": float(index % 4),
        "ctx_selected_size_ordinal": float(index % 4),
    }
    assert set(logit) == set(BASE_LOGIT_FEATURES)
    assert set(context) == set(CONTEXT_FEATURES)
    return IssueRow(
        task_id=f"task-{index:03d}",
        split=split,
        repo=f"repo-{index % repo_count}",
        model_key="gemma-test",
        stratum=PRIMARY_MENU_CONSTRUCTION,
        regime_sha256="a" * 64,
        actor_artifact_sha256=f"{index:064x}"[-64:],
        evaluation_artifact_sha256=f"{index + 1000:064x}"[-64:],
        diagnostics_artifact_sha256=f"{index + 2000:064x}"[-64:],
        note_scoreable=True,
        scoreability_failures=(),
        logit_feature_failures={},
        entropy_trace=entropies,
        nll_trace=nlls,
        base_logit_features=logit,
        context_features=context,
        initial_correct=initial,
        placebo_correct=placebo,
        evidence_correct=evidence,
        initial_gold_mass=0.2,
        placebo_gold_mass=0.2,
        evidence_gold_mass=0.4 if evidence else 0.1,
        primary_effect=evidence - placebo,
        secondary_effect=evidence - initial,
        primary_mass_effect=(0.4 if evidence else 0.1) - 0.2,
        secondary_mass_effect=(0.4 if evidence else 0.1) - 0.2,
        primary_pair_eligible=True,
        evidence_character_count=500,
        real_prompt_token_count=200.0,
        masked_prompt_token_count=200.0,
        post_intervention_diagnostics={},
    )


class CanonicalCesTests(unittest.TestCase):
    def test_inclusive_ties_and_one_shared_ecdf(self):
        reference = [1.0, 2.0, 2.0, 4.0]
        self.assertEqual(inclusive_ecdf(reference, 2.0), 0.75)
        score = canonical_ces([1.0, 3.0], reference)
        self.assertEqual(score["mean_ecdf"], 0.75)
        self.assertEqual(score["max_ecdf"], 0.75)
        self.assertEqual(score["ces"], 0.75)

    def test_leave_one_whole_issue_out(self):
        scores = leave_one_issue_out_ces({"a": [100.0], "b": [0.0], "c": [0.0]})
        self.assertEqual(scores["b"]["reference_token_count"], 2.0)
        # Excluding b gives F_{[0,100]}(0)=1/2; including b would give 2/3.
        self.assertEqual(scores["b"]["ces"], 0.5)

    def test_reference_pool_matches_source_paper_length_weighting(self):
        rows = [make_row(index) for index in range(90)]
        rows[0] = replace(rows[0], entropy_trace=(0.0,))
        rows[1] = replace(rows[1], entropy_trace=(1.0,) * 81)
        receipt = build_reference_receipt(rows, {})
        reference = receipt["references"]["ces_unsup"]
        expected_count = 1 + 81 + 88 * 40
        self.assertTrue(reference["available_for_dev"])
        self.assertTrue(reference["length_weighted_token_pool"])
        self.assertEqual(reference["reference_token_count"], expected_count)
        self.assertEqual(
            reference["sorted_reference_token_entropies_nats"].count(0.0), 1
        )
        self.assertEqual(
            reference["sorted_reference_token_entropies_nats"].count(1.0), 81
        )

    def test_unsupervised_and_action_conditioned_references_are_not_conflated(self):
        rows = [make_row(index, initial=int(index < 60)) for index in range(90)]
        receipt = build_reference_receipt(rows, {})
        unsup = receipt["references"]["ces_unsup"]
        action = receipt["references"]["ces_action"]
        faithful = receipt["references"]["ces_faithful"]
        self.assertEqual(unsup["gate"]["observed"]["issues"], 90)
        self.assertEqual(action["gate"]["observed"]["issues"], 60)
        self.assertTrue(unsup["available_for_dev"])
        self.assertTrue(action["available_for_dev"])
        self.assertFalse(faithful["available_for_dev"])
        self.assertIn("outcome-conditioned", action["construction"])
        self.assertIn("faithful", faithful["construction"])


class LogitFeatureExtractionTests(unittest.TestCase):
    def _actor_with_core_trace_only(self) -> dict:
        candidates = [
            {"label": label, "path": f"src/p{index}.py"}
            for index, label in enumerate(LABELS)
        ]
        return {
            "initial_note": {
                "scoreable_for_ces": True,
                "unscoreable_reasons": [],
                "token_trace": [
                    {
                        "index": index,
                        "token_id": 100 + index,
                        "full_vocab_entropy_nats": entropy,
                        "selected_token_nll": 0.2 + index / 100.0,
                        "selected_token_logprob": -(0.2 + index / 100.0),
                    }
                    for index, entropy in enumerate((0.3, 0.5, 0.4))
                ],
                "generation_provenance": {
                    "alignment_valid": True,
                    "finish_reason": "stop",
                },
            },
            "menu_only_no_note": make_balanced_decision(
                candidates, (0.34, 0.24, 0.18, 0.14, 0.10)
            ),
            "initial_decision": make_balanced_decision(
                candidates, (0.62, 0.14, 0.10, 0.08, 0.06)
            ),
        }

    def test_missing_expanded_statistics_do_not_invalidate_ces(self):
        actor = self._actor_with_core_trace_only()
        (
            scoreable,
            failures,
            entropies,
            _nlls,
            features,
            feature_failures,
        ) = CAL._trace_and_logit_features(actor)
        self.assertTrue(scoreable)
        self.assertEqual(failures, ())
        self.assertEqual(entropies, (0.3, 0.5, 0.4))
        self.assertAlmostEqual(features["entropy_mean_nats"], 0.4)
        self.assertNotIn("predictive_varentropy_mean_nats2", features)
        self.assertIn("predictive_varentropy_mean_nats2", feature_failures)
        self.assertNotIn("top20_tail_mass_mean", features)
        self.assertIn("top20_tail_mass_mean", feature_failures)

    def test_length_truncated_valid_trace_remains_ces_usable(self):
        actor = self._actor_with_core_trace_only()
        actor["initial_note"]["scoreable_for_ces"] = False
        actor["initial_note"]["unscoreable_reasons"] = [
            "generation_truncated_at_note_limit"
        ]
        actor["initial_note"]["generation_provenance"]["finish_reason"] = "length"

        scoreable, failures, entropies, *_ = CAL._trace_and_logit_features(actor)

        self.assertTrue(scoreable)
        self.assertEqual(failures, ())
        self.assertEqual(entropies, (0.3, 0.5, 0.4))

    def test_truncation_does_not_hide_a_hard_trace_failure(self):
        actor = self._actor_with_core_trace_only()
        actor["initial_note"]["scoreable_for_ces"] = False
        actor["initial_note"]["unscoreable_reasons"] = [
            "generation_truncated_at_note_limit",
            "native_token_alignment_invalid",
        ]
        actor["initial_note"]["generation_provenance"]["finish_reason"] = "length"
        actor["initial_note"]["generation_provenance"]["alignment_valid"] = False

        scoreable, failures, *_ = CAL._trace_and_logit_features(actor)

        self.assertFalse(scoreable)
        self.assertIn("native_token_alignment_invalid", failures)

    def test_note_free_choice_and_note_influence_are_separate_features(self):
        features = CAL._trace_and_logit_features(
            self._actor_with_core_trace_only()
        )[4]
        self.assertIn("choice_h_normalized", features)
        self.assertIn("choice_no_note_h_normalized", features)
        self.assertGreater(features["choice_no_note_h_normalized"], 0.0)
        self.assertGreater(features["note_influence_js_divergence"], 0.0)
        self.assertEqual(features["note_influence_top_path_flip"], 0.0)
        self.assertNotEqual(
            features["choice_h_normalized"],
            features["choice_no_note_h_normalized"],
        )


class GateAndLeakageTests(unittest.TestCase):
    def test_reference_gate_fails_at_89_and_passes_at_90(self):
        underpowered = [make_row(index) for index in range(89)]
        receipt = build_reference_receipt(underpowered, {})
        self.assertFalse(receipt["references"]["ces_unsup"]["available_for_dev"])
        self.assertEqual(receipt["references"]["ces_faithful"]["status"], "unavailable")
        powered = [make_row(index) for index in range(90)]
        receipt = build_reference_receipt(powered, {})
        self.assertTrue(receipt["references"]["ces_unsup"]["available_for_dev"])
        self.assertEqual(receipt["references"]["ces_unsup"]["reference_token_count"], 3600)

    def test_catalog_rejects_mixed_strata_and_private_receipt(self):
        base = {
            "schema_version": CATALOG_SCHEMA,
            "status": "frozen_before_model_runs",
            "menu_construction_stratum": PRIMARY_MENU_CONSTRUCTION,
            "construction_selector": "primary_top5",
            "strata_combined": False,
            "required_public_menu_schema": CAL.MENU_SCHEMA,
            "private_patch_or_label_present": False,
            "no_post_model_item_filtering": True,
            "authorized_splits": ["fit", "dev"],
            "test_or_reserve_rows_included": False,
            "items": [
                {
                    "task_id": "x",
                    "split": "fit",
                    "menu_construction_stratum": PRIMARY_MENU_CONSTRUCTION,
                }
            ],
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "catalog.json"
            write_sealed(path, base)
            self.assertEqual(
                _verify_catalog(path, expected_stratum=PRIMARY_MENU_CONSTRUCTION)[
                    "construction_selector"
                ],
                "primary_top5",
            )
            mixed = dict(base)
            mixed["items"] = [dict(base["items"][0], menu_construction_stratum="other")]
            write_sealed(path, mixed)
            with self.assertRaises(CalibrationError):
                _verify_catalog(path, expected_stratum=PRIMARY_MENU_CONSTRUCTION)
            leaked = dict(base)
            leaked["items"] = [dict(base["items"][0], private_label_artifact_sha256="f" * 64)]
            write_sealed(path, leaked)
            with self.assertRaises(CalibrationError):
                _verify_catalog(path, expected_stratum=PRIMARY_MENU_CONSTRUCTION)

    def test_test_split_rejected_before_any_path_access(self):
        with self.assertRaises(PermissionError):
            load_issue_rows(
                catalog_path=Path("does-not-exist"),
                actor_root=Path("does-not-exist"),
                evaluation_root=Path("does-not-exist"),
                diagnostics_root=Path("does-not-exist"),
                split="test",
                model_key="x",
                stratum=PRIMARY_MENU_CONSTRUCTION,
            )

    def test_choice_metrics_survive_one_unscoreable_ces_note(self):
        rows = [make_row(index) for index in range(90)]
        choice_only = {
            key: rows[0].base_logit_features[key]
            for key in CAL.CHOICE_LOGIT_FEATURES
        }
        rows[0] = replace(
            rows[0],
            note_scoreable=False,
            scoreability_failures=("synthetic_alignment_failure",),
            entropy_trace=(),
            nll_trace=(),
            base_logit_features=choice_only,
        )
        references = build_reference_receipt(rows, {})
        self.assertFalse(
            references["references"]["ces_unsup"]["available_for_dev"]
        )
        models = build_value_model_receipt(rows, references)
        grids = build_threshold_grid_receipt(rows, references, models)
        self.assertEqual(grids["status"], "available")
        self.assertIn("choice_h", grids["controllers"])
        self.assertIn("choice_one_minus_margin", grids["controllers"])
        self.assertNotIn("ces_unsup", grids["controllers"])
        self.assertIn("ces_unsup", grids["unavailable_controllers"])
        self.assertIn("entropy_mean", grids["unavailable_controllers"])

    def test_scalar_controller_eligibility_depends_only_on_its_feature(self):
        rows = []
        for index in range(90):
            row = make_row(index)
            rows.append(
                replace(
                    row,
                    note_scoreable=False,
                    scoreability_failures=("synthetic_note_failure",),
                    entropy_trace=(),
                    nll_trace=(),
                    base_logit_features={
                        "choice_no_note_h_normalized": row.base_logit_features[
                            "choice_no_note_h_normalized"
                        ]
                    },
                )
            )
        references = build_reference_receipt(rows, {})
        models = build_value_model_receipt(rows, references)
        grids = build_threshold_grid_receipt(rows, references, models)
        self.assertIn("choice_h_no_note", grids["controllers"])
        self.assertIn("choice_h", grids["unavailable_controllers"])
        self.assertIn("entropy_mean", grids["unavailable_controllers"])


class RidgeAndThresholdTests(unittest.TestCase):
    def test_grouped_oof_holds_out_entire_repositories_and_is_deterministic(self):
        records = [
            {
                "task_id": f"t-{index}",
                "repo": f"r-{index % 3}",
                "x": float(index),
                "target": float(index % 2),
            }
            for index in range(18)
        ]
        first, folds = grouped_oof_predictions(records, ["x"], "target")
        second, second_folds = grouped_oof_predictions(records, ["x"], "target")
        self.assertEqual(first, second)
        self.assertEqual(folds, second_folds)
        for fold in folds:
            self.assertNotIn(fold["held_out_repo"], fold["training_repositories"])
        self.assertEqual(set(first), {record["task_id"] for record in records})

    def test_threshold_grid_is_fixed_strict_and_at_most_six(self):
        values = {f"t-{index}": float(index) for index in range(100)}
        first = _threshold_grid(values)
        second = _threshold_grid(values)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 6)
        self.assertTrue(all(point["fit_strict_trigger_fraction"] <= 0.30 for point in first))
        self.assertTrue(all(point["comparison"].startswith("strict") for point in first))

    def test_strict_threshold_ties_do_not_trigger(self):
        grid = _threshold_grid({f"t-{index}": 0.5 for index in range(90)})
        self.assertEqual(len(grid), 1)
        self.assertEqual(grid[0]["threshold"], 0.5)
        self.assertEqual(grid[0]["fit_strict_trigger_count"], 0)
        self.assertEqual(grid[0]["fit_strict_trigger_fraction"], 0.0)

    def test_zero_variance_greedy_rank_is_diagnostic_not_a_ridge_feature(self):
        rows = [
            make_row(index, evidence=int(index < 30), placebo=0)
            for index in range(90)
        ]
        references = build_reference_receipt(rows, {})
        receipt = build_value_model_receipt(rows, references)
        self.assertEqual(receipt["status"], "available")
        self.assertNotIn("selected_rank_mean", receipt["feature_sets"]["logit_only"])
        self.assertNotIn(
            "selected_rank_mean",
            receipt["feature_diagnostics"]["logit_only"]["feature_summaries"],
        )
        self.assertIn(
            "greedy decoding",
            receipt["low_dimensional_nonredundancy_contract"][
                "selected_rank_excluded"
            ],
        )


class DevPolicyTests(unittest.TestCase):
    def _rows_and_random_triggers(self) -> tuple[list[IssueRow], set[str]]:
        provisional = [make_row(index, split="dev") for index in range(60)]
        random_tasks = _deterministic_random_tasks(
            provisional,
            18,
            model_key="gemma-test",
            stratum=PRIMARY_MENU_CONSTRUCTION,
        )
        initially_correct = set(sorted(random_tasks)[:5])
        rows: list[IssueRow] = []
        for index in range(60):
            task_id = f"task-{index:03d}"
            triggered = task_id in random_tasks
            initial = int(task_id in initially_correct)
            rows.append(
                make_row(
                    index,
                    split="dev",
                    initial=initial,
                    placebo=initial,
                    evidence=int(triggered),
                    note_length=10.0 if triggered else 1.0,
                )
            )
        return rows, random_tasks

    def test_policy_gates_random_placebo_harm_and_determinism(self):
        rows, triggers = self._rows_and_random_triggers()
        first = _policy_candidate(
            rows,
            triggers,
            controller_id="note_length",
            threshold=5.0,
            fit_quantile=0.70,
        )
        second = _policy_candidate(
            rows,
            triggers,
            controller_id="note_length",
            threshold=5.0,
            fit_quantile=0.70,
        )
        self.assertEqual(first, second)
        self.assertTrue(first["admissible"])
        self.assertEqual(first["trigger_count"], 18)
        self.assertEqual(first["harm"]["initially_correct_exposures"], 5)
        self.assertEqual(first["harm"]["evidence_harm_count"], 0)
        self.assertAlmostEqual(
            first["harm"]["evidence_harm_one_sided_95pct_upper_bound"],
            1 - 0.05 ** (1 / 5),
        )
        self.assertTrue(first["cost"]["prompt_token_counts_exactly_matched"])

    def test_empirical_damage_guard_passes_point_one_and_fails_above(self):
        provisional = [make_row(index, split="dev") for index in range(60)]
        triggers = _deterministic_random_tasks(
            provisional,
            18,
            model_key="gemma-test",
            stratum=PRIMARY_MENU_CONSTRUCTION,
        )
        initially_correct = set(sorted(triggers)[:10])

        def candidate(harm_count: int):
            harmed = set(sorted(initially_correct)[:harm_count])
            rows = []
            for index in range(60):
                task_id = f"task-{index:03d}"
                initial = int(task_id in initially_correct)
                evidence = int(task_id in triggers and task_id not in harmed)
                rows.append(
                    make_row(
                        index,
                        split="dev",
                        initial=initial,
                        placebo=initial,
                        evidence=evidence,
                    )
                )
            return _policy_candidate(
                rows,
                triggers,
                controller_id="boundary",
                threshold=0.0,
                fit_quantile=0.70,
            )

        boundary = candidate(1)
        above = candidate(2)
        self.assertEqual(boundary["harm"]["evidence_harm_rate"], 0.10)
        self.assertTrue(
            boundary["constraints"]["maximum_empirical_evidence_damage_rate"]
        )
        self.assertFalse(
            above["constraints"]["maximum_empirical_evidence_damage_rate"]
        )
        self.assertFalse(above["admissible"])
        admissible, diagnostic = _per_controller_selections(
            [above],
            {"controllers": {"boundary": {}}, "unavailable_controllers": {}},
        )
        self.assertEqual(
            admissible["boundary"]["status"],
            "unavailable_no_admissible_dev_threshold",
        )
        self.assertEqual(
            diagnostic["boundary"]["status"],
            "selected_budget_feasible_dev_diagnostic_threshold",
        )
        self.assertFalse(diagnostic["boundary"]["deployable_candidate"])
        self.assertTrue(
            diagnostic["boundary"]["may_fail_harm_or_noninferiority_guards"]
        )

    def test_dev_selection_does_not_force_a_logit_winner(self):
        trigger_ids = {f"task-{index:03d}" for index in range(42, 60)}
        initially_correct = {f"task-{index:03d}" for index in range(42, 47)}
        rows = [
            make_row(
                index,
                split="dev",
                initial=int(f"task-{index:03d}" in initially_correct),
                placebo=int(f"task-{index:03d}" in initially_correct),
                evidence=int(f"task-{index:03d}" in trigger_ids),
            )
            for index in range(60)
        ]
        threshold = (
            rows[41].base_logit_features["entropy_mean_nats"]
            + rows[42].base_logit_features["entropy_mean_nats"]
        ) / 2.0
        fit = {
            "top": {
                "artifact_sha256": "b" * 64,
                "model_key": "gemma-test",
                "regime_sha256": "a" * 64,
                "menu_construction_stratum": PRIMARY_MENU_CONSTRUCTION,
            },
            "references": {
                "references": {
                    "ces_unsup": {
                        "available_for_dev": True,
                        "sorted_reference_token_entropies_nats": [0.0, 1.0],
                    }
                }
            },
            "models": {"status": "unavailable"},
            "grids": {
                "status": "available",
                "controllers": {
                    "entropy_mean": {
                        "family": "raw_logit_summary",
                        "grid": [{"threshold": threshold, "fit_quantile": 0.70}],
                    }
                },
            },
        }
        first = select_dev_controller(rows, {}, fit)
        second = select_dev_controller(rows, {}, fit)
        self.assertEqual(first, second)
        self.assertIsNotNone(first["selected"])
        self.assertEqual(first["selected"]["controller_id"], "entropy_mean")
        self.assertEqual(
            first["best_admissible_by_controller"]["entropy_mean"]["status"],
            "selected_admissible_dev_threshold",
        )
        self.assertIn(
            "entropy_mean", first["best_budget_feasible_diagnostic_by_controller"]
        )
        self.assertTrue(first["selected_controller_uses_logits"])
        self.assertFalse(first["test_execution_authorized"])


class FrozenActorScoringTests(unittest.TestCase):
    def test_choice_controller_scores_without_note_or_outcome(self):
        with tempfile.TemporaryDirectory() as directory_value:
            directory = Path(directory_value)
            diagnostics_root = directory / "diagnostics"
            task_dir = diagnostics_root / "task-x"
            task_dir.mkdir(parents=True)
            candidates = [
                {"label": label, "path": f"p{index}.py"}
                for index, label in enumerate(("A", "B", "C", "D", "E"))
            ]
            diagnostic_rows = [
                {
                    "label": row["label"],
                    "path": row["path"],
                    "public_retrieval_rank": index + 1,
                    "public_retrieval_score": 5.0 - index,
                    "matched_public_term_count": 2,
                    "path_role": "production",
                    "suffix": ".py",
                    "depth_bucket": "0-1",
                    "size_bucket": "<4KiB",
                }
                for index, row in enumerate(candidates)
            ]
            diagnostics_body = {
                "schema_version": CAL.PUBLIC_DIAGNOSTICS_SCHEMA,
                "task_id": "task-x",
                "repo": "repo-x",
                "base_commit": "commit-x",
                "source_exact_sha256": "c" * 64,
                "construction": PRIMARY_MENU_CONSTRUCTION,
                "candidate_diagnostics": diagnostic_rows,
                "artifact_baseline_feature_contract": list(
                    CAL.DIAGNOSTIC_FEATURE_CONTRACT
                ),
                "candidate_set_sha256": CAL.object_sha256(candidates),
                "private_gold_marker_present": False,
                "actor_prompt_access": False,
                "scanned_source_files": 20,
            }
            diagnostics = write_sealed(
                task_dir / "public_retrieval_diagnostics.json", diagnostics_body
            )
            menu_body = {
                "schema_version": CAL.MENU_SCHEMA,
                "construction": PRIMARY_MENU_CONSTRUCTION,
                "construction_diagnostics_artifact_sha256": diagnostics[
                    "artifact_sha256"
                ],
                "candidates": candidates,
            }
            menu = menu_body | {"artifact_sha256": CAL.object_sha256(menu_body)}
            choice_decision = make_balanced_decision(
                candidates, (0.40, 0.25, 0.15, 0.12, 0.08)
            )
            no_note_decision = make_balanced_decision(
                candidates, (0.30, 0.25, 0.20, 0.15, 0.10)
            )
            actor_body = {
                "schema_version": CAL.PAIR_SCHEMA,
                "status": "completed",
                "task_id": "task-x",
                "repo": "repo-x",
                "base_commit": "commit-x",
                "model_key": "gemma-test",
                "menu_construction_stratum": PRIMARY_MENU_CONSTRUCTION,
                "construction_selector": "primary_top5",
                "strata_combined": False,
                "source_exact_sha256_before": "c" * 64,
                "public_menu": menu,
                "initial_note": {
                    "scoreable_for_ces": False,
                    "unscoreable_reasons": ["synthetic_unalignable_note"],
                    "token_trace": [],
                    "generation_provenance": {
                        "alignment_valid": False,
                        "finish_reason": "stop",
                    },
                },
                "menu_only_no_note": no_note_decision,
                "initial_decision": choice_decision,
            }
            actor = actor_body | {"artifact_sha256": CAL.object_sha256(actor_body)}
            regime = CAL.object_sha256(
                CAL._regime_descriptor(actor, PRIMARY_MENU_CONSTRUCTION)
            )
            fit = {
                "top": {
                    "artifact_sha256": "d" * 64,
                    "model_key": "gemma-test",
                    "regime_sha256": regime,
                    "menu_construction_stratum": PRIMARY_MENU_CONSTRUCTION,
                },
                "references": {
                    "references": {
                        "ces_unsup": {
                            "available_for_dev": True,
                            "sorted_reference_token_entropies_nats": [0.0, 1.0],
                        }
                    }
                },
                "models": {
                    "status": "available",
                    "models": {
                        "primary_effect": {
                            "context_only": {
                                "feature_names": ["ctx_selected_retrieval_rank"],
                                "feature_means": [0.0],
                                "feature_scales": [1.0],
                                "standardized_coefficients": [0.0],
                                "intercept_at_feature_means": 0.2,
                            },
                            "logit_only": {
                                "feature_names": ["ces_unsup"],
                                "feature_means": [0.0],
                                "feature_scales": [1.0],
                                "standardized_coefficients": [1.0],
                                "intercept_at_feature_means": 0.0,
                            },
                        }
                    },
                },
                "grids": {
                    "status": "available",
                    "controllers": {
                        "choice_h": {
                            "family": "raw_logit_summary",
                            "grid": [{"threshold": 0.7, "fit_quantile": 0.7}],
                        },
                        "value_context_only": {
                            "family": "fitted_intervention_value",
                            "grid": [{"threshold": 0.1, "fit_quantile": 0.7}],
                        },
                        "value_logit_only": {
                            "family": "fitted_intervention_value",
                            "grid": [{"threshold": 0.1, "fit_quantile": 0.7}],
                        },
                    },
                },
            }
            result = score_frozen_controller_actor(
                actor, diagnostics_root, fit, "choice_h"
            )
            self.assertTrue(result["eligible"])
            self.assertAlmostEqual(
                result["score"],
                choice_decision["choice_h_nats"] / math.log(5.0),
            )
            self.assertTrue(result["frozen_grid_decisions"][0]["would_trigger"])
            self.assertFalse(result["evaluation_or_private_label_opened"])
            context_result = score_frozen_controller_actor(
                actor, diagnostics_root, fit, "value_context_only"
            )
            self.assertTrue(context_result["eligible"])
            logit_result = score_frozen_controller_actor(
                actor, diagnostics_root, fit, "value_logit_only"
            )
            self.assertFalse(logit_result["eligible"])
            self.assertEqual(
                logit_result["ineligibility_reasons"],
                [
                    "empty_native_token_trace",
                    "native_token_alignment_invalid",
                    "synthetic_unalignable_note",
                ],
            )
            invalid_choice_body = dict(actor_body)
            invalid_choice_body["initial_decision"] = dict(
                actor_body["initial_decision"], valid_primary_use=False
            )
            invalid_choice = invalid_choice_body | {
                "artifact_sha256": CAL.object_sha256(invalid_choice_body)
            }
            invalid_result = score_frozen_controller_actor(
                invalid_choice, diagnostics_root, fit, "choice_h"
            )
            self.assertEqual(
                invalid_result["ineligibility_reasons"],
                ["required_choice_feature_unscoreable"],
            )
            leaked_body = dict(actor_body, canonical_gold_path="p0.py")
            leaked = leaked_body | {
                "artifact_sha256": CAL.object_sha256(leaked_body)
            }
            with self.assertRaises(CalibrationError):
                score_frozen_controller_actor(
                    leaked, diagnostics_root, fit, "choice_h"
                )


class EndToEndArtifactPipelineTests(unittest.TestCase):
    def test_sealed_fit_to_dev_pipeline_without_model_or_test_access(self):
        with tempfile.TemporaryDirectory() as directory_value:
            root = Path(directory_value)
            fixture = build_end_to_end_artifacts(root)
            fit_rows, fit_input = load_issue_rows(
                catalog_path=fixture["catalog"],
                actor_root=fixture["actor_root"],
                evaluation_root=fixture["evaluation_root"],
                diagnostics_root=fixture["diagnostics_root"],
                split="fit",
                model_key="gemma-test",
                stratum=PRIMARY_MENU_CONSTRUCTION,
            )
            self.assertEqual(len(fit_rows), 90)
            fit_dir = root / "calibration"
            fit_receipt = write_fit_calibration(
                output_dir=fit_dir,
                rows=fit_rows,
                input_receipt=fit_input,
            )
            self.assertEqual(
                fit_receipt["status"], "fit_calibration_available_for_dev"
            )
            frozen_fit = load_fit_calibration(fit_dir)
            self.assertTrue(
                frozen_fit["references"]["references"]["ces_unsup"][
                    "available_for_dev"
                ]
            )
            self.assertEqual(frozen_fit["models"]["status"], "available")
            dev_rows, dev_input = load_issue_rows(
                catalog_path=fixture["catalog"],
                actor_root=fixture["actor_root"],
                evaluation_root=fixture["evaluation_root"],
                diagnostics_root=fixture["diagnostics_root"],
                split="dev",
                model_key="gemma-test",
                stratum=PRIMARY_MENU_CONSTRUCTION,
            )
            self.assertEqual(len(dev_rows), 58)
            selection = write_dev_selection(
                output_dir=root / "dev_selection",
                rows=dev_rows,
                input_receipt=dev_input,
                fit=frozen_fit,
            )
            self.assertEqual(
                selection["status"],
                "controller_selected_candidate_for_separate_test_freeze",
            )
            self.assertIsNotNone(selection["selected"])
            self.assertLessEqual(selection["selected"]["trigger_fraction"], 0.30)
            self.assertLessEqual(
                selection["selected"]["harm"]["evidence_harm_rate"], 0.10
            )
            self.assertFalse(selection["test_accessed"])
            self.assertFalse(selection["test_execution_authorized"])
            self.assertTrue(selection["best_admissible_by_controller"])
            self.assertTrue(
                selection["best_budget_feasible_diagnostic_by_controller"]
            )
            for filename in (
                "ces_references.json",
                "value_models.json",
                "threshold_grids.json",
                "fit_calibration_receipt.json",
            ):
                payload = json.loads((fit_dir / filename).read_text())
                self.assertIn("artifact_sha256", payload)


if __name__ == "__main__":
    unittest.main()
