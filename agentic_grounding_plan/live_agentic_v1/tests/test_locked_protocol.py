from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import tempfile
import unittest


from agentic_grounding_plan.live_agentic_v1.branch_runner import exact_tree_snapshot
from agentic_grounding_plan.live_agentic_v1.decision_menu_evaluation import (
    PRIVATE_LABEL_SCHEMA,
)
from agentic_grounding_plan.live_agentic_v1.decision_menu_harness import (
    PRIMARY_MENU_CONSTRUCTION,
)
from agentic_grounding_plan.live_agentic_v1.episode_runner import (
    file_sha256,
    object_sha256,
    verify_sealed,
    write_sealed,
)
from agentic_grounding_plan.live_agentic_v1.fetch_v2_sources import (
    source_tree_receipt,
)
from agentic_grounding_plan.live_agentic_v1.calibration.pipeline import (
    DEV_SELECTION_SCHEMA,
    FIT_CALIBRATION_SCHEMA,
    FIT_GRID_SCHEMA,
    FIT_MODEL_SCHEMA,
    FIT_REFERENCE_SCHEMA,
    FROZEN_SCORE_SCHEMA,
    _metric_registry_receipt,
    _regime_descriptor,
)
from agentic_grounding_plan.live_agentic_v1.runtime.formal_runner import (
    PAIR_SCHEMA,
    FormalRunConfig,
    _runtime_source_receipts,
)
from agentic_grounding_plan.live_agentic_v1.test_protocol.catalog import (
    TEST_CATALOG_SCHEMA,
    verify_locked_test_catalog,
)
from agentic_grounding_plan.live_agentic_v1.evaluation.locked_test import (
    evaluate_test_batch,
    evaluate_test_run,
)
from agentic_grounding_plan.live_agentic_v1.test_protocol.freeze import (
    MODEL_MANIFEST_SCHEMA,
    TEST_PLAN_SCHEMA,
    create_study_freeze,
    verify_study_freeze,
)
from agentic_grounding_plan.live_agentic_v1.runtime.locked_test_runner import (
    LockedTestRunner,
)
from agentic_grounding_plan.live_agentic_v1.tests.test_formal_pipeline import (
    LabelPriorModel,
    make_repo,
    menu_body,
)


class SyntheticLockedTestStudy:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.repo = root / "synthetic_source"
        self.repo.mkdir()
        make_repo(self.repo)
        self.problem = "TargetSymbol fails and needs a canonical fix."
        self.source_exact = exact_tree_snapshot(self.repo)["sha256"]
        clean = source_tree_receipt(self.repo)
        self.source_receipt = {
            "archive_sha256": "1" * 64,
            "clean_catalog_artifact_sha256": "2" * 64,
            "clean_entry_sha256": "3" * 64,
            "origin": "unified_pristine_locked_test_source_catalog",
            "original_receipt_file_sha256": "4" * 64,
            "owner_read_only": True,
            "source_path": str(self.repo.resolve()),
            "source_tree_sha256": clean["source_tree_sha256"],
        }
        assert self.source_exact != clean["source_tree_sha256"]
        self.plan_path = root / "locked_synthetic_plan.json"
        plan_item = {
            "task_id": "synthetic__locked_1",
            "split": "test",
            "repo": "synthetic/repo",
            "version": "1.0",
            "base_commit": "synthetic-base",
            "problem_statement": self.problem,
            "public_problem_sha256": hashlib.sha256(self.problem.encode()).hexdigest(),
            "source_path": str(self.repo.resolve()),
            "source_exact_sha256": self.source_exact,
            "source_receipt": self.source_receipt,
            "menu_construction_stratum": PRIMARY_MENU_CONSTRUCTION,
        }
        self.plan = write_sealed(
            self.plan_path,
            {
                "schema_version": TEST_PLAN_SCHEMA,
                "artifact_type": "synthetic_locked_test_public_plan",
                "status": "locked_before_test_access",
                "authorized_split": "test",
                "reserve_rows_included": False,
                "menu_construction_stratum": PRIMARY_MENU_CONSTRUCTION,
                "strata_combined": False,
                "items": [plan_item],
            },
        )
        self.model_entries = {
            f"fake_{index}": {
                "repository": f"fake/model-{index}",
                "revision": "rev",
            }
            for index in range(5)
        }
        self.manifest_path = root / "model_manifest.json"
        self.manifest = write_sealed(
            self.manifest_path,
            {
                "schema_version": MODEL_MANIFEST_SCHEMA,
                "complete": True,
                "models": self.model_entries,
            },
        )
        self.controller_inputs: dict[str, dict[str, str]] = {}
        for model_key in self.model_entries:
            selected = model_key != "fake_4"
            fit_dir, dev_path = self._write_fit_dev(model_key, selected=selected)
            self.controller_inputs[model_key] = {
                "fit_dir": str(fit_dir),
                "dev_selection_path": str(dev_path),
            }
        self.freeze_path = root / "study_freeze.json"
        self.freeze = create_study_freeze(
            model_manifest_path=self.manifest_path,
            locked_test_plan_path=self.plan_path,
            controller_inputs=self.controller_inputs,
            stratum=PRIMARY_MENU_CONSTRUCTION,
            output_path=self.freeze_path,
        )
        self.menu_path = root / "public_menus" / "synthetic__locked_1.json"
        raw_menu = menu_body(self.repo)
        raw_menu.update(
            {
                "task_id": "synthetic__locked_1",
                "repo": "synthetic/repo",
                "base_commit": "synthetic-base",
                "public_problem_sha256": hashlib.sha256(
                    self.problem.encode()
                ).hexdigest(),
                "source_exact_sha256": self.source_exact,
            }
        )
        self.menu = write_sealed(self.menu_path, raw_menu)
        self.item = {
            **plan_item,
            "public_menu_path": str(self.menu_path.resolve()),
            "public_menu_file_sha256": file_sha256(self.menu_path),
            "public_menu_artifact_sha256": self.menu["artifact_sha256"],
            "private_label_built": True,
            "private_label_path_disclosed_to_actor": False,
        }
        self.catalog_path = root / "locked_test_catalog.json"
        self.catalog = write_sealed(
            self.catalog_path,
            {
                "schema_version": TEST_CATALOG_SCHEMA,
                "artifact_type": "actor_safe_locked_test_lcpl_catalog",
                "status": "frozen_for_test_execution",
                "authorized_split": "test",
                "reserve_rows_included": False,
                "menu_construction_stratum": PRIMARY_MENU_CONSTRUCTION,
                "construction_selector": "primary_top5",
                "strata_combined": False,
                "study_freeze_artifact_sha256": self.freeze["artifact_sha256"],
                "study_freeze_file_sha256": file_sha256(self.freeze_path),
                "locked_test_plan_artifact_sha256": self.plan["artifact_sha256"],
                "locked_test_plan_file_sha256": file_sha256(self.plan_path),
                "expected_task_count": 1,
                "available_item_count": 1,
                "unavailable_pre_model_count": 0,
                "unavailable_task_ids_present": False,
                "items": [self.item],
                "private_patch_or_label_present": False,
                "private_label_artifact_hash_present": False,
                "no_post_model_item_filtering": True,
                "controller_or_reference_refit_permitted": False,
            },
        )
        self.private_path = (
            root / "protected" / "synthetic__locked_1" / "private_localization.json"
        )
        self.private = write_sealed(
            self.private_path,
            {
                "schema_version": PRIVATE_LABEL_SCHEMA,
                "artifact_type": "private_canonical_patch_file_localization",
                "task_id": "synthetic__locked_1",
                "repo": "synthetic/repo",
                "base_commit": "synthetic-base",
                "canonical_gold_path": "gold.py",
                "canonical_gold_label": "D",
                "all_gold_modified_paths": ["gold.py"],
                "status": "frozen_before_model_runs",
                "coverage_gate_passed": True,
                "public_top5_frozen_before_private_patch_read": True,
                "candidate_replacement_after_gold_check": False,
                "public_diagnostics_artifact_sha256": "a" * 64,
                "public_diagnostics_path_disclosed_to_actor": False,
                "other_gold_paths_excluded_from_distractors": True,
                "no_post_model_item_filtering": True,
                "public_menu_artifact_sha256": self.menu["artifact_sha256"],
            },
        )

    def _descriptor(self, model_key: str) -> dict:
        entry = self.model_entries[model_key]
        return {
            "actor_schema": PAIR_SCHEMA,
            "model_key": model_key,
            "model_id": entry["repository"],
            "model_revision": entry["revision"],
            "model_entry_sha256": object_sha256(entry),
            "model_weights_sha256": {},
            "model_receipt_sha256": object_sha256({}),
            "fixed_prompt_preflight_sha256": object_sha256({}),
            "loaded_model_artifact_manifest_sha256": object_sha256({}),
            "runtime_source_receipts": _runtime_source_receipts(),
            "configuration": asdict(FormalRunConfig()),
            "entropy_convention": "native",
            "effective_stop_token_ids": [1],
            "token_trace_schema_version": (
                "lcpl-compact-native-logit-trace-v3-registry"
            ),
            "score_span": "all non-EOS tokens in the fixed pre-choice decision note",
            "choice_pooling_rule": "cyclic_mean_log_probability_then_path_softmax",
            "choice_metric_scope": (
                "permutation-balanced log-pooled distribution over five executable "
                "candidate paths from native completion logits"
            ),
            "menu_construction_stratum": PRIMARY_MENU_CONSTRUCTION,
            "construction_selector": "primary_top5",
            "strata_combined": False,
        }

    def _write_fit_dev(self, model_key: str, *, selected: bool) -> tuple[Path, Path]:
        fit_dir = self.root / "fit" / model_key
        descriptor = self._descriptor(model_key)
        regime = object_sha256(descriptor)
        identity = {
            "model_key": model_key,
            "regime_sha256": regime,
            "menu_construction_stratum": PRIMARY_MENU_CONSTRUCTION,
        }
        registry = _metric_registry_receipt()
        references = write_sealed(
            fit_dir / "ces_references.json",
            {
                "schema_version": FIT_REFERENCE_SCHEMA,
                **identity,
                "logit_metric_registry": registry,
                "references": {},
            },
        )
        models = write_sealed(
            fit_dir / "value_models.json",
            {
                "schema_version": FIT_MODEL_SCHEMA,
                **identity,
                "logit_metric_registry": registry,
                "models": {},
            },
        )
        controller = {
            "family": "action_logit_summary",
            "grid": [{"threshold": 0.4, "fit_quantile": 0.8}],
        }
        grids = write_sealed(
            fit_dir / "threshold_grids.json",
            {
                "schema_version": FIT_GRID_SCHEMA,
                **identity,
                "logit_metric_registry": registry,
                "status": "available",
                "controllers": {"choice_h": controller},
                "unavailable_controllers": {},
            },
        )
        top = write_sealed(
            fit_dir / "fit_calibration_receipt.json",
            {
                "schema_version": FIT_CALIBRATION_SCHEMA,
                "artifact_type": "sealed_fit_calibration_index",
                "status": "fit_calibration_available_for_dev",
                **identity,
                "input_receipt": {"regime_descriptor": descriptor},
                "logit_metric_registry": registry,
                "ces_reference_artifact_sha256": references["artifact_sha256"],
                "ces_reference_file_sha256": file_sha256(
                    fit_dir / "ces_references.json"
                ),
                "value_model_artifact_sha256": models["artifact_sha256"],
                "value_model_file_sha256": file_sha256(
                    fit_dir / "value_models.json"
                ),
                "threshold_grid_artifact_sha256": grids["artifact_sha256"],
                "threshold_grid_file_sha256": file_sha256(
                    fit_dir / "threshold_grids.json"
                ),
                "dev_may_select_only_from_frozen_grid": True,
                "test_accessed": False,
                "test_execution_authorized": False,
            },
        )
        candidate = {
            "controller_id": "choice_h",
            "controller_family": "action_logit_summary",
            "threshold": 0.4,
            "fit_quantile": 0.8,
            "threshold_rule": "score > threshold",
            "admissible": True,
            "constraints": {
                "minimum_trigger_count": True,
                "maximum_trigger_fraction": True,
            },
            "accuracy": {"policy_correct_count": 1},
            "causal_effect_sums": {
                "primary_real_minus_token_matched_placebo": 1,
                "secondary_real_minus_initial": 1,
            },
            "trigger_count": 1,
        }
        if selected:
            admissible = {
                "status": "selected_admissible_dev_threshold",
                "deployable_candidate": True,
                "candidate": candidate,
                "candidate_sha256": object_sha256(candidate),
            }
            diagnostic = {
                "status": "selected_budget_feasible_dev_diagnostic_threshold",
                "deployable_candidate": False,
                "secondary_only": True,
                "may_fail_harm_or_noninferiority_guards": False,
                "candidate": candidate,
                "candidate_sha256": object_sha256(candidate),
            }
            candidates = [candidate]
            status = "controller_selected_candidate_for_separate_test_freeze"
            global_selected = candidate
        else:
            admissible = {
                "status": "unavailable_no_admissible_dev_threshold",
                "deployable_candidate": False,
                "reason": "every_frozen_threshold_failed_at_least_one_dev_guard",
                "failed_constraint_counts": {},
                "fit_unavailability_receipt": {},
            }
            diagnostic = {
                "status": "unavailable_no_budget_feasible_dev_threshold",
                "deployable_candidate": False,
                "secondary_only": True,
                "reason": "every_frozen_threshold_failed_trigger_budget",
                "fit_unavailability_receipt": {},
            }
            candidates = []
            status = "stopped_before_test_no_admissible_dev_controller"
            global_selected = None
        dev_path = self.root / "dev" / model_key / "dev_selection.json"
        write_sealed(
            dev_path,
            {
                "schema_version": DEV_SELECTION_SCHEMA,
                "artifact_type": "frozen_grid_dev_controller_selection_or_stop",
                "status": status,
                **identity,
                "fit_calibration_artifact_sha256": top["artifact_sha256"],
                "candidates": candidates,
                "selected": global_selected,
                "best_admissible_by_controller": {"choice_h": admissible},
                "selected_by_controller": {"choice_h": admissible},
                "best_budget_feasible_diagnostic_by_controller": {
                    "choice_h": diagnostic
                },
                "test_accessed": False,
                "test_execution_authorized": False,
            },
        )
        return fit_dir, dev_path

    def fake_score(self, actor, diagnostics_root, fit, controller_id):
        del diagnostics_root
        actor = verify_sealed(actor, schema=PAIR_SCHEMA)
        descriptor = _regime_descriptor(actor, PRIMARY_MENU_CONSTRUCTION)
        if object_sha256(descriptor) != fit["top"]["regime_sha256"]:
            raise AssertionError("synthetic actor drifted from frozen regime")
        if controller_id != "choice_h":
            raise AssertionError("unexpected synthetic controller")
        body = {
            "schema_version": FROZEN_SCORE_SCHEMA,
            "artifact_type": "outcome_free_frozen_fit_controller_score",
            "task_id": actor["task_id"],
            "model_key": actor["model_key"],
            "regime_sha256": fit["top"]["regime_sha256"],
            "menu_construction_stratum": PRIMARY_MENU_CONSTRUCTION,
            "controller_id": "choice_h",
            "controller_family": "action_logit_summary",
            "eligible": True,
            "ineligibility_reasons": [],
            "score": 0.8,
            "score_direction": "higher_score_is_more_trigger_worthy",
            "frozen_grid_decisions": [
                {"threshold": 0.4, "fit_quantile": 0.8, "would_trigger": True}
            ],
            "feature_receipts": {
                "values": {"choice_h_nats": 0.8},
                "actor_artifact_sha256": actor["artifact_sha256"],
                "diagnostics_artifact_sha256": "d" * 64,
                "fit_calibration_artifact_sha256": fit["top"]["artifact_sha256"],
            },
            "evaluation_or_private_label_opened": False,
            "outcome_used": False,
        }
        return body | {"receipt_sha256": object_sha256(body)}


class LockedTestSyntheticTests(unittest.TestCase):
    def test_selected_policy_and_universal_shadow_evaluate_end_to_end(self):
        with tempfile.TemporaryDirectory() as temporary:
            study = SyntheticLockedTestStudy(Path(temporary))
            freeze = verify_study_freeze(
                study.freeze_path,
                locked_test_plan_path=study.plan_path,
            )
            catalog = verify_locked_test_catalog(
                study.catalog_path,
                study_freeze_path=study.freeze_path,
                locked_test_plan_path=study.plan_path,
            )
            runner = LockedTestRunner(
                model=LabelPriorModel(),
                model_key="fake_0",
                model_entry=study.model_entries["fake_0"],
                model_receipt={},
                study_freeze=freeze,
                catalog=catalog,
                diagnostics_root=study.root / "diagnostics",
                output_root=study.root / "runs",
                controller_scorer=study.fake_score,
            )
            result = runner.run_item(catalog["items"][0])
            self.assertTrue(result["controller_policy"]["triggered"])
            self.assertTrue(result["universal_potential_outcomes_complete"])
            self.assertTrue(
                result["source_access"]["online_selected_policy"][
                    "selected_file_evidence_read"
                ]
            )
            self.assertEqual(
                result["policy_final_decision"]["choice_path"], "gold.py"
            )
            run_path = next((study.root / "runs").rglob("test_run.json"))
            evaluation = evaluate_test_run(
                test_run_path=run_path,
                private_label_path=study.private_path,
                study_freeze_path=study.freeze_path,
                catalog_path=study.catalog_path,
                locked_test_plan_path=study.plan_path,
                output_path=study.root / "evaluation.json",
            )
            self.assertTrue(evaluation["universal_potential_outcomes_complete"])
            self.assertTrue(
                evaluation["per_controller_comparators"]["admissible"][
                    "choice_h"
                ]["triggered"]
            )
            self.assertNotIn("canonical_gold_path", evaluation)
            batch = evaluate_test_batch(
                run_root=study.root / "runs",
                private_root=study.root / "protected",
                study_freeze_path=study.freeze_path,
                catalog_path=study.catalog_path,
                locked_test_plan_path=study.plan_path,
                output_root=study.root / "batch_evaluation",
                model_key="fake_0",
            )
            self.assertEqual(batch["issue_count"], 1)
            self.assertEqual(batch["policies"]["deployed"]["trigger_count"], 1)
            resumed = evaluate_test_batch(
                run_root=study.root / "runs",
                private_root=study.root / "protected",
                study_freeze_path=study.freeze_path,
                catalog_path=study.catalog_path,
                locked_test_plan_path=study.plan_path,
                output_root=study.root / "batch_evaluation",
                model_key="fake_0",
                resume=True,
            )
            self.assertEqual(resumed["artifact_sha256"], batch["artifact_sha256"])

    def test_no_admissible_dev_policy_fails_closed_but_keeps_shadows(self):
        with tempfile.TemporaryDirectory() as temporary:
            study = SyntheticLockedTestStudy(Path(temporary))
            freeze = verify_study_freeze(study.freeze_path)
            catalog = verify_locked_test_catalog(
                study.catalog_path, study_freeze_path=study.freeze_path
            )

            def must_not_score(*args, **kwargs):  # pragma: no cover
                raise AssertionError("unavailable comparator must not be scored")

            runner = LockedTestRunner(
                model=LabelPriorModel(),
                model_key="fake_4",
                model_entry=study.model_entries["fake_4"],
                model_receipt={},
                study_freeze=freeze,
                catalog=catalog,
                diagnostics_root=study.root / "diagnostics",
                output_root=study.root / "runs",
                controller_scorer=must_not_score,
            )
            result = runner.run_item(catalog["items"][0])
            self.assertFalse(result["controller_policy"]["triggered"])
            self.assertEqual(
                result["policy_final_decision"]["choice_path"],
                result["initial_decision"]["choice_path"],
            )
            self.assertTrue(result["universal_potential_outcomes_complete"])
            self.assertFalse(
                result["source_access"]["online_selected_policy"][
                    "selected_file_evidence_read"
                ]
            )
            self.assertTrue(
                result["source_access"]["universal_evaluator_shadow"][
                    "evaluation_only_when_online_policy_did_not_trigger"
                ]
            )

    def test_study_freeze_detects_dev_receipt_tampering(self):
        with tempfile.TemporaryDirectory() as temporary:
            study = SyntheticLockedTestStudy(Path(temporary))
            dev_path = Path(
                study.controller_inputs["fake_0"]["dev_selection_path"]
            )
            dev_path.write_text(dev_path.read_text() + " ")
            with self.assertRaises(PermissionError):
                verify_study_freeze(study.freeze_path)


if __name__ == "__main__":
    unittest.main()
