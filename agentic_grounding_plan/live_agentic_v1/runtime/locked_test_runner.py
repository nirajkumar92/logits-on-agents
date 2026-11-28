#!/usr/bin/env python3
"""Locked online LCPL TEST runner.

This module is inert until given a completed one-way study freeze and a
separately sealed actor-safe TEST catalog.  It seals the initial model state
before scoring the frozen FIT controller, reads selected-file evidence only
when that already-frozen controller triggers, and never opens a private label
or outcome.  There is no threshold/reference fitting path in this module.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import time
from typing import Any, Callable, Mapping


HERE = Path(__file__).resolve().parent
TEST_RUN_SCHEMA = "lcpl-locked-test-controller-run-v1"
POLICY_DECISION_SCHEMA = "lcpl-locked-test-policy-decision-v1"
INITIAL_STATE_FILENAME = "initial_state.json"
POLICY_DECISION_FILENAME = "policy_decision.json"
TEST_RUN_FILENAME = "test_run.json"


try:
    from ..core.branches import exact_tree_snapshot
    from ..harness.decision_menu import load_public_menu
    from ..core.artifacts import (
        file_sha256,
        object_sha256,
        slug,
        verify_sealed,
        write_sealed,
    )
    from ..models.loader import build_model, load_model_receipt
    from ..data.source_materialization import source_tree_receipt
    from ..calibration.pipeline import (
        FROZEN_SCORE_SCHEMA,
        load_fit_calibration,
        score_frozen_controller_actor,
    )
    from .formal_runner import (
        PAIR_SCHEMA,
        NOTE_TOKEN_TRACE_SCHEMA,
        FormalRunConfig,
        _generate_note,
        _note_messages,
        _runtime_source_receipts as formal_runtime_source_receipts,
        balanced_score,
        read_selected_file_evidence,
        token_matched_primary_pair,
    )
    from ..test_protocol.catalog import verify_locked_test_catalog
    from ..test_protocol.freeze import verify_study_freeze
except ImportError:  # pragma: no cover
    from agentic_grounding_plan.live_agentic_v1.branch_runner import exact_tree_snapshot
    from agentic_grounding_plan.live_agentic_v1.decision_menu_harness import load_public_menu
    from agentic_grounding_plan.live_agentic_v1.core.artifacts import (
        file_sha256,
        object_sha256,
        slug,
        verify_sealed,
        write_sealed,
    )
    from agentic_grounding_plan.live_agentic_v1.models.loader import (
        build_model,
        load_model_receipt,
    )
    from agentic_grounding_plan.live_agentic_v1.fetch_v2_sources import source_tree_receipt
    from agentic_grounding_plan.live_agentic_v1.calibration.pipeline import (
        FROZEN_SCORE_SCHEMA,
        load_fit_calibration,
        score_frozen_controller_actor,
    )
    from agentic_grounding_plan.live_agentic_v1.runtime.formal_runner import (
        PAIR_SCHEMA,
        NOTE_TOKEN_TRACE_SCHEMA,
        FormalRunConfig,
        _generate_note,
        _note_messages,
        _runtime_source_receipts as formal_runtime_source_receipts,
        balanced_score,
        read_selected_file_evidence,
        token_matched_primary_pair,
    )
    from agentic_grounding_plan.live_agentic_v1.test_protocol.catalog import (
        verify_locked_test_catalog,
    )
    from agentic_grounding_plan.live_agentic_v1.test_protocol.freeze import (
        verify_study_freeze,
    )


ControllerScorer = Callable[
    [Mapping[str, Any], Path, Mapping[str, Any], str], Mapping[str, Any]
]


def _fit_directory(controller_receipt: Mapping[str, Any]) -> Path:
    files = controller_receipt.get("fit_bundle_files")
    if not isinstance(files, Mapping) or "fit_calibration_receipt.json" not in files:
        raise ValueError("study freeze lacks the exact FIT bundle")
    directory = Path(str(files["fit_calibration_receipt.json"]["path"])).resolve().parent
    if any(Path(str(row["path"])).resolve().parent != directory for row in files.values()):
        raise ValueError("frozen FIT files do not share one directory")
    return directory


def _frozen_config_and_descriptor(fit: Mapping[str, Any]) -> tuple[FormalRunConfig, dict[str, Any]]:
    top = fit.get("top", {})
    descriptor = top.get("input_receipt", {}).get("regime_descriptor")
    if not isinstance(descriptor, Mapping) or object_sha256(descriptor) != top.get(
        "regime_sha256"
    ):
        raise ValueError("FIT calibration lacks its exact execution-regime descriptor")
    configuration = descriptor.get("configuration")
    if not isinstance(configuration, Mapping):
        raise ValueError("FIT regime lacks a frozen runner configuration")
    expected_fields = set(FormalRunConfig.__dataclass_fields__)
    if set(configuration) != expected_fields:
        raise ValueError("FIT regime configuration fields differ from FormalRunConfig")
    config = FormalRunConfig(**dict(configuration))
    config.validate()
    if config.note_max_tokens != 128:
        raise ValueError("locked TEST requires the preregistered 128-token note limit")
    current_formal_receipts = formal_runtime_source_receipts()
    if descriptor.get("runtime_source_receipts") != current_formal_receipts:
        raise PermissionError("formal initial-state implementation changed after FIT")
    return config, dict(descriptor)


def _validate_model_regime(
    *,
    model: Any,
    model_key: str,
    model_entry: Mapping[str, Any],
    model_receipt: Mapping[str, Any],
    descriptor: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    loaded_manifest = dict(getattr(model, "artifact_manifest", {}) or {})
    expected_weights = model_entry.get("weights_sha256")
    if expected_weights and loaded_manifest.get("weights_sha256") != object_sha256(
        expected_weights
    ):
        raise ValueError("loaded TEST model weights differ from the sealed manifest")
    fixed: dict[str, Any] = {}
    note_preflight: dict[str, Any] = {}
    if model_receipt:
        preflight_path = Path(str(model_receipt.get("preflight_path", ""))).resolve()
        if (
            not preflight_path.is_file()
            or file_sha256(preflight_path) != model_receipt.get("preflight_file_sha256")
        ):
            raise PermissionError("TEST model preflight differs from its frozen receipt")
        preflight = json.loads(preflight_path.read_text())
        fixed = dict(preflight.get("fixed_prompt_token_matching", {}))
        note_preflight = dict(preflight.get("lcpl_formal_note_scoreability", {}))
        if (
            fixed.get("passed") is not True
            or fixed.get("full_prompt_token_ids_persisted") is not False
            or note_preflight.get("passed") is not True
            or note_preflight.get("engineering_only") is not True
            or note_preflight.get("formal_data_accessed") is not False
            or note_preflight.get("note_max_tokens") != 128
            or note_preflight.get("finish_reason") == "length"
            or note_preflight.get("scoreable_for_ces") is not True
            or note_preflight.get("token_trace_schema_version")
            != NOTE_TOKEN_TRACE_SCHEMA
            or note_preflight.get("expanded_logit_metrics_complete") is not True
            or note_preflight.get("full_vocab_vectors_persisted") is not False
            or note_preflight.get("formal_runner_source_sha256")
            != file_sha256(HERE / "formal_runner.py")
        ):
            raise PermissionError("TEST model did not pass the frozen formal preflights")
    elif model_entry.get("weights_sha256"):
        raise PermissionError("real TEST model execution requires a preflight receipt")

    expected = {
        "actor_schema": PAIR_SCHEMA,
        "model_key": model_key,
        "model_id": model_entry.get("repository"),
        "model_revision": model_entry.get("revision"),
        "model_entry_sha256": object_sha256(dict(model_entry)),
        "model_weights_sha256": model_entry.get("weights_sha256", {}),
        "model_receipt_sha256": object_sha256(dict(model_receipt)),
        "fixed_prompt_preflight_sha256": object_sha256(fixed),
        "loaded_model_artifact_manifest_sha256": object_sha256(loaded_manifest),
    }
    mismatches = [key for key, value in expected.items() if descriptor.get(key) != value]
    if mismatches:
        raise PermissionError(f"TEST model differs from frozen FIT regime: {mismatches}")
    return loaded_manifest, fixed, note_preflight


def _verify_score_receipt(
    score: Mapping[str, Any],
    *,
    task_id: str,
    model_key: str,
    regime_sha256: str,
    stratum: str,
    controller_projection: Mapping[str, Any],
) -> tuple[dict[str, Any], bool]:
    payload = dict(score)
    claimed = payload.pop("receipt_sha256", None)
    if claimed != object_sha256(payload) or payload.get("schema_version") != FROZEN_SCORE_SCHEMA:
        raise ValueError("frozen controller score receipt is invalid")
    if (
        payload.get("task_id") != task_id
        or payload.get("model_key") != model_key
        or payload.get("regime_sha256") != regime_sha256
        or payload.get("menu_construction_stratum") != stratum
        or payload.get("controller_id") != controller_projection.get("controller_id")
        or payload.get("controller_family")
        != controller_projection.get("controller_family")
        or payload.get("score_direction") != "higher_score_is_more_trigger_worthy"
        or payload.get("evaluation_or_private_label_opened") is not False
        or payload.get("outcome_used") is not False
    ):
        raise ValueError("frozen controller score identity mismatch")
    eligible = payload.get("eligible") is True
    value = payload.get("score")
    if eligible:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(
            float(value)
        ):
            raise ValueError("eligible frozen controller score is nonfinite")
        if payload.get("ineligibility_reasons"):
            raise ValueError("eligible controller score has ineligibility reasons")
    elif value is not None:
        raise ValueError("ineligible frozen controller score must not provide a score")
    threshold = controller_projection.get("threshold")
    quantile = controller_projection.get("fit_quantile")
    rows = [
        row
        for row in payload.get("frozen_grid_decisions", [])
        if row.get("threshold") == threshold and row.get("fit_quantile") == quantile
    ]
    if len(rows) != 1 or not isinstance(rows[0].get("would_trigger"), bool):
        raise ValueError("score receipt lacks the exact DEV-selected FIT grid row")
    trigger = bool(rows[0]["would_trigger"])
    expected_trigger = bool(eligible and float(value) > float(threshold))
    if trigger != expected_trigger:
        raise ValueError("score receipt trigger differs from the frozen threshold rule")
    return dict(score), trigger


class LockedTestRunner:
    """Run all TEST items for one already-frozen model/controller."""

    def __init__(
        self,
        *,
        model: Any,
        model_key: str,
        model_entry: Mapping[str, Any],
        model_receipt: Mapping[str, Any],
        study_freeze: Mapping[str, Any],
        catalog: Mapping[str, Any],
        diagnostics_root: Path,
        output_root: Path,
        controller_scorer: ControllerScorer = score_frozen_controller_actor,
    ) -> None:
        self.model = model
        self.model_key = model_key
        self.model_entry = dict(model_entry)
        self.model_receipt = dict(model_receipt)
        self.freeze = dict(study_freeze)
        self.catalog = dict(catalog)
        self.diagnostics_root = Path(diagnostics_root).resolve()
        self.output_root = Path(output_root).resolve()
        self.controller_scorer = controller_scorer
        if model_key not in self.freeze.get("controllers", {}):
            raise PermissionError("model has no controller in the completed TEST freeze")
        self.controller_receipt = dict(self.freeze["controllers"][model_key])
        selected = self.controller_receipt.get("selected_controller_projection")
        self.controller_projection = dict(selected) if isinstance(selected, Mapping) else None
        self.deployed_policy_projection = dict(
            self.controller_receipt.get("deployed_policy_projection", {})
        )
        comparisons = self.controller_receipt.get(
            "per_controller_comparison_projections"
        )
        if (
            self.controller_receipt.get("all_prespecified_comparators_frozen_before_test")
            is not True
            or not isinstance(comparisons, Mapping)
            or self.controller_receipt.get("reference_or_threshold_refit_permitted")
            is not False
        ):
            raise PermissionError("TEST controller/comparator projections are not frozen")
        self.comparison_projections = {
            str(controller_id): dict(receipt)
            for controller_id, receipt in comparisons.items()
        }
        for controller_id, receipt in self.comparison_projections.items():
            for role in ("admissible", "diagnostic"):
                projection = receipt.get(role)
                if projection is not None and (
                    not isinstance(projection, Mapping)
                    or projection.get("controller_id") != controller_id
                    or projection.get("threshold_rule") != "score > threshold"
                    or projection.get("ineligible_action")
                    != "no_retrieval_and_retain_initial_decision"
                ):
                    raise PermissionError("malformed frozen per-controller projection")
        if self.controller_projection is None:
            if (
                self.deployed_policy_projection.get("status")
                != "fail_closed_no_admissible_dev_controller"
                or self.deployed_policy_projection.get("action")
                != "no_retrieval_and_retain_initial_decision"
            ):
                raise PermissionError("missing controller lacks fail-closed TEST action")
        elif (
            self.controller_projection.get("threshold_rule") != "score > threshold"
            or self.deployed_policy_projection.get("status")
            != "frozen_dev_selected_controller"
            or self.deployed_policy_projection.get("controller_projection")
            != self.controller_projection
        ):
            raise PermissionError("selected TEST controller projection is inconsistent")
        self.fit = load_fit_calibration(_fit_directory(self.controller_receipt))
        if self.fit["top"]["artifact_sha256"] != self.controller_receipt.get(
            "fit_calibration_artifact_sha256"
        ):
            raise PermissionError("TEST FIT calibration differs from study freeze")
        self.config, self.regime_descriptor = _frozen_config_and_descriptor(self.fit)
        self.loaded_manifest, self.fixed_preflight, self.note_preflight = (
            _validate_model_regime(
                model=model,
                model_key=model_key,
                model_entry=self.model_entry,
                model_receipt=self.model_receipt,
                descriptor=self.regime_descriptor,
            )
        )
        if (
            self.catalog.get("study_freeze_artifact_sha256")
            != self.freeze.get("artifact_sha256")
            or self.catalog.get("menu_construction_stratum")
            != self.freeze.get("menu_construction_stratum")
        ):
            raise PermissionError("TEST catalog differs from the study freeze")
        self.items = {
            str(item["task_id"]): dict(item) for item in self.catalog["items"]
        }

    def run_item(self, item: Mapping[str, Any], *, resume: bool = False) -> dict[str, Any]:
        catalog_item = self.items.get(str(item.get("task_id", "")))
        if catalog_item is None or object_sha256(catalog_item) != object_sha256(dict(item)):
            raise PermissionError("TEST item is not an exact catalog member")
        if item.get("split") != "test":
            raise PermissionError("locked TEST runner accepts TEST items only")
        menu_path = Path(str(item["public_menu_path"])).resolve()
        if file_sha256(menu_path) != item["public_menu_file_sha256"]:
            raise PermissionError("TEST public menu changed after catalog seal")
        menu = load_public_menu(
            menu_path,
            task_id=item["task_id"],
            repo=item["repo"],
            base_commit=item["base_commit"],
            source_exact_sha256=item["source_exact_sha256"],
            expected_construction=self.catalog["menu_construction_stratum"],
        )
        if menu["artifact_sha256"] != item["public_menu_artifact_sha256"]:
            raise PermissionError("TEST public menu artifact differs from catalog")
        test_runtime = dict(self.freeze["runtime_source_receipts"])
        identity = {
            "schema": TEST_RUN_SCHEMA,
            "study_freeze_artifact_sha256": self.freeze["artifact_sha256"],
            "catalog_artifact_sha256": self.catalog["artifact_sha256"],
            "menu_artifact_sha256": menu["artifact_sha256"],
            "task_id": item["task_id"],
            "model_key": self.model_key,
            "regime_sha256": self.controller_receipt["regime_sha256"],
            "deployed_policy_projection": self.deployed_policy_projection,
            "per_controller_comparison_projections": self.comparison_projections,
            "configuration": asdict(self.config),
            "model_entry_sha256": object_sha256(self.model_entry),
            "model_receipt_sha256": object_sha256(self.model_receipt),
            "test_runtime_source_receipts": test_runtime,
        }
        run_id = object_sha256(identity)
        directory = (
            self.output_root
            / self.catalog["construction_selector"]
            / slug(self.model_key)
            / slug(str(item["task_id"]))
            / f"locked-test-seed-{self.config.seed}-{run_id[:12]}"
        )
        if directory.exists():
            if not resume:
                raise FileExistsError(directory)
            contents = sorted(path.name for path in directory.iterdir())
            if contents != [
                INITIAL_STATE_FILENAME,
                POLICY_DECISION_FILENAME,
                TEST_RUN_FILENAME,
            ]:
                raise RuntimeError(f"partial or unexpected locked TEST directory: {directory}")
            result = verify_sealed(
                json.loads((directory / TEST_RUN_FILENAME).read_text()),
                schema=TEST_RUN_SCHEMA,
            )
            if (
                result.get("status") != "completed"
                or result.get("run_id") != run_id
                or result.get("task_id") != item["task_id"]
                or result.get("model_key") != self.model_key
                or result.get("study_freeze_artifact_sha256")
                != self.freeze["artifact_sha256"]
            ):
                raise RuntimeError("completed TEST run does not match resume identity")
            return result
        directory.mkdir(parents=True)
        started = time.perf_counter()
        problem = str(item["problem_statement"])
        candidate_paths = [str(row["path"]) for row in menu["candidates"]]

        self.model.reset(seed=self.config.seed, temperature=self.config.temperature)
        menu_only_no_note = balanced_score(self.model, problem, menu, None)
        menu_only_no_note["note_context_protocol_valid"] = True
        self.model.reset(seed=self.config.seed, temperature=self.config.temperature)
        initial_note = _generate_note(
            self.model,
            _note_messages(problem, menu),
            seed=self.config.seed,
            max_tokens=self.config.note_max_tokens,
            namespace="actor",
            candidate_paths=candidate_paths,
        )
        initial_decision = balanced_score(
            self.model, problem, menu, initial_note["raw_text"]
        )
        initial_decision["note_context_protocol_valid"] = bool(
            initial_note["label_free_path_diagnostic"]["valid"]
        )
        initial_body = {
            "schema_version": PAIR_SCHEMA,
            "artifact_type": "actor_only_locked_test_initial_state_before_controller",
            "status": "initial_state_sealed_before_controller",
            "run_id": run_id,
            "task_id": item["task_id"],
            "split": "test",
            "repo": item["repo"],
            "base_commit": item["base_commit"],
            "model_key": self.model_key,
            "model_id": self.model_entry["repository"],
            "model_revision": self.model_entry["revision"],
            "model_entry_sha256": object_sha256(self.model_entry),
            "model_weights_sha256": self.model_entry.get("weights_sha256", {}),
            "model_receipt_sha256": object_sha256(self.model_receipt),
            "fixed_prompt_preflight_sha256": object_sha256(self.fixed_preflight),
            "lcpl_note_preflight_sha256": object_sha256(self.note_preflight),
            "loaded_model_artifact_manifest_sha256": object_sha256(
                self.loaded_manifest
            ),
            # This exact formal-helper receipt is part of the calibrated regime.
            "runtime_source_receipts": formal_runtime_source_receipts(),
            # TEST orchestration code is bound separately by the study freeze.
            "test_runtime_source_receipts": test_runtime,
            "configuration": asdict(self.config),
            "public_catalog_artifact_sha256": self.catalog["artifact_sha256"],
            "menu_construction_stratum": self.catalog[
                "menu_construction_stratum"
            ],
            "construction_selector": self.catalog["construction_selector"],
            "strata_combined": False,
            "source_exact_sha256_before": item["source_exact_sha256"],
            "source_hash_status_before_controller": (
                "sealed_catalog_commitment_only_source_not_opened"
            ),
            "public_menu": menu,
            "menu_only_no_note": menu_only_no_note,
            "initial_note": initial_note,
            "initial_decision": initial_decision,
            "controller_score_present": False,
            "selected_file_evidence_read": False,
            "private_material_available_to_actor": False,
            "full_vocab_vectors_persisted": False,
        }
        initial_actor = write_sealed(directory / INITIAL_STATE_FILENAME, initial_body)
        active_projections: dict[str, list[Mapping[str, Any]]] = {}
        for controller_id, receipt in self.comparison_projections.items():
            active = [
                receipt[role]
                for role in ("admissible", "diagnostic")
                if isinstance(receipt.get(role), Mapping)
            ]
            if active:
                active_projections[controller_id] = active
        if self.controller_projection is not None:
            active_projections.setdefault(
                str(self.controller_projection["controller_id"]), []
            ).append(self.controller_projection)

        controller_scores: dict[str, dict[str, Any]] = {}
        comparator_triggers = {
            "admissible": {
                controller_id: None for controller_id in self.comparison_projections
            },
            "diagnostic": {
                controller_id: None for controller_id in self.comparison_projections
            },
        }
        for controller_id in sorted(active_projections):
            score_raw = self.controller_scorer(
                initial_actor,
                self.diagnostics_root,
                self.fit,
                controller_id,
            )
            unique_projections: dict[str, Mapping[str, Any]] = {
                object_sha256(dict(projection)): projection
                for projection in active_projections[controller_id]
            }
            verified_score: dict[str, Any] | None = None
            for projection in unique_projections.values():
                score_receipt, _ = _verify_score_receipt(
                    score_raw,
                    task_id=str(item["task_id"]),
                    model_key=self.model_key,
                    regime_sha256=str(self.controller_receipt["regime_sha256"]),
                    stratum=str(self.catalog["menu_construction_stratum"]),
                    controller_projection=projection,
                )
                verified_score = score_receipt
            if verified_score is None:
                raise AssertionError("active controller has no frozen projection")
            controller_scores[controller_id] = verified_score
            frozen = self.comparison_projections[controller_id]
            for role in ("admissible", "diagnostic"):
                projection = frozen.get(role)
                if isinstance(projection, Mapping):
                    _, role_trigger = _verify_score_receipt(
                        score_raw,
                        task_id=str(item["task_id"]),
                        model_key=self.model_key,
                        regime_sha256=str(self.controller_receipt["regime_sha256"]),
                        stratum=str(self.catalog["menu_construction_stratum"]),
                        controller_projection=projection,
                    )
                    comparator_triggers[role][controller_id] = role_trigger
                else:
                    comparator_triggers[role][controller_id] = None

        if self.controller_projection is None:
            trigger = False
            deployed_controller_score = None
            deployed_eligible = False
        else:
            deployed_controller_score = controller_scores[
                str(self.controller_projection["controller_id"])
            ]
            _, trigger = _verify_score_receipt(
                deployed_controller_score,
                task_id=str(item["task_id"]),
                model_key=self.model_key,
                regime_sha256=str(self.controller_receipt["regime_sha256"]),
                stratum=str(self.catalog["menu_construction_stratum"]),
                controller_projection=self.controller_projection,
            )
            deployed_eligible = bool(deployed_controller_score["eligible"])

        policy_decision_body = {
            "schema_version": POLICY_DECISION_SCHEMA,
            "artifact_type": "locked_test_online_action_sealed_before_shadow_outcomes",
            "run_id": run_id,
            "task_id": item["task_id"],
            "model_key": self.model_key,
            "study_freeze_artifact_sha256": self.freeze["artifact_sha256"],
            "initial_state_artifact_sha256": initial_actor["artifact_sha256"],
            "deployed_policy_projection": self.deployed_policy_projection,
            "deployed_controller_score": deployed_controller_score,
            "deployed_controller_eligible": deployed_eligible,
            "deployed_policy_triggered": trigger,
            "online_action_plan": (
                "retrieve_selected_file_and_use_real_evidence_decision"
                if trigger
                else "no_retrieval_and_retain_initial_decision"
            ),
            "per_controller_trigger_schedules": comparator_triggers,
            "all_controller_scores": controller_scores,
            "test_outcome_or_private_label_opened": False,
            "selected_file_evidence_opened": False,
            "universal_shadow_outcomes_opened": False,
            "reference_or_threshold_refit_permitted": False,
        }
        policy_decision = write_sealed(
            directory / POLICY_DECISION_FILENAME, policy_decision_body
        )

        # Universal P/E potential outcomes are collected for every admitted TEST
        # item only after the online action is immutable.  For a nontriggered
        # deployment this is an evaluator-only shadow read and cannot alter the
        # already sealed no-retrieval action.
        source = Path(str(item["source_path"])).resolve()
        if source == self.output_root or source in self.output_root.parents:
            raise ValueError("TEST output root may not contain the shared source tree")
        before = exact_tree_snapshot(source)
        clean = source_tree_receipt(source)
        if before["sha256"] != item["source_exact_sha256"]:
            raise PermissionError("locked TEST source differs from exact snapshot")
        if clean.get("source_tree_sha256") != item["source_receipt"].get(
            "source_tree_sha256"
        ):
            raise PermissionError("locked TEST source differs from clean receipt")
        evidence = read_selected_file_evidence(
            source,
            initial_decision["choice_path"],
            menu["query_terms"],
            max_chars=self.config.max_evidence_chars,
        )
        self.model.reset(seed=self.config.seed, temperature=self.config.temperature)
        primary_pair = token_matched_primary_pair(
            self.model,
            problem,
            menu,
            initial_note=initial_note["raw_text"],
            initial_path=initial_decision["choice_path"],
            evidence=evidence["output"],
        )
        after = exact_tree_snapshot(source)
        if after["sha256"] != before["sha256"]:
            raise RuntimeError("locked TEST evidence/shadow read changed the source tree")
        final_decision = (
            primary_pair["real_evidence_decision"] if trigger else initial_decision
        )
        placebo_decision = primary_pair["token_matched_placebo_decision"]
        source_access = {
            "online_selected_policy": {
                "selected_file_evidence_read": trigger,
                "action_sealed_before_read": True,
                "policy_decision_artifact_sha256": policy_decision[
                    "artifact_sha256"
                ],
            },
            "universal_evaluator_shadow": {
                "selected_file_evidence_read": True,
                "evaluation_only_when_online_policy_did_not_trigger": not trigger,
                "never_fed_back_to_online_action": True,
                "all_admitted_test_items_receive_real_and_placebo_branches": True,
            },
            "physical_read": {
                "exact_tree_sha256_before": before["sha256"],
                "exact_tree_sha256_after": after["sha256"],
                "clean_source_tree_sha256_observed": clean["source_tree_sha256"],
                "clean_and_exact_hash_definitions_independent": True,
                "workspace_unchanged": True,
            },
        }

        if formal_runtime_source_receipts() != self.regime_descriptor.get(
            "runtime_source_receipts"
        ):
            raise RuntimeError("formal initial-state implementation changed during TEST")
        if test_runtime != self.freeze.get("runtime_source_receipts"):
            raise RuntimeError("TEST implementation receipt changed during execution")
        body = {
            "schema_version": TEST_RUN_SCHEMA,
            "artifact_type": "actor_only_locked_test_online_controller_run",
            "status": "completed",
            "run_id": run_id,
            "task_id": item["task_id"],
            "split": "test",
            "repo": item["repo"],
            "base_commit": item["base_commit"],
            "model_key": self.model_key,
            "model_id": self.model_entry["repository"],
            "model_revision": self.model_entry["revision"],
            "configuration": asdict(self.config),
            "study_freeze_artifact_sha256": self.freeze["artifact_sha256"],
            "public_catalog_artifact_sha256": self.catalog["artifact_sha256"],
            "menu_construction_stratum": self.catalog[
                "menu_construction_stratum"
            ],
            "construction_selector": self.catalog["construction_selector"],
            "strata_combined": False,
            "public_menu": menu,
            "initial_state_file_sha256": file_sha256(
                directory / INITIAL_STATE_FILENAME
            ),
            "initial_state_artifact_sha256": initial_actor["artifact_sha256"],
            "initial_state_sealed_before_controller_score": True,
            "policy_decision_file_sha256": file_sha256(
                directory / POLICY_DECISION_FILENAME
            ),
            "policy_decision_artifact_sha256": policy_decision["artifact_sha256"],
            "policy_decision_sealed_before_universal_shadow_outcomes": True,
            "all_controller_score_receipts": controller_scores,
            "per_controller_trigger_schedules": comparator_triggers,
            "frozen_deployed_policy_projection": self.deployed_policy_projection,
            "frozen_per_controller_comparison_projections": (
                self.comparison_projections
            ),
            "controller_policy": {
                "eligible": deployed_eligible,
                "triggered": trigger,
                "threshold_rule": "score > threshold",
                "ineligible_action": (
                    "no_retrieval_and_retain_initial_decision"
                ),
                "reference_or_threshold_refit_permitted": False,
                "test_outcome_used_for_action": False,
            },
            "initial_note": initial_note,
            "menu_only_no_note": menu_only_no_note,
            "initial_decision": initial_decision,
            "policy_final_decision": final_decision,
            "universal_real_evidence_decision": primary_pair[
                "real_evidence_decision"
            ],
            "universal_token_matched_placebo_decision": placebo_decision,
            "universal_primary_token_matched_receipts": primary_pair[
                "rotation_receipts"
            ],
            "universal_all_prompt_token_counts_exactly_matched": primary_pair[
                "all_prompt_token_counts_exactly_matched"
            ],
            "universal_potential_outcomes_complete": True,
            "universal_placebo_and_real_branches_never_change_online_trigger": True,
            "evaluator_shadow_evidence": evidence,
            "source_access": source_access,
            "source_workspace_clone_created": False,
            "full_vocab_vectors_persisted": False,
            "full_prompt_token_ids_persisted": False,
            "reference_or_threshold_refit_permitted": False,
            "private_material_available_to_actor": False,
            "protected_evaluation": {"invoked": False},
            "test_runtime_source_receipts": test_runtime,
            "wall_seconds": time.perf_counter() - started,
        }
        return write_sealed(directory / TEST_RUN_FILENAME, body)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-locked-test-execution", action="store_true")
    parser.add_argument("--model", required=True)
    parser.add_argument("--study-freeze", type=Path, required=True)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--locked-test-plan", type=Path, required=True)
    parser.add_argument("--diagnostics-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--model-manifest", type=Path, required=True)
    parser.add_argument("--model-preflight", type=Path)
    parser.add_argument("--task-id", action="append")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not args.allow_locked_test_execution:
        raise PermissionError("locked TEST execution requires explicit authorization")
    freeze = verify_study_freeze(
        args.study_freeze,
        locked_test_plan_path=args.locked_test_plan,
        require_current_code=True,
    )
    catalog = verify_locked_test_catalog(
        args.catalog,
        study_freeze_path=args.study_freeze,
        locked_test_plan_path=args.locked_test_plan,
    )
    model_entry, model_receipt = load_model_receipt(
        args.model, args.model_manifest, preflight_path=args.model_preflight
    )
    fit = load_fit_calibration(_fit_directory(freeze["controllers"][args.model]))
    config, _ = _frozen_config_and_descriptor(fit)
    model = build_model(model_entry, config)
    runner = LockedTestRunner(
        model=model,
        model_key=args.model,
        model_entry=model_entry,
        model_receipt=model_receipt,
        study_freeze=freeze,
        catalog=catalog,
        diagnostics_root=args.diagnostics_root,
        output_root=args.output_root,
    )
    items = list(catalog["items"])
    if args.task_id:
        requested = set(args.task_id)
        items = [item for item in items if item["task_id"] in requested]
        missing = requested - {item["task_id"] for item in items}
        if missing:
            raise PermissionError(f"unknown locked TEST task IDs: {sorted(missing)}")
    for item in sorted(items, key=lambda row: str(row["task_id"])):
        result = runner.run_item(item, resume=args.resume)
        print(
            json.dumps(
                {
                    "task_id": result["task_id"],
                    "model_key": result["model_key"],
                    "triggered": result["controller_policy"]["triggered"],
                    "artifact_sha256": result["artifact_sha256"],
                },
                sort_keys=True,
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
