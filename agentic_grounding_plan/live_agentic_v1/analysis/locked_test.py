#!/usr/bin/env python3
"""Prespecified repository-aware analysis for the locked LCPL TEST study.

This module consumes only protected TEST evaluation artifacts produced after
all online actions were sealed.  It never fits a score, chooses a controller,
or changes a threshold.  The study freeze names the DEV-selected controller,
the DEV-selected logit-only comparator, and every per-controller comparison.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import random
from typing import Any, Mapping, Sequence

import numpy as np


HERE = Path(__file__).resolve().parent
TEST_ANALYSIS_SCHEMA = "lcpl-locked-test-prespecified-analysis-v1"
BOOTSTRAP_SEED = 20261122
BOOTSTRAP_REPLICATES = 10_000
CONTEXT_CONTROLLER_ID = "value_context_only"
LEARNED_LOGIT_CONTROLLER_ID = "value_logit_only"
COMBINED_CONTROLLER_ID = "value_context_plus_logit"


try:
    from ..core.artifacts import file_sha256, object_sha256, verify_sealed, write_sealed
    from ..calibration.pipeline import RANDOM_POLICY_NAMESPACE
    from ..test_protocol.catalog import verify_locked_test_catalog
    from ..evaluation.locked_test import TEST_EVALUATION_SCHEMA
    from ..test_protocol.freeze import (
        LOGIT_ONLY_CONTROLLER_IDS,
        verify_study_freeze,
    )
except ImportError:  # pragma: no cover
    from agentic_grounding_plan.live_agentic_v1.core.artifacts import (
        file_sha256,
        object_sha256,
        verify_sealed,
        write_sealed,
    )
    from agentic_grounding_plan.live_agentic_v1.calibration.pipeline import (
        RANDOM_POLICY_NAMESPACE,
    )
    from agentic_grounding_plan.live_agentic_v1.test_protocol.catalog import (
        verify_locked_test_catalog,
    )
    from agentic_grounding_plan.live_agentic_v1.evaluation.locked_test import (
        TEST_EVALUATION_SCHEMA,
    )
    from agentic_grounding_plan.live_agentic_v1.test_protocol.freeze import (
        LOGIT_ONLY_CONTROLLER_IDS,
        verify_study_freeze,
    )


def _mean(values: Sequence[float]) -> float:
    if not values:
        raise ValueError("cannot estimate an empty vector")
    value = math.fsum(float(item) for item in values) / len(values)
    if not math.isfinite(value):
        raise ValueError("non-finite analysis value")
    return value


def _exact_mcnemar(left: Sequence[int], right: Sequence[int]) -> dict[str, Any]:
    """Two-sided exact McNemar/binomial sensitivity test."""

    if len(left) != len(right) or not left:
        raise ValueError("McNemar vectors must be nonempty and aligned")
    left_only = sum(int(a == 1 and b == 0) for a, b in zip(left, right))
    right_only = sum(int(a == 0 and b == 1) for a, b in zip(left, right))
    discordant = left_only + right_only
    if discordant == 0:
        p_value = 1.0
    else:
        tail = sum(
            math.comb(discordant, k) for k in range(min(left_only, right_only) + 1)
        ) / (2**discordant)
        p_value = min(1.0, 2.0 * tail)
    return {
        "left_only_correct": left_only,
        "right_only_correct": right_only,
        "discordant_pair_count": discordant,
        "two_sided_exact_p_value": p_value,
        "role": "sensitivity_analysis_not_repository_aware_primary_interval",
    }


def _bootstrap_design(
    repositories: Sequence[str], *, replicates: int, seed: int
) -> np.ndarray:
    """Sample tasks within fixed repository strata, preserving stratum sizes."""

    if replicates <= 0 or not repositories:
        raise ValueError("bootstrap design requires tasks and positive replicates")
    groups: dict[str, list[int]] = {}
    for index, repository in enumerate(repositories):
        groups.setdefault(str(repository), []).append(index)
    rng = random.Random(seed)
    design = np.empty((replicates, len(repositories)), dtype=np.int32)
    ordered_groups = [groups[key] for key in sorted(groups)]
    for replicate in range(replicates):
        offset = 0
        for indices in ordered_groups:
            for position in range(len(indices)):
                design[replicate, offset + position] = indices[
                    rng.randrange(len(indices))
                ]
            offset += len(indices)
    return design


def _bootstrap_means(values: Sequence[float], design: np.ndarray) -> np.ndarray:
    vector = np.asarray(values, dtype=np.float64)
    if vector.ndim != 1 or vector.size != design.shape[1] or not np.isfinite(vector).all():
        raise ValueError("bootstrap vector is invalid or misaligned")
    return vector[design].mean(axis=1)


def _estimate(
    values: Sequence[float], design: np.ndarray
) -> tuple[dict[str, Any], np.ndarray]:
    replicates = _bootstrap_means(values, design)
    point = _mean(values)
    lower, upper = np.quantile(replicates, [0.025, 0.975], method="linear")
    return (
        {
            "issue_count": len(values),
            "sum": math.fsum(float(value) for value in values),
            "mean": point,
            "bootstrap_standard_error": float(np.std(replicates, ddof=1)),
            "percentile_95pct_interval": [float(lower), float(upper)],
        },
        replicates,
    )


def _leave_one_repository_out(
    values: Sequence[float], repositories: Sequence[str]
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for omitted in sorted(set(repositories)):
        retained = [
            float(value)
            for value, repository in zip(values, repositories)
            if repository != omitted
        ]
        result[omitted] = (
            {"available": False, "reason": "no_tasks_after_repository_deletion"}
            if not retained
            else {
                "available": True,
                "retained_issue_count": len(retained),
                "mean": _mean(retained),
                "sum": math.fsum(retained),
            }
        )
    return result


def _policy_from_components(
    *,
    triggered: bool,
    initial: Mapping[str, Any],
    evidence: Mapping[str, Any],
    placebo: Mapping[str, Any],
) -> dict[str, Any]:
    policy = evidence if triggered else initial
    placebo_policy = placebo if triggered else initial
    return {
        "triggered": bool(triggered),
        "policy_correct": int(bool(policy["correct"])),
        "placebo_policy_correct": int(bool(placebo_policy["correct"])),
        "uplift_vs_no_guidance": int(bool(policy["correct"]))
        - int(bool(initial["correct"])),
        "information_specific_uplift_vs_placebo": int(bool(policy["correct"]))
        - int(bool(placebo_policy["correct"])),
        "recovery": int(triggered and not initial["correct"] and evidence["correct"]),
        "harm": int(triggered and initial["correct"] and not evidence["correct"]),
        "policy_canonical_probability_mass": float(
            policy["canonical_probability_mass"]
        ),
        "placebo_policy_canonical_probability_mass": float(
            placebo_policy["canonical_probability_mass"]
        ),
        "gold_mass_uplift_vs_no_guidance": float(
            policy["canonical_probability_mass"]
            - initial["canonical_probability_mass"]
        ),
        "gold_mass_information_specific_uplift": float(
            policy["canonical_probability_mass"]
            - placebo_policy["canonical_probability_mass"]
        ),
    }


def _static_branch_policy(
    branch: Mapping[str, Any], structured_initial: Mapping[str, Any]
) -> dict[str, Any]:
    """Represent a non-retrieval branch in the common policy-vector schema.

    The menu-only branch is not an evidence intervention, so recovery, harm,
    and information-specific effects are structurally zero.  Its accuracy and
    gold-mass differences are nevertheless paired against the structured-note
    initial decision to expose the effect of generating that note.
    """

    return {
        "triggered": False,
        "policy_correct": int(bool(branch["correct"])),
        "placebo_policy_correct": int(bool(branch["correct"])),
        "uplift_vs_no_guidance": int(bool(branch["correct"]))
        - int(bool(structured_initial["correct"])),
        "information_specific_uplift_vs_placebo": 0,
        "recovery": 0,
        "harm": 0,
        "policy_canonical_probability_mass": float(
            branch["canonical_probability_mass"]
        ),
        "placebo_policy_canonical_probability_mass": float(
            branch["canonical_probability_mass"]
        ),
        "gold_mass_uplift_vs_no_guidance": float(
            branch["canonical_probability_mass"]
            - structured_initial["canonical_probability_mass"]
        ),
        "gold_mass_information_specific_uplift": 0.0,
    }


def _hindsight_oracle_policy(
    *,
    initial: Mapping[str, Any],
    evidence: Mapping[str, Any],
    placebo: Mapping[str, Any],
    evaluator_oracle: Mapping[str, Any],
) -> dict[str, Any]:
    """Represent the protected evaluator's nondeployable hindsight ceiling.

    Correctness and canonical-file mass are componentwise upper bounds over
    the initial and real-evidence branches.  For binary outcomes, ties are
    resolved to no retrieval, so ``triggered`` counts the minimum hindsight
    evidence interventions needed to attain the correctness ceiling.  The
    continuous mass ceiling may select a different branch and is therefore
    reported only as an evaluator-only upper bound, never as one executable
    policy trajectory.
    """

    if evaluator_oracle.get("available") is not True:
        raise ValueError("protected TEST hindsight oracle is unavailable")
    oracle_correct = bool(initial["correct"] or evidence["correct"])
    oracle_mass = max(
        float(initial["canonical_probability_mass"]),
        float(evidence["canonical_probability_mass"]),
    )
    if (
        bool(evaluator_oracle.get("correct")) != oracle_correct
        or not math.isclose(
            float(evaluator_oracle.get("canonical_probability_mass")),
            oracle_mass,
            rel_tol=0.0,
            abs_tol=1e-12,
        )
        or evaluator_oracle.get("deployable") is not False
    ):
        raise ValueError("protected TEST hindsight oracle is internally inconsistent")

    evidence_for_correctness = bool(
        evidence["correct"] and not initial["correct"]
    )
    correctness_placebo = placebo if evidence_for_correctness else initial
    evidence_for_mass = bool(
        float(evidence["canonical_probability_mass"])
        > float(initial["canonical_probability_mass"])
    )
    mass_placebo = placebo if evidence_for_mass else initial
    return {
        "triggered": evidence_for_correctness,
        "policy_correct": int(oracle_correct),
        "placebo_policy_correct": int(bool(correctness_placebo["correct"])),
        "uplift_vs_no_guidance": int(oracle_correct)
        - int(bool(initial["correct"])),
        "information_specific_uplift_vs_placebo": int(oracle_correct)
        - int(bool(correctness_placebo["correct"])),
        "recovery": int(evidence_for_correctness),
        "harm": 0,
        "policy_canonical_probability_mass": oracle_mass,
        "placebo_policy_canonical_probability_mass": float(
            mass_placebo["canonical_probability_mass"]
        ),
        "gold_mass_uplift_vs_no_guidance": oracle_mass
        - float(initial["canonical_probability_mass"]),
        "gold_mass_information_specific_uplift": oracle_mass
        - float(mass_placebo["canonical_probability_mass"]),
    }


def _normalized_evaluator_policy(value: Mapping[str, Any]) -> dict[str, Any]:
    if value.get("available") is not True:
        raise ValueError("requested TEST policy is unavailable")
    required = {
        "triggered",
        "policy_correct",
        "placebo_policy_correct",
        "uplift_vs_no_guidance",
        "information_specific_uplift_vs_placebo",
        "recovery",
        "harm",
        "policy_canonical_probability_mass",
        "placebo_policy_canonical_probability_mass",
        "gold_mass_uplift_vs_no_guidance",
        "gold_mass_information_specific_uplift",
    }
    if not required.issubset(value):
        raise ValueError("protected TEST policy omits a prespecified outcome")
    return {
        "triggered": bool(value["triggered"]),
        "policy_correct": int(bool(value["policy_correct"])),
        "placebo_policy_correct": int(bool(value["placebo_policy_correct"])),
        "uplift_vs_no_guidance": int(value["uplift_vs_no_guidance"]),
        "information_specific_uplift_vs_placebo": int(
            value["information_specific_uplift_vs_placebo"]
        ),
        "recovery": int(bool(value["recovery"])),
        "harm": int(bool(value["harm"])),
        "policy_canonical_probability_mass": float(
            value["policy_canonical_probability_mass"]
        ),
        "placebo_policy_canonical_probability_mass": float(
            value["placebo_policy_canonical_probability_mass"]
        ),
        "gold_mass_uplift_vs_no_guidance": float(
            value["gold_mass_uplift_vs_no_guidance"]
        ),
        "gold_mass_information_specific_uplift": float(
            value["gold_mass_information_specific_uplift"]
        ),
    }


def _load_evaluations(
    *,
    evaluation_root: Path,
    study_freeze_path: Path,
    catalog_path: Path,
    locked_test_plan_path: Path | None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, dict[str, dict[str, Any]]]]:
    freeze = verify_study_freeze(
        study_freeze_path,
        locked_test_plan_path=locked_test_plan_path,
        require_current_code=True,
    )
    catalog = verify_locked_test_catalog(
        catalog_path,
        study_freeze_path=study_freeze_path,
        locked_test_plan_path=locked_test_plan_path,
    )
    expected_models = set(freeze["model_keys"])
    expected_items = {str(item["task_id"]): item for item in catalog["items"]}
    rows: dict[str, dict[str, dict[str, Any]]] = {
        model_key: {} for model_key in expected_models
    }
    paths = sorted(Path(evaluation_root).resolve().rglob("evaluation.json"))
    for path in paths:
        row = verify_sealed(json.loads(path.read_text()), schema=TEST_EVALUATION_SCHEMA)
        model_key = str(row.get("model_key", ""))
        task_id = str(row.get("task_id", ""))
        if model_key not in expected_models:
            raise ValueError(f"unexpected model in TEST evaluation: {model_key}")
        if task_id not in expected_items or task_id in rows[model_key]:
            raise ValueError("TEST evaluation has an extra or duplicate task")
        item = expected_items[task_id]
        if (
            row.get("study_freeze_artifact_sha256") != freeze["artifact_sha256"]
            or row.get("public_catalog_artifact_sha256") != catalog["artifact_sha256"]
            or row.get("repo") != item.get("repo")
            or row.get("menu_construction_stratum")
            != catalog["menu_construction_stratum"]
            or row.get("universal_potential_outcomes_complete") is not True
            or row.get("same_I_P_E_used_for_every_frozen_policy") is not True
            or row.get("reference_or_threshold_refit_permitted") is not False
        ):
            raise ValueError("TEST evaluation differs from the frozen study contract")
        rows[model_key][task_id] = row
    expected_tasks = set(expected_items)
    for model_key, model_rows in rows.items():
        if set(model_rows) != expected_tasks:
            raise ValueError(
                f"{model_key}: incomplete TEST denominator; "
                f"missing={sorted(expected_tasks-set(model_rows))}"
            )
    return freeze, catalog, rows


def _build_policy_vectors(
    *,
    freeze: Mapping[str, Any],
    catalog: Mapping[str, Any],
    rows: Mapping[str, Mapping[str, Mapping[str, Any]]],
) -> tuple[list[str], list[str], dict[str, dict[str, Any]]]:
    task_ids = sorted(str(item["task_id"]) for item in catalog["items"])
    repositories = [
        str(next(item for item in catalog["items"] if item["task_id"] == task_id)["repo"])
        for task_id in task_ids
    ]
    all_vectors: dict[str, dict[str, Any]] = {}
    for model_key in freeze["model_keys"]:
        controller = freeze["controllers"][model_key]
        model_rows = rows[model_key]
        vectors: dict[str, Any] = {}
        baseline: dict[str, list[dict[str, Any]]] = {
            "menu_only_no_note": [],
            "no_guidance": [],
            "always_evidence": [],
            "always_placebo": [],
            "hindsight_oracle_evaluator_only": [],
            "deployed": [],
        }
        for task_id in task_ids:
            row = model_rows[task_id]
            branches = row["branches"]
            menu_only = branches["menu_only_no_note"]
            initial = branches["initial_no_guidance_I"]
            evidence = branches["real_evidence_E"]
            placebo = branches["token_matched_placebo_P"]
            baseline["menu_only_no_note"].append(
                _static_branch_policy(menu_only, initial)
            )
            baseline["no_guidance"].append(
                _policy_from_components(
                    triggered=False,
                    initial=initial,
                    evidence=evidence,
                    placebo=placebo,
                )
            )
            baseline["always_evidence"].append(
                _policy_from_components(
                    triggered=True,
                    initial=initial,
                    evidence=evidence,
                    placebo=placebo,
                )
            )
            # The matched-placebo branch is a negative-control policy, not an
            # evidence policy.  Its information-specific effect is therefore 0.
            placebo_policy = _policy_from_components(
                triggered=True,
                initial=initial,
                evidence=placebo,
                placebo=placebo,
            )
            baseline["always_placebo"].append(placebo_policy)
            baseline["hindsight_oracle_evaluator_only"].append(
                _hindsight_oracle_policy(
                    initial=initial,
                    evidence=evidence,
                    placebo=placebo,
                    evaluator_oracle=row["baselines"][
                        "hindsight_oracle_evaluator_only"
                    ],
                )
            )
            baseline["deployed"].append(
                _normalized_evaluator_policy(row["deployed_policy"])
            )
        vectors.update({name: {"available": True, "rows": value} for name, value in baseline.items()})
        vectors["hindsight_oracle_evaluator_only"].update(
            {
                "deployable": False,
                "status": "evaluator_only_componentwise_hindsight_upper_bound",
            }
        )

        projections = controller["per_controller_comparison_projections"]
        for role in ("admissible", "diagnostic"):
            for controller_id, projection_pair in sorted(projections.items()):
                name = f"{role}/{controller_id}"
                projection = projection_pair[role]
                if projection is None:
                    vectors[name] = {
                        "available": False,
                        "reason": "no_frozen_dev_threshold",
                    }
                    continue
                vectors[name] = {
                    "available": True,
                    "rows": [
                        _normalized_evaluator_policy(
                            model_rows[task_id]["per_controller_comparators"][role][
                                controller_id
                            ]
                        )
                        for task_id in task_ids
                    ],
                    "controller_projection": projection,
                    "deployable": role == "admissible",
                }

        selected_logit = controller.get("selected_logit_only_controller_projection")
        if selected_logit is None:
            vectors["selected_logit"] = {
                "available": True,
                "rows": list(vectors["no_guidance"]["rows"]),
                "controller_id": None,
                "status": "fail_closed_no_admissible_logit_only_controller",
            }
        else:
            controller_id = str(selected_logit["controller_id"])
            source = vectors[f"admissible/{controller_id}"]
            if source.get("available") is not True:
                raise ValueError("frozen selected logit controller is unavailable")
            vectors["selected_logit"] = {
                "available": True,
                "rows": list(source["rows"]),
                "controller_id": controller_id,
                "status": "frozen_dev_selected_logit_only_controller",
                "controller_projection": selected_logit,
            }

        deployed_budget = sum(
            int(row["triggered"]) for row in vectors["deployed"]["rows"]
        )
        random_tasks = set(
            sorted(
                task_ids,
                key=lambda task_id: hashlib.sha256(
                    f"{RANDOM_POLICY_NAMESPACE}|{model_key}|"
                    f"{catalog['menu_construction_stratum']}|{deployed_budget}|{task_id}".encode()
                ).hexdigest(),
            )[:deployed_budget]
        )
        vectors["budget_matched_random"] = {
            "available": True,
            "rows": [
                _policy_from_components(
                    triggered=task_id in random_tasks,
                    initial=model_rows[task_id]["branches"]["initial_no_guidance_I"],
                    evidence=model_rows[task_id]["branches"]["real_evidence_E"],
                    placebo=model_rows[task_id]["branches"]["token_matched_placebo_P"],
                )
                for task_id in task_ids
            ],
            "namespace": RANDOM_POLICY_NAMESPACE,
            "triggered_task_ids_sha256": object_sha256(sorted(random_tasks)),
        }
        all_vectors[model_key] = vectors
    return task_ids, repositories, all_vectors


def _policy_summary(
    policy: Mapping[str, Any], design: np.ndarray, repositories: Sequence[str]
) -> dict[str, Any]:
    if policy.get("available") is not True:
        return {
            "available": False,
            "reason": policy.get("reason", "unavailable"),
        }
    rows = policy["rows"]
    fields = {
        "policy_accuracy": "policy_correct",
        "uplift_vs_no_guidance": "uplift_vs_no_guidance",
        "information_specific_uplift_vs_placebo": (
            "information_specific_uplift_vs_placebo"
        ),
        "gold_mass_uplift_vs_no_guidance": "gold_mass_uplift_vs_no_guidance",
        "gold_mass_information_specific_uplift": (
            "gold_mass_information_specific_uplift"
        ),
    }
    estimates: dict[str, Any] = {}
    for output_name, field in fields.items():
        values = [float(row[field]) for row in rows]
        estimates[output_name], _ = _estimate(values, design)
    uplift = [float(row["uplift_vs_no_guidance"]) for row in rows]
    information = [
        float(row["information_specific_uplift_vs_placebo"]) for row in rows
    ]
    return {
        "available": True,
        "issue_count": len(rows),
        "trigger_count": math.fsum(float(row["triggered"]) for row in rows),
        "correct_count": math.fsum(float(row["policy_correct"]) for row in rows),
        "recovery_count": math.fsum(float(row["recovery"]) for row in rows),
        "harm_count": math.fsum(float(row["harm"]) for row in rows),
        "estimates": estimates,
        "leave_one_repository_out": {
            "uplift_vs_no_guidance": _leave_one_repository_out(
                uplift, repositories
            ),
            "information_specific_uplift_vs_placebo": _leave_one_repository_out(
                information, repositories
            ),
        },
        "controller_id": policy.get("controller_id"),
        "status": policy.get("status"),
        "deployable": policy.get("deployable"),
    }


def _paired_contrast(
    *,
    left: Mapping[str, Any],
    right: Mapping[str, Any],
    design: np.ndarray,
    repositories: Sequence[str],
    mcnemar_sensitivity: bool = True,
) -> tuple[dict[str, Any], np.ndarray | None, list[float] | None]:
    if left.get("available") is not True or right.get("available") is not True:
        return (
            {
                "available": False,
                "reason": "one_or_both_frozen_policies_unavailable",
            },
            None,
            None,
        )
    left_values = [float(row["policy_correct"]) for row in left["rows"]]
    right_values = [float(row["policy_correct"]) for row in right["rows"]]
    values = [float(a - b) for a, b in zip(left_values, right_values)]
    estimate, replicates = _estimate(values, design)
    return (
        {
            "available": True,
            "left_minus_right": estimate,
            "exact_mcnemar": (
                _exact_mcnemar(
                    [int(value) for value in left_values],
                    [int(value) for value in right_values],
                )
                if mcnemar_sensitivity
                else {
                    "available": False,
                    "reason": "not_defined_for_equal_weight_cross_model_macro",
                }
            ),
            "leave_one_repository_out": _leave_one_repository_out(
                values, repositories
            ),
        },
        replicates,
        values,
    )


def _macro_policy(
    model_keys: Sequence[str],
    vectors: Mapping[str, Mapping[str, Any]],
    policy_name: str,
) -> dict[str, Any]:
    missing = [
        model_key
        for model_key in model_keys
        if vectors[model_key].get(policy_name, {}).get("available") is not True
    ]
    if missing:
        return {
            "available": False,
            "reason": "policy_unavailable_for_at_least_one_pinned_model",
            "missing_models": missing,
        }
    row_count = len(vectors[model_keys[0]][policy_name]["rows"])
    fields = (
        "triggered",
        "policy_correct",
        "placebo_policy_correct",
        "uplift_vs_no_guidance",
        "information_specific_uplift_vs_placebo",
        "recovery",
        "harm",
        "policy_canonical_probability_mass",
        "placebo_policy_canonical_probability_mass",
        "gold_mass_uplift_vs_no_guidance",
        "gold_mass_information_specific_uplift",
    )
    macro_rows: list[dict[str, Any]] = []
    for index in range(row_count):
        macro_rows.append(
            {
                field: _mean(
                    [
                        float(vectors[model_key][policy_name]["rows"][index][field])
                        for model_key in model_keys
                    ]
                )
                for field in fields
            }
        )
    return {
        "available": True,
        "rows": macro_rows,
        "status": "fixed_equal_weight_five_model_macro",
    }


def _simultaneous_max_t(
    family: Mapping[str, tuple[float, np.ndarray]]
) -> dict[str, Any]:
    if not family:
        return {
            "available": False,
            "reason": "no_available_prespecified_contrasts",
            "contrasts": {},
        }
    keys = sorted(family)
    standard_errors = {
        key: float(np.std(family[key][1], ddof=1)) for key in keys
    }
    maxima = np.zeros_like(family[keys[0]][1], dtype=np.float64)
    for key in keys:
        point, replicates = family[key]
        standard_error = standard_errors[key]
        if standard_error > 0.0:
            maxima = np.maximum(maxima, np.abs((replicates - point) / standard_error))
    critical = float(np.quantile(maxima, 0.95, method="linear"))
    contrasts: dict[str, Any] = {}
    for key in keys:
        point, replicates = family[key]
        standard_error = standard_errors[key]
        unadjusted = np.quantile(replicates, [0.025, 0.975], method="linear")
        radius = critical * standard_error
        contrasts[key] = {
            "point": point,
            "bootstrap_standard_error": standard_error,
            "unadjusted_percentile_95pct_interval": [
                float(unadjusted[0]),
                float(unadjusted[1]),
            ],
            "simultaneous_max_t_95pct_interval": [
                point - radius,
                point + radius,
            ],
        }
    return {
        "available": True,
        "family_size": len(keys),
        "critical_value": critical,
        "studentization": (
            f"bootstrap_standard_deviation_same_{len(maxima)}_replicates"
        ),
        "contrasts": contrasts,
    }


def analyze_loaded_study(
    *,
    freeze: Mapping[str, Any],
    catalog: Mapping[str, Any],
    rows: Mapping[str, Mapping[str, Mapping[str, Any]]],
    bootstrap_replicates: int = BOOTSTRAP_REPLICATES,
    bootstrap_seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    task_ids, repositories, vectors = _build_policy_vectors(
        freeze=freeze, catalog=catalog, rows=rows
    )
    design = _bootstrap_design(
        repositories, replicates=bootstrap_replicates, seed=bootstrap_seed
    )
    model_keys = list(freeze["model_keys"])
    model_results: dict[str, Any] = {}
    max_t_family: dict[str, tuple[float, np.ndarray]] = {}
    for model_key in model_keys:
        policies = vectors[model_key]
        policy_summaries = {
            name: _policy_summary(policy, design, repositories)
            for name, policy in sorted(policies.items())
        }
        context = policies.get(f"admissible/{CONTEXT_CONTROLLER_ID}", {})
        selected_context, _, _ = _paired_contrast(
            left=policies["selected_logit"],
            right=context,
            design=design,
            repositories=repositories,
        )
        structured_note_menu_only, _, _ = _paired_contrast(
            left=policies["no_guidance"],
            right=policies["menu_only_no_note"],
            design=design,
            repositories=repositories,
        )
        controller_contrasts: dict[str, Any] = {}
        for controller_id in sorted(LOGIT_ONLY_CONTROLLER_IDS):
            policy = policies.get(f"admissible/{controller_id}", {})
            vs_no, no_reps, _ = _paired_contrast(
                left=policy,
                right=policies["no_guidance"],
                design=design,
                repositories=repositories,
            )
            vs_context, context_reps, _ = _paired_contrast(
                left=policy,
                right=context,
                design=design,
                repositories=repositories,
            )
            controller_contrasts[controller_id] = {
                "versus_no_guidance": vs_no,
                "versus_context_only": vs_context,
            }
            if no_reps is not None:
                key = f"model={model_key}|controller={controller_id}|vs=no_guidance"
                max_t_family[key] = (
                    vs_no["left_minus_right"]["mean"], no_reps
                )
            if context_reps is not None:
                key = f"model={model_key}|controller={controller_id}|vs=context_only"
                max_t_family[key] = (
                    vs_context["left_minus_right"]["mean"], context_reps
                )
        model_results[model_key] = {
            "selected_logit_controller_id": policies["selected_logit"].get(
                "controller_id"
            ),
            "policies": policy_summaries,
            "selected_logit_minus_context_only": selected_context,
            "structured_note_minus_menu_only": structured_note_menu_only,
            "scalar_logit_contrasts": controller_contrasts,
        }

    macro_policy_names = sorted(
        set.intersection(*(set(vectors[model_key]) for model_key in model_keys))
    )
    macro_vectors = {
        name: _macro_policy(model_keys, vectors, name) for name in macro_policy_names
    }
    macro_summaries = {
        name: _policy_summary(policy, design, repositories)
        for name, policy in macro_vectors.items()
    }
    macro_context = macro_vectors.get(f"admissible/{CONTEXT_CONTROLLER_ID}", {})
    macro_selected_context, _, _ = _paired_contrast(
        left=macro_vectors["selected_logit"],
        right=macro_context,
        design=design,
        repositories=repositories,
        mcnemar_sensitivity=False,
    )
    macro_structured_note_menu_only, _, _ = _paired_contrast(
        left=macro_vectors["no_guidance"],
        right=macro_vectors["menu_only_no_note"],
        design=design,
        repositories=repositories,
        mcnemar_sensitivity=False,
    )
    macro_controller_contrasts: dict[str, Any] = {}
    for controller_id in sorted(LOGIT_ONLY_CONTROLLER_IDS):
        policy = macro_vectors.get(f"admissible/{controller_id}", {})
        vs_no, no_reps, _ = _paired_contrast(
            left=policy,
            right=macro_vectors["no_guidance"],
            design=design,
            repositories=repositories,
            mcnemar_sensitivity=False,
        )
        vs_context, context_reps, _ = _paired_contrast(
            left=policy,
            right=macro_context,
            design=design,
            repositories=repositories,
            mcnemar_sensitivity=False,
        )
        macro_controller_contrasts[controller_id] = {
            "versus_no_guidance": vs_no,
            "versus_context_only": vs_context,
        }
        if no_reps is not None:
            key = f"macro=five_model|controller={controller_id}|vs=no_guidance"
            max_t_family[key] = (vs_no["left_minus_right"]["mean"], no_reps)
        if context_reps is not None:
            key = f"macro=five_model|controller={controller_id}|vs=context_only"
            max_t_family[key] = (
                vs_context["left_minus_right"]["mean"], context_reps
            )

    headline: dict[str, Any] = {}
    for model_key in model_keys:
        result = model_results[model_key]
        policies = result["policies"]
        headline[model_key] = {
            "selected_logit_controller_id": result["selected_logit_controller_id"],
            "menu_only_no_note": policies["menu_only_no_note"],
            "initial_no_guidance": policies["no_guidance"],
            "always_evidence": policies["always_evidence"],
            "selected_logit": policies["selected_logit"],
            "structured_note_minus_menu_only": result[
                "structured_note_minus_menu_only"
            ],
            "selected_logit_minus_context_only": result[
                "selected_logit_minus_context_only"
            ],
        }
    headline["five_model_macro"] = {
        "menu_only_no_note": macro_summaries["menu_only_no_note"],
        "initial_no_guidance": macro_summaries["no_guidance"],
        "always_evidence": macro_summaries["always_evidence"],
        "selected_logit": macro_summaries["selected_logit"],
        "structured_note_minus_menu_only": macro_structured_note_menu_only,
        "selected_logit_minus_context_only": macro_selected_context,
    }
    return {
        "schema_version": TEST_ANALYSIS_SCHEMA,
        "artifact_type": "prespecified_locked_test_repository_aware_analysis",
        "study_freeze_artifact_sha256": freeze["artifact_sha256"],
        "public_catalog_artifact_sha256": catalog["artifact_sha256"],
        "model_keys": model_keys,
        "task_ids_sha256": object_sha256(task_ids),
        "issue_count_per_model": len(task_ids),
        "repository_count": len(set(repositories)),
        "bootstrap": {
            "seed": bootstrap_seed,
            "replicates": bootstrap_replicates,
            "sampling": "within_repository_with_replacement_fixed_stratum_sizes",
            "cross_model_task_resample_shared": True,
            "numpy_version": np.__version__,
        },
        "headline": headline,
        "per_model": model_results,
        "five_model_macro": {
            "weighting": "equal_model_weight",
            "policies": macro_summaries,
            "structured_note_minus_menu_only": (
                macro_structured_note_menu_only
            ),
            "selected_logit_minus_context_only": macro_selected_context,
            "scalar_logit_contrasts": macro_controller_contrasts,
        },
        "simultaneous_scalar_logit_family": _simultaneous_max_t(max_t_family),
        "test_side_selection_or_refit_performed": False,
        "finite_frozen_test_set_is_estimand": True,
    }


def analyze_test_study(
    *,
    evaluation_root: Path,
    study_freeze_path: Path,
    catalog_path: Path,
    output_path: Path,
    locked_test_plan_path: Path | None = None,
    resume: bool = False,
) -> dict[str, Any]:
    freeze, catalog, rows = _load_evaluations(
        evaluation_root=evaluation_root,
        study_freeze_path=study_freeze_path,
        catalog_path=catalog_path,
        locked_test_plan_path=locked_test_plan_path,
    )
    body = analyze_loaded_study(freeze=freeze, catalog=catalog, rows=rows)
    body["analysis_source_sha256"] = file_sha256(Path(__file__))
    output_path = Path(output_path).resolve()
    if output_path.exists():
        if not resume:
            raise FileExistsError(output_path)
        existing = verify_sealed(
            json.loads(output_path.read_text()), schema=TEST_ANALYSIS_SCHEMA
        )
        existing_body = {
            key: value for key, value in existing.items() if key != "artifact_sha256"
        }
        if object_sha256(existing_body) != object_sha256(body):
            raise RuntimeError("existing TEST analysis differs from frozen inputs")
        return existing
    return write_sealed(output_path, body)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation-root", type=Path, required=True)
    parser.add_argument("--study-freeze", type=Path, required=True)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--locked-test-plan", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    result = analyze_test_study(
        evaluation_root=args.evaluation_root,
        study_freeze_path=args.study_freeze,
        catalog_path=args.catalog,
        locked_test_plan_path=args.locked_test_plan,
        output_path=args.output,
        resume=args.resume,
    )
    print(json.dumps({"artifact_sha256": result["artifact_sha256"]}, sort_keys=True))


if __name__ == "__main__":
    main()
