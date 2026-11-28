#!/usr/bin/env python3
"""Outcome-blind v2 allocation: expand FIT/DEV without changing primary TEST.

Version 1 remains immutable. This amendment reallocates a prespecified subset
of v1's fresh TEST reserve queue to calibration and policy selection. It reads
no trajectories, labels, uncertainty scores, model outputs, or evaluator
outcomes. The 70 primary TEST task IDs and their identity hash are unchanged.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import copy
import hashlib
import json
import math
from pathlib import Path
from typing import Mapping, Sequence

try:  # Support both `python file.py` and package-based test discovery.
    from .build_task_manifest import (
        object_sha256,
        test_lock_projection,
        validate_manifest as validate_v1_manifest,
    )
except ImportError:  # pragma: no cover - exercised by direct CLI invocation
    from build_task_manifest import (
        object_sha256,
        test_lock_projection,
        validate_manifest as validate_v1_manifest,
    )


HERE = Path(__file__).resolve().parent
DEFAULT_V1 = HERE / "manifests" / "task_manifest.json"
DEFAULT_OUTPUT = HERE / "manifests" / "task_manifest_v2.json"
V2_SCHEMA_VERSION = 2
V2_SALT = "live-logit-control-v2-expanded-calibration-20261122"

# Add 60 FIT and 40 DEV issues, retaining at least one reserve in every repo.
# These quotas were chosen without model outcomes.
V2_AUGMENTATION = {
    "astropy/astropy": {"fit": 1, "dev": 0},
    "django/django": {"fit": 17, "dev": 11},
    "matplotlib/matplotlib": {"fit": 6, "dev": 4},
    "mwaskom/seaborn": {"fit": 0, "dev": 1},
    "psf/requests": {"fit": 1, "dev": 1},
    "pydata/xarray": {"fit": 1, "dev": 0},
    "pylint-dev/pylint": {"fit": 0, "dev": 1},
    "pytest-dev/pytest": {"fit": 5, "dev": 3},
    "scikit-learn/scikit-learn": {"fit": 7, "dev": 5},
    "sphinx-doc/sphinx": {"fit": 5, "dev": 3},
    "sympy/sympy": {"fit": 17, "dev": 11},
}


def v2_selection_hash(partition: str, entry: Mapping[str, object]) -> str:
    material = "|".join(
        (
            V2_SALT,
            partition,
            str(entry["repo"]),
            str(entry["version"]),
            str(entry["task_id"]),
        )
    )
    return hashlib.sha256(material.encode()).hexdigest()


def _version_key(version: str) -> tuple:
    result = []
    for part in version.replace("-", ".").split("."):
        result.append((0, int(part)) if part.isdigit() else (1, part))
    return tuple(result)


def allocate_versions(entries: Sequence[Mapping[str, object]], target: int, *, role: str) -> dict[str, int]:
    """Version-stratified Hamilton allocation for one repository/partition."""
    capacities = Counter(str(entry["version"]) for entry in entries)
    if target < 0 or target > sum(capacities.values()):
        raise ValueError(f"Invalid target {target} for capacity {sum(capacities.values())}")
    allocation = {version: 0 for version in capacities}
    if not target:
        return allocation
    versions = sorted(capacities, key=_version_key)
    if target >= len(versions):
        for version in versions:
            allocation[version] = 1
    else:
        ranked = sorted(
            versions,
            key=lambda version: hashlib.sha256(
                f"{V2_SALT}|{role}|version|{version}".encode()
            ).hexdigest(),
        )
        for version in ranked[:target]:
            allocation[version] = 1
        return allocation
    remaining = target - sum(allocation.values())
    while remaining:
        residual = {version: capacities[version] - allocation[version] for version in versions}
        total = sum(residual.values())
        ideal = {version: remaining * residual[version] / total for version in versions}
        floors = {version: min(residual[version], int(ideal[version])) for version in versions}
        for version, count in floors.items():
            allocation[version] += count
        remaining = target - sum(allocation.values())
        if not remaining:
            break
        ranked = sorted(
            (version for version in versions if allocation[version] < capacities[version]),
            key=lambda version: (
                -(ideal[version] - int(ideal[version])),
                hashlib.sha256(f"{V2_SALT}|{role}|remainder|{version}".encode()).hexdigest(),
            ),
        )
        for version in ranked[:remaining]:
            allocation[version] += 1
        remaining = target - sum(allocation.values())
    if sum(allocation.values()) != target:
        raise AssertionError("Version allocation failed to meet target")
    return allocation


def _select_partition(
    candidates: list[dict], target: int, *, repo: str, partition: str
) -> tuple[list[dict], list[dict], dict[str, int]]:
    version_counts = allocate_versions(candidates, target, role=f"{repo}|{partition}")
    selected_ids: set[str] = set()
    selected: list[dict] = []
    for version, count in sorted(version_counts.items(), key=lambda item: _version_key(item[0])):
        stratum = [entry for entry in candidates if str(entry["version"]) == version]
        stratum.sort(key=lambda entry: v2_selection_hash(partition, entry))
        for entry in stratum[:count]:
            selected.append(entry)
            selected_ids.add(str(entry["task_id"]))
    remaining = [entry for entry in candidates if str(entry["task_id"]) not in selected_ids]
    return selected, remaining, version_counts


def _formal_entry(entry: Mapping[str, object], *, partition: str) -> dict:
    record = copy.deepcopy(dict(entry))
    for key in ("primary", "reserve_rank_within_repo", "qualification_status"):
        record.pop(key, None)
    record.update(
        partition=partition,
        allocation_generation="v2_fresh_reserve_reallocation",
        v2_selection_hash=v2_selection_hash(partition, entry),
        prior_use="none_before_v2_allocation",
        formal_evidence_eligible=False,
        required_next_status="source_and_protected_repair_preflight_not_run",
    )
    return record


def required_zero_harm_exposures(target_upper: float, alpha: float = 0.05) -> int:
    if not 0 < target_upper < 1 or not 0 < alpha < 1:
        raise ValueError("target_upper and alpha must lie in (0, 1)")
    return math.ceil(math.log(alpha) / math.log(1 - target_upper))


def zero_harm_upper(exposures: int, alpha: float = 0.05) -> float | None:
    return None if exposures <= 0 else 1 - alpha ** (1 / exposures)


def dkw_epsilon(tasks: int, alpha: float = 0.05) -> float:
    """Two-sided DKW uniform-CDF radius for independent task clusters."""
    if tasks <= 0 or not 0 < alpha < 1:
        raise ValueError("tasks must be positive and alpha must lie in (0, 1)")
    return math.sqrt(math.log(2 / alpha) / (2 * tasks))


def calibration_reference_size_table(
    *, task_sizes: Sequence[int] = (40, 60, 80, 100, 150, 200, 300), models: int = 5
) -> list[dict]:
    """Outcome-free sampling-resolution diagnostic for per-model references.

    The simultaneous column uses a Bonferroni family-wise alpha of .05 across
    five separately calibrated models. These are task-level iid sensitivity
    bounds, not claims about correctness, transport, event balance, or
    repository-clustered effective sample size.
    """
    return [
        {
            "independent_reference_tasks_per_model": tasks,
            "per_model_dkw_uniform_cdf_radius_95": dkw_epsilon(tasks),
            "simultaneous_five_model_dkw_uniform_cdf_radius_95_bonferroni": dkw_epsilon(
                tasks, alpha=0.05 / models
            ),
            "expected_events_at_10_percent_prevalence": tasks * 0.10,
            "expected_events_at_20_percent_prevalence": tasks * 0.20,
        }
        for tasks in task_sizes
    ]


def harm_denominator_table(
    *, task_sizes: Sequence[int] = (20, 40, 60, 80, 100, 150, 200, 300),
    trigger_rate: float = 0.30,
    baseline_success_rates: Sequence[float] = (0.10, 0.20, 0.30, 0.50),
) -> list[dict]:
    rows = []
    for tasks in task_sizes:
        success_scenarios = []
        for success_rate in baseline_success_rates:
            expected = tasks * trigger_rate * success_rate
            rounded = int(round(expected))
            pooled_expected = expected * 5
            pooled_rounded = int(round(pooled_expected))
            success_scenarios.append(
                {
                    "baseline_success_rate": success_rate,
                    "expected_triggered_baseline_successes_per_model": expected,
                    "rounded_exposures_per_model_for_illustration": rounded,
                    "nominal_zero_harm_upper_95_per_model_if_independent": zero_harm_upper(rounded),
                    "expected_model_task_exposures_across_five_models": pooled_expected,
                    "rounded_pooled_exposures_for_illustration": pooled_rounded,
                    "nominal_zero_harm_upper_95_pooled_if_independent": zero_harm_upper(pooled_rounded),
                }
            )
        rows.append(
            {
                "independent_tasks_per_model": tasks,
                "expected_triggered_episodes_per_model": tasks * trigger_rate,
                "success_scenarios": success_scenarios,
            }
        )
    return rows


def task_requirements_for_zero_harm_planning(
    *, trigger_rate: float = 0.30, baseline_success_rates: Sequence[float] = (0.10, 0.20, 0.30, 0.50)
) -> dict:
    result = {}
    for target_upper in (0.10, 0.05):
        exposures = required_zero_harm_exposures(target_upper)
        result[str(target_upper)] = {
            "required_independent_zero_harm_exposures": exposures,
            "tasks_to_reach_required_exposures_in_expectation_only_by_baseline_success_rate": {
                str(rate): math.ceil(exposures / (trigger_rate * rate))
                for rate in baseline_success_rates
            },
            "warning": (
                "This is an expected-denominator planning floor, not certification. Formal inference "
                "requires the actual number of independent exposed baseline-success tasks and must "
                "account for task/repository clustering and stochastic trigger counts."
            ),
        }
    return result


def build_v2(v1: Mapping[str, object]) -> dict:
    validate_v1_manifest(v1)
    v1_partitions = v1["partitions"]
    reserve_by_repo: dict[str, list[dict]] = defaultdict(list)
    for entry in v1_partitions["test_reserves_locked"]:
        reserve_by_repo[str(entry["repo"])].append(copy.deepcopy(entry))
    if set(reserve_by_repo) != set(V2_AUGMENTATION):
        raise ValueError("V2 allocation does not cover exactly the v1 reserve repositories")

    added_fit, added_dev, remaining_reserves = [], [], []
    allocation_receipts = []
    for repo, quotas in sorted(V2_AUGMENTATION.items()):
        candidates = reserve_by_repo[repo]
        original_count = len(candidates)
        fit_selected, after_fit, fit_versions = _select_partition(
            candidates, quotas["fit"], repo=repo, partition="fit"
        )
        dev_selected, remaining, dev_versions = _select_partition(
            after_fit, quotas["dev"], repo=repo, partition="dev"
        )
        if not remaining:
            raise ValueError(f"V2 must retain at least one infrastructure reserve for {repo}")
        added_fit.extend(_formal_entry(entry, partition="fit") for entry in fit_selected)
        added_dev.extend(_formal_entry(entry, partition="dev") for entry in dev_selected)
        remaining.sort(key=lambda entry: v2_selection_hash("remaining-reserve", entry))
        for rank, entry in enumerate(remaining, start=1):
            record = copy.deepcopy(entry)
            record.update(
                partition="test_reserve_v2",
                reserve_rank_within_repo_v2=rank,
                v2_selection_hash=v2_selection_hash("remaining-reserve", entry),
            )
            remaining_reserves.append(record)
        allocation_receipts.append(
            {
                "repo": repo,
                "v1_reserves": original_count,
                "added_fit": len(fit_selected),
                "added_dev": len(dev_selected),
                "remaining_reserves": len(remaining),
                "fit_version_allocation": fit_versions,
                "dev_version_allocation": dev_versions,
            }
        )

    base_fit = []
    for entry in v1_partitions["fit"]:
        record = copy.deepcopy(entry)
        record["allocation_generation"] = "v1_prior_report_pool"
        base_fit.append(record)
    base_dev = []
    for entry in v1_partitions["dev"]:
        record = copy.deepcopy(entry)
        record["allocation_generation"] = "v1_prior_report_pool"
        base_dev.append(record)

    fit = sorted(base_fit + added_fit, key=lambda entry: (entry["repo"], entry["version"], entry["task_id"]))
    dev = sorted(base_dev + added_dev, key=lambda entry: (entry["repo"], entry["version"], entry["task_id"]))
    test_id = copy.deepcopy(v1_partitions["test_id_locked"])
    test_ood = copy.deepcopy(v1_partitions["test_ood_locked"])
    primary_test_ids = sorted(entry["task_id"] for entry in test_id + test_ood)
    if object_sha256(primary_test_ids) != v1["test_primary_ids_sha256"]:
        raise AssertionError("V2 changed the locked primary TEST identity")

    partitions = {
        "engineering_smoke": copy.deepcopy(v1_partitions["engineering_smoke"]),
        "prior_native_exclusions": copy.deepcopy(v1_partitions["prior_native_exclusions"]),
        "fit": fit,
        "dev": dev,
        "test_id_locked": test_id,
        "test_ood_locked": test_ood,
        "test_reserves_locked_v2": sorted(
            remaining_reserves,
            key=lambda entry: (entry["repo"], entry["reserve_rank_within_repo_v2"]),
        ),
    }
    formal_names = ("fit", "dev", "test_id_locked", "test_ood_locked")
    formal_ids = [entry["task_id"] for name in formal_names for entry in partitions[name]]
    if len(formal_ids) != len(set(formal_ids)):
        raise AssertionError("V2 formal partitions overlap")
    remaining_ids = {entry["task_id"] for entry in partitions["test_reserves_locked_v2"]}
    if remaining_ids.intersection(formal_ids):
        raise AssertionError("V2 remaining reserves overlap formal partitions")

    reserve_lock = {
        "salt": V2_SALT,
        "activation_rule": (
            "After v2 qualification, replace an infrastructure-failed primary TEST only with "
            "the first qualified remaining v2 reserve in the same repo/version, then same repo; "
            "otherwise retain a shortfall. Never use model outcomes or scores."
        ),
        "primary_test_ids_sha256": v1["test_primary_ids_sha256"],
        "remaining_reserves": [test_lock_projection(entry) for entry in partitions["test_reserves_locked_v2"]],
    }

    manifest = {
        "schema_version": V2_SCHEMA_VERSION,
        "protocol_family": "live-logit-control-v2-expanded-calibration",
        "status": "V2_ALLOCATION_LOCKED_ENVIRONMENTS_UNQUALIFIED",
        "outcome_blindness": (
            "This amendment reads only the sealed v1 task manifest. It does not read model "
            "outputs, trajectories, labels, scores, evaluator outcomes, or task difficulty."
        ),
        "v1_receipts": {
            "artifact_sha256": v1["artifact_sha256"],
            "test_lock_sha256": v1["test_lock_sha256"],
            "test_primary_ids_sha256": v1["test_primary_ids_sha256"],
            "v1_counts": v1["counts"],
        },
        "selection": {
            "salt": V2_SALT,
            "rationale": (
                "Expand per-model reference/value fitting from 40 to 100 independent tasks and "
                "DEV policy selection from 20 to 60, while preserving all 70 primary TEST IDs "
                "and at least one infrastructure reserve in each repository."
            ),
            "augmentation_quotas": V2_AUGMENTATION,
            "allocation_receipts": allocation_receipts,
            "added_fit_ids_sha256": object_sha256(sorted(entry["task_id"] for entry in added_fit)),
            "added_dev_ids_sha256": object_sha256(sorted(entry["task_id"] for entry in added_dev)),
        },
        "counts": {name: len(entries) for name, entries in partitions.items()},
        "repo_counts": {
            name: dict(sorted(Counter(entry["repo"] for entry in entries).items()))
            for name, entries in partitions.items()
        },
        "adequacy_gates_v2": {
            "fit": {
                "independent_tasks_per_model": 100,
                "minimum_evaluable_tasks_per_model": 90,
                "minimum_positive_uplift_tasks_per_model": 20,
                "minimum_nonpositive_uplift_tasks_per_model": 20,
                "minimum_faithful_reference_tasks_for_ces_sup": 60,
                "minimum_faithful_packets_for_ces_sup": 200,
                "minimum_non_eos_reference_tokens_for_ces_sup": 10000,
                "permitted_primary_monitor": "regularized low-dimensional linear/ridge only",
            },
            "dev": {
                "independent_tasks_per_model": 60,
                "minimum_evaluable_tasks_per_model": 54,
                "minimum_baseline_successes_per_model": 10,
                "minimum_baseline_failures_per_model": 10,
                "maximum_threshold_grid_size": 6,
                "intervention_rate_ceiling": 0.30,
                "empirical_damage_rate_ceiling": 0.10,
                "warning": (
                    "The damage ceiling is an empirical policy-selection guard, not a rare-harm "
                    "population certificate. Triggered-success exposure is the relevant denominator."
                ),
            },
            "test": {
                "primary_ids_unchanged": True,
                "independent_tasks_per_model": 70,
                "primary_ids_sha256": v1["test_primary_ids_sha256"],
            },
        },
        "calibration_reference_size_analysis": {
            "candidate_size_table": calibration_reference_size_table(),
            "interpretation": (
                "At 100 independent task clusters per model, the outcome-free iid DKW diagnostic is "
                "approximately +/-0.136 for one model and +/-0.163 simultaneously over five models. "
                "These are sampling-resolution diagnostics only: they do not establish calibration "
                "correctness, enough rare events, or transport to TEST. Repository dependence makes "
                "the simple iid bound optimistic, so all fitting and bootstrap units remain tasks and "
                "repository sensitivity is mandatory."
            ),
            "event_gate_warning": (
                "No nominal FIT size alone certifies adequacy. V2 proceeds only if the prespecified "
                "per-model evaluability, class/event-balance, faithful-task, packet, and token gates pass."
            ),
        },
        "harm_denominator_analysis": {
            "trigger_rate": 0.30,
            "candidate_size_table": harm_denominator_table(),
            "zero_harm_independent_exposure_requirements": task_requirements_for_zero_harm_planning(),
            "clustering_warning": (
                "The five models repeat the same tasks. Nominal pooled model-task exposures are "
                "shown only for scale and are not independent binomial trials. Harm inference must "
                "cluster by task and report per-model counts; repository correlation further reduces "
                "effective information."
            ),
            "v2_conclusion": (
                "100 FIT/60 DEV is adequate for a constrained per-model calibration study if event "
                "gates pass. It is not sufficient for formal certification of a rare 5% or 10% harm "
                "rate at a 30% trigger rate. Report observed damage with clustered uncertainty and "
                "treat the DEV ceiling as selection, not guarantee."
            ),
        },
        "qualification_rule": (
            "All newly allocated FIT/DEV tasks and remaining TEST reserves require the same frozen "
            "source, base/gold protected repair, runtime, and actor-sandbox preflight. Infrastructure "
            "failures remain visible; no outcome-dependent replacement or resplitting."
        ),
        "partitions": partitions,
        "test_primary_ids_sha256": v1["test_primary_ids_sha256"],
        "v1_test_lock_sha256": v1["test_lock_sha256"],
        "v2_remaining_reserve_lock_sha256": object_sha256(reserve_lock),
    }
    manifest["artifact_sha256"] = object_sha256(manifest)
    return manifest


def validate_v2(v2: Mapping[str, object], v1: Mapping[str, object]) -> None:
    validate_v1_manifest(v1)
    payload = dict(v2)
    claimed = payload.pop("artifact_sha256")
    if object_sha256(payload) != claimed:
        raise ValueError("V2 artifact hash mismatch")
    expected = {
        "engineering_smoke": 22,
        "prior_native_exclusions": 2,
        "fit": 100,
        "dev": 60,
        "test_id_locked": 30,
        "test_ood_locked": 40,
        "test_reserves_locked_v2": 46,
    }
    if v2["counts"] != expected:
        raise ValueError(f"Unexpected v2 counts: {v2['counts']}")
    v1_test_ids = sorted(
        entry["task_id"]
        for name in ("test_id_locked", "test_ood_locked")
        for entry in v1["partitions"][name]
    )
    v2_test_ids = sorted(
        entry["task_id"]
        for name in ("test_id_locked", "test_ood_locked")
        for entry in v2["partitions"][name]
    )
    if v1_test_ids != v2_test_ids:
        raise ValueError("V2 altered a primary TEST task ID")
    if v2["test_primary_ids_sha256"] != v1["test_primary_ids_sha256"]:
        raise ValueError("V2 primary TEST hash differs from v1")
    if v2["v1_receipts"]["artifact_sha256"] != v1["artifact_sha256"]:
        raise ValueError("V2 does not preserve the v1 receipt")
    all_formal = [
        entry["task_id"]
        for name in ("fit", "dev", "test_id_locked", "test_ood_locked")
        for entry in v2["partitions"][name]
    ]
    if len(all_formal) != len(set(all_formal)):
        raise ValueError("V2 formal partitions overlap")
    if any(
        entry["task_id"] in set(all_formal)
        for entry in v2["partitions"]["test_reserves_locked_v2"]
    ):
        raise ValueError("V2 reserve overlaps a formal partition")


def save_json(path: Path, payload: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v1", type=Path, default=DEFAULT_V1)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    v1 = json.loads(args.v1.read_text())
    if args.check:
        v2 = json.loads(args.output.read_text())
    else:
        v2 = build_v2(v1)
        save_json(args.output, v2)
    validate_v2(v2, v1)
    print(
        json.dumps(
            {
                "path": str(args.output.resolve()),
                "status": v2["status"],
                "counts": v2["counts"],
                "artifact_sha256": v2["artifact_sha256"],
                "test_primary_ids_sha256": v2["test_primary_ids_sha256"],
                "remaining_reserve_lock_sha256": v2["v2_remaining_reserve_lock_sha256"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
