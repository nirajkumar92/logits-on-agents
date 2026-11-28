#!/usr/bin/env python3
"""Prespecified statistical design and outcome-blind sensitivity simulations.

The simulations in this module are design diagnostics under declared synthetic
assumptions. They are never model outcomes and cannot be reported as evidence
that any uncertainty method works.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import platform
import random
import statistics
from typing import Iterable, Mapping, Sequence


HERE = Path(__file__).resolve().parent
DEFAULT_MANIFEST = HERE / "manifests" / "task_manifest.json"
DEFAULT_OUTPUT = HERE / "design" / "statistical_design.json"
DESIGN_VERSION = "live-logit-control-v1-statistics-20261122"
SIMULATION_SEED = 20261122

MODEL_KEYS = (
    "gemma3-1b",
    "gemma2-2b",
    "gemma3-4b",
    "ministral3-3b",
    "mistral7b",
)
MODEL_LOGIT_OFFSETS = (-0.80, -0.40, 0.00, 0.30, 0.55)


def canonical_json(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def object_sha256(value: object) -> str:
    return hashlib.sha256(canonical_json(value)).hexdigest()


def percentile(values: Sequence[float], q: float) -> float:
    if not values:
        raise ValueError("Percentile requires a nonempty sequence")
    if not 0 <= q <= 1:
        raise ValueError("q must be in [0, 1]")
    ordered = sorted(values)
    position = q * (len(ordered) - 1)
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return float(ordered[lower])
    weight = position - lower
    return float(ordered[lower] * (1 - weight) + ordered[upper] * weight)


def exact_binomial_upper_tail(successes: int, trials: int, probability: float = 0.5) -> float:
    if not (0 <= successes <= trials):
        raise ValueError("successes must lie in [0, trials]")
    if probability != 0.5:
        return sum(
            math.comb(trials, k) * probability**k * (1 - probability) ** (trials - k)
            for k in range(successes, trials + 1)
        )
    return sum(math.ldexp(float(math.comb(trials, k)), -trials) for k in range(successes, trials + 1))


def paired_binary_summary(baseline: Sequence[int], policy: Sequence[int]) -> dict:
    if len(baseline) != len(policy) or not baseline:
        raise ValueError("Paired binary vectors must be nonempty and equal length")
    if any(value not in (0, 1, False, True) for value in tuple(baseline) + tuple(policy)):
        raise ValueError("Paired resolution values must be binary")
    recovered = sum((not bool(b)) and bool(p) for b, p in zip(baseline, policy))
    damaged = sum(bool(b) and (not bool(p)) for b, p in zip(baseline, policy))
    discordant = recovered + damaged
    one_sided = exact_binomial_upper_tail(recovered, discordant) if discordant else 1.0
    if discordant:
        lower = sum(
            math.ldexp(float(math.comb(discordant, k)), -discordant)
            for k in range(0, min(recovered, damaged) + 1)
        )
        upper = exact_binomial_upper_tail(max(recovered, damaged), discordant)
        two_sided = min(1.0, 2 * min(lower, upper))
    else:
        two_sided = 1.0
    return {
        "n": len(baseline),
        "baseline_successes": int(sum(baseline)),
        "policy_successes": int(sum(policy)),
        "recovered": recovered,
        "damaged": damaged,
        "discordant": discordant,
        "risk_difference": (recovered - damaged) / len(baseline),
        "mcnemar_exact_one_sided_p": one_sided,
        "mcnemar_exact_two_sided_p": two_sided,
    }


def sign_flip_pvalue(
    differences: Sequence[float], *, draws: int = 20_000, seed: int = SIMULATION_SEED
) -> float:
    values = [float(value) for value in differences]
    if not values:
        raise ValueError("Sign-flip test requires paired differences")
    observed = statistics.fmean(values)
    if len(values) <= 20:
        exceed = 0
        total = 1 << len(values)
        for mask in range(total):
            permuted = sum(value if mask & (1 << i) else -value for i, value in enumerate(values))
            if permuted / len(values) >= observed - 1e-15:
                exceed += 1
        return exceed / total
    rng = random.Random(seed)
    exceed = 0
    for _ in range(draws):
        permuted = statistics.fmean(value if rng.random() < 0.5 else -value for value in values)
        if permuted >= observed - 1e-15:
            exceed += 1
    return (exceed + 1) / (draws + 1)


def stratified_task_bootstrap_ci(
    records: Sequence[Mapping[str, object]],
    *,
    draws: int = 10_000,
    seed: int = SIMULATION_SEED,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Fixed-benchmark bootstrap: resample tasks within each repository stratum."""
    by_repo: dict[str, list[float]] = defaultdict(list)
    for record in records:
        by_repo[str(record["repo"])].append(float(record["difference"]))
    if not by_repo:
        raise ValueError("Bootstrap requires records")
    rng = random.Random(seed)
    estimates = []
    for _ in range(draws):
        sample = []
        for values in by_repo.values():
            sample.extend(rng.choice(values) for _ in values)
        estimates.append(statistics.fmean(sample))
    return percentile(estimates, alpha / 2), percentile(estimates, 1 - alpha / 2)


def holm_adjust(pvalues: Sequence[float]) -> list[float]:
    if any(not 0 <= p <= 1 for p in pvalues):
        raise ValueError("p-values must lie in [0, 1]")
    ranked = sorted(enumerate(pvalues), key=lambda item: item[1])
    adjusted = [0.0] * len(pvalues)
    running = 0.0
    total = len(pvalues)
    for rank, (index, pvalue) in enumerate(ranked):
        running = max(running, min(1.0, (total - rank) * pvalue))
        adjusted[index] = running
    return adjusted


def zero_event_upper_bound(exposures: int, alpha: float = 0.05) -> float:
    """Exact one-sided binomial upper bound after zero observed events."""
    if exposures <= 0:
        raise ValueError("exposures must be positive")
    return 1 - alpha ** (1 / exposures)


def _logistic(value: float) -> float:
    if value >= 0:
        return 1 / (1 + math.exp(-value))
    exp_value = math.exp(value)
    return exp_value / (1 + exp_value)


def _logit(probability: float) -> float:
    return math.log(probability / (1 - probability))


def scaled_repo_sizes(repo_sizes: Mapping[str, int], target: int) -> dict[str, int]:
    """Hamilton allocation that preserves repositories when target permits."""
    if target < len(repo_sizes):
        raise ValueError("target must be at least the number of repositories")
    total = sum(repo_sizes.values())
    allocation = {repo: 1 for repo in repo_sizes}
    remaining = target - len(repo_sizes)
    capacity_weights = {repo: max(0, size - 1) for repo, size in repo_sizes.items()}
    weight_total = sum(capacity_weights.values()) or total
    ideal = {
        repo: remaining * (capacity_weights[repo] if sum(capacity_weights.values()) else repo_sizes[repo]) / weight_total
        for repo in repo_sizes
    }
    for repo in repo_sizes:
        allocation[repo] += int(ideal[repo])
    leftover = target - sum(allocation.values())
    ranked = sorted(
        repo_sizes,
        key=lambda repo: (-(ideal[repo] - int(ideal[repo])), repo),
    )
    for repo in ranked[:leftover]:
        allocation[repo] += 1
    if sum(allocation.values()) != target:
        raise AssertionError("Scaled repository sizes do not sum to target")
    return allocation


def cluster_t_statistic(task_differences: Mapping[str, Sequence[float]]) -> float:
    """Repository-clustered t statistic for an equal-task mean."""
    values = [float(value) for group in task_differences.values() for value in group]
    if len(values) < 2 or len(task_differences) < 2:
        return 0.0
    mean = statistics.fmean(values)
    cluster_sums = [sum(value - mean for value in group) for group in task_differences.values()]
    groups = len(cluster_sums)
    variance = groups / (groups - 1) * sum(value * value for value in cluster_sums) / len(values) ** 2
    if variance <= 0:
        return math.inf if mean > 0 else (-math.inf if mean < 0 else 0.0)
    return mean / math.sqrt(variance)


def one_sided_t_critical_approx(groups: int, alpha: float = 0.05) -> float:
    """Cornish-Fisher approximation to t_(1-alpha, groups-1)."""
    if alpha != 0.05:
        raise ValueError("Current design fixes one-sided alpha at 0.05")
    if groups < 3:
        raise ValueError("At least three repository clusters are required")
    z = 1.6448536269514722
    df = groups - 1
    return z + (z**3 + z) / (4 * df) + (5 * z**5 + 16 * z**3 + 3 * z) / (96 * df**2)


def simulate_policy_trial(
    repo_sizes: Mapping[str, int],
    *,
    baseline_resolution: float,
    trigger_rate: float,
    recovery_probability: float,
    harm_probability: float,
    intervention_cost: float,
    repo_sigma: float,
    task_sigma: float,
    rng: random.Random,
) -> tuple[dict[str, list[float]], dict[str, list[float]]]:
    resolution: dict[str, list[float]] = defaultdict(list)
    utility: dict[str, list[float]] = defaultdict(list)
    for repo, count in repo_sizes.items():
        repo_effect = rng.gauss(0, repo_sigma)
        for _ in range(count):
            task_effect = rng.gauss(0, task_sigma)
            task_resolution = []
            task_utility = []
            for offset in MODEL_LOGIT_OFFSETS:
                probability = _logistic(_logit(baseline_resolution) + offset + repo_effect + task_effect)
                baseline = int(rng.random() < probability)
                triggered = rng.random() < trigger_rate
                policy = baseline
                if triggered and baseline:
                    policy = int(not (rng.random() < harm_probability))
                elif triggered and not baseline:
                    policy = int(rng.random() < recovery_probability)
                difference = policy - baseline
                task_resolution.append(difference)
                task_utility.append(difference - intervention_cost * int(triggered))
            resolution[repo].append(statistics.fmean(task_resolution))
            utility[repo].append(statistics.fmean(task_utility))
    return dict(resolution), dict(utility)


def simulate_power_scenario(
    repo_sizes: Mapping[str, int],
    *,
    trials: int,
    seed: int,
    baseline_resolution: float,
    trigger_rate: float,
    recovery_probability: float,
    harm_probability: float,
    intervention_cost: float = 0.01,
    repo_sigma: float = 0.35,
    task_sigma: float = 0.50,
) -> dict:
    rng = random.Random(seed)
    critical = one_sided_t_critical_approx(len(repo_sizes))
    resolution_rejections = 0
    utility_rejections = 0
    resolution_effects = []
    utility_effects = []
    for _ in range(trials):
        resolution, utility = simulate_policy_trial(
            repo_sizes,
            baseline_resolution=baseline_resolution,
            trigger_rate=trigger_rate,
            recovery_probability=recovery_probability,
            harm_probability=harm_probability,
            intervention_cost=intervention_cost,
            repo_sigma=repo_sigma,
            task_sigma=task_sigma,
            rng=rng,
        )
        resolution_values = [value for group in resolution.values() for value in group]
        utility_values = [value for group in utility.values() for value in group]
        resolution_effects.append(statistics.fmean(resolution_values))
        utility_effects.append(statistics.fmean(utility_values))
        resolution_rejections += cluster_t_statistic(resolution) > critical
        utility_rejections += cluster_t_statistic(utility) > critical
    analytical_approximation = trigger_rate * (
        (1 - baseline_resolution) * recovery_probability
        - baseline_resolution * harm_probability
    )
    return {
        "tasks": sum(repo_sizes.values()),
        "repositories": len(repo_sizes),
        "models_per_task": len(MODEL_KEYS),
        "baseline_resolution_nominal": baseline_resolution,
        "trigger_rate": trigger_rate,
        "recovery_probability_given_triggered_failure": recovery_probability,
        "harm_probability_given_triggered_success": harm_probability,
        "intervention_cost": intervention_cost,
        "analytical_resolution_uplift_ignoring_random_effects": analytical_approximation,
        "simulated_mean_resolution_uplift": statistics.fmean(resolution_effects),
        "simulated_mean_net_utility_uplift": statistics.fmean(utility_effects),
        "resolution_power_cluster_t_approx": resolution_rejections / trials,
        "utility_power_cluster_t_approx": utility_rejections / trials,
        "trials": trials,
    }


def power_curves(repo_sizes: Mapping[str, int], *, trials: int, seed: int) -> dict:
    scenarios = []
    index = 0
    for baseline in (0.10, 0.20, 0.30):
        for recovery in (0.10, 0.20, 0.30):
            for harm in (0.00, 0.05, 0.10):
                scenarios.append(
                    simulate_power_scenario(
                        repo_sizes,
                        trials=trials,
                        seed=seed + index * 7919,
                        baseline_resolution=baseline,
                        trigger_rate=0.20,
                        recovery_probability=recovery,
                        harm_probability=harm,
                    )
                )
                index += 1
    size_curve = []
    for offset, count in enumerate((30, 50, 70, 100)):
        size_curve.append(
            simulate_power_scenario(
                scaled_repo_sizes(repo_sizes, count),
                trials=trials,
                seed=seed + 1_000_003 + offset * 104729,
                baseline_resolution=0.20,
                trigger_rate=0.20,
                recovery_probability=0.30,
                harm_probability=0.05,
            )
        )
    return {
        "scenario_grid": scenarios,
        "test_task_count_sensitivity": size_curve,
        "test": (
            "One-sided repository-clustered t approximation at alpha=.05. This is a "
            "planning approximation; final inference uses paired task-level randomization "
            "and the frozen bootstrap/randomization rules."
        ),
    }


def _ks_sup(sample: Sequence[float], reference: Sequence[float]) -> float:
    left = sorted(sample)
    right = sorted(reference)
    i = j = 0
    maximum = 0.0
    while i < len(left) or j < len(right):
        if j >= len(right) or (i < len(left) and left[i] <= right[j]):
            value = left[i]
        else:
            value = right[j]
        while i < len(left) and left[i] <= value:
            i += 1
        while j < len(right) and right[j] <= value:
            j += 1
        maximum = max(maximum, abs(i / len(left) - j / len(right)))
    return maximum


def _ecdf(sorted_reference: Sequence[float], value: float) -> float:
    import bisect

    return bisect.bisect_right(sorted_reference, value) / len(sorted_reference)


def simulate_reference_stability(
    *,
    repetitions: int = 150,
    seed: int = SIMULATION_SEED,
    calibration_tasks: int = 40,
    oracle_tasks: int = 120,
    tokens_per_task: int = 60,
) -> list[dict]:
    """Hierarchical token simulation; task count, not token count, is varied."""
    rng = random.Random(seed)
    task_counts = (5, 10, 20, 30, calibration_tasks)
    ks_values = {count: [] for count in task_counts}
    ces_errors = {count: [] for count in task_counts}
    for _ in range(repetitions):
        task_tokens = []
        for _task in range(oracle_tasks):
            location = rng.gauss(0.7, 0.30)
            task_tokens.append(
                [math.exp(rng.gauss(location, 0.45)) for _ in range(tokens_per_task)]
            )
        oracle = sorted(value for values in task_tokens for value in values)
        calibration_indices = rng.sample(range(oracle_tasks), calibration_tasks)
        evaluation = [math.exp(rng.gauss(rng.gauss(0.7, 0.30), 0.45)) for _ in range(20)]
        evaluation_mean = statistics.fmean(evaluation)
        evaluation_max = max(evaluation)
        oracle_ces = math.sqrt(_ecdf(oracle, evaluation_mean) * _ecdf(oracle, evaluation_max))
        for count in task_counts:
            selected = calibration_indices[:count]
            sample = sorted(value for index in selected for value in task_tokens[index])
            ks_values[count].append(_ks_sup(sample, oracle))
            sample_ces = math.sqrt(_ecdf(sample, evaluation_mean) * _ecdf(sample, evaluation_max))
            ces_errors[count].append(abs(sample_ces - oracle_ces))
    return [
        {
            "independent_tasks": count,
            "nominal_tokens": count * tokens_per_task,
            "median_ecdf_sup_error": percentile(ks_values[count], 0.50),
            "p90_ecdf_sup_error": percentile(ks_values[count], 0.90),
            "p95_ecdf_sup_error": percentile(ks_values[count], 0.95),
            "median_absolute_ces_error": percentile(ces_errors[count], 0.50),
            "p95_absolute_ces_error": percentile(ces_errors[count], 0.95),
            "repetitions": repetitions,
        }
        for count in task_counts
    ]


def simulate_threshold_stability(
    *, repetitions: int = 500, seed: int = SIMULATION_SEED
) -> list[dict]:
    """Simplified one-decision DEV threshold diagnostic, not an outcome model."""
    rng = random.Random(seed)
    grid = (0.50, 0.60, 0.70, 0.80, 0.90)
    results = []
    for tasks in (10, 20, 40):
        selected = Counter()
        regrets = []
        for _ in range(repetitions):
            dev = []
            for _task in range(tasks):
                score = rng.random()
                uplift = 0.35 * (score - 0.55) + rng.gauss(0, 0.15) - 0.01
                dev.append((score, uplift))
            admissible = []
            for threshold in grid:
                triggered = [uplift for score, uplift in dev if score > threshold]
                intervention_rate = len(triggered) / tasks
                harm_rate = sum(value < 0 for value in triggered) / len(triggered) if triggered else 0
                mean_policy_value = sum(triggered) / tasks
                if triggered and intervention_rate <= 0.30 and harm_rate <= 0.10:
                    admissible.append((mean_policy_value, threshold))
            if not admissible or max(admissible)[0] <= 0:
                threshold = None
                selected["ABSTAIN"] += 1
            else:
                _, threshold = max(admissible, key=lambda item: (item[0], item[1]))
                selected[f"{threshold:.2f}"] += 1

            validation = []
            for _item in range(1000):
                score = rng.random()
                uplift = 0.35 * (score - 0.55) + rng.gauss(0, 0.15) - 0.01
                validation.append((score, uplift))
            oracle_values = {
                candidate: statistics.fmean(
                    uplift if score > candidate else 0.0 for score, uplift in validation
                )
                for candidate in grid
            }
            oracle_values[None] = 0.0
            chosen_value = statistics.fmean(
                uplift if threshold is not None and score > threshold else 0.0
                for score, uplift in validation
            )
            regrets.append(max(oracle_values.values()) - chosen_value)
        results.append(
            {
                "independent_dev_tasks": tasks,
                "selection_frequency": dict(sorted(selected.items())),
                "abstention_rate": selected["ABSTAIN"] / repetitions,
                "median_oracle_regret": percentile(regrets, 0.50),
                "p90_oracle_regret": percentile(regrets, 0.90),
                "repetitions": repetitions,
                "synthetic_grid": list(grid),
            }
        )
    return results


def repository_sizes_from_manifest(manifest: Mapping[str, object]) -> dict[str, int]:
    entries = (
        list(manifest["partitions"]["test_id_locked"])
        + list(manifest["partitions"]["test_ood_locked"])
    )
    return dict(sorted(Counter(str(entry["repo"]) for entry in entries).items()))


def build_design(manifest: Mapping[str, object], *, trials: int = 300) -> dict:
    repo_sizes = repository_sizes_from_manifest(manifest)
    power = power_curves(repo_sizes, trials=trials, seed=SIMULATION_SEED)
    reference = simulate_reference_stability(seed=SIMULATION_SEED + 17)
    thresholds = simulate_threshold_stability(seed=SIMULATION_SEED + 29)
    design = {
        "design_version": DESIGN_VERSION,
        "status": "PRESPECIFIED_DESIGN_DIAGNOSTIC_NOT_OBSERVED_RESULTS",
        "observed_model_or_policy_results": False,
        "task_manifest_artifact_sha256": manifest["artifact_sha256"],
        "task_manifest_test_lock_sha256": manifest["test_lock_sha256"],
        "independent_units": {
            "fit_tasks_per_model": 40,
            "dev_tasks_per_model": 20,
            "test_tasks_per_model": 70,
            "test_model_task_pairs": 70 * len(MODEL_KEYS),
            "test_repository_clusters": len(repo_sizes),
            "models": list(MODEL_KEYS),
            "rule": (
                "Tasks/issues are independent units. Turns, branches, packets, tokens, "
                "and repeated models on the same task are correlated observations."
            ),
        },
        "adequacy_gates": {
            "fit": {
                "minimum_evaluable_tasks_per_model": 36,
                "minimum_positive_uplift_tasks_per_model": 10,
                "minimum_nonpositive_uplift_tasks_per_model": 10,
                "minimum_faithful_reference_tasks_for_ces_sup": 30,
                "minimum_faithful_packets_for_ces_sup": 100,
                "minimum_non_eos_reference_tokens_for_ces_sup": 5000,
                "model_complexity": (
                    "Regularized linear/ridge only for the primary monitor. No boosted-tree "
                    "or broad interaction search with only 40 task clusters."
                ),
            },
            "dev": {
                "minimum_evaluable_tasks_per_model": 18,
                "minimum_baseline_successes_per_model": 5,
                "minimum_baseline_failures_per_model": 5,
                "maximum_threshold_grid_size": 6,
                "note": (
                    "Twenty tasks are pilot-scale for policy selection. With zero harms in "
                    "20 exposed successes, the exact one-sided 95% upper bound is still "
                    f"{zero_event_upper_bound(20):.3f}; a 10% population-harm guarantee is impossible."
                ),
            },
            "test": {
                "required_qualified_primary_tasks": 70,
                "repository_coverage_required": repo_sizes,
                "intention_to_treat": (
                    "After qualification/freeze, malformed outputs, model timeouts, and no-op "
                    "patches remain failures; no model-dependent task replacement."
                ),
            },
        },
        "estimands": {
            "binary_resolution": (
                "Per model and pooled: E[resolved(policy)-resolved(P0)] on the frozen TEST "
                "task distribution. Report recovered and damaged discordant pairs."
            ),
            "continuous_net_utility": {
                "formula": (
                    "resolved + 0.25*FAIL_TO_PASS_fraction - 0.25*PASS_TO_PASS_regression_fraction "
                    "- 0.01*interventions - 0.002*extra_tool_calls "
                    "- 0.00001*extra_generated_tokens - 0.0001*extra_wall_seconds"
                ),
                "costs_are_incremental_to": "P0 on the same task/model",
                "sensitivity": (
                    "Repeat with intervention/token/tool/time costs at 0.5x and 2x. The binary "
                    "resolution result is never reweighted."
                ),
            },
            "pooled_weighting": (
                "Average paired differences across the five models within each task, then "
                "give every task equal weight. Also report every model separately."
            ),
        },
        "analysis": {
            "binary": (
                "Exact McNemar/binomial discordant-pair analysis per model; pooled task-level "
                "five-model mean difference uses sign-flip randomization."
            ),
            "continuous": (
                "Paired task-level mean difference, repository-stratified task bootstrap "
                "(10,000 draws), and task-level sign-flip randomization (20,000 draws)."
            ),
            "repository_sensitivity": (
                "Leave one repository out; report the full vector. The fixed-stratum bootstrap "
                "conditions on the selected repository set and is not a superpopulation claim."
            ),
            "confidence_level": 0.95,
            "direction": "one-sided only for the frozen superiority chain; two-sided elsewhere",
            "missingness": (
                "No score-dependent deletion. Missing detector values make that policy unavailable "
                "before TEST; post-freeze execution failures stay in denominators."
            ),
        },
        "policy_shortlist": {
            "fit": (
                "Fit every prespecified scalar and the two regularized monitors with grouped "
                "out-of-fold predictions; do not rank on in-sample uplift."
            ),
            "dev": (
                "Choose exactly one LVI-logit model and exactly one scalar logit trigger by mean "
                "net utility among policies satisfying intervention and harm budgets. Ties: lower "
                "damage, fewer interventions, simpler feature set, then lexical method ID."
            ),
            "test_closed_loop": [
                "N0",
                "P0",
                "ALWAYS",
                "RANDOM",
                "CES-SUP",
                "CES-UNSUP",
                "DEV-selected scalar logit trigger",
                "DEV-selected LVI-logit",
                "CONTEXT-only",
                "LVI-context+logit",
            ],
            "no_test_selection": True,
        },
        "harm_and_intervention_budgets": {
            "maximum_interventions_per_episode": 1,
            "dev_intervention_rate_ceiling": 0.30,
            "dev_empirical_damage_rate_ceiling_among_triggered_baseline_successes": 0.10,
            "catastrophic_regression_tolerance": 0,
            "qualification": (
                "The DEV ceiling is an empirical selection constraint, not a population guarantee. "
                "Report Wilson/exact intervals and TEST damage without suppressing an overrun."
            ),
            "zero_harm_upper_95_by_exposures": {
                str(count): zero_event_upper_bound(count) for count in (10, 20, 40, 70, 100)
            },
        },
        "multiplicity": {
            "confirmatory_gatekeeping_order": [
                "Selected LVI-logit has positive pooled TEST net utility versus P0",
                "Selected LVI-logit has positive pooled TEST resolution difference versus P0",
                "Selected LVI-logit has positive pooled TEST net utility versus matched RANDOM",
                "Selected LVI-logit has positive pooled TEST net utility versus the DEV-selected scalar logit trigger",
            ],
            "rule": (
                "Test each one-sided hypothesis at alpha=.05 only if every preceding hypothesis "
                "rejects. Stop at the first failure. This fixed hierarchy controls family-wise error."
            ),
            "ces_secondary_family": (
                "Holm-adjust the ten model-specific CES-SUP/CES-UNSUP versus P0 comparisons. "
                "All other per-model/feature analyses are labeled exploratory."
            ),
            "effect_sizes_and_intervals_always_reported": True,
        },
        "stability_diagnostics_on_actual_fit_dev": [
            "CES ECDF and score change under 5/10/20/30/40-task subsampling",
            "task-cluster bootstrap of reference quantiles and DEV thresholds",
            "leave-one-repository-out reference and policy refits",
            "selection frequency for every candidate threshold and feature set",
            "ridge coefficient sign/rank stability and out-of-fold prediction correlation",
            "faithful-reference task, packet, token, action-type, and length coverage",
            "F(max)=1, F(max)>=.99, ties, and CES/sqrt(F(mean)) saturation",
        ],
        "simulation_assumptions": {
            "purpose": "Sensitivity analysis only; not observed evidence and not a power guarantee.",
            "seed": SIMULATION_SEED,
            "trials_per_power_scenario": trials,
            "test_repo_sizes": repo_sizes,
            "model_logit_offsets": list(MODEL_LOGIT_OFFSETS),
            "repo_random_effect_sd": 0.35,
            "task_random_effect_sd": 0.50,
            "fixed_trigger_rate": 0.20,
            "paired_transition": (
                "Triggered baseline failures recover with the stated recovery probability; "
                "triggered baseline successes fail with the stated harm probability."
            ),
        },
        "power_sensitivity": power,
        "synthetic_reference_size_stability": reference,
        "synthetic_dev_threshold_stability": thresholds,
        "interpretation_limits": [
            "A large token count cannot repair a small independent-task count.",
            "Power depends strongly on recoverability, harm, triggering rate, baseline competence, and repository correlation.",
            "The 70-task pooled analysis can detect moderate consistent uplift more readily than small model-specific uplift.",
            "If ALWAYS has no positive ceiling or FIT has too few positive-uplift tasks, the controller question is not identified and TEST must not be opened.",
        ],
        "runtime": {"python": platform.python_version(), "platform": platform.platform()},
    }
    design["artifact_sha256"] = object_sha256(design)
    return design


def validate_design(design: Mapping[str, object]) -> None:
    payload = dict(design)
    claimed = payload.pop("artifact_sha256")
    if object_sha256(payload) != claimed:
        raise ValueError("Statistical-design artifact hash mismatch")
    if design["observed_model_or_policy_results"] is not False:
        raise ValueError("Design simulation cannot be labeled observed evidence")
    units = design["independent_units"]
    if (units["fit_tasks_per_model"], units["dev_tasks_per_model"], units["test_tasks_per_model"]) != (40, 20, 70):
        raise ValueError("Unexpected independent-task design")
    if design["harm_and_intervention_budgets"]["maximum_interventions_per_episode"] != 1:
        raise ValueError("Online design currently assumes one intervention per episode")


def save_json(path: Path, payload: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--trials", type=int, default=300)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        design = json.loads(args.output.read_text())
        validate_design(design)
    else:
        manifest = json.loads(args.manifest.read_text())
        design = build_design(manifest, trials=args.trials)
        validate_design(design)
        save_json(args.output, design)
    print(
        json.dumps(
            {
                "path": str(args.output.resolve()),
                "status": design["status"],
                "artifact_sha256": design["artifact_sha256"],
                "power_scenarios": len(design["power_sensitivity"]["scenario_grid"]),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
