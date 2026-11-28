"""FIT-only calibration-size diagnostics for the expanded CES reference."""

from __future__ import annotations

from collections import defaultdict
import hashlib
import math
import random
from typing import Any, Mapping, Sequence

from ...calibration.pipeline import canonical_ces, empirical_quantile
from ..literature_controllers.metrics import spearman_correlation


SIZES = (10, 20, 30, 45, 60, 75, 90)
REPLICATES = 100
SEED = 20261127


def _allocation(capacities: Mapping[str, int], size: int) -> dict[str, int]:
    repositories = sorted(capacities)
    total = sum(capacities.values())
    if not repositories or not 0 < size <= total:
        raise ValueError("invalid calibration-size allocation")
    allocation = {repo: int(size >= len(repositories)) for repo in repositories}
    ideals = {repo: size * capacities[repo] / total for repo in repositories}
    while sum(allocation.values()) < size:
        eligible = [
            repo for repo in repositories if allocation[repo] < capacities[repo]
        ]
        selected = max(
            eligible,
            key=lambda repo: (
                ideals[repo] - allocation[repo],
                capacities[repo] - allocation[repo],
                repo,
            ),
        )
        allocation[selected] += 1
    return allocation


def _sample_ids(
    records: Sequence[Mapping[str, Any]], *, size: int, namespace: str
) -> list[str]:
    by_repo: dict[str, list[str]] = defaultdict(list)
    for record in records:
        by_repo[str(record["repo"])].append(str(record["task_id"]))
    allocation = _allocation(
        {repo: len(task_ids) for repo, task_ids in by_repo.items()}, size
    )
    selected: list[str] = []
    for repo in sorted(by_repo):
        seed = int.from_bytes(
            hashlib.sha256(f"{SEED}|{namespace}|{repo}".encode()).digest()[:8],
            "big",
        )
        ordered = sorted(by_repo[repo])
        random.Random(seed).shuffle(ordered)
        selected.extend(ordered[: allocation[repo]])
    if len(selected) != size or len(set(selected)) != size:
        raise AssertionError("stratified calibration sample has wrong cardinality")
    return sorted(selected)


def _ks(left: Sequence[float], right: Sequence[float]) -> float:
    a = sorted(float(value) for value in left)
    b = sorted(float(value) for value in right)
    points = sorted(set(a) | set(b))
    left_index = 0
    right_index = 0
    distance = 0.0
    for point in points:
        while left_index < len(a) and a[left_index] <= point:
            left_index += 1
        while right_index < len(b) and b[right_index] <= point:
            right_index += 1
        distance = max(
            distance,
            abs(left_index / len(a) - right_index / len(b)),
        )
    return distance


def _summary(values: Sequence[float]) -> dict[str, float | int]:
    clean = [float(value) for value in values]
    return {
        "replicate_count": len(clean),
        "mean": math.fsum(clean) / len(clean),
        "p05": empirical_quantile(clean, 0.05),
        "median": empirical_quantile(clean, 0.50),
        "p95": empirical_quantile(clean, 0.95),
        "minimum": min(clean),
        "maximum": max(clean),
    }


def _jaccard(left: set[str], right: set[str]) -> float:
    union = left | right
    return 1.0 if not union else len(left & right) / len(union)


def ces_calibration_size_analysis(
    records: Sequence[Mapping[str, Any]], *, model_key: str
) -> dict[str, Any]:
    """Measure reference and score stability without opening DEV or TEST."""

    by_id = {str(record["task_id"]): record for record in records}
    if len(by_id) != len(records) or len(records) != 90:
        raise ValueError("calibration-size analysis requires 90 unique FIT issues")
    full_tokens = sorted(
        float(value) for record in records for value in record["entropy_trace"]
    )
    full_scores = {
        task_id: float(canonical_ces(record["entropy_trace"], full_tokens)["ces"])
        for task_id, record in by_id.items()
    }
    points: dict[str, Any] = {}
    for size in SIZES:
        repeats = 1 if size == len(records) else REPLICATES
        ks_values: list[float] = []
        correlations: list[float] = []
        mean_absolute_differences: list[float] = []
        token_counts: list[float] = []
        jaccards: dict[str, list[float]] = {"0.75": [], "0.9": []}
        for replicate in range(repeats):
            ids = _sample_ids(
                records,
                size=size,
                namespace=f"{model_key}|size={size}|replicate={replicate}",
            )
            tokens = sorted(
                float(value)
                for task_id in ids
                for value in by_id[task_id]["entropy_trace"]
            )
            subset_scores = {
                task_id: float(
                    canonical_ces(record["entropy_trace"], tokens)["ces"]
                )
                for task_id, record in by_id.items()
            }
            ordered_ids = sorted(by_id)
            subset_values = [subset_scores[task_id] for task_id in ordered_ids]
            full_values = [full_scores[task_id] for task_id in ordered_ids]
            correlation = spearman_correlation(subset_values, full_values)
            if correlation is None:
                raise ValueError("CES calibration-size correlation is undefined")
            correlations.append(correlation)
            mean_absolute_differences.append(
                math.fsum(
                    abs(subset_scores[task_id] - full_scores[task_id])
                    for task_id in ordered_ids
                )
                / len(ordered_ids)
            )
            ks_values.append(_ks(tokens, full_tokens))
            token_counts.append(float(len(tokens)))
            for quantile in (0.75, 0.90):
                subset_threshold = empirical_quantile(subset_values, quantile)
                full_threshold = empirical_quantile(full_values, quantile)
                subset_trigger = {
                    task_id
                    for task_id, score in subset_scores.items()
                    if score > subset_threshold
                }
                full_trigger = {
                    task_id
                    for task_id, score in full_scores.items()
                    if score > full_threshold
                }
                jaccards[str(quantile)].append(
                    _jaccard(subset_trigger, full_trigger)
                )
        points[str(size)] = {
            "issue_count": size,
            "replicate_count": repeats,
            "reference_token_count": _summary(token_counts),
            "token_ecdf_ks_distance_to_full": _summary(ks_values),
            "all_fit_score_spearman_with_full_reference": _summary(correlations),
            "all_fit_score_mean_absolute_difference": _summary(
                mean_absolute_differences
            ),
            "trigger_set_jaccard": {
                quantile: _summary(values) for quantile, values in jaccards.items()
            },
        }
    return {
        "scientific_status": "FIT-only numerical stability diagnostic",
        "selection_or_test_authorization_permitted": False,
        "sampling": "repository-stratified issue subsampling without replacement",
        "replicates_per_nonfull_size": REPLICATES,
        "seed": SEED,
        "full_issue_count": len(records),
        "full_reference_token_count": len(full_tokens),
        "points": points,
    }
