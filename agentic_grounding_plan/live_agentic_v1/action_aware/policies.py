"""Frozen, label-free acquisition policies for action-aware LCPL branches."""

from __future__ import annotations

import hashlib
import math
from typing import Any, Mapping


def _ranked_paths(initial_decision: Mapping[str, Any]) -> list[str]:
    probabilities = {
        str(path): float(value)
        for path, value in initial_decision["path_probabilities"].items()
    }
    if len(probabilities) != 5 or any(
        not math.isfinite(value) or value < 0 for value in probabilities.values()
    ):
        raise ValueError("initial decision must contain five finite path probabilities")
    return sorted(probabilities, key=lambda path: (-probabilities[path], path))


def frozen_policy_paths(
    initial_decision: Mapping[str, Any],
    *,
    task_id: str,
    model_key: str,
    random_seed: int = 20261123,
) -> dict[str, str]:
    """Choose inspection targets without labels or branch outcomes.

    ``top1`` reproduces the old selected-file policy. ``runner_up`` is the
    simplest logit-aware alternative: inspect the strongest competing
    hypothesis. ``least_likely`` is a negative control. ``hash_random`` is a
    deterministic, outcome-blind random baseline.
    """

    ranked = _ranked_paths(initial_decision)
    material = f"{random_seed}|{task_id}|{model_key}".encode()
    random_index = int.from_bytes(hashlib.sha256(material).digest()[:8], "big") % len(
        ranked
    )
    return {
        "top1_selected_file": ranked[0],
        "runner_up_logit": ranked[1],
        "least_likely_logit_control": ranked[-1],
        "hash_random": ranked[random_index],
    }
