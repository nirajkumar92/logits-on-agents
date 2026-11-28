"""Typed pre-inspection probabilities for the unified factual-acquisition FIT.

The decomposition is deliberately small and auditable:

``P(read file j) = P(need evidence) * P(file j | read)``.

The need probability is obtained from two A/B label-swapped native-logit
scores.  The source distribution is the already label-balanced five-file
decision.  The combined six-way distribution is derived from those two
factors, so it requires no unvalidated sixth completion label.
"""

from __future__ import annotations

import math
from typing import Any, Mapping

from ..core.artifacts import object_sha256


NEED_SYSTEM = """Decide whether repository evidence is needed before making the
final file decision. Return exactly the requested option label and nothing else."""


def _messages(
    problem: str,
    menu: Mapping[str, Any],
    initial_note: str,
    label_to_meaning: Mapping[str, str],
) -> list[dict[str, str]]:
    paths = "\n".join(f"- {row['path']}" for row in menu["candidates"])
    options = "\n".join(
        f"{label}: {meaning}" for label, meaning in label_to_meaning.items()
    )
    return [
        {"role": "system", "content": NEED_SYSTEM},
        {
            "role": "user",
            "content": (
                f"Public issue:\n{problem.strip()}\n\n"
                f"Candidate files:\n{paths}\n\n"
                f"Current decision note:\n{initial_note.strip()}\n\n"
                f"Options:\n{options}\n\nReturn exactly A or B."
            ),
        },
    ]


def _score_need(model: Any, problem: str, menu: Mapping[str, Any], note: str) -> dict[str, Any]:
    meanings = ("inspect_repository_evidence", "commit_without_inspection")
    log_sums = {meaning: 0.0 for meaning in meanings}
    receipts: list[dict[str, Any]] = []
    for shift in range(2):
        mapping = {
            "A": meanings[shift],
            "B": meanings[(shift + 1) % 2],
        }
        messages = _messages(problem, menu, note, mapping)
        scored = model.score_completions(messages, {"A": "A", "B": "B"})
        probabilities = scored["normalized_sequence_probabilities"]
        logprobs = scored["normalized_sequence_logprobs"]
        details = scored["details"]
        if set(probabilities) != {"A", "B"} or set(logprobs) != {"A", "B"}:
            raise ValueError("typed need score does not contain exactly A/B")
        for label in ("A", "B"):
            detail = details[label]
            if (
                detail.get("token_count") != 1
                or len(detail.get("token_ids", [])) != 1
                or detail.get("tokenization", {}).get(
                    "contextual_prompt_prefix_exact"
                )
                is not True
            ):
                raise ValueError("typed need labels must be exact single tokens")
            value = float(logprobs[label])
            if not math.isfinite(value):
                raise ValueError("typed need score contains a nonfinite log-probability")
            log_sums[mapping[label]] += value
        receipts.append(
            {
                "shift": shift,
                "label_to_meaning": mapping,
                "prompt_sha256": scored.get("prompt_sha256"),
                "prompt_token_count": scored.get("prompt_token_count"),
                "raw_label_probabilities": {
                    label: float(probabilities[label]) for label in ("A", "B")
                },
                "raw_label_logprobs": {
                    label: float(logprobs[label]) for label in ("A", "B")
                },
                "completion_token_ids": {
                    label: list(details[label]["token_ids"]) for label in ("A", "B")
                },
            }
        )
    means = {meaning: total / 2 for meaning, total in log_sums.items()}
    maximum = max(means.values())
    weights = {meaning: math.exp(value - maximum) for meaning, value in means.items()}
    denominator = math.fsum(weights.values())
    probabilities = {meaning: value / denominator for meaning, value in weights.items()}
    entropy = -math.fsum(
        probability * math.log(probability)
        for probability in probabilities.values()
        if probability > 0
    )
    return {
        "probability_need_evidence": probabilities["inspect_repository_evidence"],
        "probability_commit_now": probabilities["commit_without_inspection"],
        "entropy_nats": entropy,
        "mean_mapped_logprob": means,
        "pooling_rule": "two label-swapped A/B scores with mean-log pooling",
        "rotation_receipts": receipts,
        "valid_primary_use": True,
        "metric_scope": "pre-inspection need for repository evidence",
    }


def typed_need_source_decisions(
    model: Any,
    problem: str,
    menu: Mapping[str, Any],
    *,
    initial_note: str,
    source_decision: Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    """Return need, conditional source, and derived joint stop/read probabilities."""

    paths = [str(row["path"]) for row in menu["candidates"]]
    source_probabilities = {
        str(path): float(value)
        for path, value in source_decision["path_probabilities"].items()
    }
    if set(source_probabilities) != set(paths):
        raise ValueError("typed source distribution does not cover the public menu")
    if abs(math.fsum(source_probabilities.values()) - 1.0) > 1e-8:
        raise ValueError("typed source probabilities do not sum to one")
    need = _score_need(model, problem, menu, initial_note)
    p_read = float(need["probability_need_evidence"])
    p_stop = float(need["probability_commit_now"])
    combined = {"STOP": p_stop}
    combined.update({path: p_read * value for path, value in source_probabilities.items()})
    if abs(math.fsum(combined.values()) - 1.0) > 1e-8:
        raise AssertionError("typed combined probabilities do not sum to one")
    ordered = sorted(combined, key=lambda key: (-combined[key], key))
    return {
        "need_decision": need,
        "source_decision": {
            "conditional_on_read_path_probabilities": source_probabilities,
            "choice_path": source_decision["choice_path"],
            "source_decision_artifact_sha256": object_sha256(dict(source_decision)),
            "valid_primary_use": True,
        },
        "combined_stop_read_decision": {
            "action_probabilities": combined,
            "choice": ordered[0],
            "probability_stop": p_stop,
            "probability_read_any": p_read,
            "factorization": "P(read_file_j)=P(read_any)*P(file_j|read_any)",
            "derived_without_unvalidated_sixth_completion_label": True,
            "valid_primary_use": True,
        },
    }
