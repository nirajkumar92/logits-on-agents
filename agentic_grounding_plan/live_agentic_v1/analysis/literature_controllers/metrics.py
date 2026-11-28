"""Numerically small, paper-traceable uncertainty metrics.

Only quantities recoverable from the persisted native token traces are
implemented here.  In particular, no hidden-state, attention, or stochastic
multi-sample proxy is silently substituted for a published method that needs
those data.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence


TARG_PREFIX_TOKENS = 20
TARG_MARGIN_BETA = 3.0
KNOWNO_ALPHA = 0.10


def _finite(value: Any, *, name: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} is not numeric") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} is non-finite")
    return result


def _mean(values: Sequence[float]) -> float:
    if not values:
        raise ValueError("cannot average an empty sequence")
    return math.fsum(values) / len(values)


def _token_trace(note: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    trace = note.get("token_trace")
    if not isinstance(trace, list) or not trace:
        raise ValueError("note has no persisted token trace")
    if any(not isinstance(token, Mapping) for token in trace):
        raise ValueError("token trace contains a non-mapping entry")
    return list(trace)


def targ_prefix_metrics(
    note: Mapping[str, Any],
    *,
    prefix_tokens: int = TARG_PREFIX_TOKENS,
    beta: float = TARG_MARGIN_BETA,
) -> dict[str, float | int | bool]:
    """Adapt TARG's entropy and logit-margin gates to a decision-note prefix.

    TARG uses exactly ``k`` draft tokens.  Existing runs may terminate their
    structured note before ``k``; therefore this function uses the first
    ``min(k, generated_length)`` tokens and records whether the requested
    prefix was complete.  The distinction is surfaced in the study artifact.
    """

    if prefix_tokens <= 0 or beta <= 0.0:
        raise ValueError("TARG prefix length and beta must be positive")
    trace = _token_trace(note)
    prefix = trace[:prefix_tokens]
    entropies = [
        _finite(token.get("full_vocab_entropy_nats"), name="token entropy")
        for token in prefix
    ]
    gaps = [
        _finite(token.get("top1_top2_logit_margin"), name="top-1/top-2 logit gap")
        for token in prefix
    ]
    if any(value < 0.0 for value in entropies + gaps):
        raise ValueError("TARG inputs must be non-negative")
    return {
        "entropy": _mean(entropies),
        "margin_uncertainty": _mean([math.exp(-gap / beta) for gap in gaps]),
        "observed_prefix_tokens": len(prefix),
        "requested_prefix_tokens": prefix_tokens,
        "fixed_prefix_complete": len(trace) >= prefix_tokens,
        "beta": beta,
    }


def uala_single_inference_metrics(
    note: Mapping[str, Any],
) -> dict[str, float | int]:
    """Reproduce UALA's five free-form single-inference summaries.

    Following UALA, selected-token log probabilities are softmaxed *across
    token positions* to obtain ``z``.  This is not vocabulary predictive
    entropy.  Normalised Product and Log-sum are algebraically identical when
    evaluated in log space, as they are in the source paper's experiments.
    """

    trace = _token_trace(note)
    logps = [
        _finite(token.get("selected_token_logprob"), name="selected-token logprob")
        for token in trace
    ]
    maximum = max(logps)
    log_normalizer = maximum + math.log(
        math.fsum(math.exp(value - maximum) for value in logps)
    )
    log_z = [value - log_normalizer for value in logps]
    z = [math.exp(value) for value in log_z]
    if abs(math.fsum(z) - 1.0) > 1e-10:
        raise AssertionError("UALA position softmax does not sum to one")
    normalized_product = -_mean(log_z)
    return {
        "minimum": -min(log_z),
        "average": -math.log(_mean(z)),
        "normalized_product": normalized_product,
        "log_sum": -_mean(log_z),
        "entropy": -math.fsum(probability * log_probability for probability, log_probability in zip(z, log_z)),
        "token_count": len(trace),
    }


def flare_min_token_probability_uncertainty(note: Mapping[str, Any]) -> float:
    """FLARE-style uncertainty: negative log of the least likely emitted token."""

    trace = _token_trace(note)
    return max(
        _finite(token.get("selected_token_nll"), name="selected-token NLL")
        for token in trace
    )


def action_space_metrics(decision: Mapping[str, Any]) -> dict[str, float]:
    """Return EGB-style action entropy and a TARG link on the action gap."""

    probabilities_raw = decision.get("path_probabilities")
    if not isinstance(probabilities_raw, Mapping) or len(probabilities_raw) < 2:
        raise ValueError("decision lacks an action distribution")
    probabilities = sorted(
        (
            _finite(value, name="action probability")
            for value in probabilities_raw.values()
        ),
        reverse=True,
    )
    if any(value <= 0.0 for value in probabilities):
        raise ValueError("action probabilities must be positive")
    if abs(math.fsum(probabilities) - 1.0) > 1e-8:
        raise ValueError("action probabilities do not sum to one")
    entropy = -math.fsum(value * math.log(value) for value in probabilities)
    logit_gap = math.log(probabilities[0]) - math.log(probabilities[1])
    return {
        "entropy_nats": entropy,
        "entropy_normalized": entropy / math.log(len(probabilities)),
        "top1_top2_probability_margin": probabilities[0] - probabilities[1],
        "top1_top2_logit_gap": logit_gap,
        "margin_uncertainty_beta3": math.exp(-logit_gap / TARG_MARGIN_BETA),
        "max_probability": probabilities[0],
    }


def conformal_quantile(
    nonconformity_scores: Sequence[float], *, alpha: float = KNOWNO_ALPHA
) -> dict[str, float | int]:
    """Split-conformal quantile used by KnowNo.

    The selected order statistic is
    ``ceil((N + 1) * (1 - alpha))``, clipped to the largest calibration score.
    """

    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie strictly between zero and one")
    scores = sorted(
        _finite(value, name="nonconformity score")
        for value in nonconformity_scores
    )
    if not scores or any(not 0.0 <= value <= 1.0 for value in scores):
        raise ValueError("nonconformity scores must be a nonempty subset of [0,1]")
    one_based = math.ceil((len(scores) + 1) * (1.0 - alpha))
    index = min(len(scores), one_based) - 1
    return {
        "qhat": scores[index],
        "threshold_probability": 1.0 - scores[index],
        "order_statistic_one_based": index + 1,
        "calibration_count": len(scores),
        "alpha": alpha,
        "nominal_coverage": 1.0 - alpha,
    }


def know_no_prediction_set(
    probabilities: Mapping[str, Any], *, qhat: float
) -> tuple[str, ...]:
    threshold = 1.0 - _finite(qhat, name="KnowNo qhat")
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("KnowNo threshold is outside [0,1]")
    clean = {
        str(label): _finite(value, name="candidate probability")
        for label, value in probabilities.items()
    }
    if not clean or any(not 0.0 <= value <= 1.0 for value in clean.values()):
        raise ValueError("candidate probabilities are invalid")
    if abs(math.fsum(clean.values()) - 1.0) > 1e-8:
        raise ValueError("candidate probabilities do not sum to one")
    return tuple(sorted(label for label, value in clean.items() if value >= threshold))


def roc_auc(labels: Sequence[int | bool], scores: Sequence[float]) -> float | None:
    """Tie-aware binary ROC AUC without an external statistics dependency."""

    if len(labels) != len(scores) or not labels:
        raise ValueError("AUC inputs must be nonempty and aligned")
    positive = [
        _finite(score, name="AUC score")
        for label, score in zip(labels, scores)
        if bool(label)
    ]
    negative = [
        _finite(score, name="AUC score")
        for label, score in zip(labels, scores)
        if not bool(label)
    ]
    if not positive or not negative:
        return None
    wins = 0.0
    for left in positive:
        for right in negative:
            wins += 1.0 if left > right else 0.5 if left == right else 0.0
    return wins / (len(positive) * len(negative))


def _average_ranks(values: Sequence[float]) -> list[float]:
    indexed = sorted(enumerate(values), key=lambda item: item[1])
    ranks = [0.0] * len(values)
    start = 0
    while start < len(indexed):
        end = start + 1
        while end < len(indexed) and indexed[end][1] == indexed[start][1]:
            end += 1
        average = 0.5 * ((start + 1) + end)
        for offset in range(start, end):
            ranks[indexed[offset][0]] = average
        start = end
    return ranks


def _pearson(left: Sequence[float], right: Sequence[float]) -> float | None:
    if len(left) != len(right) or len(left) < 2:
        raise ValueError("correlation inputs must be aligned and contain two values")
    left_mean = _mean(left)
    right_mean = _mean(right)
    left_ss = math.fsum((value - left_mean) ** 2 for value in left)
    right_ss = math.fsum((value - right_mean) ** 2 for value in right)
    if left_ss == 0.0 or right_ss == 0.0:
        return None
    covariance = math.fsum(
        (x - left_mean) * (y - right_mean) for x, y in zip(left, right)
    )
    return covariance / math.sqrt(left_ss * right_ss)


def spearman_correlation(
    left: Sequence[float], right: Sequence[float]
) -> float | None:
    clean_left = [_finite(value, name="Spearman value") for value in left]
    clean_right = [_finite(value, name="Spearman value") for value in right]
    return _pearson(_average_ranks(clean_left), _average_ranks(clean_right))
