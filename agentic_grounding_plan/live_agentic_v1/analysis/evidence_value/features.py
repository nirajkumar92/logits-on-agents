"""Features derived from saved action distributions.

All feature names state when the signal is available.  ``pre_*`` features are
available before reading a file.  ``post_real_*`` features require the real
file excerpt.  ``paired_*`` features additionally require the exact-token
neutral scoring pass and isolate the change attributable to excerpt content.
"""

from __future__ import annotations

import math
from typing import Any, Mapping


EPSILON = 1e-15

PRE_ACTION_FEATURES = (
    "pre_entropy_normalized",
    "pre_inverse_max_probability",
    "pre_inverse_margin",
)

POST_REAL_FEATURES = (
    "post_real_entropy_normalized",
    "post_real_inverse_max_probability",
    "post_real_inverse_margin",
    "post_real_entropy_change_from_pre",
    "post_real_max_probability_change_from_pre",
    "post_real_initial_choice_log_support",
    "post_real_choice_changed_from_pre",
)

PAIRED_CONTRAST_FEATURES = (
    "paired_entropy_reduction",
    "paired_max_probability_gain",
    "paired_margin_gain",
    "paired_js_divergence",
    "paired_total_variation",
    "paired_initial_choice_log_support",
    "paired_real_choice_log_support",
    "paired_real_choice_margin_gain",
)

SWITCH_LVE_FEATURES = ("paired_switch_log_odds_gain",)

COMBINED_LOGIT_FEATURES = (
    PRE_ACTION_FEATURES + POST_REAL_FEATURES + PAIRED_CONTRAST_FEATURES
)


def _finite(value: Any, *, name: str) -> float:
    try:
        numeric = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} is not numeric") from exc
    if not math.isfinite(numeric):
        raise ValueError(f"{name} is non-finite")
    return numeric


def _distribution(decision: Mapping[str, Any], *, name: str) -> dict[str, float]:
    raw = decision.get("path_probabilities")
    if not isinstance(raw, Mapping) or len(raw) < 2:
        raise ValueError(f"{name} has no action distribution")
    probabilities = {
        str(path): _finite(value, name=f"{name} probability")
        for path, value in raw.items()
    }
    if any(value <= 0.0 for value in probabilities.values()):
        raise ValueError(f"{name} probabilities must be strictly positive")
    if abs(math.fsum(probabilities.values()) - 1.0) > 1e-8:
        raise ValueError(f"{name} probabilities do not sum to one")
    choice = str(decision.get("choice_path", ""))
    if choice not in probabilities:
        raise ValueError(f"{name} choice is outside its action support")
    return probabilities


def _entropy(probabilities: Mapping[str, float]) -> float:
    return -math.fsum(value * math.log(value) for value in probabilities.values())


def _max_probability(probabilities: Mapping[str, float]) -> float:
    return max(probabilities.values())


def _margin(probabilities: Mapping[str, float]) -> float:
    ordered = sorted(probabilities.values(), reverse=True)
    return ordered[0] - ordered[1]


def _js_divergence(
    left: Mapping[str, float], right: Mapping[str, float]
) -> float:
    mixture = {path: 0.5 * (left[path] + right[path]) for path in left}
    return 0.5 * math.fsum(
        left[path] * math.log(left[path] / mixture[path]) for path in left
    ) + 0.5 * math.fsum(
        right[path] * math.log(right[path] / mixture[path]) for path in right
    )


def _choice_log_margin(probabilities: Mapping[str, float], choice: str) -> float:
    competitor = max(value for path, value in probabilities.items() if path != choice)
    return math.log(probabilities[choice]) - math.log(competitor)


def distribution_features(
    initial: Mapping[str, Any],
    real: Mapping[str, Any],
    neutral: Mapping[str, Any],
    *,
    inspected_path: str | None = None,
) -> dict[str, float]:
    """Extract causally timed features from one saved evidence comparison."""

    pre = _distribution(initial, name="initial decision")
    post_real = _distribution(real, name="real-evidence decision")
    post_neutral = _distribution(neutral, name="neutral-control decision")
    if set(pre) != set(post_real) or set(pre) != set(post_neutral):
        raise ValueError("initial, real, and neutral action supports differ")

    pre_choice = str(initial["choice_path"])
    real_choice = str(real["choice_path"])
    neutral_choice = str(neutral["choice_path"])
    action_count = len(pre)
    pre_entropy = _entropy(pre)
    real_entropy = _entropy(post_real)
    neutral_entropy = _entropy(post_neutral)
    pre_max = _max_probability(pre)
    real_max = _max_probability(post_real)
    neutral_max = _max_probability(post_neutral)
    pre_margin = _margin(pre)
    real_margin = _margin(post_real)
    neutral_margin = _margin(post_neutral)

    features = {
        "pre_entropy_normalized": pre_entropy / math.log(action_count),
        "pre_inverse_max_probability": 1.0 - pre_max,
        "pre_inverse_margin": 1.0 - pre_margin,
        "post_real_entropy_normalized": real_entropy / math.log(action_count),
        "post_real_inverse_max_probability": 1.0 - real_max,
        "post_real_inverse_margin": 1.0 - real_margin,
        "post_real_entropy_change_from_pre": real_entropy - pre_entropy,
        "post_real_max_probability_change_from_pre": real_max - pre_max,
        "post_real_initial_choice_log_support": math.log(
            post_real[pre_choice] / pre[pre_choice]
        ),
        "post_real_choice_changed_from_pre": float(real_choice != pre_choice),
        # Positive means the real excerpt made the action distribution sharper
        # than an otherwise identical neutral-token prompt.
        "paired_entropy_reduction": neutral_entropy - real_entropy,
        "paired_max_probability_gain": real_max - neutral_max,
        "paired_margin_gain": real_margin - neutral_margin,
        "paired_js_divergence": _js_divergence(post_real, post_neutral),
        "paired_total_variation": 0.5
        * math.fsum(abs(post_real[path] - post_neutral[path]) for path in pre),
        "paired_initial_choice_log_support": math.log(
            post_real[pre_choice] / post_neutral[pre_choice]
        ),
        "paired_real_choice_log_support": math.log(
            post_real[real_choice] / post_neutral[real_choice]
        ),
        "paired_real_choice_margin_gain": (
            _choice_log_margin(post_real, real_choice)
            - _choice_log_margin(post_neutral, real_choice)
        ),
        "diagnostic_real_neutral_choice_agreement": float(
            real_choice == neutral_choice
        ),
    }
    if real_choice == pre_choice:
        features.update(
            {
                "post_real_switch_log_odds": 0.0,
                "paired_switch_log_odds_gain": 0.0,
                "diagnostic_content_specific_switch": 0.0,
            }
        )
    else:
        post_switch = math.log(post_real[real_choice] / post_real[pre_choice])
        neutral_switch = math.log(
            post_neutral[real_choice] / post_neutral[pre_choice]
        )
        features.update(
            {
                "post_real_switch_log_odds": post_switch,
                "paired_switch_log_odds_gain": post_switch - neutral_switch,
                "diagnostic_content_specific_switch": float(
                    neutral_choice == pre_choice
                ),
            }
        )
    if inspected_path is not None:
        if inspected_path not in pre:
            raise ValueError("inspected path is outside the action support")
        features.update(
            {
                "pre_inspected_path_probability": pre[inspected_path],
                "paired_inspected_path_log_support": math.log(
                    post_real[inspected_path] / post_neutral[inspected_path]
                ),
                "post_real_inspected_path_log_support": math.log(
                    post_real[inspected_path] / pre[inspected_path]
                ),
            }
        )
    if any(not math.isfinite(value) for value in features.values()):
        raise ValueError("derived evidence-value feature is non-finite")
    return features
