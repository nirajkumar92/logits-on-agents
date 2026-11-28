"""Auditable logit features, canonical CES, and value-based calibration.

This module deliberately separates three operations that must not share data:

1. FIT constructs model/regime-specific token reference CDFs and fits a value
   monitor.
2. DEV chooses a strict ``score > threshold`` intervention policy under frozen
   intervention and harm budgets.
3. TEST only applies the sealed artifacts.

Canonical CES follows the original construction: one inclusive empirical CDF
of reference *token* entropies transforms both the sequence mean and maximum,
and the two ranks are combined by their geometric mean.  The score is a rank
statistic, not a probability of error or an intervention-value estimate.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np


SCHEMA_VERSION = "live-agentic-logit-calibration-v1"

# These fields bind a calibration artifact to the exact probability regime.
# A caller may add more fields, but none of these may be omitted.
REQUIRED_MODEL_PROVENANCE = (
    "model_id",
    "revision",
    "weights_sha256",
    "quantization",
    "runtime",
    "prompt_template_sha256",
    "action_grammar",
    "decoding",
    "entropy_convention",
)

DEFAULT_LOGIT_FEATURES = (
    "ces_supervised",
    "ces_unsupervised",
    "entropy_mean",
    "entropy_max",
    "entropy_q90",
    "selected_nll_mean",
    "selected_nll_max",
    "selected_nll_q90",
    "top1_probability_mean",
    "top1_probability_min",
    "top1_top2_margin_mean",
    "top1_top2_margin_min",
)

# Length is useful as a nuisance/control variable but is not itself a logit
# signal.  Keep it out of the default logit-only monitor.
OPTIONAL_CONTROL_FEATURES = ("token_length",)


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical_bytes(value)).hexdigest()


def _finite_number(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be numeric, not boolean")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _quantile(values: Sequence[float], q: float) -> float:
    """Linear quantile with an explicit, version-independent definition."""
    if not values or not 0 <= q <= 1:
        raise ValueError("a nonempty sequence and q in [0,1] are required")
    ordered = sorted(float(value) for value in values)
    position = (len(ordered) - 1) * q
    lower, upper = math.floor(position), math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] + fraction * (ordered[upper] - ordered[lower])


def _span_tokens(
    tokens: Sequence[Mapping[str, Any]], token_indices: Iterable[int]
) -> list[Mapping[str, Any]]:
    requested = list(token_indices)
    if not requested:
        raise ValueError("fixed span_token_indices must be nonempty")
    if len(requested) != len(set(requested)):
        raise ValueError("fixed span_token_indices contain duplicates")
    by_index: dict[int, Mapping[str, Any]] = {}
    for position, token in enumerate(tokens, 1):
        index = token.get("index", position)
        if isinstance(index, bool) or not isinstance(index, int):
            raise ValueError("token index must be an integer")
        if index in by_index:
            raise ValueError(f"duplicate token index {index}")
        by_index[index] = token
    missing = sorted(set(requested) - set(by_index))
    if missing:
        raise ValueError(f"fixed span references missing token indices: {missing}")
    # Preserve generation order rather than the order supplied by the caller.
    selected = [token for index, token in by_index.items() if index in set(requested)]
    selected = [token for token in selected if not token.get("eos", False)]
    if not selected:
        raise ValueError("fixed span has no non-EOS tokens")
    return selected


def _top1_probability(token: Mapping[str, Any]) -> float | None:
    if "top1_probability" in token:
        value = _finite_number(token["top1_probability"], "top1_probability")
    elif "top1_logprob" in token:
        value = math.exp(_finite_number(token["top1_logprob"], "top1_logprob"))
    elif "max_token_logprob" in token:
        value = math.exp(_finite_number(token["max_token_logprob"], "max_token_logprob"))
    else:
        return None
    if not 0 <= value <= 1 + 1e-7:
        raise ValueError("top1 probability must lie in [0,1]")
    return min(1.0, value)


def _top1_top2_margin(token: Mapping[str, Any]) -> float | None:
    if "top1_top2_probability_margin" in token:
        margin = _finite_number(
            token["top1_top2_probability_margin"], "top1_top2_probability_margin"
        )
    elif "top1_top2_margin" in token:
        margin = _finite_number(token["top1_top2_margin"], "top1_top2_margin")
    elif "top1_probability" in token and "top2_probability" in token:
        first = _finite_number(token["top1_probability"], "top1_probability")
        second = _finite_number(token["top2_probability"], "top2_probability")
        margin = first - second
    elif "top1_logprob" in token and "top2_logprob" in token:
        first = math.exp(_finite_number(token["top1_logprob"], "top1_logprob"))
        second = math.exp(_finite_number(token["top2_logprob"], "top2_logprob"))
        margin = first - second
    else:
        return None
    if not -1e-7 <= margin <= 1 + 1e-7:
        raise ValueError("top1-top2 probability margin must lie in [0,1]")
    return min(1.0, max(0.0, margin))


def extract_span_features(
    tokens: Sequence[Mapping[str, Any]],
    token_indices: Iterable[int],
    *,
    entropy_key: str = "full_vocab_entropy_nats",
    selected_logprob_key: str = "selected_token_logprob",
) -> dict[str, float]:
    """Extract fixed-span features from native generation token records.

    Optional top-one probability and top-one/top-two margin summaries are
    emitted only when every included token contains the corresponding data.
    Coverage indicators are always emitted so partial runtime records cannot be
    mistaken for complete features.
    """
    selected = _span_tokens(tokens, token_indices)
    entropies, nlls = [], []
    top1_values: list[float] = []
    margin_values: list[float] = []
    for token in selected:
        if entropy_key not in token or selected_logprob_key not in token:
            raise ValueError("every fixed-span token needs entropy and selected logprob")
        entropy = _finite_number(token[entropy_key], entropy_key)
        selected_logprob = _finite_number(token[selected_logprob_key], selected_logprob_key)
        if entropy < -1e-8:
            raise ValueError("entropy cannot be negative")
        if selected_logprob > 1e-7:
            raise ValueError("normalized selected-token log probability cannot exceed zero")
        entropies.append(max(0.0, entropy))
        nlls.append(max(0.0, -selected_logprob))
        top1 = _top1_probability(token)
        margin = _top1_top2_margin(token)
        if top1 is not None:
            top1_values.append(top1)
        if margin is not None:
            margin_values.append(margin)

    result = {
        "entropy_mean": math.fsum(entropies) / len(entropies),
        "entropy_max": max(entropies),
        "entropy_q90": _quantile(entropies, 0.9),
        "selected_nll_mean": math.fsum(nlls) / len(nlls),
        "selected_nll_max": max(nlls),
        "selected_nll_q90": _quantile(nlls, 0.9),
        "token_length": float(len(selected)),
        "top1_probability_coverage": len(top1_values) / len(selected),
        "top1_top2_margin_coverage": len(margin_values) / len(selected),
    }
    if len(top1_values) == len(selected):
        result.update(
            top1_probability_mean=math.fsum(top1_values) / len(top1_values),
            top1_probability_min=min(top1_values),
        )
    if len(margin_values) == len(selected):
        result.update(
            top1_top2_margin_mean=math.fsum(margin_values) / len(margin_values),
            top1_top2_margin_min=min(margin_values),
        )
    return result


def empirical_cdf(reference_sorted: Sequence[float], value: float) -> float:
    """Inclusive empirical CDF, matching the canonical CES ``<=`` rule."""
    if not reference_sorted:
        raise ValueError("CES reference is empty")
    if any(reference_sorted[i] > reference_sorted[i + 1]
           for i in range(len(reference_sorted) - 1)):
        raise ValueError("CES reference must be sorted")
    query = _finite_number(value, "CDF query")
    return bisect_right(reference_sorted, query) / len(reference_sorted)


def ces_from_entropies(
    entropies: Sequence[float], reference_sorted: Sequence[float]
) -> dict[str, float]:
    """Compute canonical CES and expose both calibrated factors."""
    if not entropies:
        raise ValueError("CES needs a nonempty fixed-span entropy sequence")
    values = [_finite_number(value, "entropy") for value in entropies]
    if any(value < -1e-8 for value in values):
        raise ValueError("entropy cannot be negative")
    mean_entropy = math.fsum(values) / len(values)
    max_entropy = max(values)
    mean_cdf = empirical_cdf(reference_sorted, mean_entropy)
    max_cdf = empirical_cdf(reference_sorted, max_entropy)
    return {
        "score": math.sqrt(mean_cdf * max_cdf),
        "mean_cdf": mean_cdf,
        "max_cdf": max_cdf,
        "mean_entropy": mean_entropy,
        "max_entropy": max_entropy,
    }


@dataclass(frozen=True)
class ReferencePool:
    name: str
    values: tuple[float, ...]
    unit_ids: tuple[str, ...]
    family_ids: tuple[str, ...]
    available: bool
    unavailable_reasons: tuple[str, ...]
    membership_rule: str

    def to_dict(self) -> dict[str, Any]:
        values = list(self.values)
        return {
            "name": self.name,
            "reference_entropy_sorted_nats": values,
            "reference_entropy_sha256": _digest(values),
            "unit_ids": list(self.unit_ids),
            "unit_count": len(self.unit_ids),
            "family_ids": list(self.family_ids),
            "family_count": len(self.family_ids),
            "token_count": len(values),
            "available": self.available,
            "unavailable_reasons": list(self.unavailable_reasons),
            "membership_rule": self.membership_rule,
            "pooling": "all fixed-span tokens; sequence-length weighted",
            "cdf_tie_rule": "inclusive <= (bisect_right)",
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ReferencePool":
        values = tuple(
            _finite_number(value, "reference entropy")
            for value in payload["reference_entropy_sorted_nats"]
        )
        if list(values) != sorted(values):
            raise ValueError("reference pool is not sorted")
        if any(value < -1e-8 for value in values):
            raise ValueError("reference entropy cannot be negative")
        if payload.get("reference_entropy_sha256") != _digest(list(values)):
            raise ValueError("reference entropy digest mismatch")
        unit_ids = tuple(str(value) for value in payload["unit_ids"])
        family_ids = tuple(str(value) for value in payload["family_ids"])
        if len(set(unit_ids)) != len(unit_ids) or len(set(family_ids)) != len(family_ids):
            raise ValueError("reference membership IDs must be distinct")
        if (payload.get("unit_count") != len(unit_ids)
                or payload.get("family_count") != len(family_ids)
                or payload.get("token_count") != len(values)):
            raise ValueError("reference membership counts are inconsistent")
        reasons = tuple(str(value) for value in payload["unavailable_reasons"])
        available = bool(payload["available"])
        if available == bool(reasons):
            raise ValueError("reference availability and reasons are inconsistent")
        return cls(
            name=str(payload["name"]),
            values=values,
            unit_ids=unit_ids,
            family_ids=family_ids,
            available=available,
            unavailable_reasons=reasons,
            membership_rule=str(payload["membership_rule"]),
        )


@dataclass(frozen=True)
class ReferenceBundle:
    model_provenance: Mapping[str, Any]
    span_definition: str
    entropy_key: str
    selected_logprob_key: str
    fit_input_sha256: str
    fit_unit_ids: tuple[str, ...]
    supervised: ReferencePool
    unsupervised: ReferencePool
    adequacy_gate: Mapping[str, int]

    def to_dict(self) -> dict[str, Any]:
        body = {
            "schema_version": SCHEMA_VERSION,
            "stage": "FIT",
            "model_provenance": dict(self.model_provenance),
            "model_provenance_sha256": _digest(dict(self.model_provenance)),
            "span_definition": self.span_definition,
            "entropy_key": self.entropy_key,
            "selected_logprob_key": self.selected_logprob_key,
            "fit_input_sha256": self.fit_input_sha256,
            "fit_unit_ids": list(self.fit_unit_ids),
            "supervised": self.supervised.to_dict(),
            "unsupervised": self.unsupervised.to_dict(),
            "adequacy_gate": dict(self.adequacy_gate),
            "scientific_scope": (
                "Availability gates are experimental safeguards, not population-FPR "
                "or report-risk guarantees. CES is not a probability or p-value."
            ),
        }
        return body | {"artifact_sha256": _digest(body)}

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ReferenceBundle":
        body = dict(payload)
        seal = body.pop("artifact_sha256", None)
        if seal != _digest(body):
            raise ValueError("reference bundle seal mismatch")
        if body.get("schema_version") != SCHEMA_VERSION or body.get("stage") != "FIT":
            raise ValueError("unsupported reference bundle schema or stage")
        model_provenance = dict(body["model_provenance"])
        _validate_model_provenance(model_provenance)
        if body.get("model_provenance_sha256") != _digest(model_provenance):
            raise ValueError("model provenance digest mismatch")
        fit_unit_ids = tuple(str(value) for value in body["fit_unit_ids"])
        if len(set(fit_unit_ids)) != len(fit_unit_ids):
            raise ValueError("FIT unit membership contains duplicates")
        supervised = ReferencePool.from_dict(body["supervised"])
        unsupervised = ReferencePool.from_dict(body["unsupervised"])
        if not set(supervised.unit_ids) <= set(unsupervised.unit_ids) <= set(fit_unit_ids):
            raise ValueError("CES reference membership is inconsistent with FIT membership")
        adequacy_gate = {str(key): int(value) for key, value in body["adequacy_gate"].items()}
        if set(adequacy_gate) != {
            "min_reference_units", "min_reference_families", "min_reference_tokens"
        } or any(value < 1 for value in adequacy_gate.values()):
            raise ValueError("reference adequacy gate is invalid")
        return cls(
            model_provenance=model_provenance,
            span_definition=str(body["span_definition"]),
            entropy_key=str(body["entropy_key"]),
            selected_logprob_key=str(body["selected_logprob_key"]),
            fit_input_sha256=str(body["fit_input_sha256"]),
            fit_unit_ids=fit_unit_ids,
            supervised=supervised,
            unsupervised=unsupervised,
            adequacy_gate=adequacy_gate,
        )

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n")
        temporary.replace(path)

    @classmethod
    def read(cls, path: Path) -> "ReferenceBundle":
        return cls.from_dict(json.loads(path.read_text()))


def _validate_model_provenance(model_provenance: Mapping[str, Any]) -> None:
    missing = [key for key in REQUIRED_MODEL_PROVENANCE if key not in model_provenance]
    if missing:
        raise ValueError(f"model provenance is incomplete: {missing}")
    if not all(str(model_provenance[key]).strip() for key in REQUIRED_MODEL_PROVENANCE):
        raise ValueError("required model provenance values must be nonempty")


def _make_pool(
    name: str,
    units: Sequence[Mapping[str, Any]],
    entropy_sequences: Mapping[str, Sequence[float]],
    *,
    min_reference_units: int,
    min_reference_families: int,
    min_reference_tokens: int,
    membership_rule: str,
) -> ReferencePool:
    unit_ids = tuple(str(unit["unit_id"]) for unit in units)
    family_ids = tuple(sorted({str(unit["family_id"]) for unit in units}))
    values = tuple(sorted(
        value for unit_id in unit_ids for value in entropy_sequences[unit_id]
    ))
    reasons = []
    if len(unit_ids) < min_reference_units:
        reasons.append(f"fewer_than_{min_reference_units}_independent_FIT_units")
    if len(family_ids) < min_reference_families:
        reasons.append(f"fewer_than_{min_reference_families}_FIT_families")
    if len(values) < min_reference_tokens:
        reasons.append(f"fewer_than_{min_reference_tokens}_FIT_tokens")
    return ReferencePool(
        name=name,
        values=values,
        unit_ids=unit_ids,
        family_ids=family_ids,
        available=not reasons,
        unavailable_reasons=tuple(reasons),
        membership_rule=membership_rule,
    )


def fit_reference_bundle(
    fit_units: Sequence[Mapping[str, Any]],
    *,
    model_provenance: Mapping[str, Any],
    span_definition: str,
    entropy_key: str = "full_vocab_entropy_nats",
    selected_logprob_key: str = "selected_token_logprob",
    min_reference_units: int = 20,
    min_reference_families: int = 5,
    min_reference_tokens: int = 200,
) -> ReferenceBundle:
    """Fit canonical supervised and unsupervised CES token references on FIT."""
    _validate_model_provenance(model_provenance)
    if not span_definition.strip():
        raise ValueError("a fixed span definition is required")
    if not fit_units:
        raise ValueError("FIT reference construction needs units")
    for value, name in (
        (min_reference_units, "min_reference_units"),
        (min_reference_families, "min_reference_families"),
        (min_reference_tokens, "min_reference_tokens"),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")

    unit_ids: set[str] = set()
    eligible: list[Mapping[str, Any]] = []
    entropy_sequences: dict[str, list[float]] = {}
    for unit in fit_units:
        required = {"unit_id", "family_id", "split", "model_id", "complete",
                    "faithful", "tokens", "span_token_indices"}
        missing = sorted(required - set(unit))
        if missing:
            raise ValueError(f"FIT unit lacks required fields: {missing}")
        unit_id = str(unit["unit_id"])
        if unit_id in unit_ids:
            raise ValueError(f"duplicate FIT unit_id {unit_id}")
        unit_ids.add(unit_id)
        if unit["split"] != "fit":
            raise ValueError("reference CDFs may contain FIT units only")
        if str(unit["model_id"]) != str(model_provenance["model_id"]):
            raise ValueError("FIT unit belongs to a different model")
        if not isinstance(unit["faithful"], bool) or not isinstance(unit["complete"], bool):
            raise ValueError("faithful and complete must be explicit booleans")
        if not unit["complete"]:
            continue
        selected = _span_tokens(unit["tokens"], unit["span_token_indices"])
        entropies = []
        for token in selected:
            if entropy_key not in token:
                raise ValueError("reference token lacks the declared entropy")
            value = _finite_number(token[entropy_key], entropy_key)
            if value < -1e-8:
                raise ValueError("reference entropy cannot be negative")
            entropies.append(max(0.0, value))
        eligible.append(unit)
        entropy_sequences[unit_id] = entropies

    if not eligible:
        raise ValueError("no complete FIT units remain")
    faithful = [unit for unit in eligible if unit["faithful"]]
    gate = {
        "min_reference_units": min_reference_units,
        "min_reference_families": min_reference_families,
        "min_reference_tokens": min_reference_tokens,
    }
    supervised = _make_pool(
        "ces_supervised", faithful, entropy_sequences,
        **gate,
        membership_rule="complete faithful FIT units only (oracle/reference label)",
    )
    unsupervised = _make_pool(
        "ces_unsupervised", eligible, entropy_sequences,
        **gate,
        membership_rule="all complete FIT units; label ignored",
    )
    return ReferenceBundle(
        model_provenance=dict(model_provenance),
        span_definition=span_definition,
        entropy_key=entropy_key,
        selected_logprob_key=selected_logprob_key,
        fit_input_sha256=_digest(list(fit_units)),
        fit_unit_ids=tuple(sorted(str(unit["unit_id"]) for unit in fit_units)),
        supervised=supervised,
        unsupervised=unsupervised,
        adequacy_gate=gate,
    )


def score_ces(
    features: Mapping[str, Any], bundle: ReferenceBundle, variant: str
) -> dict[str, float]:
    """Score fixed-span features with a frozen FIT reference bundle."""
    pools = {"supervised": bundle.supervised, "unsupervised": bundle.unsupervised,
             "ces_supervised": bundle.supervised, "ces_unsupervised": bundle.unsupervised}
    if variant not in pools:
        raise ValueError("variant must be supervised or unsupervised")
    pool = pools[variant]
    if not pool.available:
        raise ValueError(f"{pool.name} is unavailable: {list(pool.unavailable_reasons)}")
    mean_entropy = _finite_number(features["entropy_mean"], "entropy_mean")
    max_entropy = _finite_number(features["entropy_max"], "entropy_max")
    mean_cdf = empirical_cdf(pool.values, mean_entropy)
    max_cdf = empirical_cdf(pool.values, max_entropy)
    return {
        "score": math.sqrt(mean_cdf * max_cdf),
        "mean_cdf": mean_cdf,
        "max_cdf": max_cdf,
    }


def apply_strict_threshold(score: float, threshold: float) -> bool:
    """One deployable threshold convention: alarm iff score is strictly larger."""
    return _finite_number(score, "score") > _finite_number(threshold, "threshold")


def _group_dev_rows(
    rows: Sequence[Mapping[str, Any]], *, expected_model_id: str
) -> dict[str, list[dict[str, Any]]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    seen_units: set[str] = set()
    for position, original in enumerate(rows):
        required = {
            "episode_id", "unit_id", "model_id", "split", "step", "score",
            "uplift", "harm",
        }
        missing = sorted(required - set(original))
        if missing:
            raise ValueError(f"DEV row lacks required fields: {missing}")
        unit_id = str(original["unit_id"])
        if unit_id in seen_units:
            raise ValueError(f"duplicate DEV unit_id {unit_id}")
        seen_units.add(unit_id)
        if str(original["model_id"]) != expected_model_id:
            raise ValueError("DEV row belongs to a different model")
        if original["split"] != "dev":
            raise ValueError("threshold selection may contain DEV rows only")
        step = original["step"]
        if isinstance(step, bool) or not isinstance(step, int) or step < 0:
            raise ValueError("DEV step must be a nonnegative integer")
        if not isinstance(original["harm"], bool):
            raise ValueError("DEV harm must be an explicit boolean")
        row = dict(original)
        row["episode_id"] = str(original["episode_id"])
        row["unit_id"] = unit_id
        row["score"] = _finite_number(original["score"], "DEV score")
        row["uplift"] = _finite_number(original["uplift"], "DEV uplift")
        row["harm_eligible"] = bool(original.get("harm_eligible", True))
        row["_position"] = position
        groups.setdefault(row["episode_id"], []).append(row)
    for episode_rows in groups.values():
        episode_rows.sort(key=lambda row: (row["step"], row["_position"], row["unit_id"]))
        eligibility = {row["harm_eligible"] for row in episode_rows}
        if len(eligibility) != 1:
            raise ValueError("harm_eligible must be episode-level and consistent")
    return groups


def _evaluate_dev_threshold(
    groups: Mapping[str, Sequence[Mapping[str, Any]]], threshold: float
) -> dict[str, Any]:
    triggered = []
    for episode_id in sorted(groups):
        row = next(
            (candidate for candidate in groups[episode_id]
             if apply_strict_threshold(candidate["score"], threshold)),
            None,
        )
        if row is not None:
            triggered.append(row)
    episode_count = len(groups)
    harm_denominator = sum(bool(rows[0]["harm_eligible"]) for rows in groups.values())
    harms = sum(bool(row["harm"]) and bool(row["harm_eligible"]) for row in triggered)
    total_uplift = math.fsum(row["uplift"] for row in triggered)
    return {
        "threshold": threshold,
        "alarm_rule": "score > threshold",
        "episode_count": episode_count,
        "intervention_count": len(triggered),
        "intervention_rate": len(triggered) / episode_count,
        "harm_eligible_episode_count": harm_denominator,
        "harm_count": harms,
        "harm_rate": harms / harm_denominator if harm_denominator else 0.0,
        "total_uplift": total_uplift,
        "mean_net_uplift_per_episode": total_uplift / episode_count,
        "triggered_unit_ids": [row["unit_id"] for row in triggered],
    }


def select_dev_threshold(
    dev_rows: Sequence[Mapping[str, Any]],
    *,
    score_name: str,
    model_provenance: Mapping[str, Any],
    fit_artifact_sha256: str,
    max_intervention_rate: float,
    max_harm_rate: float,
) -> dict[str, Any]:
    """Freeze the best online first-crossing threshold on DEV.

    Each threshold is evaluated as it would run online: within an episode the
    first checkpoint with ``score > threshold`` consumes the single allowed
    intervention.  The objective is mean recorded counterfactual net uplift per
    episode.  Harm rate is harms divided by predeclared harm-eligible episodes
    (normally baseline-success episodes), not divided by triggered episodes.
    """
    _validate_model_provenance(model_provenance)
    if not score_name.strip():
        raise ValueError("score_name is required")
    if (len(fit_artifact_sha256) != 64
            or any(character not in "0123456789abcdef" for character in fit_artifact_sha256.lower())):
        raise ValueError("fit_artifact_sha256 must be a SHA256 hex digest")
    intervention_budget = _finite_number(max_intervention_rate, "max_intervention_rate")
    harm_budget = _finite_number(max_harm_rate, "max_harm_rate")
    if not 0 <= intervention_budget <= 1 or not 0 <= harm_budget <= 1:
        raise ValueError("DEV budgets must lie in [0,1]")
    if not dev_rows:
        raise ValueError("DEV threshold selection needs counterfactual rows")
    groups = _group_dev_rows(
        dev_rows, expected_model_id=str(model_provenance["model_id"])
    )
    scores = sorted({row["score"] for rows in groups.values() for row in rows})
    # With a strict rule, threshold=max(scores) is the no-intervention policy;
    # nextafter(min,-inf) is the all-first-checkpoint policy.
    thresholds = [math.nextafter(scores[0], -math.inf), *scores]
    candidates = [_evaluate_dev_threshold(groups, threshold) for threshold in thresholds]
    feasible = [candidate for candidate in candidates
                if candidate["intervention_rate"] <= intervention_budget + 1e-12
                and candidate["harm_rate"] <= harm_budget + 1e-12]
    if not feasible:  # Defensive: the no-trigger candidate should always be feasible.
        raise RuntimeError("no DEV threshold satisfies the declared budgets")
    selected = max(
        feasible,
        key=lambda candidate: (
            candidate["mean_net_uplift_per_episode"],
            -candidate["harm_count"],
            -candidate["intervention_count"],
            candidate["threshold"],
        ),
    )
    body = {
        "schema_version": SCHEMA_VERSION,
        "stage": "DEV",
        "score_name": score_name,
        "model_provenance_sha256": _digest(dict(model_provenance)),
        "fit_artifact_sha256": fit_artifact_sha256,
        "selection_objective": "maximize mean counterfactual net uplift per episode",
        "max_intervention_rate": intervention_budget,
        "max_harm_rate": harm_budget,
        "policy": "at most one intervention; first strict threshold crossing",
        "selected": selected,
        "candidates": candidates,
        "dev_input_sha256": _digest(list(dev_rows)),
    }
    return body | {"artifact_sha256": _digest(body)}


def verify_dev_threshold_artifact(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Verify a serialized DEV threshold artifact before TEST application."""
    body = dict(payload)
    seal = body.pop("artifact_sha256", None)
    if seal != _digest(body):
        raise ValueError("DEV threshold artifact seal mismatch")
    if body.get("schema_version") != SCHEMA_VERSION or body.get("stage") != "DEV":
        raise ValueError("unsupported DEV threshold artifact")
    if body.get("policy") != "at most one intervention; first strict threshold crossing":
        raise ValueError("DEV policy semantics changed")
    if not str(body.get("score_name", "")).strip():
        raise ValueError("DEV score identity is missing")
    candidates = body.get("candidates", [])
    selected = body.get("selected")
    if not candidates or selected not in candidates:
        raise ValueError("selected DEV threshold is absent from candidate audit")
    if selected.get("alarm_rule") != "score > threshold":
        raise ValueError("DEV alarm tie convention changed")
    for key in ("model_provenance_sha256", "fit_artifact_sha256", "dev_input_sha256"):
        value = str(body.get(key, ""))
        if len(value) != 64 or any(character not in "0123456789abcdef" for character in value.lower()):
            raise ValueError(f"invalid {key}")
    return dict(payload)


@dataclass(frozen=True)
class RidgeValueMonitor:
    """A small deterministic ridge regressor for counterfactual uplift."""

    feature_names: tuple[str, ...]
    impute: tuple[float, ...]
    center: tuple[float, ...]
    scale: tuple[float, ...]
    coefficients: tuple[float, ...]
    penalty: float
    training_provenance: Mapping[str, Any]

    @classmethod
    def fit(
        cls,
        feature_rows: Sequence[Mapping[str, Any]],
        targets: Sequence[float],
        *,
        fit_unit_ids: Sequence[str],
        model_provenance: Mapping[str, Any],
        target_definition: str,
        feature_names: Sequence[str] = DEFAULT_LOGIT_FEATURES,
        penalty: float = 1.0,
    ) -> "RidgeValueMonitor":
        _validate_model_provenance(model_provenance)
        if len(feature_rows) != len(targets) or len(feature_rows) != len(fit_unit_ids):
            raise ValueError("features, targets, and FIT unit IDs must align")
        if len(feature_rows) < 2:
            raise ValueError("ridge monitor needs at least two FIT examples")
        if len(set(fit_unit_ids)) != len(fit_unit_ids):
            raise ValueError("FIT unit IDs must be unique")
        expected_model_id = str(model_provenance["model_id"])
        for row, expected_unit_id in zip(feature_rows, fit_unit_ids):
            missing_metadata = {"unit_id", "model_id", "split"} - set(row)
            if missing_metadata:
                raise ValueError(
                    "value-monitor FIT row lacks required metadata: "
                    f"{sorted(missing_metadata)}"
                )
            if str(row["unit_id"]) != str(expected_unit_id):
                raise ValueError("value-monitor FIT row and unit ID are misaligned")
            if str(row["model_id"]) != expected_model_id:
                raise ValueError("value-monitor FIT row belongs to a different model")
            if row["split"] != "fit":
                raise ValueError("value monitor may be fitted on FIT rows only")
        if not target_definition.strip():
            raise ValueError("counterfactual target definition is required")
        names = tuple(str(name) for name in feature_names)
        if not names or len(set(names)) != len(names):
            raise ValueError("feature names must be nonempty and distinct")
        ridge = _finite_number(penalty, "ridge penalty")
        if ridge < 0:
            raise ValueError("ridge penalty cannot be negative")
        y = np.asarray([_finite_number(value, "uplift target") for value in targets], dtype=float)
        raw = np.full((len(feature_rows), len(names)), np.nan, dtype=float)
        for row_index, row in enumerate(feature_rows):
            for column, name in enumerate(names):
                value = row.get(name)
                if value is None:
                    continue
                raw[row_index, column] = _finite_number(value, f"feature {name}")
        impute = np.asarray([
            float(np.mean(raw[np.isfinite(raw[:, column]), column]))
            if np.isfinite(raw[:, column]).any() else 0.0
            for column in range(raw.shape[1])
        ])
        missing = ~np.isfinite(raw)
        filled = np.where(missing, impute[None, :], raw)
        # Always retain missingness columns.  This makes optional runtime fields
        # explicit and keeps the serialized schema stable across models.
        design_raw = np.column_stack([filled, missing.astype(float)])
        center = design_raw.mean(axis=0)
        scale = design_raw.std(axis=0)
        scale[scale < 1e-12] = 1.0
        standardized = (design_raw - center) / scale
        design = np.column_stack([np.ones(len(y)), standardized])
        regularizer = np.diag([0.0] + [ridge] * standardized.shape[1])
        lhs = design.T @ design / len(y) + regularizer
        rhs = design.T @ y / len(y)
        try:
            coefficients = np.linalg.solve(lhs, rhs)
        except np.linalg.LinAlgError:
            coefficients = np.linalg.pinv(lhs) @ rhs
        provenance = {
            "stage": "FIT",
            "model_provenance_sha256": _digest(dict(model_provenance)),
            "fit_unit_ids": list(fit_unit_ids),
            "fit_unit_ids_sha256": _digest(list(fit_unit_ids)),
            "target_definition": target_definition,
            "feature_definition": "native-logit summaries; missing values mean-imputed with indicators",
        }
        return cls(
            feature_names=names,
            impute=tuple(float(value) for value in impute),
            center=tuple(float(value) for value in center),
            scale=tuple(float(value) for value in scale),
            coefficients=tuple(float(value) for value in coefficients),
            penalty=ridge,
            training_provenance=provenance,
        )

    def _matrix(self, feature_rows: Sequence[Mapping[str, Any]]) -> np.ndarray:
        raw = np.full((len(feature_rows), len(self.feature_names)), np.nan, dtype=float)
        for row_index, row in enumerate(feature_rows):
            for column, name in enumerate(self.feature_names):
                value = row.get(name)
                if value is not None:
                    raw[row_index, column] = _finite_number(value, f"feature {name}")
        impute = np.asarray(self.impute)
        missing = ~np.isfinite(raw)
        filled = np.where(missing, impute[None, :], raw)
        design_raw = np.column_stack([filled, missing.astype(float)])
        standardized = (design_raw - np.asarray(self.center)) / np.asarray(self.scale)
        return np.column_stack([np.ones(len(feature_rows)), standardized])

    def predict(self, feature_rows: Sequence[Mapping[str, Any]]) -> list[float]:
        if not feature_rows:
            return []
        result = self._matrix(feature_rows) @ np.asarray(self.coefficients)
        return [float(value) for value in result]

    def to_dict(self) -> dict[str, Any]:
        body = {
            "schema_version": SCHEMA_VERSION,
            "stage": "FIT",
            "monitor_type": "ridge_counterfactual_uplift",
            "feature_names": list(self.feature_names),
            "expanded_columns": [*self.feature_names,
                                 *[f"{name}__missing" for name in self.feature_names]],
            "impute": list(self.impute),
            "center": list(self.center),
            "scale": list(self.scale),
            "coefficients": list(self.coefficients),
            "penalty": self.penalty,
            "training_provenance": dict(self.training_provenance),
        }
        return body | {"artifact_sha256": _digest(body)}

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "RidgeValueMonitor":
        body = dict(payload)
        seal = body.pop("artifact_sha256", None)
        if seal != _digest(body):
            raise ValueError("value-monitor seal mismatch")
        if (body.get("schema_version") != SCHEMA_VERSION
                or body.get("monitor_type") != "ridge_counterfactual_uplift"
                or body.get("stage") != "FIT"):
            raise ValueError("unsupported value-monitor artifact")
        names = tuple(str(value) for value in body["feature_names"])
        impute = tuple(_finite_number(value, "impute") for value in body["impute"])
        center = tuple(_finite_number(value, "center") for value in body["center"])
        scale = tuple(_finite_number(value, "scale") for value in body["scale"])
        coefficients = tuple(_finite_number(value, "coefficient") for value in body["coefficients"])
        if len(impute) != len(names) or len(center) != 2 * len(names) or len(scale) != 2 * len(names):
            raise ValueError("value-monitor dimensions are inconsistent")
        if len(coefficients) != 1 + 2 * len(names) or any(value <= 0 for value in scale):
            raise ValueError("value-monitor coefficients or scales are invalid")
        provenance = dict(body["training_provenance"])
        if provenance.get("stage") != "FIT":
            raise ValueError("value monitor was not fitted on FIT")
        if provenance.get("fit_unit_ids_sha256") != _digest(provenance.get("fit_unit_ids", [])):
            raise ValueError("value-monitor FIT membership digest mismatch")
        model_digest = str(provenance.get("model_provenance_sha256", ""))
        if len(model_digest) != 64 or any(
            character not in "0123456789abcdef" for character in model_digest.lower()
        ):
            raise ValueError("value-monitor model provenance digest is invalid")
        penalty = _finite_number(body["penalty"], "ridge penalty")
        if penalty < 0:
            raise ValueError("ridge penalty cannot be negative")
        return cls(
            feature_names=names,
            impute=impute,
            center=center,
            scale=scale,
            coefficients=coefficients,
            penalty=penalty,
            training_provenance=provenance,
        )

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n")
        temporary.replace(path)

    @classmethod
    def read(cls, path: Path) -> "RidgeValueMonitor":
        return cls.from_dict(json.loads(path.read_text()))
