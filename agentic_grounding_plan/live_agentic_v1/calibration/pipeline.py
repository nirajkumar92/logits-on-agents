#!/usr/bin/env python3
"""Leakage-resistant FIT/DEV calibration for formal LCPL actor artifacts.

This module deliberately has no TEST mode. It consumes sealed, already-run
FIT or DEV artifacts; it never runs a language model. Every reference, fitted
model, and controller is bound to one model execution regime and one menu
construction stratum. Insufficient data produces an explicit stop receipt.
"""

from __future__ import annotations

import argparse
from bisect import bisect_right
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence


HERE = Path(__file__).resolve().parent
PACKAGE_ROOT = HERE.parent
LOGIT_METRIC_REGISTRY_PATH = PACKAGE_ROOT / "protocols" / "LOGIT_METRIC_REGISTRY.md"

# Repeated here intentionally: calibration must remain lightweight and must not
# import the model runner (which initializes the agent/model dependency stack).
# Sealed input validation fails immediately if any producer schema changes.
MENU_SCHEMA = "live-agent-decision-menu-v2"
PUBLIC_DIAGNOSTICS_SCHEMA = "public-menu-construction-diagnostics-v1"
PRIMARY_MENU_CONSTRUCTION = (
    "public_only_production_lexical_top5_frozen_before_private_exactly_one_gold_gate_v3"
)
RANK_MATCHED_MENU_CONSTRUCTION = (
    "private_gold_conditioned_strict_production_rank_type_matched_v1"
)
CATALOG_SCHEMA = "lcpl-fit-dev-public-catalog-v2"
PAIR_SCHEMA = "lcpl-formal-paired-actor-v2"
EVALUATION_SCHEMA = "lcpl-formal-paired-evaluation-v2"


FIT_REFERENCE_SCHEMA = "lcpl-fit-ces-references-v1"
FIT_MODEL_SCHEMA = "lcpl-fit-value-models-v1"
FIT_GRID_SCHEMA = "lcpl-fit-threshold-grids-v1"
FIT_CALIBRATION_SCHEMA = "lcpl-fit-calibration-receipt-v1"
DEV_SELECTION_SCHEMA = "lcpl-dev-controller-selection-v1"
FAITHFUL_LABEL_SCHEMA = "lcpl-blinded-faithfulness-labels-v1"
FROZEN_SCORE_SCHEMA = "lcpl-frozen-controller-score-v1"

ALLOWED_SPLITS = ("fit", "dev")
ALLOWED_STRATA = (PRIMARY_MENU_CONSTRUCTION, RANK_MATCHED_MENU_CONSTRUCTION)

CES_UNSUP_GATE = {"issues": 90, "repositories": 8, "tokens": 3000}
CES_FAITHFUL_GATE = {"issues": 60, "repositories": 8, "tokens": 2000}
CES_ACTION_GATE = {"issues": 60, "repositories": 8, "tokens": 2000}
VALUE_GATE = {
    "issues": 90,
    "repositories": 8,
    "positive_primary_effects": 20,
    "nonpositive_primary_effects": 20,
}
DEV_GATE = {
    "minimum_triggers": 15,
    "maximum_trigger_fraction": 0.30,
    "minimum_initially_correct_exposures": 5,
    "maximum_empirical_evidence_damage_rate": 0.10,
}
RIDGE_ALPHA = 1.0
THRESHOLD_QUANTILES = (0.70, 0.75, 0.80, 0.85, 0.90, 0.95)
RANDOM_POLICY_NAMESPACE = "lcpl-budget-matched-random-evidence-v1"

CONTEXT_FEATURES = (
    "ctx_selected_retrieval_rank",
    "ctx_selected_rank_fraction",
    "ctx_selected_retrieval_score",
    "ctx_selected_matched_term_count",
    "ctx_menu_score_mean",
    "ctx_menu_score_spread",
    "ctx_scanned_source_log1p",
    "ctx_selected_depth_ordinal",
    "ctx_selected_size_ordinal",
)
NOTE_LOGIT_FEATURES = (
    "entropy_mean_nats",
    "entropy_max_nats",
    "entropy_q90_nats",
    "entropy_q95_nats",
    "entropy_median_nats",
    "entropy_min_nats",
    "entropy_std_nats",
    "entropy_cv",
    "entropy_spike_max_minus_median_nats",
    "entropy_max_positive_jump_nats",
    "entropy_linear_slope_nats",
    "entropy_late_minus_early_nats",
    "predictive_varentropy_mean_nats2",
    "predictive_varentropy_max_nats2",
    "predictive_varentropy_q90_nats2",
    "renyi2_entropy_mean_nats",
    "renyi2_entropy_max_nats",
    "selected_nll_mean",
    "selected_nll_max",
    "selected_nll_q90",
    "selected_nll_q95",
    "selected_nll_std",
    "selected_nll_tail_mean_q90",
    "selected_sequence_nll",
    "selected_min_logprob",
    "top1_probability_mean",
    "top1_probability_min",
    "top1_probability_q10",
    "top1_probability_median",
    "top1_margin_mean",
    "top1_margin_min",
    "selected_rank_mean",
    "selected_rank_q90",
    "top20_tail_mass_mean",
    "top20_tail_mass_max",
    "log_note_token_count",
)
CHOICE_LOGIT_FEATURES = (
    "choice_h_nats",
    "choice_h_normalized",
    "choice_max_probability",
    "choice_margin",
    "choice_selected_nll",
    "rotation_js_divergence",
    "choice_no_note_h_normalized",
    "choice_no_note_max_probability",
    "choice_no_note_margin",
    "choice_no_note_selected_nll",
    "choice_no_note_rotation_js_divergence",
    "note_influence_js_divergence",
    "note_influence_top_path_flip",
    "note_minus_no_note_h_normalized",
    "note_minus_no_note_margin",
)
BASE_LOGIT_FEATURES = NOTE_LOGIT_FEATURES + CHOICE_LOGIT_FEATURES
# Keep the ridge genuinely low-dimensional. The larger registry is compared as
# frozen scalar controllers; exact/near duplicates are not all put in one fit.
VALUE_LOGIT_FEATURES = (
    "entropy_mean_nats",
    "entropy_max_nats",
    "entropy_std_nats",
    "entropy_late_minus_early_nats",
    "predictive_varentropy_mean_nats2",
    "renyi2_entropy_mean_nats",
    "selected_nll_mean",
    "top20_tail_mass_mean",
    "log_note_token_count",
    "choice_no_note_h_normalized",
    "choice_margin",
    "rotation_js_divergence",
    "note_influence_js_divergence",
)
LOGIT_MODEL_FEATURES = ("ces_unsup",) + VALUE_LOGIT_FEATURES

# Every direct controller is oriented so larger means more trigger-worthy.
SCALAR_CONTROLLER_REGISTRY: dict[str, dict[str, str]] = {
    "entropy_mean": {"feature": "entropy_mean_nats", "transform": "identity"},
    "entropy_max": {"feature": "entropy_max_nats", "transform": "identity"},
    "selected_nll_mean": {"feature": "selected_nll_mean", "transform": "identity"},
    "choice_h": {"feature": "choice_h_normalized", "transform": "identity"},
    "choice_h_no_note": {
        "feature": "choice_no_note_h_normalized", "transform": "identity"
    },
    "choice_one_minus_margin": {
        "feature": "choice_margin", "transform": "one_minus"
    },
    "rotation_js": {"feature": "rotation_js_divergence", "transform": "identity"},
    "note_influence_js": {
        "feature": "note_influence_js_divergence", "transform": "identity"
    },
}

FEATURE_REGISTRY = {
    name: {
        "source": "initial_note_native_trace" if name in NOTE_LOGIT_FEATURES else "balanced_fixed_choice",
        "causal_timing": "available_before_retrieval_decision",
        "included_in_low_dimensional_value_model": name in VALUE_LOGIT_FEATURES,
        "direct_controller_ids": sorted(
            controller_id
            for controller_id, spec in SCALAR_CONTROLLER_REGISTRY.items()
            if spec["feature"] == name
        ),
    }
    for name in BASE_LOGIT_FEATURES
}


def _orient_scalar_controller_value(controller_id: str, raw_value: float) -> float:
    spec = SCALAR_CONTROLLER_REGISTRY[controller_id]
    transform = spec["transform"]
    if transform == "identity":
        return raw_value
    if transform == "one_minus":
        return 1.0 - raw_value
    if transform == "expm1":
        return math.expm1(raw_value)
    raise AssertionError(f"unknown frozen scalar transform: {transform}")
DIAGNOSTIC_FEATURE_CONTRACT = (
    "public_retrieval_rank",
    "public_retrieval_score",
    "matched_public_term_count",
    "path_role",
    "suffix",
    "depth_bucket",
    "size_bucket",
)


class CalibrationError(ValueError):
    """Sealed inputs violate the frozen calibration protocol."""


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def object_sha256(value: Any) -> str:
    return hashlib.sha256(_canonical_bytes(value)).hexdigest()


def file_sha256(path: Path, *, chunk_bytes: int = 8 << 20) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while True:
            chunk = stream.read(chunk_bytes)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def verify_sealed(payload: Mapping[str, Any], *, schema: str) -> dict[str, Any]:
    body = dict(payload)
    claimed = body.pop("artifact_sha256", None)
    if claimed != object_sha256(body):
        raise CalibrationError("artifact seal mismatch")
    if body.get("schema_version") != schema:
        raise CalibrationError(
            f"expected {schema}, observed {body.get('schema_version')}"
        )
    return dict(payload)


def write_sealed(path: Path, body: Mapping[str, Any]) -> dict[str, Any]:
    payload = dict(body) | {"artifact_sha256": object_sha256(dict(body))}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(
            payload,
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    )
    temporary.replace(path)
    return verify_sealed(json.loads(path.read_text()), schema=str(body["schema_version"]))


def _metric_registry_receipt() -> dict[str, Any]:
    if not LOGIT_METRIC_REGISTRY_PATH.is_file():
        raise FileNotFoundError(LOGIT_METRIC_REGISTRY_PATH)
    return {
        "specification_path": str(LOGIT_METRIC_REGISTRY_PATH),
        "specification_file_sha256": file_sha256(LOGIT_METRIC_REGISTRY_PATH),
        "extracted_feature_registry_sha256": object_sha256(FEATURE_REGISTRY),
        "standalone_controller_registry_sha256": object_sha256(
            SCALAR_CONTROLLER_REGISTRY
        ),
        "low_dimensional_value_features": list(LOGIT_MODEL_FEATURES),
        "low_dimensional_value_features_sha256": object_sha256(
            list(LOGIT_MODEL_FEATURES)
        ),
    }


def _finite(value: Any, *, name: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise CalibrationError(f"{name} is not numeric") from exc
    if not math.isfinite(result):
        raise CalibrationError(f"{name} is nonfinite")
    return result


def _safe_mean(values: Sequence[float]) -> float:
    if not values:
        raise CalibrationError("cannot average an empty sequence")
    return math.fsum(values) / len(values)


def empirical_quantile(values: Sequence[float], q: float) -> float:
    """Deterministic nearest-rank empirical quantile."""

    if not values or not 0.0 <= q <= 1.0:
        raise CalibrationError("invalid empirical quantile request")
    ordered = sorted(_finite(value, name="quantile value") for value in values)
    index = max(0, min(len(ordered) - 1, math.ceil(q * len(ordered)) - 1))
    return ordered[index]


def inclusive_ecdf(sorted_reference: Sequence[float], value: float) -> float:
    """Inclusive empirical CDF F(x)=count(r<=x)/|R|."""

    if not sorted_reference:
        raise CalibrationError("CES reference is empty")
    if any(
        sorted_reference[index] > sorted_reference[index + 1]
        for index in range(len(sorted_reference) - 1)
    ):
        raise CalibrationError("CES reference must be sorted")
    return bisect_right(
        sorted_reference, _finite(value, name="ECDF query")
    ) / len(sorted_reference)


def canonical_ces(
    entropies: Sequence[float], sorted_reference: Sequence[float]
) -> dict[str, float]:
    """Canonical token-ECDF CES, never separate mean/max fitted CDFs."""

    trace = [_finite(value, name="token entropy") for value in entropies]
    if not trace:
        raise CalibrationError("CES requires a nonempty entropy trace")
    mean_entropy = _safe_mean(trace)
    max_entropy = max(trace)
    mean_ecdf = inclusive_ecdf(sorted_reference, mean_entropy)
    max_ecdf = inclusive_ecdf(sorted_reference, max_entropy)
    return {
        "entropy_mean_nats": mean_entropy,
        "entropy_max_nats": max_entropy,
        "mean_ecdf": mean_ecdf,
        "max_ecdf": max_ecdf,
        "ces": math.sqrt(mean_ecdf * max_ecdf),
    }


def leave_one_issue_out_ces(
    traces_by_issue: Mapping[str, Sequence[float]],
) -> dict[str, dict[str, float]]:
    """Score each FIT issue against tokens from every other issue."""

    if len(traces_by_issue) < 2:
        raise CalibrationError("leave-one-issue-out CES requires two issues")
    clean = {
        str(issue): tuple(
            _finite(value, name=f"{issue} entropy") for value in trace
        )
        for issue, trace in traces_by_issue.items()
    }
    if any(not trace for trace in clean.values()):
        raise CalibrationError("leave-one-issue-out CES received an empty trace")
    result: dict[str, dict[str, float]] = {}
    for issue in sorted(clean):
        reference = sorted(
            value
            for other, trace in clean.items()
            if other != issue
            for value in trace
        )
        score = canonical_ces(clean[issue], reference)
        score["reference_token_count"] = float(len(reference))
        result[issue] = score
    return result


def _contains_forbidden_key(value: Any, forbidden: set[str]) -> bool:
    if isinstance(value, Mapping):
        return bool(set(value).intersection(forbidden)) or any(
            _contains_forbidden_key(child, forbidden) for child in value.values()
        )
    if isinstance(value, list):
        return any(_contains_forbidden_key(child, forbidden) for child in value)
    return False


def _load_sealed(path: Path, schema: str) -> dict[str, Any]:
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    return verify_sealed(json.loads(path.read_text()), schema=schema)


def _verify_catalog(path: Path, *, expected_stratum: str) -> dict[str, Any]:
    catalog = _load_sealed(path, CATALOG_SCHEMA)
    if catalog.get("test_or_reserve_rows_included") is not False:
        raise PermissionError("calibration catalog is not explicitly TEST-free")
    authorized = catalog.get("authorized_splits")
    if (
        not isinstance(authorized, list)
        or not authorized
        or not set(authorized).issubset(ALLOWED_SPLITS)
    ):
        raise PermissionError("catalog authorizes a split outside FIT/DEV")
    items = catalog.get("items")
    if not isinstance(items, list) or not items:
        raise CalibrationError("calibration catalog is empty")
    if any(item.get("split") not in ALLOWED_SPLITS for item in items):
        raise PermissionError("catalog contains a non-FIT/DEV item")
    selectors = {
        PRIMARY_MENU_CONSTRUCTION: "primary_top5",
        RANK_MATCHED_MENU_CONSTRUCTION: "rank_matched",
    }
    if (
        expected_stratum not in selectors
        or catalog.get("menu_construction_stratum") != expected_stratum
        or catalog.get("construction_selector") != selectors[expected_stratum]
        or catalog.get("strata_combined") is not False
    ):
        raise CalibrationError("catalog is not bound to exactly the requested stratum")
    if any(
        item.get("menu_construction_stratum") != expected_stratum for item in items
    ):
        raise CalibrationError("catalog items mix menu-construction strata")
    if (
        catalog.get("status") != "frozen_before_model_runs"
        or catalog.get("required_public_menu_schema") != MENU_SCHEMA
        or catalog.get("private_patch_or_label_present") is not False
        or catalog.get("no_post_model_item_filtering") is not True
    ):
        raise CalibrationError("catalog is not a frozen actor-safe formal catalog")
    task_ids = [str(item.get("task_id", "")) for item in items]
    if any(not task_id for task_id in task_ids) or len(task_ids) != len(set(task_ids)):
        raise CalibrationError("catalog has blank or duplicate task IDs")
    forbidden = {
        "patch", "test_patch", "FAIL_TO_PASS", "PASS_TO_PASS",
        "canonical_gold_path", "canonical_gold_label", "gold_modified_paths",
        "private_label_artifact_sha256",
    }
    if _contains_forbidden_key(catalog, forbidden):
        raise CalibrationError("actor catalog contains private outcome material")
    return catalog


@dataclass(frozen=True)
class IssueRow:
    task_id: str
    split: str
    repo: str
    model_key: str
    stratum: str
    regime_sha256: str
    actor_artifact_sha256: str
    evaluation_artifact_sha256: str
    diagnostics_artifact_sha256: str
    note_scoreable: bool
    scoreability_failures: tuple[str, ...]
    logit_feature_failures: Mapping[str, tuple[str, ...]]
    entropy_trace: tuple[float, ...]
    nll_trace: tuple[float, ...]
    base_logit_features: Mapping[str, float]
    context_features: Mapping[str, float]
    initial_correct: int
    placebo_correct: int
    evidence_correct: int
    initial_gold_mass: float
    placebo_gold_mass: float
    evidence_gold_mass: float
    primary_effect: int
    secondary_effect: int
    primary_mass_effect: float
    secondary_mass_effect: float
    primary_pair_eligible: bool
    evidence_character_count: int
    real_prompt_token_count: float
    masked_prompt_token_count: float
    post_intervention_diagnostics: Mapping[str, float]
    note_length_truncated: bool = False

    def common_model_eligible(self) -> bool:
        return bool(
            self.note_scoreable
            and self.primary_pair_eligible
            and all(
                name in self.base_logit_features for name in VALUE_LOGIT_FEATURES
            )
            and set(self.context_features) == set(CONTEXT_FEATURES)
        )

    def note_summary_eligible(self) -> bool:
        return bool(self.note_scoreable and self.primary_pair_eligible)

    def choice_summary_eligible(self) -> bool:
        return bool(
            self.primary_pair_eligible
            and all(name in self.base_logit_features for name in CHOICE_LOGIT_FEATURES)
        )

    def controller_feature_eligible(self, feature: str) -> bool:
        return bool(self.primary_pair_eligible and feature in self.base_logit_features)


def _population_std(values: Sequence[float]) -> float:
    mean = _safe_mean(values)
    return math.sqrt(_safe_mean([(value - mean) ** 2 for value in values]))


def _linear_slope(values: Sequence[float]) -> float:
    """OLS slope over ordinal token position normalized to [0,1]."""

    if len(values) < 2:
        return 0.0
    positions = [index / (len(values) - 1) for index in range(len(values))]
    x_mean = 0.5
    y_mean = _safe_mean(values)
    denominator = math.fsum((position - x_mean) ** 2 for position in positions)
    return math.fsum(
        (position - x_mean) * (value - y_mean)
        for position, value in zip(positions, values)
    ) / denominator


def _late_minus_early(values: Sequence[float]) -> float:
    width = max(1, math.ceil(len(values) / 3))
    return _safe_mean(values[-width:]) - _safe_mean(values[:width])


def _rotation_js_divergence(decision: Mapping[str, Any]) -> float:
    """Generalized JS divergence of five path-aligned rotation distributions."""

    receipts = decision.get("rotation_receipts")
    if not isinstance(receipts, list) or len(receipts) != 5:
        raise CalibrationError("choice rotation receipts are missing")
    path_vectors: list[dict[str, float]] = []
    support: set[str] | None = None
    for receipt in receipts:
        if not isinstance(receipt, Mapping):
            raise CalibrationError("choice rotation receipt is invalid")
        mapping = receipt.get("label_to_path")
        raw_score = receipt.get("raw_score", {})
        probabilities = (
            raw_score.get("candidate_probabilities")
            if isinstance(raw_score, Mapping)
            else None
        )
        if probabilities is None:
            probabilities = receipt.get("raw_label_probabilities")
        if not isinstance(mapping, Mapping) or not isinstance(probabilities, Mapping):
            raise CalibrationError("choice rotation lacks mapping/probabilities")
        if set(mapping) != set(probabilities):
            raise CalibrationError("choice rotation labels do not align")
        vector = {
            str(mapping[label]): _finite(
                probabilities[label], name="rotation path probability"
            )
            for label in mapping
        }
        if len(vector) != 5 or any(value < 0.0 for value in vector.values()):
            raise CalibrationError("choice rotation distribution is invalid")
        if abs(math.fsum(vector.values()) - 1.0) > 1e-8:
            raise CalibrationError("choice rotation probabilities do not sum to one")
        if support is None:
            support = set(vector)
        elif set(vector) != support:
            raise CalibrationError("choice rotations have different path support")
        path_vectors.append(vector)
    assert support is not None
    mixture = {
        path: _safe_mean([vector[path] for vector in path_vectors])
        for path in support
    }
    divergences = []
    for vector in path_vectors:
        divergences.append(
            math.fsum(
                probability * math.log(probability / mixture[path])
                for path, probability in vector.items()
                if probability > 0.0
            )
        )
    return _safe_mean(divergences)


def _pooled_path_distribution(decision: Mapping[str, Any]) -> dict[str, float]:
    raw = decision.get("path_probabilities")
    if not isinstance(raw, Mapping) or len(raw) != 5:
        raise CalibrationError("balanced path distribution is missing")
    result = {
        str(path): _finite(value, name="balanced path probability")
        for path, value in raw.items()
    }
    if any(value <= 0.0 for value in result.values()):
        raise CalibrationError("balanced path probability is nonpositive")
    if abs(math.fsum(result.values()) - 1.0) > 1e-8:
        raise CalibrationError("balanced path probabilities do not sum to one")
    return result


def _two_distribution_js(
    first: Mapping[str, float], second: Mapping[str, float]
) -> float:
    if set(first) != set(second):
        raise CalibrationError("path distributions have different support")
    mixture = {path: 0.5 * (first[path] + second[path]) for path in first}
    return 0.5 * math.fsum(
        value * math.log(value / mixture[path]) for path, value in first.items()
    ) + 0.5 * math.fsum(
        value * math.log(value / mixture[path]) for path, value in second.items()
    )


def _choice_feature_family(
    decision: Mapping[str, Any], *, no_note: bool
) -> tuple[dict[str, float], dict[str, list[str]]]:
    if no_note:
        names = {
            "h": "choice_no_note_h_normalized",
            "max": "choice_no_note_max_probability",
            "margin": "choice_no_note_margin",
            "nll": "choice_no_note_selected_nll",
            "rotation": "choice_no_note_rotation_js_divergence",
        }
    else:
        names = {
            "h_raw": "choice_h_nats",
            "h": "choice_h_normalized",
            "max": "choice_max_probability",
            "margin": "choice_margin",
            "nll": "choice_selected_nll",
            "rotation": "rotation_js_divergence",
        }
    values: dict[str, float] = {}
    errors: dict[str, list[str]] = {}
    if decision.get("valid_primary_use") is not True:
        for feature in names.values():
            errors.setdefault(feature, []).append("fixed_choice_unscoreable")
        return values, errors
    try:
        h_nats = _finite(decision.get("choice_h_nats"), name="Choice-H")
        if h_nats < -2e-6 or h_nats > math.log(5.0) + 2e-6:
            raise CalibrationError("Choice-H outside five-way entropy range")
        h_normalized = h_nats / math.log(5.0)
        claimed = decision.get("candidate_entropy_normalized")
        if claimed is not None and abs(
            _finite(claimed, name="normalized Choice-H") - h_normalized
        ) > 2e-6:
            raise CalibrationError("normalized Choice-H inconsistency")
        values[names["h"]] = h_normalized
        if not no_note:
            values[names["h_raw"]] = h_nats
    except CalibrationError as exc:
        errors.setdefault(names["h"], []).append(str(exc))
        if not no_note:
            errors.setdefault(names["h_raw"], []).append(str(exc))
    for short, key, label in (
        ("max", "max_candidate_probability", "choice max probability"),
        ("margin", "top1_top2_probability_margin", "choice margin"),
        ("nll", "selected_candidate_nll", "choice selected NLL"),
    ):
        try:
            value = _finite(decision.get(key), name=label)
            if short == "nll" and value < 0.0:
                raise CalibrationError(f"{label} is negative")
            if short != "nll" and not 0.0 <= value <= 1.0:
                raise CalibrationError(f"{label} outside [0,1]")
            values[names[short]] = value
        except CalibrationError as exc:
            errors.setdefault(names[short], []).append(str(exc))
    try:
        values[names["rotation"]] = _rotation_js_divergence(decision)
    except CalibrationError as exc:
        errors.setdefault(names["rotation"], []).append(str(exc))
    return values, errors


def _trace_and_logit_features(actor: Mapping[str, Any]) -> tuple[
    bool,
    tuple[str, ...],
    tuple[float, ...],
    tuple[float, ...],
    dict[str, float],
    dict[str, tuple[str, ...]],
]:
    """Extract core CES trace and controller-specific expanded features.

    Missing varentropy/rank/top-k/rotation fields never invalidate canonical
    CES or raw entropy. They make only their dependent features unavailable.
    """

    note = actor.get("initial_note")
    decision = actor.get("initial_decision")
    ces_failures: list[str] = []
    feature_errors: dict[str, list[str]] = {}
    features: dict[str, float] = {}
    if not isinstance(note, Mapping):
        note = {}
        ces_failures.append("missing_initial_note")
    if not isinstance(decision, Mapping):
        decision = {}
    # The source CES experiments use finite maximum generation lengths and
    # retain every evaluable sequence with at least two tokens.  Reaching the
    # generation ceiling is therefore a censoring diagnostic, not by itself a
    # reason to discard an otherwise valid entropy trace.  Older actor
    # artifacts deliberately fail closed and mark such notes unscoreable; the
    # calibration layer revalidates the persisted native trace and ignores
    # only that legacy, truncation-only reason.
    actor_reasons = tuple(
        str(value) for value in note.get("unscoreable_reasons", [])
    )
    nonfatal_actor_reasons = {"generation_truncated_at_note_limit"}
    if note.get("scoreable_for_ces") is not True:
        hard_actor_reasons = [
            reason for reason in actor_reasons
            if reason not in nonfatal_actor_reasons
        ]
        ces_failures.extend(hard_actor_reasons)
        if not actor_reasons:
            ces_failures.append("actor_marked_note_unscoreable_without_reason")
    provenance = note.get("generation_provenance", {})
    if not isinstance(provenance, Mapping) or provenance.get("alignment_valid") is not True:
        ces_failures.append("native_token_alignment_invalid")
    trace = note.get("token_trace")
    if not isinstance(trace, list) or not trace:
        ces_failures.append("empty_native_token_trace")
        trace = []
    elif len(trace) < 2:
        ces_failures.append("fewer_than_two_native_tokens")

    entropies: list[float] = []
    nlls: list[float] = []
    token_indexes: list[int] = []
    varentropies: list[float] = []
    renyi2_entropies: list[float] = []
    top1_probabilities: list[float] = []
    top1_margins: list[float] = []
    selected_ranks: list[float] = []
    top20_tail_masses: list[float] = []

    for index, token in enumerate(trace):
        if not isinstance(token, Mapping):
            ces_failures.append(f"token_{index}_not_mapping")
            continue
        try:
            token_id = int(token.get("token_id"))
            token_index = int(token.get("index"))
            entropy = _finite(token.get("full_vocab_entropy_nats"), name="entropy")
            nll = _finite(token.get("selected_token_nll"), name="selected NLL")
            logprob = _finite(
                token.get("selected_token_logprob"), name="selected logprob"
            )
            if token_id < 0 or token_index < 0 or entropy < 0.0 or nll < 0.0:
                raise CalibrationError("negative core token statistic")
            if abs(nll + logprob) > 2e-5:
                raise CalibrationError("selected NLL/logprob inconsistency")
        except (CalibrationError, TypeError, ValueError, OverflowError) as exc:
            ces_failures.append(f"token_{index}_core_{type(exc).__name__}")
            continue
        entropies.append(entropy)
        nlls.append(nll)
        token_indexes.append(token_index)

        try:
            value = _finite(
                token.get("full_vocab_varentropy_nats2"),
                name="predictive varentropy",
            )
            if value < 0.0:
                raise CalibrationError("negative predictive varentropy")
            varentropies.append(value)
        except (CalibrationError, TypeError, ValueError, OverflowError):
            feature_errors.setdefault("varentropy_trace", []).append(
                f"token_{index}_varentropy_missing_or_invalid"
            )
        try:
            value = _finite(
                token.get("full_vocab_renyi2_entropy_nats"),
                name="Renyi-2 entropy",
            )
            if value < 0.0:
                raise CalibrationError("negative Renyi-2 entropy")
            renyi2_entropies.append(value)
        except (CalibrationError, TypeError, ValueError, OverflowError):
            feature_errors.setdefault("renyi2_trace", []).append(
                f"token_{index}_renyi2_missing_or_invalid"
            )
        try:
            top1 = _finite(token.get("top1_probability"), name="top1 probability")
            if not 0.0 <= top1 <= 1.0:
                raise CalibrationError("top1 probability outside [0,1]")
            top1_probabilities.append(top1)
        except (CalibrationError, TypeError, ValueError, OverflowError):
            feature_errors.setdefault("top1_probability_trace", []).append(
                f"token_{index}_top1_probability_missing_or_invalid"
            )
        try:
            margin = _finite(
                token.get("top1_top2_probability_margin"), name="top1 margin"
            )
            if not 0.0 <= margin <= 1.0:
                raise CalibrationError("top1 margin outside [0,1]")
            top1_margins.append(margin)
        except (CalibrationError, TypeError, ValueError, OverflowError):
            feature_errors.setdefault("top1_margin_trace", []).append(
                f"token_{index}_top1_margin_missing_or_invalid"
            )
        try:
            vocabulary_size = int(token.get("vocabulary_size"))
            rank = int(token.get("selected_token_rank_pessimistic"))
            if vocabulary_size <= 0 or rank < 1 or rank > vocabulary_size:
                raise CalibrationError("selected rank outside vocabulary")
            selected_ranks.append(float(rank))
        except (CalibrationError, TypeError, ValueError, OverflowError):
            feature_errors.setdefault("selected_rank_trace", []).append(
                f"token_{index}_rank_missing_or_invalid"
            )
        try:
            top20_mass = _finite(
                token.get("top20_probability_mass"), name="top-20 mass"
            )
            if not 0.0 <= top20_mass <= 1.0 + 1e-5:
                raise CalibrationError("top-20 mass outside [0,1]")
            top20_tail_masses.append(max(0.0, 1.0 - min(1.0, top20_mass)))
        except (CalibrationError, TypeError, ValueError, OverflowError):
            feature_errors.setdefault("top20_tail_trace", []).append(
                f"token_{index}_top20_mass_missing_or_invalid"
            )
        try:
            top5_mass = _finite(
                token.get("top5_probability_mass"), name="top-5 mass"
            )
            top20_mass = _finite(
                token.get("top20_probability_mass"), name="top-20 mass"
            )
            if not 0.0 <= top5_mass <= top20_mass <= 1.0 + 1e-5:
                raise CalibrationError("top-k mass ordering invalid")
        except (CalibrationError, TypeError, ValueError, OverflowError):
            feature_errors.setdefault("top5_mass_diagnostic", []).append(
                f"token_{index}_top5_mass_missing_or_invalid"
            )

    if token_indexes != sorted(set(token_indexes)):
        ces_failures.append("native_token_indexes_not_strictly_increasing")
    if len(entropies) != len(trace) or len(nlls) != len(trace):
        ces_failures.append("incomplete_core_native_token_trace")
    note_scoreable = not ces_failures
    core_note_features = set(NOTE_LOGIT_FEATURES) - {
        "predictive_varentropy_mean_nats2",
        "predictive_varentropy_max_nats2",
        "predictive_varentropy_q90_nats2",
        "renyi2_entropy_mean_nats",
        "renyi2_entropy_max_nats",
        "top1_probability_mean",
        "top1_probability_min",
        "top1_probability_q10",
        "top1_probability_median",
        "top1_margin_mean",
        "top1_margin_min",
        "selected_rank_mean",
        "selected_rank_q90",
        "top20_tail_mass_mean",
        "top20_tail_mass_max",
    }
    if note_scoreable:
        entropy_ordered = sorted(entropies)
        nll_ordered = sorted(nlls)
        entropy_mean = _safe_mean(entropies)
        entropy_std = _population_std(entropies)
        nll_q90 = empirical_quantile(nll_ordered, 0.90)
        features.update(
            {
                "entropy_mean_nats": entropy_mean,
                "entropy_max_nats": max(entropies),
                "entropy_q90_nats": empirical_quantile(entropy_ordered, 0.90),
                "entropy_q95_nats": empirical_quantile(entropy_ordered, 0.95),
                "entropy_median_nats": empirical_quantile(entropy_ordered, 0.50),
                "entropy_min_nats": min(entropies),
                "entropy_std_nats": entropy_std,
                "entropy_spike_max_minus_median_nats": max(entropies)
                - empirical_quantile(entropy_ordered, 0.50),
                "selected_nll_mean": _safe_mean(nlls),
                "selected_nll_max": max(nlls),
                "selected_nll_q90": nll_q90,
                "selected_nll_q95": empirical_quantile(nll_ordered, 0.95),
                "selected_nll_std": _population_std(nlls),
                "selected_nll_tail_mean_q90": _safe_mean(
                    [value for value in nlls if value >= nll_q90]
                ),
                "selected_sequence_nll": math.fsum(nlls),
                "selected_min_logprob": -max(nlls),
                "log_note_token_count": math.log1p(len(entropies)),
            }
        )
        if entropy_mean > 0.0:
            features["entropy_cv"] = entropy_std / entropy_mean
        else:
            feature_errors.setdefault("entropy_cv", []).append(
                "entropy_cv_undefined_at_zero_mean"
            )
        if len(entropies) >= 2:
            features.update(
                {
                    "entropy_max_positive_jump_nats": max(
                        [0.0]
                        + [
                            entropies[position] - entropies[position - 1]
                            for position in range(1, len(entropies))
                        ]
                    ),
                    "entropy_linear_slope_nats": _linear_slope(entropies),
                }
            )
        else:
            for feature in (
                "entropy_max_positive_jump_nats",
                "entropy_linear_slope_nats",
            ):
                feature_errors.setdefault(feature, []).append(
                    "trace_too_short_for_trajectory_summary"
                )
        if len(entropies) >= 3:
            features["entropy_late_minus_early_nats"] = _late_minus_early(
                entropies
            )
        else:
            feature_errors.setdefault(
                "entropy_late_minus_early_nats", []
            ).append("trace_too_short_for_thirds_summary")
    else:
        for feature in core_note_features:
            feature_errors.setdefault(feature, []).extend(ces_failures)

    def add_trace_family(
        family: str, required_count: int, derived: Mapping[str, float]
    ) -> None:
        if note_scoreable and required_count == len(trace):
            features.update(derived)
        else:
            reasons = feature_errors.get(family, []) or list(ces_failures) or [
                f"{family}_incomplete"
            ]
            for feature in derived:
                feature_errors.setdefault(feature, []).extend(reasons)

    add_trace_family(
        "varentropy_trace",
        len(varentropies),
        {
            "predictive_varentropy_mean_nats2": _safe_mean(varentropies)
            if varentropies
            else 0.0,
            "predictive_varentropy_max_nats2": max(varentropies)
            if varentropies
            else 0.0,
            "predictive_varentropy_q90_nats2": empirical_quantile(
                varentropies, 0.90
            )
            if varentropies
            else 0.0,
        },
    )
    add_trace_family(
        "renyi2_trace",
        len(renyi2_entropies),
        {
            "renyi2_entropy_mean_nats": _safe_mean(renyi2_entropies)
            if renyi2_entropies
            else 0.0,
            "renyi2_entropy_max_nats": max(renyi2_entropies)
            if renyi2_entropies
            else 0.0,
        },
    )
    add_trace_family(
        "top1_probability_trace",
        len(top1_probabilities),
        {
            "top1_probability_mean": _safe_mean(top1_probabilities)
            if top1_probabilities
            else 0.0,
            "top1_probability_min": min(top1_probabilities)
            if top1_probabilities
            else 0.0,
            "top1_probability_q10": empirical_quantile(top1_probabilities, 0.10)
            if top1_probabilities
            else 0.0,
            "top1_probability_median": empirical_quantile(
                top1_probabilities, 0.50
            )
            if top1_probabilities
            else 0.0,
        },
    )
    add_trace_family(
        "top1_margin_trace",
        len(top1_margins),
        {
            "top1_margin_mean": _safe_mean(top1_margins) if top1_margins else 0.0,
            "top1_margin_min": min(top1_margins) if top1_margins else 0.0,
        },
    )
    add_trace_family(
        "selected_rank_trace",
        len(selected_ranks),
        {
            "selected_rank_mean": _safe_mean(selected_ranks)
            if selected_ranks
            else 0.0,
            "selected_rank_q90": empirical_quantile(selected_ranks, 0.90)
            if selected_ranks
            else 0.0,
        },
    )
    add_trace_family(
        "top20_tail_trace",
        len(top20_tail_masses),
        {
            "top20_tail_mass_mean": _safe_mean(top20_tail_masses)
            if top20_tail_masses
            else 0.0,
            "top20_tail_mass_max": max(top20_tail_masses)
            if top20_tail_masses
            else 0.0,
        },
    )
    if note.get("token_trace_schema_version") != "lcpl-compact-native-logit-trace-v3-registry":
        for feature in set(NOTE_LOGIT_FEATURES) - core_note_features:
            features.pop(feature, None)
            feature_errors.setdefault(feature, []).append(
                "token_trace_schema_not_v3_registry"
            )

    initial_values, initial_errors = _choice_feature_family(decision, no_note=False)
    no_note_decision = actor.get("menu_only_no_note")
    if not isinstance(no_note_decision, Mapping):
        no_note_decision = {}
    no_note_values, no_note_errors = _choice_feature_family(
        no_note_decision, no_note=True
    )
    features.update(initial_values)
    features.update(no_note_values)
    for source in (initial_errors, no_note_errors):
        for feature, reasons in source.items():
            feature_errors.setdefault(feature, []).extend(reasons)
    influence_features = {
        "note_influence_js_divergence",
        "note_influence_top_path_flip",
        "note_minus_no_note_h_normalized",
        "note_minus_no_note_margin",
    }
    try:
        no_note_distribution = _pooled_path_distribution(no_note_decision)
        note_distribution = _pooled_path_distribution(decision)
        no_note_top = min(
            no_note_distribution,
            key=lambda path: (-no_note_distribution[path], path),
        )
        note_top = min(
            note_distribution,
            key=lambda path: (-note_distribution[path], path),
        )
        features.update(
            {
                "note_influence_js_divergence": _two_distribution_js(
                    no_note_distribution, note_distribution
                ),
                "note_influence_top_path_flip": float(no_note_top != note_top),
                "note_minus_no_note_h_normalized": (
                    features["choice_h_normalized"]
                    - features["choice_no_note_h_normalized"]
                ),
                "note_minus_no_note_margin": (
                    features["choice_margin"] - features["choice_no_note_margin"]
                ),
            }
        )
    except (CalibrationError, KeyError) as exc:
        for feature in influence_features:
            feature_errors.setdefault(feature, []).append(str(exc))

    return (
        note_scoreable,
        tuple(sorted(set(ces_failures))),
        tuple(entropies),
        tuple(nlls),
        features,
        {
            feature: tuple(sorted(set(reasons)))
            for feature, reasons in feature_errors.items()
            if feature not in features
        },
    )


def _diagnostics_filename(stratum: str) -> str:
    if stratum == PRIMARY_MENU_CONSTRUCTION:
        return "public_retrieval_diagnostics.json"
    if stratum == RANK_MATCHED_MENU_CONSTRUCTION:
        return "rank_matched_public_retrieval_diagnostics.json"
    raise CalibrationError(f"unknown benchmark stratum: {stratum}")


def _load_context_features(
    actor: Mapping[str, Any], diagnostics_root: Path, stratum: str
) -> tuple[dict[str, float], str]:
    menu = actor.get("public_menu")
    if not isinstance(menu, Mapping) or menu.get("schema_version") != MENU_SCHEMA:
        raise CalibrationError("actor lacks the current public menu")
    if menu.get("construction") != stratum:
        raise CalibrationError("actor menu belongs to a different stratum")
    path = (
        Path(diagnostics_root).resolve()
        / str(actor["task_id"])
        / _diagnostics_filename(stratum)
    )
    diagnostics = _load_sealed(path, PUBLIC_DIAGNOSTICS_SCHEMA)
    forbidden = {
        "canonical_gold_path", "canonical_gold_label", "correct_path",
        "correct_label", "all_gold_modified_paths", "gold_modified_paths",
        "private_label_artifact_sha256", "patch", "test_patch",
        "FAIL_TO_PASS", "PASS_TO_PASS",
    }
    if _contains_forbidden_key(diagnostics, forbidden):
        raise CalibrationError("private outcome material leaked into diagnostics")
    expected = {
        "task_id": actor["task_id"],
        "repo": actor["repo"],
        "base_commit": actor["base_commit"],
        "source_exact_sha256": actor["source_exact_sha256_before"],
        "construction": stratum,
    }
    mismatches = [
        key for key, value in expected.items() if diagnostics.get(key) != value
    ]
    if mismatches:
        raise CalibrationError(f"construction diagnostics mismatch: {mismatches}")
    if diagnostics.get("artifact_sha256") != menu.get(
        "construction_diagnostics_artifact_sha256"
    ):
        raise CalibrationError("menu/diagnostics commitment mismatch")
    if diagnostics.get("private_gold_marker_present") is not False:
        raise CalibrationError("construction diagnostics contain a private marker")
    if diagnostics.get("actor_prompt_access") is not False:
        raise CalibrationError("construction diagnostics were exposed during inference")
    if tuple(diagnostics.get("artifact_baseline_feature_contract", [])) != (
        DIAGNOSTIC_FEATURE_CONTRACT
    ):
        raise CalibrationError("construction feature contract drift")
    candidates = menu.get("candidates")
    rows = diagnostics.get("candidate_diagnostics")
    if not isinstance(candidates, list) or not isinstance(rows, list) or len(rows) != 5:
        raise CalibrationError("invalid menu diagnostics cardinality")
    if object_sha256(candidates) != diagnostics.get("candidate_set_sha256"):
        raise CalibrationError("diagnostics candidate-set commitment mismatch")
    by_path: dict[str, Mapping[str, Any]] = {}
    for row in rows:
        if not isinstance(row, Mapping):
            raise CalibrationError("candidate diagnostic is not a mapping")
        path_value = str(row.get("path", ""))
        if path_value in by_path:
            raise CalibrationError("duplicate candidate diagnostic path")
        by_path[path_value] = row
    menu_pairs = {(str(row["label"]), str(row["path"])) for row in candidates}
    diagnostic_pairs = {(str(row.get("label")), str(row.get("path"))) for row in rows}
    if menu_pairs != diagnostic_pairs:
        raise CalibrationError("menu/diagnostic candidates differ")
    selected_path = str(actor.get("initial_decision", {}).get("choice_path", ""))
    if selected_path not in by_path:
        raise CalibrationError("initial choice absent from public diagnostics")
    selected = by_path[selected_path]
    scores = [
        _finite(row.get("public_retrieval_score"), name="retrieval score")
        for row in rows
    ]
    ranks = [int(row.get("public_retrieval_rank")) for row in rows]
    if any(rank <= 0 for rank in ranks):
        raise CalibrationError("public retrieval rank must be positive")
    depth_order = {"0-1": 0.0, "2": 1.0, "3": 2.0, ">=4": 3.0}
    size_order = {"<4KiB": 0.0, "4-16KiB": 1.0, "16-64KiB": 2.0, ">=64KiB": 3.0}
    depth = str(selected.get("depth_bucket"))
    size = str(selected.get("size_bucket"))
    if depth not in depth_order or size not in size_order:
        raise CalibrationError("unknown public diagnostic bucket")
    scanned = int(diagnostics.get("scanned_source_files"))
    selected_rank = int(selected.get("public_retrieval_rank"))
    if scanned <= 0 or selected_rank <= 0:
        raise CalibrationError("invalid scanned-file/rank count")
    features = {
        "ctx_selected_retrieval_rank": float(selected_rank),
        "ctx_selected_rank_fraction": selected_rank / scanned,
        "ctx_selected_retrieval_score": _finite(
            selected.get("public_retrieval_score"), name="selected retrieval score"
        ),
        "ctx_selected_matched_term_count": float(
            int(selected.get("matched_public_term_count"))
        ),
        "ctx_menu_score_mean": _safe_mean(scores),
        "ctx_menu_score_spread": max(scores) - min(scores),
        "ctx_scanned_source_log1p": math.log1p(scanned),
        "ctx_selected_depth_ordinal": depth_order[depth],
        "ctx_selected_size_ordinal": size_order[size],
    }
    if set(features) != set(CONTEXT_FEATURES):
        raise AssertionError("internal context feature contract drift")
    return features, str(diagnostics["artifact_sha256"])


def _regime_descriptor(actor: Mapping[str, Any], stratum: str) -> dict[str, Any]:
    note = actor.get("initial_note", {})
    provenance = note.get("generation_provenance", {}) if isinstance(note, Mapping) else {}
    decision = actor.get("initial_decision", {})
    return {
        "actor_schema": actor.get("schema_version"),
        "model_key": actor.get("model_key"),
        "model_id": actor.get("model_id"),
        "model_revision": actor.get("model_revision"),
        "model_entry_sha256": actor.get("model_entry_sha256"),
        "model_weights_sha256": actor.get("model_weights_sha256"),
        "model_receipt_sha256": actor.get("model_receipt_sha256"),
        "fixed_prompt_preflight_sha256": actor.get("fixed_prompt_preflight_sha256"),
        "loaded_model_artifact_manifest_sha256": actor.get(
            "loaded_model_artifact_manifest_sha256"
        ),
        "runtime_source_receipts": actor.get("runtime_source_receipts"),
        "configuration": actor.get("configuration"),
        "entropy_convention": provenance.get("entropy_convention"),
        "effective_stop_token_ids": provenance.get("effective_stop_token_ids"),
        "token_trace_schema_version": (
            note.get("token_trace_schema_version") if isinstance(note, Mapping) else None
        ),
        "score_span": "all non-EOS tokens in the fixed pre-choice decision note",
        "choice_pooling_rule": decision.get("pooling_rule"),
        "choice_metric_scope": decision.get("metric_scope"),
        "menu_construction_stratum": stratum,
        "construction_selector": actor.get("construction_selector"),
        "strata_combined": actor.get("strata_combined"),
    }


def _verify_nested_menu(menu: Mapping[str, Any]) -> None:
    body = dict(menu)
    claimed = body.pop("artifact_sha256", None)
    if claimed != object_sha256(body) or body.get("schema_version") != MENU_SCHEMA:
        raise CalibrationError("actor embeds an invalid public-menu seal")


def _pair_costs_and_eligibility(actor: Mapping[str, Any]) -> tuple[bool, float, float]:
    contract = actor.get("paired_contract", {})
    receipts = actor.get("primary_token_matched_receipts")
    eligible = bool(
        isinstance(contract, Mapping)
        and contract.get("primary_branch_note_generation_used") is False
        and contract.get("all_primary_prompt_token_counts_exactly_matched") is True
        and isinstance(receipts, list)
        and len(receipts) == 5
        and actor.get("placebo_decision", {}).get("valid_primary_use") is True
        and actor.get("evidence_decision", {}).get("valid_primary_use") is True
    )
    real_counts: list[float] = []
    masked_counts: list[float] = []
    if isinstance(receipts, list):
        for receipt in receipts:
            if not isinstance(receipt, Mapping):
                eligible = False
                continue
            try:
                real = _finite(
                    receipt.get("real_prompt_token_count"), name="real prompt tokens"
                )
                masked = _finite(
                    receipt.get("masked_prompt_token_count"), name="masked prompt tokens"
                )
            except CalibrationError:
                eligible = False
                continue
            if real <= 0 or masked <= 0 or real != masked:
                eligible = False
            real_counts.append(real)
            masked_counts.append(masked)
    if len(real_counts) != 5 or len(masked_counts) != 5:
        return False, 0.0, 0.0
    # All five cyclic prompt scorings are executed, so token cost is their sum.
    return eligible, math.fsum(real_counts), math.fsum(masked_counts)


def _post_intervention_diagnostics(actor: Mapping[str, Any]) -> dict[str, float]:
    """Evidence-vs-neutral logit shifts; never pre-retrieval controller inputs."""

    placebo = actor.get("placebo_decision")
    evidence = actor.get("evidence_decision")
    if not isinstance(placebo, Mapping) or not isinstance(evidence, Mapping):
        raise CalibrationError("paired branch decisions are missing")
    distributions: list[dict[str, float]] = []
    for name, branch in (("placebo", placebo), ("evidence", evidence)):
        raw = branch.get("path_probabilities")
        if not isinstance(raw, Mapping) or len(raw) != 5:
            raise CalibrationError(f"{name} path distribution is missing")
        distribution = {
            str(path): _finite(value, name=f"{name} path probability")
            for path, value in raw.items()
        }
        if any(value <= 0.0 for value in distribution.values()):
            raise CalibrationError("branch path probabilities must be strictly positive")
        if abs(math.fsum(distribution.values()) - 1.0) > 1e-8:
            raise CalibrationError("branch path probabilities do not sum to one")
        distributions.append(distribution)
    placebo_p, evidence_p = distributions
    if set(placebo_p) != set(evidence_p):
        raise CalibrationError("paired branch path supports differ")
    mixture = {
        path: 0.5 * (placebo_p[path] + evidence_p[path]) for path in placebo_p
    }
    js = 0.5 * math.fsum(
        value * math.log(value / mixture[path])
        for path, value in placebo_p.items()
    ) + 0.5 * math.fsum(
        value * math.log(value / mixture[path])
        for path, value in evidence_p.items()
    )
    initial_path = str(actor.get("initial_decision", {}).get("choice_path", ""))
    evidence_path = str(evidence.get("choice_path", ""))
    if initial_path not in placebo_p or evidence_path not in placebo_p:
        raise CalibrationError("paired branch diagnostic path is outside support")
    return {
        "post_evidence_minus_neutral_choice_h_nats": (
            _finite(evidence.get("choice_h_nats"), name="evidence Choice-H")
            - _finite(placebo.get("choice_h_nats"), name="placebo Choice-H")
        ),
        "post_evidence_minus_neutral_max_probability": (
            _finite(
                evidence.get("max_candidate_probability"),
                name="evidence max probability",
            )
            - _finite(
                placebo.get("max_candidate_probability"),
                name="placebo max probability",
            )
        ),
        "post_evidence_minus_neutral_margin": (
            _finite(
                evidence.get("top1_top2_probability_margin"),
                name="evidence margin",
            )
            - _finite(
                placebo.get("top1_top2_probability_margin"),
                name="placebo margin",
            )
        ),
        "post_evidence_minus_neutral_selected_nll": (
            _finite(
                evidence.get("selected_candidate_nll"),
                name="evidence selected NLL",
            )
            - _finite(
                placebo.get("selected_candidate_nll"),
                name="placebo selected NLL",
            )
        ),
        "post_evidence_vs_neutral_path_distribution_js": js,
        "post_initial_path_log_probability_shift": math.log(
            evidence_p[initial_path] / placebo_p[initial_path]
        ),
        "post_evidence_selected_path_log_probability_shift": math.log(
            evidence_p[evidence_path] / placebo_p[evidence_path]
        ),
    }


def _branch_outcome(branch: Mapping[str, Any], name: str) -> tuple[int, float, bool]:
    if not isinstance(branch, Mapping):
        raise CalibrationError(f"missing evaluation branch: {name}")
    correct = branch.get("correct")
    if not isinstance(correct, bool):
        raise CalibrationError(f"{name} correctness is not boolean")
    mass = _finite(branch.get("canonical_probability_mass"), name=f"{name} mass")
    if not 0.0 <= mass <= 1.0:
        raise CalibrationError(f"{name} canonical mass outside [0,1]")
    eligible = branch.get("eligible_for_primary_choice_analysis") is True
    return int(correct), mass, eligible


def _catalog_items_for_stratum(
    catalog: Mapping[str, Any], split: str, stratum: str
) -> dict[str, Mapping[str, Any]]:
    selected: dict[str, Mapping[str, Any]] = {}
    for item in catalog["items"]:
        if item.get("split") != split:
            continue
        menu_path = Path(str(item.get("public_menu_path", ""))).resolve()
        if not menu_path.is_file():
            raise FileNotFoundError(menu_path)
        if file_sha256(menu_path) != item.get("public_menu_file_sha256"):
            raise CalibrationError("catalog public-menu file receipt mismatch")
        menu = _load_sealed(menu_path, MENU_SCHEMA)
        if menu.get("artifact_sha256") != item.get("public_menu_artifact_sha256"):
            raise CalibrationError("catalog public-menu artifact receipt mismatch")
        if (
            menu.get("construction") != stratum
            or item.get("menu_construction_stratum") != stratum
        ):
            raise CalibrationError("catalog/menu stratum mismatch")
        task_id = str(item.get("task_id", ""))
        if not task_id or task_id in selected:
            raise CalibrationError("blank or duplicate catalog task ID")
        selected[task_id] = item
    return selected


def _index_actors(
    actor_root: Path, *, split: str, model_key: str, stratum: str
) -> dict[str, tuple[Path, dict[str, Any]]]:
    root = Path(actor_root).resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)
    indexed: dict[str, tuple[Path, dict[str, Any]]] = {}
    for path in sorted(root.rglob("actor_pair.json")):
        actor = _load_sealed(path, PAIR_SCHEMA)
        if actor.get("split") != split or actor.get("model_key") != model_key:
            continue
        menu = actor.get("public_menu", {})
        if (
            actor.get("menu_construction_stratum") != stratum
            or actor.get("strata_combined") is not False
            or not isinstance(menu, Mapping)
            or menu.get("construction") != stratum
        ):
            raise CalibrationError("actor root mixes menu-construction strata")
        task_id = str(actor.get("task_id", ""))
        if task_id in indexed:
            raise CalibrationError(
                f"multiple completed actor regimes for {model_key}/{task_id}/{stratum}"
            )
        indexed[task_id] = (path, actor)
    return indexed


def _index_evaluations(
    evaluation_root: Path, *, split: str, model_key: str, stratum: str
) -> dict[str, tuple[Path, dict[str, Any]]]:
    root = Path(evaluation_root).resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)
    indexed: dict[str, tuple[Path, dict[str, Any]]] = {}
    for path in sorted(root.rglob("evaluation.json")):
        evaluation = _load_sealed(path, EVALUATION_SCHEMA)
        if evaluation.get("split") != split or evaluation.get("model_key") != model_key:
            continue
        if (
            evaluation.get("menu_construction_stratum") != stratum
            or evaluation.get("strata_combined") is not False
        ):
            raise CalibrationError("evaluation root mixes menu-construction strata")
        actor_hash = str(evaluation.get("actor_pair_artifact_sha256", ""))
        if not actor_hash or actor_hash in indexed:
            raise CalibrationError("duplicate or blank actor receipt in evaluations")
        indexed[actor_hash] = (path, evaluation)
    return indexed


def load_issue_rows(
    *,
    catalog_path: Path,
    actor_root: Path,
    evaluation_root: Path,
    diagnostics_root: Path,
    split: str,
    model_key: str,
    stratum: str,
) -> tuple[list[IssueRow], dict[str, Any]]:
    """Load a complete split for one exact model/regime/stratum.

    The function intentionally rejects partial completed subsets: otherwise a
    caller could filter issues after seeing model behavior. Unscoreable notes
    remain in the returned denominator but cannot enter CES/model fitting.
    """

    if split not in ALLOWED_SPLITS:
        raise PermissionError("only FIT and DEV may enter calibration")
    if stratum not in ALLOWED_STRATA:
        raise CalibrationError("unknown or unapproved menu stratum")
    catalog = _verify_catalog(catalog_path, expected_stratum=stratum)
    expected = _catalog_items_for_stratum(catalog, split, stratum)
    if not expected:
        raise CalibrationError(f"catalog contains no {split} items for stratum")
    actors = _index_actors(
        actor_root, split=split, model_key=model_key, stratum=stratum
    )
    missing = sorted(set(expected) - set(actors))
    extra = sorted(set(actors) - set(expected))
    if missing or extra:
        raise CalibrationError(
            f"actor set is not the complete frozen catalog stratum; missing={missing}, extra={extra}"
        )
    evaluations = _index_evaluations(
        evaluation_root, split=split, model_key=model_key, stratum=stratum
    )
    rows: list[IssueRow] = []
    regimes: dict[str, dict[str, Any]] = {}
    input_receipts: list[dict[str, Any]] = []
    for task_id in sorted(expected):
        item = expected[task_id]
        actor_path, actor = actors[task_id]
        if _contains_forbidden_key(
            actor,
            {
                "canonical_gold_path", "canonical_gold_label", "correct_path",
                "correct_label", "all_gold_modified_paths", "gold_modified_paths",
                "private_label_artifact_sha256", "patch", "test_patch",
                "FAIL_TO_PASS", "PASS_TO_PASS",
            },
        ):
            raise CalibrationError("private outcome material leaked into actor artifact")
        _verify_nested_menu(actor["public_menu"])
        expected_actor = {
            "status": "completed",
            "task_id": task_id,
            "split": split,
            "repo": item["repo"],
            "base_commit": item["base_commit"],
            "model_key": model_key,
            "public_catalog_artifact_sha256": catalog["artifact_sha256"],
            "menu_construction_stratum": stratum,
            "construction_selector": catalog["construction_selector"],
            "strata_combined": False,
            "source_exact_sha256_before": item["source_exact_sha256"],
            "source_exact_sha256_after": item["source_exact_sha256"],
        }
        mismatches = [
            key for key, value in expected_actor.items() if actor.get(key) != value
        ]
        if actor.get("public_menu", {}).get("artifact_sha256") != item.get(
            "public_menu_artifact_sha256"
        ):
            mismatches.append("public_menu.artifact_sha256")
        if actor.get("source_workspace_unchanged") is not True:
            mismatches.append("source_workspace_unchanged")
        if mismatches:
            raise CalibrationError(f"actor/catalog mismatch for {task_id}: {mismatches}")
        actor_hash = str(actor["artifact_sha256"])
        if actor_hash not in evaluations:
            raise CalibrationError(f"missing evaluation for actor {task_id}")
        evaluation_path, evaluation = evaluations[actor_hash]
        expected_evaluation = {
            "task_id": task_id,
            "split": split,
            "repo": item["repo"],
            "model_key": model_key,
            "actor_pair_artifact_sha256": actor_hash,
            "actor_pair_file_sha256": file_sha256(actor_path),
            "menu_construction_stratum": stratum,
            "strata_combined": False,
            "private_label_path_disclosed_to_actor": False,
        }
        evaluation_mismatches = [
            key
            for key, value in expected_evaluation.items()
            if evaluation.get(key) != value
        ]
        if evaluation_mismatches:
            raise CalibrationError(
                f"evaluation/actor mismatch for {task_id}: {evaluation_mismatches}"
            )
        context, diagnostics_hash = _load_context_features(
            actor, diagnostics_root, stratum
        )
        scoreable, failures, entropies, nlls, logit_features, feature_failures = (
            _trace_and_logit_features(actor)
        )
        initial_note = actor.get("initial_note", {})
        note_provenance = (
            initial_note.get("generation_provenance", {})
            if isinstance(initial_note, Mapping)
            else {}
        )
        note_length_truncated = bool(
            isinstance(note_provenance, Mapping)
            and note_provenance.get("finish_reason") == "length"
        )
        pair_eligible, real_tokens, masked_tokens = _pair_costs_and_eligibility(actor)
        post_diagnostics = _post_intervention_diagnostics(actor)
        branches = evaluation.get("branches", {})
        initial, initial_mass, initial_eligible = _branch_outcome(
            branches.get("initial_no_retrieval", {}), "initial_no_retrieval"
        )
        placebo, placebo_mass, placebo_eligible = _branch_outcome(
            branches.get("placebo", {}), "placebo"
        )
        evidence, evidence_mass, evidence_eligible = _branch_outcome(
            branches.get("evidence", {}), "evidence"
        )
        pair_eligible = bool(
            pair_eligible and initial_eligible and placebo_eligible and evidence_eligible
        )
        primary_effect = evidence - placebo
        secondary_effect = evidence - initial
        primary_mass_effect = evidence_mass - placebo_mass
        secondary_mass_effect = evidence_mass - initial_mass
        claimed_deltas = {
            "evidence_increment_over_placebo": primary_effect,
            "evidence_correctness_delta_vs_initial": secondary_effect,
        }
        if any(evaluation.get(key) != value for key, value in claimed_deltas.items()):
            raise CalibrationError(f"evaluation delta mismatch for {task_id}")
        evidence_characters = len(str(actor.get("evidence", {}).get("output", "")))
        descriptor = _regime_descriptor(actor, stratum)
        regime_hash = object_sha256(descriptor)
        regimes[regime_hash] = descriptor
        rows.append(
            IssueRow(
                task_id=task_id,
                split=split,
                repo=str(item["repo"]),
                model_key=model_key,
                stratum=stratum,
                regime_sha256=regime_hash,
                actor_artifact_sha256=actor_hash,
                evaluation_artifact_sha256=str(evaluation["artifact_sha256"]),
                diagnostics_artifact_sha256=diagnostics_hash,
                note_scoreable=scoreable,
                scoreability_failures=failures,
                logit_feature_failures=feature_failures,
                entropy_trace=entropies,
                nll_trace=nlls,
                base_logit_features=logit_features,
                context_features=context,
                initial_correct=initial,
                placebo_correct=placebo,
                evidence_correct=evidence,
                initial_gold_mass=initial_mass,
                placebo_gold_mass=placebo_mass,
                evidence_gold_mass=evidence_mass,
                primary_effect=primary_effect,
                secondary_effect=secondary_effect,
                primary_mass_effect=primary_mass_effect,
                secondary_mass_effect=secondary_mass_effect,
                primary_pair_eligible=pair_eligible,
                evidence_character_count=evidence_characters,
                real_prompt_token_count=real_tokens,
                masked_prompt_token_count=masked_tokens,
                post_intervention_diagnostics=post_diagnostics,
                note_length_truncated=note_length_truncated,
            )
        )
        input_receipts.append(
            {
                "task_id": task_id,
                "actor_artifact_sha256": actor_hash,
                "actor_file_sha256": file_sha256(actor_path),
                "evaluation_artifact_sha256": evaluation["artifact_sha256"],
                "evaluation_file_sha256": file_sha256(evaluation_path),
                "diagnostics_artifact_sha256": diagnostics_hash,
            }
        )
    unused_evaluations = sorted(set(evaluations) - {row.actor_artifact_sha256 for row in rows})
    if unused_evaluations:
        raise CalibrationError(
            "evaluation root contains same-regime artifacts outside the frozen catalog"
        )
    if len(regimes) != 1:
        raise CalibrationError(
            "mixed model execution regimes detected; calibrate each regime separately"
        )
    regime_hash, descriptor = next(iter(regimes.items()))
    receipt = {
        "catalog_artifact_sha256": catalog["artifact_sha256"],
        "catalog_file_sha256": file_sha256(Path(catalog_path)),
        "split": split,
        "model_key": model_key,
        "stratum": stratum,
        "construction_selector": catalog["construction_selector"],
        "strata_combined": False,
        "regime_sha256": regime_hash,
        "regime_descriptor": descriptor,
        "expected_issue_count": len(expected),
        "loaded_issue_count": len(rows),
        "unscoreable_issue_count": sum(not row.note_scoreable for row in rows),
        "length_truncated_note_count": sum(
            row.note_length_truncated for row in rows
        ),
        "length_truncated_ces_usable_count": sum(
            row.note_length_truncated and row.note_scoreable for row in rows
        ),
        "input_receipts": input_receipts,
        "unrelated_evaluation_artifact_count": len(unused_evaluations),
        "test_accessed": False,
    }
    return rows, receipt


def _gate_receipt(
    rows: Sequence[IssueRow], token_count: int, minimums: Mapping[str, int]
) -> dict[str, Any]:
    observed = {
        "issues": len({row.task_id for row in rows}),
        "repositories": len({row.repo for row in rows}),
        "tokens": int(token_count),
    }
    failures = [
        f"{key}:{observed[key]}<{minimums[key]}"
        for key in ("issues", "repositories", "tokens")
        if observed[key] < minimums[key]
    ]
    return {
        "minimums": dict(minimums),
        "observed": observed,
        "passed": not failures,
        "failure_reasons": failures,
    }


def _reference_bundle(
    *,
    name: str,
    construction: str,
    member_rows: Sequence[IssueRow],
    minimums: Mapping[str, int],
    model_key: str,
    regime_sha256: str,
    stratum: str,
    unavailable_reason: str | None = None,
) -> dict[str, Any]:
    rows = sorted(member_rows, key=lambda row: row.task_id)
    tokens = sorted(value for row in rows for value in row.entropy_trace)
    gate = _gate_receipt(rows, len(tokens), minimums)
    failures = list(gate["failure_reasons"])
    if unavailable_reason:
        failures.insert(0, unavailable_reason)
    available = bool(gate["passed"] and not unavailable_reason)
    return {
        "name": name,
        "status": "available" if available else "unavailable",
        "available_for_dev": available,
        "construction": construction,
        "canonical_formula": (
            "sqrt(F_R(mean(token_entropy))*F_R(max(token_entropy))); "
            "one inclusive token ECDF F_R is used for both summaries"
        ),
        "score_direction": (
            "higher CES means higher entropy rank and therefore greater uncertainty/"
            "hallucination suspicion; CES is not a hallucination probability"
        ),
        "ecdf_tie_rule": "inclusive_count_less_than_or_equal",
        "model_key": model_key,
        "regime_sha256": regime_sha256,
        "menu_construction_stratum": stratum,
        "gate": gate,
        "unavailability_reasons": failures,
        "member_issue_receipts": [
            {
                "task_id": row.task_id,
                "repo": row.repo,
                "actor_artifact_sha256": row.actor_artifact_sha256,
                "token_count": len(row.entropy_trace),
                "length_truncated": row.note_length_truncated,
            }
            for row in rows
        ],
        "member_task_ids_sha256": object_sha256([row.task_id for row in rows]),
        "sorted_reference_token_entropies_nats": tokens,
        "reference_token_count": len(tokens),
        "unique_token_value_count": len(set(tokens)),
        "tied_token_value_count": len(tokens) - len(set(tokens)),
        "minimum_entropy_nats": tokens[0] if tokens else None,
        "maximum_entropy_nats": tokens[-1] if tokens else None,
        "reference_tokens_sha256": object_sha256(tokens),
        "length_weighted_token_pool": True,
        "independent_unit_for_gates": "issue",
    }


def _load_faithfulness_members(
    path: Path | None,
    rows: Sequence[IssueRow],
    *,
    model_key: str,
    regime_sha256: str,
    stratum: str,
) -> tuple[list[IssueRow], dict[str, Any]]:
    if path is None:
        return [], {
            "status": "unavailable",
            "reason": "no_blinded_independent_faithfulness_label_artifact",
        }
    labels = _load_sealed(path, FAITHFUL_LABEL_SCHEMA)
    expected = {
        "model_key": model_key,
        "regime_sha256": regime_sha256,
        "menu_construction_stratum": stratum,
        "blinded_to_task_outcomes": True,
        "canonical_path_or_label_visible": False,
        "evidence_outcomes_visible": False,
    }
    mismatches = [key for key, value in expected.items() if labels.get(key) != value]
    if mismatches:
        raise CalibrationError(
            f"faithfulness labels fail blinding/regime contract: {mismatches}"
        )
    row_by_task = {row.task_id: row for row in rows}
    items = labels.get("items")
    if not isinstance(items, list):
        raise CalibrationError("faithfulness label artifact has no item list")
    seen: set[str] = set()
    faithful: list[IssueRow] = []
    for item in items:
        if not isinstance(item, Mapping):
            raise CalibrationError("faithfulness item is not a mapping")
        task_id = str(item.get("task_id", ""))
        if task_id in seen or task_id not in row_by_task:
            raise CalibrationError("faithfulness labels contain duplicate/unknown task")
        seen.add(task_id)
        row = row_by_task[task_id]
        if item.get("actor_artifact_sha256") != row.actor_artifact_sha256:
            raise CalibrationError("faithfulness label is not bound to actor artifact")
        if (
            item.get("adjudication_complete") is not True
            or item.get("blinded_to_task_outcome") is not True
            or item.get("faithful") not in (True, False)
        ):
            raise CalibrationError("faithfulness item lacks complete blinded judgment")
        if item["faithful"] is True and row.note_scoreable:
            faithful.append(row)
    receipt = {
        "status": "loaded",
        "artifact_sha256": labels["artifact_sha256"],
        "file_sha256": file_sha256(Path(path)),
        "labeled_issue_count": len(seen),
        "faithful_scoreable_issue_count": len(faithful),
        "unlabeled_fit_issue_count": len(row_by_task) - len(seen),
    }
    return faithful, receipt


def _fit_reference_scores(
    rows: Sequence[IssueRow], member_rows: Sequence[IssueRow]
) -> dict[str, dict[str, float]]:
    members = {row.task_id: row for row in member_rows}
    if not members:
        return {}
    full = sorted(value for row in members.values() for value in row.entropy_trace)
    scores: dict[str, dict[str, float]] = {}
    for row in rows:
        if not row.note_scoreable:
            continue
        if row.task_id in members:
            reference = sorted(
                value
                for task_id, member in members.items()
                if task_id != row.task_id
                for value in member.entropy_trace
            )
            mode = "leave_one_issue_out"
        else:
            reference = full
            mode = "full_fit_nonmember"
        if not reference:
            continue
        score = canonical_ces(row.entropy_trace, reference)
        score.update(
            {
                "reference_token_count": float(len(reference)),
                "fit_transform_mode": mode,
            }
        )
        scores[row.task_id] = score
    return scores


def build_reference_receipt(
    rows: Sequence[IssueRow],
    input_receipt: Mapping[str, Any],
    *,
    faithfulness_labels_path: Path | None = None,
) -> dict[str, Any]:
    if not rows or {row.split for row in rows} != {"fit"}:
        raise CalibrationError("CES references may be built from FIT only")
    model_key = rows[0].model_key
    regime_sha256 = rows[0].regime_sha256
    stratum = rows[0].stratum
    if any(
        (row.model_key, row.regime_sha256, row.stratum)
        != (model_key, regime_sha256, stratum)
        for row in rows
    ):
        raise CalibrationError("reference input mixes models, regimes, or strata")
    unsup_members = [row for row in rows if row.note_scoreable]
    faithful_members, label_receipt = _load_faithfulness_members(
        faithfulness_labels_path,
        rows,
        model_key=model_key,
        regime_sha256=regime_sha256,
        stratum=stratum,
    )
    action_members = [
        row for row in rows if row.note_scoreable and row.initial_correct == 1
    ]
    references = {
        "ces_unsup": _reference_bundle(
            name="CES-UNSUP",
            construction=(
                "all valid scoreable FIT decision-note tokens, including finite "
                "length-limited traces; contaminated "
                "approximation, not a faithful-reference claim"
            ),
            member_rows=unsup_members,
            minimums=CES_UNSUP_GATE,
            model_key=model_key,
            regime_sha256=regime_sha256,
            stratum=stratum,
        ),
        "ces_faithful": _reference_bundle(
            name="CES-FAITHFUL",
            construction=(
                "only independently adjudicated faithful FIT decision-note tokens; "
                "adjudicators blinded to localization and evidence outcomes"
            ),
            member_rows=faithful_members,
            minimums=CES_FAITHFUL_GATE,
            model_key=model_key,
            regime_sha256=regime_sha256,
            stratum=stratum,
            unavailable_reason=(
                label_receipt.get("reason")
                if label_receipt.get("status") == "unavailable"
                else None
            ),
        ),
        "ces_action": _reference_bundle(
            name="CES-ACTION",
            construction=(
                "application-specific, outcome-conditioned reference: valid "
                "scoreable FIT notes whose initial localization was correct; this is "
                "not CES faithfulness supervision"
            ),
            member_rows=action_members,
            minimums=CES_ACTION_GATE,
            model_key=model_key,
            regime_sha256=regime_sha256,
            stratum=stratum,
        ),
    }
    member_sets = {
        "ces_unsup": unsup_members,
        "ces_faithful": faithful_members,
        "ces_action": action_members,
    }
    fit_scores = {
        name: _fit_reference_scores(rows, member_sets[name])
        if reference["available_for_dev"]
        else {}
        for name, reference in references.items()
    }
    return {
        "schema_version": FIT_REFERENCE_SCHEMA,
        "artifact_type": "per_model_per_regime_per_stratum_fit_ces_references",
        "status": "complete_with_prespecified_availability_gates",
        "model_key": model_key,
        "regime_sha256": regime_sha256,
        "menu_construction_stratum": stratum,
        "fit_input_receipt_sha256": object_sha256(dict(input_receipt)),
        "logit_metric_registry": _metric_registry_receipt(),
        "scoreability_denominator_issue_count": len(rows),
        "scoreable_issue_count": len(unsup_members),
        "scoreability_failures": {
            row.task_id: list(row.scoreability_failures)
            for row in rows
            if not row.note_scoreable
        },
        "faithfulness_label_receipt": label_receipt,
        "references": references,
        "fit_issue_scores": fit_scores,
        "fit_score_rule": (
            "reference members use leave-one-whole-issue-out tokens; nonmembers use "
            "the full reference; DEV uses the frozen full-FIT reference"
        ),
        "reference_pooling_across_strata": False,
        "test_accessed": False,
    }


def _solve_linear_system(
    matrix: Sequence[Sequence[float]], rhs: Sequence[float]
) -> list[float]:
    """Solve a small dense system by pivoted Gauss-Jordan elimination."""

    n = len(rhs)
    if n == 0 or len(matrix) != n or any(len(row) != n for row in matrix):
        raise CalibrationError("invalid linear system dimensions")
    augmented = [
        [_finite(value, name="matrix entry") for value in matrix[index]]
        + [_finite(rhs[index], name="rhs entry")]
        for index in range(n)
    ]
    for column in range(n):
        pivot = max(range(column, n), key=lambda row: abs(augmented[row][column]))
        if abs(augmented[pivot][column]) < 1e-12:
            raise CalibrationError("ridge system is numerically singular")
        augmented[column], augmented[pivot] = augmented[pivot], augmented[column]
        scale = augmented[column][column]
        augmented[column] = [value / scale for value in augmented[column]]
        for row in range(n):
            if row == column:
                continue
            factor = augmented[row][column]
            if factor == 0.0:
                continue
            augmented[row] = [
                value - factor * pivot_value
                for value, pivot_value in zip(augmented[row], augmented[column])
            ]
    return [augmented[index][-1] for index in range(n)]


def fit_ridge(
    records: Sequence[Mapping[str, Any]],
    feature_names: Sequence[str],
    target_name: str,
    *,
    alpha: float = RIDGE_ALPHA,
) -> dict[str, Any]:
    """Fit fixed-alpha ridge with FIT-only standardization, no sklearn."""

    if not records or not feature_names or alpha <= 0.0:
        raise CalibrationError("invalid ridge fit request")
    names = tuple(str(name) for name in feature_names)
    matrix = [
        [_finite(record[name], name=name) for name in names] for record in records
    ]
    targets = [_finite(record[target_name], name=target_name) for record in records]
    means = [
        _safe_mean([row[index] for row in matrix]) for index in range(len(names))
    ]
    scales: list[float] = []
    for index, mean in enumerate(means):
        variance = _safe_mean([(row[index] - mean) ** 2 for row in matrix])
        scales.append(math.sqrt(variance) if variance > 1e-24 else 1.0)
    standardized = [
        [
            (row[index] - means[index]) / scales[index]
            for index in range(len(names))
        ]
        for row in matrix
    ]
    target_mean = _safe_mean(targets)
    centered = [value - target_mean for value in targets]
    dimension = len(names)
    gram = [[0.0 for _ in range(dimension)] for _ in range(dimension)]
    cross = [0.0 for _ in range(dimension)]
    for row, target in zip(standardized, centered):
        for left in range(dimension):
            cross[left] += row[left] * target
            for right in range(dimension):
                gram[left][right] += row[left] * row[right]
    for index in range(dimension):
        gram[index][index] += alpha
    coefficients = _solve_linear_system(gram, cross)
    return {
        "model_type": "standardized_linear_ridge",
        "alpha": alpha,
        "feature_names": list(names),
        "feature_means": means,
        "feature_scales": scales,
        "standardized_coefficients": coefficients,
        "intercept_at_feature_means": target_mean,
        "training_issue_count": len(records),
        "target_name": target_name,
        "implementation": "stdlib_pivoted_gauss_jordan_no_sklearn",
    }


def predict_ridge(model: Mapping[str, Any], record: Mapping[str, Any]) -> float:
    names = model.get("feature_names")
    means = model.get("feature_means")
    scales = model.get("feature_scales")
    coefficients = model.get("standardized_coefficients")
    if not all(
        isinstance(value, list) for value in (names, means, scales, coefficients)
    ):
        raise CalibrationError("malformed ridge model")
    if not (len(names) == len(means) == len(scales) == len(coefficients)):
        raise CalibrationError("ridge model dimension mismatch")
    prediction = _finite(
        model.get("intercept_at_feature_means"), name="ridge intercept"
    )
    for name, mean, scale, coefficient in zip(names, means, scales, coefficients):
        numeric_scale = _finite(scale, name="ridge scale")
        if numeric_scale <= 0:
            raise CalibrationError("ridge feature scale is nonpositive")
        prediction += (
            (_finite(record[name], name=str(name)) - _finite(mean, name="ridge mean"))
            / numeric_scale
            * _finite(coefficient, name="ridge coefficient")
        )
    return prediction


def grouped_oof_predictions(
    records: Sequence[Mapping[str, Any]],
    feature_names: Sequence[str],
    target_name: str,
    *,
    group_name: str = "repo",
    id_name: str = "task_id",
    alpha: float = RIDGE_ALPHA,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """Leave-one-repository-out predictions with deterministic receipts."""

    groups = sorted({str(record[group_name]) for record in records})
    if len(groups) < 2:
        raise CalibrationError("grouped OOF requires at least two repositories")
    predictions: dict[str, float] = {}
    folds: list[dict[str, Any]] = []
    for held_out in groups:
        training = [record for record in records if str(record[group_name]) != held_out]
        validation = [record for record in records if str(record[group_name]) == held_out]
        model = fit_ridge(training, feature_names, target_name, alpha=alpha)
        held_ids: list[str] = []
        for record in validation:
            task_id = str(record[id_name])
            if task_id in predictions:
                raise CalibrationError("duplicate task in grouped OOF")
            predictions[task_id] = predict_ridge(model, record)
            held_ids.append(task_id)
        folds.append(
            {
                "held_out_repo": held_out,
                "training_issue_count": len(training),
                "validation_issue_count": len(validation),
                "validation_task_ids_sha256": object_sha256(sorted(held_ids)),
                "training_repositories": sorted(
                    {str(record[group_name]) for record in training}
                ),
            }
        )
    if set(predictions) != {str(record[id_name]) for record in records}:
        raise CalibrationError("grouped OOF did not predict every issue exactly once")
    return predictions, folds


def _prediction_metrics(
    records: Sequence[Mapping[str, Any]],
    predictions: Mapping[str, float],
    target_name: str,
) -> dict[str, float]:
    pairs = [
        (
            _finite(record[target_name], name=target_name),
            _finite(predictions[str(record["task_id"])], name="OOF prediction"),
        )
        for record in records
    ]
    errors = [prediction - target for target, prediction in pairs]
    targets = [target for target, _ in pairs]
    predicted = [prediction for _, prediction in pairs]
    target_mean = _safe_mean(targets)
    predicted_mean = _safe_mean(predicted)
    numerator = math.fsum(
        (target - target_mean) * (prediction - predicted_mean)
        for target, prediction in pairs
    )
    target_ss = math.fsum((target - target_mean) ** 2 for target in targets)
    prediction_ss = math.fsum(
        (prediction - predicted_mean) ** 2 for prediction in predicted
    )
    correlation = (
        numerator / math.sqrt(target_ss * prediction_ss)
        if target_ss > 0 and prediction_ss > 0
        else 0.0
    )
    return {
        "mse": _safe_mean([error * error for error in errors]),
        "mae": _safe_mean([abs(error) for error in errors]),
        "pearson_correlation": correlation,
        "target_mean": target_mean,
        "prediction_mean": predicted_mean,
    }


def _feature_diagnostics(
    records: Sequence[Mapping[str, Any]], feature_names: Sequence[str]
) -> dict[str, Any]:
    """Persist variance/correlation diagnostics without changing the frozen fit."""

    names = tuple(str(name) for name in feature_names)
    columns = {
        name: [_finite(record[name], name=name) for record in records]
        for name in names
    }
    summaries: dict[str, Any] = {}
    for name in names:
        values = columns[name]
        mean = _safe_mean(values)
        std = _population_std(values)
        summaries[name] = {
            "mean": mean,
            "population_std": std,
            "minimum": min(values),
            "maximum": max(values),
            "zero_variance": std <= 1e-12,
        }
    correlations: list[dict[str, Any]] = []
    near_perfect: list[dict[str, Any]] = []
    for left_index, left in enumerate(names):
        left_values = columns[left]
        left_mean = summaries[left]["mean"]
        left_std = summaries[left]["population_std"]
        for right in names[left_index + 1 :]:
            right_values = columns[right]
            right_mean = summaries[right]["mean"]
            right_std = summaries[right]["population_std"]
            correlation: float | None
            if left_std <= 1e-12 or right_std <= 1e-12:
                correlation = None
            else:
                correlation = _safe_mean(
                    [
                        (left_value - left_mean) * (right_value - right_mean)
                        for left_value, right_value in zip(left_values, right_values)
                    ]
                ) / (left_std * right_std)
                correlation = max(-1.0, min(1.0, correlation))
            receipt = {"left": left, "right": right, "pearson": correlation}
            correlations.append(receipt)
            if correlation is not None and abs(correlation) >= 0.995:
                near_perfect.append(receipt)
    return {
        "issue_count": len(records),
        "feature_summaries": summaries,
        "zero_variance_features": sorted(
            name for name in names if summaries[name]["zero_variance"]
        ),
        "pairwise_pearson_correlations": correlations,
        "near_perfect_abs_correlation_at_least_0_995": near_perfect,
        "diagnostics_used_to_tune_features_or_alpha": False,
    }


def _value_gate(rows: Sequence[IssueRow], unsup_available: bool) -> dict[str, Any]:
    eligible = [row for row in rows if row.common_model_eligible()]
    observed = {
        "issues": len(eligible),
        "repositories": len({row.repo for row in eligible}),
        "positive_primary_effects": sum(row.primary_effect > 0 for row in eligible),
        "nonpositive_primary_effects": sum(
            row.primary_effect <= 0 for row in eligible
        ),
    }
    failures = [
        f"{key}:{observed[key]}<{minimum}"
        for key, minimum in VALUE_GATE.items()
        if observed[key] < minimum
    ]
    if not unsup_available:
        failures.append("ces_unsup_reference_unavailable")
    return {
        "minimums": dict(VALUE_GATE),
        "observed": observed,
        "common_comparison_set": True,
        "passed": not failures,
        "failure_reasons": failures,
    }


def _model_records(
    rows: Sequence[IssueRow], reference_receipt: Mapping[str, Any]
) -> list[dict[str, Any]]:
    ces_scores = (
        reference_receipt.get("fit_issue_scores", {}).get("ces_unsup", {})
    )
    records: list[dict[str, Any]] = []
    for row in rows:
        if not row.common_model_eligible() or row.task_id not in ces_scores:
            continue
        record: dict[str, Any] = {
            "task_id": row.task_id,
            "repo": row.repo,
            "primary_effect": float(row.primary_effect),
            "secondary_effect": float(row.secondary_effect),
        }
        record.update(row.base_logit_features)
        record.update(row.context_features)
        record["ces_unsup"] = _finite(
            ces_scores[row.task_id]["ces"], name="FIT LOO CES-UNSUP"
        )
        records.append(record)
    return records


def build_value_model_receipt(
    rows: Sequence[IssueRow], reference_receipt: Mapping[str, Any]
) -> dict[str, Any]:
    if not rows or {row.split for row in rows} != {"fit"}:
        raise CalibrationError("value models may be fit on FIT only")
    unsup_available = bool(
        reference_receipt["references"]["ces_unsup"]["available_for_dev"]
    )
    gate = _value_gate(rows, unsup_available)
    common = {
        "schema_version": FIT_MODEL_SCHEMA,
        "artifact_type": "grouped_oof_lcpl_intervention_value_models",
        "model_key": rows[0].model_key,
        "regime_sha256": rows[0].regime_sha256,
        "menu_construction_stratum": rows[0].stratum,
        "ridge_alpha": RIDGE_ALPHA,
        "ridge_alpha_selection": "prespecified_fixed_before_FIT_not_tuned",
        "hyperparameter_tuning_performed": False,
        "primary_target": (
            "real_evidence_correctness minus exact-token-matched "
            "neutral-placebo correctness"
        ),
        "primary_target_field": "primary_effect",
        "secondary_target": (
            "real_evidence_correctness minus initial-no-retrieval correctness"
        ),
        "secondary_target_field": "secondary_effect",
        "grouping": "leave_one_repository_out",
        "gate": gate,
        "reference_receipt_sha256": object_sha256(dict(reference_receipt)),
        "logit_metric_registry": _metric_registry_receipt(),
        "post_intervention_mechanism_diagnostics": {
            row.task_id: dict(row.post_intervention_diagnostics) for row in rows
        },
        "post_intervention_diagnostics_used_as_controller_features": False,
        "post_intervention_diagnostic_role": (
            "mechanism analysis only; these evidence-vs-neutral shifts occur after "
            "the retrieval decision and are excluded from every controller input"
        ),
        "low_dimensional_nonredundancy_contract": {
            "included_logit_features": list(LOGIT_MODEL_FEATURES),
            "selected_rank_excluded": (
                "greedy decoding makes emitted-token rank almost always one"
            ),
            "top1_probability_excluded": (
                "under greedy decoding it is a monotone duplicate of selected NLL"
            ),
            "choice_selected_nll_excluded": (
                "it is exactly negative-log choice max probability"
            ),
            "rich_trace_summaries_role": (
                "prespecified diagnostics or scalar comparisons, not an expanded "
                "standalone-controller search"
            ),
        },
        "test_accessed": False,
    }
    if not gate["passed"]:
        return common | {
            "status": "unavailable",
            "models": {},
            "oof_predictions": {},
            "oof_metrics": {},
            "comparison": {
                "logit_increment_beyond_context": "unavailable_gate_failed"
            },
        }
    records = _model_records(rows, reference_receipt)
    if len(records) != gate["observed"]["issues"]:
        raise CalibrationError("model record set differs from gated comparison set")
    feature_sets = {
        "logit_only": list(LOGIT_MODEL_FEATURES),
        "context_only": list(CONTEXT_FEATURES),
        "context_plus_logit": list(CONTEXT_FEATURES + LOGIT_MODEL_FEATURES),
    }
    feature_diagnostics = {
        "logit_only": _feature_diagnostics(records, LOGIT_MODEL_FEATURES),
        "context_only": _feature_diagnostics(records, CONTEXT_FEATURES),
        "context_plus_logit": _feature_diagnostics(
            records, CONTEXT_FEATURES + LOGIT_MODEL_FEATURES
        ),
    }
    models: dict[str, Any] = {}
    all_predictions: dict[str, Any] = {}
    all_metrics: dict[str, Any] = {}
    fold_receipts: dict[str, Any] = {}
    for target in ("primary_effect", "secondary_effect"):
        models[target] = {}
        all_predictions[target] = {}
        all_metrics[target] = {}
        fold_receipts[target] = {}
        for name, features in feature_sets.items():
            predictions, folds = grouped_oof_predictions(
                records, features, target, alpha=RIDGE_ALPHA
            )
            models[target][name] = fit_ridge(
                records, features, target, alpha=RIDGE_ALPHA
            )
            all_predictions[target][name] = predictions
            all_metrics[target][name] = _prediction_metrics(
                records, predictions, target
            )
            fold_receipts[target][name] = folds
    primary_metrics = all_metrics["primary_effect"]
    context_mse = primary_metrics["context_only"]["mse"]
    logit_mse = primary_metrics["logit_only"]["mse"]
    combined_mse = primary_metrics["context_plus_logit"]["mse"]
    comparison = {
        "context_only_oof_mse": context_mse,
        "logit_only_oof_mse": logit_mse,
        "context_plus_logit_oof_mse": combined_mse,
        "combined_mse_reduction_vs_context": context_mse - combined_mse,
        "logit_only_mse_reduction_vs_context": context_mse - logit_mse,
        "logit_features_add_held_out_value_beyond_context": combined_mse < context_mse,
        "claim_rule": (
            "call the controller logit-based only if context+logit improves grouped "
            "OOF primary-target prediction beyond context-only"
        ),
    }
    return common | {
        "status": "available",
        "fit_feature_transform": (
            "FIT CES uses whole-issue leave-one-out references; final coefficients "
            "are trained on those cross-fitted features; DEV uses full frozen FIT ECDF"
        ),
        "feature_sets": feature_sets,
        "feature_diagnostics": feature_diagnostics,
        "models": models,
        "oof_predictions": all_predictions,
        "oof_metrics": all_metrics,
        "fold_receipts": fold_receipts,
        "comparison": comparison,
        "training_task_ids_sha256": object_sha256(
            sorted(str(record["task_id"]) for record in records)
        ),
    }


def _fit_controller_scores(
    rows: Sequence[IssueRow],
    references: Mapping[str, Any],
    value_models: Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    note_eligible = {
        row.task_id: row for row in rows if row.note_summary_eligible()
    }
    scores: dict[str, dict[str, Any]] = {}
    reference_specs = {
        "ces_unsup": "canonical_ces_unsupervised_reference",
        "ces_faithful": "canonical_ces_blinded_faithful_reference",
        "ces_action": "canonical_ces_outcome_conditioned_action_reference",
    }
    for key, description in reference_specs.items():
        reference = references["references"][key]
        fit_scores = references["fit_issue_scores"].get(key, {})
        if reference["available_for_dev"]:
            scores[key] = {
                "family": "ces",
                "description": description,
                "fit_score_source": "whole_issue_leave_one_out",
                "scores": {
                    task_id: _finite(value["ces"], name=key)
                    for task_id, value in fit_scores.items()
                    if task_id in note_eligible
                },
                "eligibility_scope": "scoreable_note_and_valid_primary_pair",
            }
    for controller_id, spec in SCALAR_CONTROLLER_REGISTRY.items():
        feature = spec["feature"]
        is_choice = feature in CHOICE_LOGIT_FEATURES
        eligible = {
            row.task_id: row
            for row in rows
            if row.controller_feature_eligible(feature)
        }
        values: dict[str, float] = {}
        for task_id, row in eligible.items():
            raw_value = _finite(row.base_logit_features[feature], name=feature)
            values[task_id] = _orient_scalar_controller_value(
                controller_id, raw_value
            )
        scores[controller_id] = {
            "family": "raw_logit_summary",
            "description": f"{spec['transform']}({feature})",
            "fit_score_source": "outcome_free_raw_fit_feature",
            "scores": values,
            "eligibility_scope": (
                f"feature_present:{feature};valid_primary_pair"
                if is_choice
                else f"scoreable_trace_feature_present:{feature};valid_primary_pair"
            ),
        }
    if value_models.get("status") == "available":
        primary_predictions = value_models["oof_predictions"]["primary_effect"]
        for name in ("logit_only", "context_only", "context_plus_logit"):
            scores[f"value_{name}"] = {
                "family": "fitted_intervention_value",
                "description": f"grouped_OOF_ridge_{name}_primary_effect",
                "fit_score_source": "leave_one_repository_out_prediction",
                "scores": {
                    task_id: _finite(value, name=f"value_{name}")
                    for task_id, value in primary_predictions[name].items()
                },
                "eligibility_scope": "common_context_plus_scoreable_logit_comparison_set",
            }
    return scores


def _threshold_grid(values: Mapping[str, float]) -> list[dict[str, Any]]:
    if not values:
        return []
    raw = list(values.values())
    grid: list[dict[str, Any]] = []
    seen: set[float] = set()
    for quantile in THRESHOLD_QUANTILES:
        threshold = empirical_quantile(raw, quantile)
        if threshold in seen:
            continue
        seen.add(threshold)
        trigger_count = sum(value > threshold for value in raw)
        grid.append(
            {
                "fit_quantile": quantile,
                "threshold": threshold,
                "comparison": "strict_score_greater_than_threshold",
                "fit_strict_trigger_count": trigger_count,
                "fit_strict_trigger_fraction": trigger_count / len(raw),
            }
        )
    if len(grid) > 6:
        raise AssertionError("threshold grid exceeds the frozen six-point maximum")
    return grid


def build_threshold_grid_receipt(
    rows: Sequence[IssueRow],
    references: Mapping[str, Any],
    value_models: Mapping[str, Any],
) -> dict[str, Any]:
    paired = [row for row in rows if row.primary_pair_eligible]
    stratum_observed = {
        "issues": len(paired),
        "repositories": len({row.repo for row in paired}),
    }
    stratum_minimums = {"issues": 90, "repositories": 8}
    stratum_failures = [
        f"{key}:{stratum_observed[key]}<{minimum}"
        for key, minimum in stratum_minimums.items()
        if stratum_observed[key] < minimum
    ]
    stratum_gate = {
        "minimums": stratum_minimums,
        "observed": stratum_observed,
        "passed": not stratum_failures,
        "failure_reasons": stratum_failures,
        "unit": "valid paired FIT issues",
    }
    common = {
        "schema_version": FIT_GRID_SCHEMA,
        "artifact_type": "fit_only_frozen_controller_threshold_grids",
        "model_key": rows[0].model_key,
        "regime_sha256": rows[0].regime_sha256,
        "menu_construction_stratum": rows[0].stratum,
        "threshold_quantiles": list(THRESHOLD_QUANTILES),
        "strict_threshold_rule": "score > threshold",
        "maximum_grid_points_per_controller": 6,
        "stratum_power_gate": stratum_gate,
        "reference_receipt_sha256": object_sha256(dict(references)),
        "value_model_receipt_sha256": object_sha256(dict(value_models)),
        "logit_metric_registry": _metric_registry_receipt(),
        "test_accessed": False,
    }
    controller_scores = _fit_controller_scores(rows, references, value_models)
    controllers: dict[str, Any] = {}
    unavailable: dict[str, Any] = {}
    row_by_task = {row.task_id: row for row in rows}
    for controller_id, detail in sorted(controller_scores.items()):
        task_scores = detail["scores"]
        observed = {
            "issues": len(task_scores),
            "repositories": len(
                {row_by_task[task_id].repo for task_id in task_scores}
            ),
        }
        failures = list(stratum_gate["failure_reasons"])
        failures.extend(
            f"{key}:{observed[key]}<{minimum}"
            for key, minimum in stratum_minimums.items()
            if observed[key] < minimum
        )
        gate = {
            "minimums": stratum_minimums,
            "observed": observed,
            "passed": not failures,
            "failure_reasons": sorted(set(failures)),
            "eligibility_scope": detail["eligibility_scope"],
        }
        if not gate["passed"]:
            unavailable[controller_id] = {
                "family": detail["family"],
                "description": detail["description"],
                "eligibility_gate": gate,
            }
            continue
        grid = _threshold_grid(task_scores)
        if not grid:
            continue
        controllers[controller_id] = {
            "controller_id": controller_id,
            "family": detail["family"],
            "description": detail["description"],
            "higher_scores_trigger": True,
            "fit_score_source": detail["fit_score_source"],
            "fit_score_issue_count": len(task_scores),
            "fit_score_task_ids_sha256": object_sha256(sorted(task_scores)),
            "eligibility_gate": gate,
            "grid": grid,
        }
    for reference_id in ("ces_unsup", "ces_faithful", "ces_action"):
        reference = references["references"][reference_id]
        if reference_id not in controllers and reference_id not in unavailable:
            unavailable[reference_id] = {
                "family": "ces",
                "description": reference["construction"],
                "eligibility_gate": reference["gate"],
                "unavailability_reasons": reference["unavailability_reasons"],
            }
    return common | {
        "status": "available" if controllers else "unavailable",
        "controllers": controllers,
        "unavailable_controllers": unavailable,
        "controller_family_count": len(controllers),
        "outcomes_used_to_choose_thresholds": False,
        "ces_reference_availability_is_not_a_global_choice_metric_gate": True,
        "unavailability_reasons": (
            []
            if controllers
            else ["no_controller_met_its_prespecified_90_issue_8_repo_gate"]
        ),
    }


def _write_sealed_once(path: Path, body: Mapping[str, Any]) -> dict[str, Any]:
    path = Path(path).resolve()
    if "artifact_sha256" in body:
        raise CalibrationError("write body must not already contain an artifact seal")
    if path.exists():
        existing = _load_sealed(path, str(body["schema_version"]))
        existing_body = {key: value for key, value in existing.items() if key != "artifact_sha256"}
        if object_sha256(existing_body) != object_sha256(dict(body)):
            raise FileExistsError(f"frozen calibration artifact differs: {path}")
        return existing
    return write_sealed(path, body)


def write_fit_calibration(
    *,
    output_dir: Path,
    rows: Sequence[IssueRow],
    input_receipt: Mapping[str, Any],
    faithfulness_labels_path: Path | None = None,
) -> dict[str, Any]:
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    references_body = build_reference_receipt(
        rows,
        input_receipt,
        faithfulness_labels_path=faithfulness_labels_path,
    )
    references = _write_sealed_once(output / "ces_references.json", references_body)
    models_body = build_value_model_receipt(rows, references_body)
    models = _write_sealed_once(output / "value_models.json", models_body)
    grids_body = build_threshold_grid_receipt(rows, references_body, models_body)
    grids = _write_sealed_once(output / "threshold_grids.json", grids_body)
    top_body = {
        "schema_version": FIT_CALIBRATION_SCHEMA,
        "artifact_type": "sealed_fit_calibration_index",
        "status": (
            "fit_calibration_available_for_dev"
            if grids_body["status"] == "available"
            else "fit_calibration_stopped_underpowered"
        ),
        "model_key": rows[0].model_key,
        "regime_sha256": rows[0].regime_sha256,
        "menu_construction_stratum": rows[0].stratum,
        "input_receipt": dict(input_receipt),
        "logit_metric_registry": _metric_registry_receipt(),
        "ces_reference_artifact_sha256": references["artifact_sha256"],
        "ces_reference_file_sha256": file_sha256(output / "ces_references.json"),
        "value_model_artifact_sha256": models["artifact_sha256"],
        "value_model_file_sha256": file_sha256(output / "value_models.json"),
        "threshold_grid_artifact_sha256": grids["artifact_sha256"],
        "threshold_grid_file_sha256": file_sha256(output / "threshold_grids.json"),
        "dev_may_select_only_from_frozen_grid": grids_body["status"] == "available",
        "test_accessed": False,
        "test_execution_authorized": False,
    }
    return _write_sealed_once(output / "fit_calibration_receipt.json", top_body)


def load_fit_calibration(directory: Path) -> dict[str, Any]:
    directory = Path(directory).resolve()
    top = _load_sealed(directory / "fit_calibration_receipt.json", FIT_CALIBRATION_SCHEMA)
    references = _load_sealed(directory / "ces_references.json", FIT_REFERENCE_SCHEMA)
    models = _load_sealed(directory / "value_models.json", FIT_MODEL_SCHEMA)
    grids = _load_sealed(directory / "threshold_grids.json", FIT_GRID_SCHEMA)
    checks = {
        "ces_reference_artifact_sha256": references["artifact_sha256"],
        "ces_reference_file_sha256": file_sha256(directory / "ces_references.json"),
        "value_model_artifact_sha256": models["artifact_sha256"],
        "value_model_file_sha256": file_sha256(directory / "value_models.json"),
        "threshold_grid_artifact_sha256": grids["artifact_sha256"],
        "threshold_grid_file_sha256": file_sha256(directory / "threshold_grids.json"),
    }
    mismatches = [key for key, value in checks.items() if top.get(key) != value]
    identity = (
        top.get("model_key"),
        top.get("regime_sha256"),
        top.get("menu_construction_stratum"),
    )
    current_registry = _metric_registry_receipt()
    for artifact in (references, models, grids):
        if (
            artifact.get("model_key"),
            artifact.get("regime_sha256"),
            artifact.get("menu_construction_stratum"),
        ) != identity:
            mismatches.append(f"identity:{artifact.get('schema_version')}")
        if artifact.get("logit_metric_registry") != current_registry:
            mismatches.append(f"metric_registry:{artifact.get('schema_version')}")
    if top.get("logit_metric_registry") != current_registry:
        mismatches.append("metric_registry:fit_calibration_receipt")
    if mismatches:
        raise CalibrationError(f"FIT calibration bundle mismatch: {mismatches}")
    return {
        "directory": str(directory),
        "top": top,
        "references": references,
        "models": models,
        "grids": grids,
    }


def _dev_feature_record(
    row: IssueRow, references: Mapping[str, Any]
) -> dict[str, Any] | None:
    if not row.common_model_eligible():
        return None
    unsup = references["references"]["ces_unsup"]
    if not unsup["available_for_dev"]:
        return None
    reference = unsup["sorted_reference_token_entropies_nats"]
    ces = canonical_ces(row.entropy_trace, reference)["ces"]
    record: dict[str, Any] = {"task_id": row.task_id, "repo": row.repo}
    record.update(row.base_logit_features)
    record.update(row.context_features)
    record["ces_unsup"] = ces
    return record


def _dev_controller_scores(
    rows: Sequence[IssueRow], fit: Mapping[str, Any]
) -> dict[str, dict[str, float]]:
    references = fit["references"]
    models = fit["models"]
    available_controllers = set(fit["grids"]["controllers"])
    records = {
        row.task_id: _dev_feature_record(row, references) for row in rows
    }
    scores: dict[str, dict[str, float]] = {
        controller_id: {} for controller_id in available_controllers
    }
    reference_ids = {"ces_unsup", "ces_faithful", "ces_action"}
    for controller_id in available_controllers & reference_ids:
        reference_detail = references["references"][controller_id]
        if not reference_detail["available_for_dev"]:
            raise CalibrationError("grid names an unavailable CES reference")
        reference = reference_detail["sorted_reference_token_entropies_nats"]
        for row in rows:
            if row.note_scoreable and row.primary_pair_eligible:
                scores[controller_id][row.task_id] = canonical_ces(
                    row.entropy_trace, reference
                )["ces"]
    for controller_id, spec in SCALAR_CONTROLLER_REGISTRY.items():
        feature = spec["feature"]
        if controller_id not in available_controllers:
            continue
        for row in rows:
            if not row.controller_feature_eligible(feature):
                continue
            raw_value = _finite(row.base_logit_features[feature], name=feature)
            scores[controller_id][row.task_id] = _orient_scalar_controller_value(
                controller_id, raw_value
            )
    model_names = {
        "value_logit_only": "logit_only",
        "value_context_only": "context_only",
        "value_context_plus_logit": "context_plus_logit",
    }
    for controller_id, model_name in model_names.items():
        if controller_id not in available_controllers:
            continue
        if models.get("status") != "available":
            raise CalibrationError("grid names an unavailable value model")
        model = models["models"]["primary_effect"][model_name]
        if model_name == "context_only":
            for row in rows:
                if not row.primary_pair_eligible or set(row.context_features) != set(
                    CONTEXT_FEATURES
                ):
                    continue
                scores[controller_id][row.task_id] = predict_ridge(
                    model, row.context_features
                )
        else:
            for task_id, record in records.items():
                if record is not None:
                    scores[controller_id][task_id] = predict_ridge(model, record)
    return scores


def score_frozen_controller_actor(
    actor: Mapping[str, Any],
    diagnostics_root: Path,
    fit: Mapping[str, Any],
    controller_id: str,
) -> dict[str, Any]:
    """Score one sealed initial actor state without opening any outcome.

    This public API is intended for a separately authorized locked runner. It
    does not inspect an evaluation, label, outcome, or TEST manifest. The
    caller remains responsible for applying a separately sealed DEV-selected
    threshold and for its own split authorization.
    """

    actor_payload = verify_sealed(actor, schema=PAIR_SCHEMA)
    forbidden = {
        "canonical_gold_path", "canonical_gold_label", "correct_path",
        "correct_label", "all_gold_modified_paths", "gold_modified_paths",
        "private_label_artifact_sha256", "canonical_probability_mass",
        "evidence_correctness_delta_vs_initial", "evidence_increment_over_placebo",
        "patch", "test_patch", "FAIL_TO_PASS", "PASS_TO_PASS",
    }
    if _contains_forbidden_key(actor_payload, forbidden):
        raise CalibrationError("outcome/private material present in actor scoring input")
    grids = fit.get("grids", {})
    controllers = grids.get("controllers", {})
    if grids.get("status") != "available" or controller_id not in controllers:
        raise CalibrationError("controller is absent from the frozen FIT grid")
    top = fit.get("top", {})
    stratum = str(top.get("menu_construction_stratum", ""))
    if (
        actor_payload.get("model_key") != top.get("model_key")
        or actor_payload.get("menu_construction_stratum") != stratum
        or actor_payload.get("strata_combined") is not False
        or actor_payload.get("public_menu", {}).get("construction") != stratum
    ):
        raise CalibrationError("actor does not match frozen model/stratum")
    _verify_nested_menu(actor_payload["public_menu"])
    descriptor = _regime_descriptor(actor_payload, stratum)
    regime_sha256 = object_sha256(descriptor)
    if regime_sha256 != top.get("regime_sha256"):
        raise CalibrationError("actor does not match the frozen execution regime")
    (
        note_scoreable,
        note_failures,
        entropies,
        _nlls,
        logit,
        feature_failures,
    ) = (
        _trace_and_logit_features(actor_payload)
    )
    context, diagnostics_hash = _load_context_features(
        actor_payload, diagnostics_root, stratum
    )
    references = fit["references"]
    models = fit["models"]
    score: float | None = None
    reasons: list[str] = []
    feature_values: dict[str, float] = {}
    required_feature_failures: dict[str, list[str]] = {}

    if controller_id in {"ces_unsup", "ces_faithful", "ces_action"}:
        reference = references["references"][controller_id]
        if not reference.get("available_for_dev"):
            raise CalibrationError("frozen grid refers to an unavailable CES reference")
        if not note_scoreable:
            reasons.extend(note_failures or ("note_unscoreable",))
        else:
            detail = canonical_ces(
                entropies, reference["sorted_reference_token_entropies_nats"]
            )
            score = detail["ces"]
            feature_values.update(
                {
                    "ces": detail["ces"],
                    "ces_mean_ecdf": detail["mean_ecdf"],
                    "ces_max_ecdf": detail["max_ecdf"],
                }
            )
    else:
        if controller_id in SCALAR_CONTROLLER_REGISTRY:
            feature = SCALAR_CONTROLLER_REGISTRY[controller_id]["feature"]
            if feature not in logit:
                reasons.append(
                    "required_choice_feature_unscoreable"
                    if feature in CHOICE_LOGIT_FEATURES
                    else "required_note_feature_unscoreable"
                )
                required_feature_failures[feature] = list(
                    feature_failures.get(feature, ("feature_absent",))
                )
            else:
                raw_value = _finite(logit[feature], name=feature)
                feature_values[feature] = raw_value
                score = _orient_scalar_controller_value(controller_id, raw_value)
        elif controller_id.startswith("value_"):
            model_name = controller_id.removeprefix("value_")
            if models.get("status") != "available":
                raise CalibrationError("frozen grid refers to an unavailable value model")
            model = models["models"]["primary_effect"].get(model_name)
            if not isinstance(model, Mapping):
                raise CalibrationError("unknown frozen value model")
            record: dict[str, Any] = dict(context)
            required_names = tuple(str(name) for name in model["feature_names"])
            needs_ces = "ces_unsup" in required_names
            required_raw_logit = [
                name
                for name in required_names
                if name in VALUE_LOGIT_FEATURES
            ]
            if needs_ces:
                unsup = references["references"]["ces_unsup"]
                if not note_scoreable or not unsup.get("available_for_dev"):
                    reasons.extend(note_failures or ("logit_value_features_unscoreable",))
                else:
                    record["ces_unsup"] = canonical_ces(
                        entropies,
                        unsup["sorted_reference_token_entropies_nats"],
                    )["ces"]
            missing_raw_logit = [
                name for name in required_raw_logit if name not in logit
            ]
            if missing_raw_logit:
                reasons.append("incomplete_logit_value_features")
                for name in missing_raw_logit:
                    required_feature_failures[name] = list(
                        feature_failures.get(name, ("feature_absent",))
                    )
            else:
                record.update({name: logit[name] for name in required_raw_logit})
            if not reasons:
                score = predict_ridge(model, record)
                feature_values.update(
                    {
                        name: _finite(record[name], name=name)
                        for name in model["feature_names"]
                    }
                )
        else:  # Defensive: the frozen grid should make this unreachable.
            raise CalibrationError("unsupported frozen controller family")

    eligible = score is not None and math.isfinite(score) and not reasons
    controller = controllers[controller_id]
    grid_decisions = [
        {
            "threshold": point["threshold"],
            "fit_quantile": point["fit_quantile"],
            "would_trigger": bool(eligible and score > float(point["threshold"])),
        }
        for point in controller["grid"]
    ]
    body = {
        "schema_version": FROZEN_SCORE_SCHEMA,
        "artifact_type": "outcome_free_frozen_fit_controller_score",
        "task_id": actor_payload["task_id"],
        "model_key": actor_payload["model_key"],
        "regime_sha256": regime_sha256,
        "menu_construction_stratum": stratum,
        "controller_id": controller_id,
        "controller_family": controller["family"],
        "eligible": eligible,
        "ineligibility_reasons": sorted(set(reasons)),
        "score": score,
        "score_direction": "higher_score_is_more_trigger_worthy",
        "frozen_grid_decisions": grid_decisions,
        "feature_receipts": {
            "values": feature_values,
            "initial_note_actor_marked_scoreable": note_scoreable,
            "note_scoreability_failures": list(note_failures),
            "required_feature_failures": required_feature_failures,
            "actor_artifact_sha256": actor_payload["artifact_sha256"],
            "diagnostics_artifact_sha256": diagnostics_hash,
            "fit_calibration_artifact_sha256": top.get("artifact_sha256"),
        },
        "evaluation_or_private_label_opened": False,
        "outcome_used": False,
    }
    return body | {"receipt_sha256": object_sha256(body)}


def _deterministic_random_tasks(
    rows: Sequence[IssueRow], count: int, *, model_key: str, stratum: str
) -> set[str]:
    if count < 0 or count > len(rows):
        raise CalibrationError("invalid random-policy budget")
    ordered = sorted(
        (row.task_id for row in rows),
        key=lambda task_id: hashlib.sha256(
            f"{RANDOM_POLICY_NAMESPACE}|{model_key}|{stratum}|{count}|{task_id}".encode()
        ).hexdigest(),
    )
    return set(ordered[:count])


def binomial_cdf(k: int, n: int, probability: float) -> float:
    if n < 0 or k < 0 or k > n or not 0.0 <= probability <= 1.0:
        raise CalibrationError("invalid binomial CDF request")
    if k == n or probability == 0.0:
        return 1.0
    if probability == 1.0:
        return 0.0
    term = (1.0 - probability) ** n
    total = term
    ratio = probability / (1.0 - probability)
    for successes in range(k):
        term *= (n - successes) / (successes + 1) * ratio
        total += term
    return min(1.0, max(0.0, total))


def one_sided_binomial_upper_bound(
    harms: int, exposures: int, *, alpha: float = 0.05
) -> float | None:
    """Exact Clopper-Pearson one-sided upper bound by monotone bisection."""

    if exposures == 0:
        return None
    if harms < 0 or harms > exposures or not 0.0 < alpha < 1.0:
        raise CalibrationError("invalid harm-bound request")
    if harms == exposures:
        return 1.0
    lower, upper = 0.0, 1.0
    for _ in range(90):
        midpoint = (lower + upper) / 2.0
        if binomial_cdf(harms, exposures, midpoint) > alpha:
            lower = midpoint
        else:
            upper = midpoint
    return upper


def _policy_candidate(
    rows: Sequence[IssueRow],
    triggered_task_ids: set[str],
    *,
    controller_id: str,
    threshold: float,
    fit_quantile: float,
) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        raise CalibrationError("cannot evaluate a policy on empty DEV")
    if not triggered_task_ids.issubset({row.task_id for row in rows}):
        raise CalibrationError("policy triggers an unknown DEV task")
    trigger_count = len(triggered_task_ids)
    p0_correct = sum(row.initial_correct for row in rows)
    policy_correct = sum(
        row.evidence_correct if row.task_id in triggered_task_ids else row.initial_correct
        for row in rows
    )
    placebo_policy_correct = sum(
        row.placebo_correct if row.task_id in triggered_task_ids else row.initial_correct
        for row in rows
    )
    random_tasks = _deterministic_random_tasks(
        rows,
        trigger_count,
        model_key=rows[0].model_key,
        stratum=rows[0].stratum,
    )
    random_correct = sum(
        row.evidence_correct if row.task_id in random_tasks else row.initial_correct
        for row in rows
    )
    triggered = [row for row in rows if row.task_id in triggered_task_ids]
    initially_correct = [row for row in triggered if row.initial_correct == 1]
    harms = sum(row.evidence_correct == 0 for row in initially_correct)
    placebo_harms = sum(row.placebo_correct == 0 for row in initially_correct)
    recoveries = sum(
        row.initial_correct == 0 and row.evidence_correct == 1 for row in triggered
    )
    placebo_recoveries = sum(
        row.initial_correct == 0 and row.placebo_correct == 1 for row in triggered
    )
    max_triggers = math.floor(DEV_GATE["maximum_trigger_fraction"] * n + 1e-12)
    constraints = {
        "minimum_trigger_count": trigger_count >= DEV_GATE["minimum_triggers"],
        "maximum_trigger_fraction": trigger_count <= max_triggers,
        "minimum_initially_correct_exposures": (
            len(initially_correct) >= DEV_GATE["minimum_initially_correct_exposures"]
        ),
        "maximum_empirical_evidence_damage_rate": bool(
            initially_correct
            and harms / len(initially_correct)
            <= DEV_GATE["maximum_empirical_evidence_damage_rate"]
        ),
        "nonnegative_accuracy_vs_p0": policy_correct >= p0_correct,
        "nonnegative_accuracy_vs_budget_matched_random": (
            policy_correct >= random_correct
        ),
        "nonnegative_accuracy_vs_token_matched_placebo": (
            policy_correct >= placebo_policy_correct
        ),
    }
    repo_effects: dict[str, Any] = {}
    for repo in sorted({row.repo for row in rows}):
        repo_rows = [row for row in rows if row.repo == repo]
        repo_policy = sum(
            row.evidence_correct
            if row.task_id in triggered_task_ids
            else row.initial_correct
            for row in repo_rows
        )
        repo_p0 = sum(row.initial_correct for row in repo_rows)
        repo_effects[repo] = {
            "issue_count": len(repo_rows),
            "trigger_count": sum(
                row.task_id in triggered_task_ids for row in repo_rows
            ),
            "policy_minus_p0_correct_count": repo_policy - repo_p0,
        }
    real_prompt_tokens = math.fsum(row.real_prompt_token_count for row in triggered)
    masked_prompt_tokens = math.fsum(
        row.masked_prompt_token_count for row in triggered
    )
    return {
        "controller_id": controller_id,
        "threshold": threshold,
        "fit_quantile": fit_quantile,
        "threshold_rule": "score > threshold",
        "trigger_count": trigger_count,
        "trigger_fraction": trigger_count / n,
        "triggered_task_ids_sha256": object_sha256(sorted(triggered_task_ids)),
        "accuracy": {
            "issue_count": n,
            "policy_correct_count": policy_correct,
            "policy_accuracy": policy_correct / n,
            "p0_correct_count": p0_correct,
            "p0_accuracy": p0_correct / n,
            "policy_minus_p0_correct_count": policy_correct - p0_correct,
            "token_matched_placebo_policy_correct_count": placebo_policy_correct,
            "token_matched_placebo_policy_accuracy": placebo_policy_correct / n,
            "policy_minus_token_matched_placebo_correct_count": (
                policy_correct - placebo_policy_correct
            ),
            "budget_matched_random_correct_count": random_correct,
            "budget_matched_random_accuracy": random_correct / n,
            "policy_minus_budget_matched_random_correct_count": (
                policy_correct - random_correct
            ),
        },
        "causal_effect_sums": {
            "primary_real_minus_token_matched_placebo": sum(
                row.primary_effect for row in triggered
            ),
            "secondary_real_minus_initial": sum(
                row.secondary_effect for row in triggered
            ),
            "primary_gold_mass_increment": math.fsum(
                row.primary_mass_effect for row in triggered
            ),
            "secondary_gold_mass_increment": math.fsum(
                row.secondary_mass_effect for row in triggered
            ),
        },
        "harm": {
            "initially_correct_exposures": len(initially_correct),
            "damage_rate_denominator": (
                "triggered DEV issues whose initial no-retrieval decision was correct"
            ),
            "evidence_harm_count": harms,
            "evidence_harm_rate": (
                harms / len(initially_correct) if initially_correct else None
            ),
            "evidence_harm_one_sided_95pct_upper_bound": (
                one_sided_binomial_upper_bound(harms, len(initially_correct))
            ),
            "token_matched_placebo_harm_count": placebo_harms,
            "evidence_recovery_count": recoveries,
            "token_matched_placebo_recovery_count": placebo_recoveries,
            "bound_interpretation": (
                "the <=0.10 empirical damage rate is a frozen DEV selection guard; "
                "the exact issue-level binomial upper bound is descriptive and does "
                "not certify a population harm rate from small DEV"
            ),
        },
        "cost": {
            "evidence_character_count_total": sum(
                row.evidence_character_count for row in triggered
            ),
            "evidence_character_count_mean_per_trigger": (
                _safe_mean([float(row.evidence_character_count) for row in triggered])
                if triggered
                else 0.0
            ),
            "real_branch_prompt_token_count_total_over_rotations": real_prompt_tokens,
            "masked_branch_prompt_token_count_total_over_rotations": masked_prompt_tokens,
            "prompt_token_counts_exactly_matched": real_prompt_tokens == masked_prompt_tokens,
            "branch_specific_latency": None,
            "latency_status": "unavailable_not_recorded_separately_by_actor",
            "undefined_utility_lambda_used": False,
        },
        "constraints": constraints,
        "admissible": all(constraints.values()),
        "budget_matched_random_receipt": {
            "namespace": RANDOM_POLICY_NAMESPACE,
            "selected_task_ids_sha256": object_sha256(sorted(random_tasks)),
            "selection_independent_of_scores_and_outcomes": True,
        },
        "leave_one_repository_out_effect_diagnostic": repo_effects,
        "all_repository_effects_nonnegative": all(
            detail["policy_minus_p0_correct_count"] >= 0
            for detail in repo_effects.values()
        ),
    }


def _always_evidence_ceiling(rows: Sequence[IssueRow]) -> dict[str, Any]:
    n = len(rows)
    initially_correct = [row for row in rows if row.initial_correct == 1]
    harms = sum(row.evidence_correct == 0 for row in initially_correct)
    return {
        "issue_count": n,
        "initial_correct_count": sum(row.initial_correct for row in rows),
        "evidence_correct_count": sum(row.evidence_correct for row in rows),
        "placebo_correct_count": sum(row.placebo_correct for row in rows),
        "evidence_minus_initial_correct_count": sum(
            row.secondary_effect for row in rows
        ),
        "evidence_minus_token_matched_placebo_correct_count": sum(
            row.primary_effect for row in rows
        ),
        "initially_correct_exposures": len(initially_correct),
        "evidence_harm_count": harms,
        "evidence_harm_one_sided_95pct_upper_bound": (
            one_sided_binomial_upper_bound(harms, len(initially_correct))
        ),
        "role": "mechanism_ceiling_not_a_budget_feasible_controller",
    }


def _candidate_order_key(candidate: Mapping[str, Any]) -> tuple[Any, ...]:
    return (
        -candidate["accuracy"]["policy_correct_count"],
        -candidate["causal_effect_sums"][
            "primary_real_minus_token_matched_placebo"
        ],
        -candidate["causal_effect_sums"]["secondary_real_minus_initial"],
        candidate["trigger_count"],
        candidate["controller_id"],
        candidate["threshold"],
    )


def _per_controller_selections(
    candidates: Sequence[Mapping[str, Any]], grids: Mapping[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    by_controller: dict[str, list[Mapping[str, Any]]] = {}
    for candidate in candidates:
        by_controller.setdefault(str(candidate["controller_id"]), []).append(candidate)
    all_ids = sorted(
        set(grids.get("controllers", {}))
        | set(grids.get("unavailable_controllers", {}))
    )
    admissible_receipts: dict[str, Any] = {}
    diagnostic_receipts: dict[str, Any] = {}
    for controller_id in all_ids:
        rows = by_controller.get(controller_id, [])
        admissible = sorted(
            (candidate for candidate in rows if candidate["admissible"]),
            key=_candidate_order_key,
        )
        budget_feasible = sorted(
            (
                candidate
                for candidate in rows
                if candidate["constraints"]["minimum_trigger_count"]
                and candidate["constraints"]["maximum_trigger_fraction"]
            ),
            key=_candidate_order_key,
        )
        if admissible:
            selected = dict(admissible[0])
            admissible_receipts[controller_id] = {
                "status": "selected_admissible_dev_threshold",
                "deployable_candidate": True,
                "candidate": selected,
                "candidate_sha256": object_sha256(selected),
            }
        else:
            failed_counts: dict[str, int] = {}
            for candidate in rows:
                for name, passed in candidate["constraints"].items():
                    if not passed:
                        failed_counts[name] = failed_counts.get(name, 0) + 1
            unavailable = grids.get("unavailable_controllers", {}).get(
                controller_id, {}
            )
            admissible_receipts[controller_id] = {
                "status": "unavailable_no_admissible_dev_threshold",
                "deployable_candidate": False,
                "reason": (
                    "fit_controller_gate_failed"
                    if not rows and unavailable
                    else "every_frozen_threshold_failed_at_least_one_dev_guard"
                ),
                "failed_constraint_counts": failed_counts,
                "fit_unavailability_receipt": unavailable,
            }
        if budget_feasible:
            selected = dict(budget_feasible[0])
            diagnostic_receipts[controller_id] = {
                "status": "selected_budget_feasible_dev_diagnostic_threshold",
                "deployable_candidate": False,
                "secondary_only": True,
                "may_fail_harm_or_noninferiority_guards": not selected["admissible"],
                "candidate": selected,
                "candidate_sha256": object_sha256(selected),
            }
        else:
            unavailable = grids.get("unavailable_controllers", {}).get(
                controller_id, {}
            )
            diagnostic_receipts[controller_id] = {
                "status": "unavailable_no_budget_feasible_dev_threshold",
                "deployable_candidate": False,
                "secondary_only": True,
                "reason": (
                    "fit_controller_gate_failed"
                    if not rows and unavailable
                    else "every_frozen_threshold_failed_trigger_budget"
                ),
                "fit_unavailability_receipt": unavailable,
            }
    return admissible_receipts, diagnostic_receipts


def select_dev_controller(
    rows: Sequence[IssueRow],
    input_receipt: Mapping[str, Any],
    fit: Mapping[str, Any],
) -> dict[str, Any]:
    if not rows or {row.split for row in rows} != {"dev"}:
        raise CalibrationError("controller selection requires DEV rows only")
    top = fit["top"]
    identity = (rows[0].model_key, rows[0].regime_sha256, rows[0].stratum)
    expected = (
        top.get("model_key"),
        top.get("regime_sha256"),
        top.get("menu_construction_stratum"),
    )
    if identity != expected or any(
        (row.model_key, row.regime_sha256, row.stratum) != identity for row in rows
    ):
        raise CalibrationError("DEV rows do not match the frozen FIT regime/stratum")
    grids = fit["grids"]
    if grids.get("status") != "available":
        raise CalibrationError("FIT grids are unavailable; DEV must not be opened")
    score_maps = _dev_controller_scores(rows, fit)
    candidates: list[dict[str, Any]] = []
    for controller_id, controller in sorted(grids["controllers"].items()):
        grid = controller.get("grid", [])
        if not isinstance(grid, list) or len(grid) > 6:
            raise CalibrationError("frozen threshold grid exceeds six points")
        scores = score_maps.get(controller_id, {})
        for point in grid:
            threshold = _finite(point.get("threshold"), name="DEV threshold")
            triggered = {
                task_id for task_id, score in scores.items() if score > threshold
            }
            result = _policy_candidate(
                rows,
                triggered,
                controller_id=controller_id,
                threshold=threshold,
                fit_quantile=_finite(point.get("fit_quantile"), name="FIT quantile"),
            )
            result["controller_family"] = controller["family"]
            result["scoreable_dev_issue_count"] = len(scores)
            result["unscoreable_dev_issue_count"] = len(rows) - len(scores)
            candidates.append(result)
    admissible = [candidate for candidate in candidates if candidate["admissible"]]
    admissible.sort(key=_candidate_order_key)
    selected = admissible[0] if admissible else None
    best_by_controller, diagnostic_by_controller = _per_controller_selections(
        candidates, grids
    )
    selected_controller = selected["controller_id"] if selected else None
    selected_uses_logits = bool(
        selected_controller and selected_controller != "value_context_only"
    )
    return {
        "schema_version": DEV_SELECTION_SCHEMA,
        "artifact_type": "frozen_grid_dev_controller_selection_or_stop",
        "status": (
            "controller_selected_candidate_for_separate_test_freeze"
            if selected
            else "stopped_before_test_no_admissible_dev_controller"
        ),
        "model_key": rows[0].model_key,
        "regime_sha256": rows[0].regime_sha256,
        "menu_construction_stratum": rows[0].stratum,
        "fit_calibration_artifact_sha256": top["artifact_sha256"],
        "dev_input_receipt": dict(input_receipt),
        "dev_constraints": dict(DEV_GATE),
        "candidate_count": len(candidates),
        "admissible_candidate_count": len(admissible),
        "candidates": candidates,
        "selected": selected,
        "best_admissible_by_controller": best_by_controller,
        "selected_by_controller": best_by_controller,
        "best_budget_feasible_diagnostic_by_controller": diagnostic_by_controller,
        "per_controller_test_comparison_rule": (
            "TEST may apply each frozen per-controller candidate without TEST-side "
            "selection; admissible receipts are deployable comparisons, while "
            "budget-feasible diagnostics are secondary and non-deployable"
        ),
        "selected_controller_uses_logits": selected_uses_logits,
        "selected_controller_is_context_only": selected_controller == "value_context_only",
        "always_evidence_mechanism_ceiling": _always_evidence_ceiling(rows),
        "selection_order": (
            "highest constrained accuracy, then real-minus-placebo effect, then "
            "real-minus-initial effect, then fewer triggers, then deterministic ID"
        ),
        "primary_endpoint": "constrained issue-level localization accuracy",
        "tokens_and_latency_reported_separately": True,
        "undefined_utility_lambda_used": False,
        "stop_reasons": (
            []
            if selected
            else [
                "no frozen FIT threshold satisfied budget, exposure, and all "
                "three noninferiority constraints"
            ]
        ),
        "test_accessed": False,
        "test_execution_authorized": False,
    }


def write_dev_fit_stop(output_dir: Path, fit: Mapping[str, Any]) -> dict[str, Any]:
    """Seal a stop without opening any DEV actor or evaluation artifact."""

    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    top = fit["top"]
    grids = fit["grids"]
    body = {
        "schema_version": DEV_SELECTION_SCHEMA,
        "artifact_type": "fit_gate_stop_before_dev_access",
        "status": "stopped_before_dev_fit_calibration_unavailable",
        "model_key": top["model_key"],
        "regime_sha256": top["regime_sha256"],
        "menu_construction_stratum": top["menu_construction_stratum"],
        "fit_calibration_artifact_sha256": top["artifact_sha256"],
        "fit_status": top["status"],
        "fit_grid_status": grids["status"],
        "fit_grid_unavailability_reasons": grids.get(
            "unavailability_reasons", []
        ),
        "dev_accessed": False,
        "candidate_count": 0,
        "admissible_candidate_count": 0,
        "selected": None,
        "test_accessed": False,
        "test_execution_authorized": False,
    }
    return _write_sealed_once(output / "dev_controller_selection.json", body)


def write_dev_selection(
    *,
    output_dir: Path,
    rows: Sequence[IssueRow],
    input_receipt: Mapping[str, Any],
    fit: Mapping[str, Any],
) -> dict[str, Any]:
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    body = select_dev_controller(rows, input_receipt, fit)
    return _write_sealed_once(output / "dev_controller_selection.json", body)


def _add_input_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--actor-root", type=Path, required=True)
    parser.add_argument("--evaluation-root", type=Path, required=True)
    parser.add_argument("--diagnostics-root", type=Path, required=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    fit_parser = subparsers.add_parser(
        "fit", help="build sealed FIT references, value models, and threshold grids"
    )
    _add_input_arguments(fit_parser)
    fit_parser.add_argument("--model", required=True)
    fit_parser.add_argument("--stratum", choices=ALLOWED_STRATA, required=True)
    fit_parser.add_argument("--faithfulness-labels", type=Path)
    fit_parser.add_argument("--output-dir", type=Path, required=True)

    dev_parser = subparsers.add_parser(
        "dev", help="select from frozen FIT thresholds or stop before TEST"
    )
    _add_input_arguments(dev_parser)
    dev_parser.add_argument("--fit-dir", type=Path, required=True)
    dev_parser.add_argument("--output-dir", type=Path, required=True)

    args = parser.parse_args()
    if args.command == "fit":
        rows, receipt = load_issue_rows(
            catalog_path=args.catalog,
            actor_root=args.actor_root,
            evaluation_root=args.evaluation_root,
            diagnostics_root=args.diagnostics_root,
            split="fit",
            model_key=args.model,
            stratum=args.stratum,
        )
        result = write_fit_calibration(
            output_dir=args.output_dir,
            rows=rows,
            input_receipt=receipt,
            faithfulness_labels_path=args.faithfulness_labels,
        )
    else:
        # Check FIT before opening any DEV path. This is a protocol property.
        fit = load_fit_calibration(args.fit_dir)
        if fit["grids"].get("status") != "available":
            result = write_dev_fit_stop(args.output_dir, fit)
        else:
            rows, receipt = load_issue_rows(
                catalog_path=args.catalog,
                actor_root=args.actor_root,
                evaluation_root=args.evaluation_root,
                diagnostics_root=args.diagnostics_root,
                split="dev",
                model_key=fit["top"]["model_key"],
                stratum=fit["top"]["menu_construction_stratum"],
            )
            result = write_dev_selection(
                output_dir=args.output_dir,
                rows=rows,
                input_receipt=receipt,
                fit=fit,
            )
    print(
        json.dumps(
            {
                "schema_version": result["schema_version"],
                "status": result["status"],
                "model_key": result["model_key"],
                "menu_construction_stratum": result[
                    "menu_construction_stratum"
                ],
                "artifact_sha256": result["artifact_sha256"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
