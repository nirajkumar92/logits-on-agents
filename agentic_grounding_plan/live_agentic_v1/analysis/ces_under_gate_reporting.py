#!/usr/bin/env python3
"""Render a sealed under-gate CES diagnostic as Markdown and CSV."""

from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path
from typing import Any, Mapping

from .ces_under_gate import SCHEMA_VERSION
from ..core.artifacts import verify_sealed


def _number(value: Any, digits: int = 3) -> str:
    if value is None:
        return "NA"
    return f"{float(value):.{digits}f}"


def candidate_rows(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for reference_id, reference in sorted(payload["controllers"].items()):
        for direction_id, direction in sorted(reference.get("directions", {}).items()):
            for candidate in direction.get("dev_candidates", []):
                accuracy = candidate["accuracy"]
                harm = candidate["harm"]
                rows.append(
                    {
                        "reference": reference_id,
                        "direction": direction_id,
                        "fit_quantile": candidate["fit_quantile"],
                        "oriented_threshold": candidate["threshold"],
                        "canonical_trigger_rule": candidate[
                            "canonical_ces_trigger_rule"
                        ],
                        "trigger_count": candidate["trigger_count"],
                        "policy_correct_count": accuracy["policy_correct_count"],
                        "policy_accuracy": accuracy["policy_accuracy"],
                        "policy_minus_initial": accuracy[
                            "policy_minus_p0_correct_count"
                        ],
                        "policy_minus_placebo": accuracy[
                            "policy_minus_token_matched_placebo_correct_count"
                        ],
                        "policy_minus_random": accuracy[
                            "policy_minus_budget_matched_random_correct_count"
                        ],
                        "recoveries": harm["evidence_recovery_count"],
                        "harms": harm["evidence_harm_count"],
                        "initially_correct_exposures": harm[
                            "initially_correct_exposures"
                        ],
                        "harm_rate": harm["evidence_harm_rate"],
                        "passes_every_formal_dev_guard": candidate["admissible"],
                        "deployable": candidate["deployable"],
                    }
                )
    return rows


def render_csv(payload: Mapping[str, Any]) -> str:
    rows = candidate_rows(payload)
    output = io.StringIO(newline="")
    fields = list(rows[0]) if rows else []
    writer = csv.DictWriter(output, fieldnames=fields, lineterminator="\n")
    if fields:
        writer.writeheader()
        writer.writerows(rows)
    return output.getvalue()


def render_markdown(payload: Mapping[str, Any]) -> str:
    lines = [
        "# Gemma 3 1B CES diagnostic",
        "",
        "> **Status:** exploratory and post-DEV. These numbers measure CES but do not "
        "override the formal calibration gate, authorize deployment, or open TEST.",
        "",
        f"Source artifact: `{payload['artifact_sha256']}`. FIT: "
        f"{payload['fit_issue_count']} issues; DEV: {payload['dev_issue_count']} issues.",
        "",
        "## Calibration references",
        "",
        "| Reference | FIT issues | Repositories | Tokens | Formal gate | Diagnostic status |",
        "|---|---:|---:|---:|---|---|",
    ]
    for reference_id, reference in sorted(payload["controllers"].items()):
        gate = reference.get("formal_gate", {})
        failure = ", ".join(gate.get("failure_reasons", [])) or "passed"
        lines.append(
            f"| {reference_id} | {reference['reference_issue_count']} | "
            f"{reference['reference_repository_count']} | "
            f"{reference['reference_token_count']} | {failure} | "
            f"{reference['status']} |"
        )

    lines.extend(
        [
            "",
            "## Ranking diagnostics on DEV",
            "",
            "AUROC asks whether the oriented score ranks a positive case above a "
            "negative case. Canonical CES uses higher CES; the inverse sensitivity "
            "uses higher `1-CES` and is a post-hoc agent-control hypothesis.",
            "",
            "| Reference | Direction | Initial-error AUROC | Evidence-vs-placebo benefit AUROC | Evidence-vs-initial benefit AUROC |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for reference_id, reference in sorted(payload["controllers"].items()):
        for direction_id, direction in sorted(reference.get("directions", {}).items()):
            diagnostic = direction["discrimination"]
            lines.append(
                f"| {reference_id} | {direction_id} | "
                f"{_number(diagnostic['initial_error']['roc_auc'].get('value'))} | "
                f"{_number(diagnostic['positive_information_benefit']['roc_auc'].get('value'))} | "
                f"{_number(diagnostic['positive_total_benefit']['roc_auc'].get('value'))} |"
            )

    lines.extend(
        [
            "",
            "## FIT-frozen threshold results on DEV",
            "",
            "| Reference | Direction | FIT q | Triggers | Correct / 58 | vs initial | vs placebo | vs random | Recoveries | Harms | Harm rate |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in candidate_rows(payload):
        lines.append(
            f"| {row['reference']} | {row['direction']} | "
            f"{_number(row['fit_quantile'], 2)} | {row['trigger_count']} | "
            f"{row['policy_correct_count']} | {row['policy_minus_initial']:+d} | "
            f"{row['policy_minus_placebo']:+d} | {row['policy_minus_random']:+d} | "
            f"{row['recoveries']} | {row['harms']} | "
            f"{_number(row['harm_rate'])} |"
        )

    stability = payload.get("fit_stability") or {}
    reference_stability = stability.get("reference_stability") or {}
    point_75 = reference_stability.get("points", {}).get("75")
    if point_75:
        lines.extend(
            [
                "",
                "## FIT-only stability of CES-UNSUP",
                "",
                "At 75-issue repository-stratified subsamples (200 deterministic "
                "replicates), the 95th-percentile token-ECDF KS distance to the "
                f"90-issue reference was {_number(point_75['token_ecdf_ks_distance_to_full']['p95'])}; "
                "the 5th-percentile correlation of leave-one-issue-out CES with the "
                f"full fit was {_number(point_75['loo_ces_pearson_with_full_fit']['p05'], 4)}; "
                "and the 95th-percentile absolute CES difference was "
                f"{_number(point_75['loo_ces_mean_absolute_difference_from_full_fit']['p95'], 4)}.",
            ]
        )

    lines.extend(
        [
            "",
            "## Interpretation boundary",
            "",
            "- Canonical CES is `higher CES = greater departure from the faithful reference`.",
            "- The inverse direction is not canonical CES; it is a new intervention-timing hypothesis.",
            "- All thresholds above were computed from FIT scores only, but the direction sensitivity was examined after DEV outcomes were available.",
            "- No row is deployable and no result authorizes TEST.",
            "- A publishable claim requires the chosen calibration and direction to be frozen before a fresh DEV split.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--markdown", type=Path, required=True)
    parser.add_argument("--csv", type=Path, required=True)
    args = parser.parse_args()
    payload = verify_sealed(
        json.loads(args.input.read_text()), schema=SCHEMA_VERSION
    )
    args.markdown.parent.mkdir(parents=True, exist_ok=True)
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    args.markdown.write_text(render_markdown(payload))
    args.csv.write_text(render_csv(payload))
    print(
        json.dumps(
            {
                "input_artifact_sha256": payload["artifact_sha256"],
                "markdown": str(args.markdown.resolve()),
                "csv": str(args.csv.resolve()),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
