#!/usr/bin/env python3
"""Render human-readable tables for the placebo-ablation diagnostic."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Mapping

from ..core.artifacts import verify_sealed
from .placebo_ablation import DEFAULT_OUTPUT, SCHEMA_VERSION


def _label(branch: str) -> str:
    labels = {
        "real_evidence": "Real selected-file evidence",
        "original_neutral_placebo": "Original neutral placebo",
    }
    return labels.get(branch, branch.replace("_", " "))


def _table(branches: Mapping[str, Mapping[str, Any]]) -> list[str]:
    lines = [
        "| Branch | Correct | vs initial | Recoveries | Harms |",
        "|---|---:|---:|---:|---:|",
    ]
    for branch, row in branches.items():
        lines.append(
            "| {label} | {correct}/{n} | {delta:+d} | {recoveries} | {harms} |".format(
                label=_label(branch),
                correct=int(row["policy_correct_count"]),
                n=int(row["issue_count"]),
                delta=int(row["policy_minus_initial_correct_count"]),
                recoveries=int(row["recovery_count"]),
                harms=int(row["harm_count"]),
            )
        )
    return lines


def render_markdown(payload: Mapping[str, Any]) -> str:
    lines = [
        "# Gemma 3 1B placebo-ablation diagnostic",
        "",
        "> **Boundary:** post-DEV diagnostic only. All controls are exact-token-count branches; no result changes the formal selector or authorizes TEST.",
        "",
        f"Denominator: {payload['issue_count']} DEV issues. Initial correct: {payload['initial_correct_count']}.",
        "",
        "## Always apply each branch",
        "",
        *_table(payload["always_branches"]),
        "",
        "## Control-family robustness",
        "",
        "| Family | Replicates | Mean accuracy | Accuracy range | Denominators | Correct counts |",
        "|---|---:|---:|---:|---|---|",
    ]
    for family, row in payload["always_control_family_summary"].items():
        lines.append(
            "| {family} | {replicates} | {mean:.3f} | {minimum:.3f}--{maximum:.3f} | {denominators} | {counts} |".format(
                family=family,
                replicates=int(row["replicate_count"]),
                mean=float(row["policy_accuracy_mean"]),
                minimum=float(row["policy_accuracy_minimum"]),
                maximum=float(row["policy_accuracy_maximum"]),
                denominators=", ".join(str(value) for value in row["issue_counts"]),
                counts=", ".join(str(value) for value in row["policy_correct_counts"]),
            )
        )
    lines.extend(
        [
            "",
            "## Control coverage",
            "",
            "| Control | Eligible issues | Excluded issues | Excluded task IDs |",
            "|---|---:|---:|---|",
        ]
    )
    for control_id, row in payload["control_coverage"].items():
        lines.append(
            "| {control} | {eligible}/{total} | {excluded} | {missing} |".format(
                control=control_id,
                eligible=int(row["eligible_issue_count"]),
                total=int(row["total_issue_count"]),
                excluded=int(row["excluded_issue_count"]),
                missing=", ".join(row["missing_task_ids"]) or "--",
            )
        )
    for policy_id, policy in payload["inverse_ces_policies"].items():
        trigger = policy["trigger"]
        lines.extend(
            [
                "",
                f"## {policy_id}",
                "",
                f"Trigger count: {trigger['trigger_count']}; FIT quantile: {trigger['fit_quantile']:.2f}; direction: `{trigger['direction']}`.",
                "",
                *_table(policy["branches"]),
                "",
                "Family ranges:",
                "",
                "| Family | Replicates | Mean accuracy | Accuracy range | Denominators | Correct counts |",
                "|---|---:|---:|---:|---|---|",
            ]
        )
        for family, row in policy["control_family_summary"].items():
            lines.append(
                "| {family} | {replicates} | {mean:.3f} | {minimum:.3f}--{maximum:.3f} | {denominators} | {counts} |".format(
                    family=family,
                    replicates=int(row["replicate_count"]),
                    mean=float(row["policy_accuracy_mean"]),
                    minimum=float(row["policy_accuracy_minimum"]),
                    maximum=float(row["policy_accuracy_maximum"]),
                    denominators=", ".join(
                        str(value) for value in row["issue_counts"]
                    ),
                    counts=", ".join(
                        str(value) for value in row["policy_correct_counts"]
                    ),
                )
            )
    lines.extend(
        [
            "",
            "## Interpretation contract",
            "",
            "- Neutral replicates test whether the original result depends on one filler sequence.",
            "- Shuffles preserve the real evidence token multiset but destroy order and syntax.",
            "- Realistic-code controls are active context controls, not inert placebos.",
            "- The same-repository realistic-code control is unavailable, rather than imputed, for repositories represented by only one issue.",
            "- Gemma 3 1B DEV was already inspected, so all findings remain exploratory.",
            "- TEST remains sealed.",
            "",
        ]
    )
    return "\n".join(lines)


def write_csv(payload: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=(
                "policy",
                "branch",
                "family",
                "trigger_count",
                "correct_count",
                "issue_count",
                "delta_vs_initial",
                "recoveries",
                "harms",
            ),
        )
        writer.writeheader()
        controls = payload["control_specs"]
        policy_sets = {"always": payload["always_branches"]} | {
            key: value["branches"]
            for key, value in payload["inverse_ces_policies"].items()
        }
        for policy, branches in policy_sets.items():
            for branch, row in branches.items():
                writer.writerow(
                    {
                        "policy": policy,
                        "branch": branch,
                        "family": controls.get(branch, {}).get("family", branch),
                        "trigger_count": row["trigger_count"],
                        "correct_count": row["policy_correct_count"],
                        "issue_count": row["issue_count"],
                        "delta_vs_initial": row[
                            "policy_minus_initial_correct_count"
                        ],
                        "recoveries": row["recovery_count"],
                        "harms": row["harm_count"],
                    }
                )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--markdown", type=Path)
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    payload = verify_sealed(json.loads(args.input.read_text()), schema=SCHEMA_VERSION)
    markdown_path = args.markdown or args.input.with_name("placebo_ablation_summary.md")
    csv_path = args.csv or args.input.with_name("placebo_ablation_policies.csv")
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.write_text(render_markdown(payload))
    write_csv(payload, csv_path)
    print(
        json.dumps(
            {
                "markdown": str(markdown_path.resolve()),
                "csv": str(csv_path.resolve()),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
