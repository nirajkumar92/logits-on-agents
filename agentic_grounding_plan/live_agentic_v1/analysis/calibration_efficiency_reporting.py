#!/usr/bin/env python3
"""Merge frozen and small-sample FIT stability receipts for paper reporting."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping

from ..calibration.small_sample_efficiency import (
    SCHEMA_VERSION as SMALL_SCHEMA,
)
from ..calibration.stability import SCHEMA_VERSION as STABILITY_SCHEMA
from ..core.artifacts import file_sha256, verify_sealed, write_json, write_sealed


SCHEMA_VERSION = "lcpl-calibration-efficiency-report-v1"
MODEL_ORDER = ("gemma3-1b", "gemma2-2b", "ministral3-3b", "gemma3-4b")
MODEL_LABELS = {
    "gemma3-1b": "Gemma 3 1B",
    "gemma2-2b": "Gemma 2 2B",
    "ministral3-3b": "Ministral 3B",
    "gemma3-4b": "Gemma 3 4B",
}
MODEL_STYLES = {
    "gemma3-1b": ("blue!70!black", "solid"),
    "gemma2-2b": ("orange!80!black", "dashed"),
    "ministral3-3b": ("green!50!black", "dotted"),
    "gemma3-4b": ("purple!70!black", "dash dot"),
}
SIZES = (10, 20, 30, 45, 60, 75, 90)
REPRESENTATIVE_QUANTILE = "0.75"


def _read_sealed(path: Path, schema: str) -> dict[str, Any]:
    return verify_sealed(json.loads(path.read_text()), schema=schema)


def _point(receipt: Mapping[str, Any], size: int) -> Mapping[str, Any]:
    try:
        return receipt["reference_stability"]["points"][str(size)]
    except KeyError as exc:
        raise ValueError(f"missing reference-stability point for n={size}") from exc


def _extract(point: Mapping[str, Any]) -> dict[str, float]:
    return {
        "mean_token_count": float(point["token_count"]["mean"]),
        "token_ecdf_ks_p95": float(
            point["token_ecdf_ks_distance_to_full"]["p95"]
        ),
        "ces_correlation_p05": float(
            point["loo_ces_pearson_with_full_fit"]["p05"]
        ),
        "ces_mae_p95": float(
            point["loo_ces_mean_absolute_difference_from_full_fit"]["p95"]
        ),
        "q75_trigger_jaccard_p05": float(
            point["full_denominator_trigger_jaccard"][
                REPRESENTATIVE_QUANTILE
            ]["p05"]
        ),
    }


def build_report(calibration_root: Path) -> dict[str, Any]:
    models: dict[str, Any] = {}
    input_files: list[Path] = []
    for model_key in MODEL_ORDER:
        model_root = calibration_root / model_key
        frozen_path = model_root / "fit_stability.json"
        small_path = model_root / "fit_small_sample_efficiency.json"
        frozen = _read_sealed(frozen_path, STABILITY_SCHEMA)
        small = _read_sealed(small_path, SMALL_SCHEMA)
        if small["prespecified_stability_artifact_sha256"] != frozen[
            "artifact_sha256"
        ]:
            raise ValueError(f"{model_key}: small-sample receipt is not bound to frozen receipt")
        points: dict[str, Any] = {}
        for size in SIZES:
            source = small if size in (10, 20) else frozen
            points[str(size)] = _extract(_point(source, size))
        models[model_key] = {
            "label": MODEL_LABELS[model_key],
            "points": points,
            "prespecified_stability_artifact_sha256": frozen["artifact_sha256"],
            "small_sample_artifact_sha256": small["artifact_sha256"],
        }
        input_files.extend((frozen_path, small_path))

    across_models: dict[str, Any] = {}
    for size in SIZES:
        rows = [models[key]["points"][str(size)] for key in MODEL_ORDER]
        across_models[str(size)] = {
            "mean_token_count_range": [
                min(row["mean_token_count"] for row in rows),
                max(row["mean_token_count"] for row in rows),
            ],
            "worst_token_ecdf_ks_p95": max(
                row["token_ecdf_ks_p95"] for row in rows
            ),
            "worst_ces_correlation_p05": min(
                row["ces_correlation_p05"] for row in rows
            ),
            "q75_trigger_jaccard_p05_range": [
                min(row["q75_trigger_jaccard_p05"] for row in rows),
                max(row["q75_trigger_jaccard_p05"] for row in rows),
            ],
        }

    return {
        "schema_version": SCHEMA_VERSION,
        "artifact_type": "calibration_efficiency_paper_report",
        "status": "complete",
        "models": models,
        "across_models": across_models,
        "sizes": list(SIZES),
        "representative_threshold_quantile": float(REPRESENTATIVE_QUANTILE),
        "interpretation": {
            "score_ranking": (
                "CES score values approach the full-90 reference rapidly; all four "
                "models have fifth-percentile correlations above 0.98 by 20 issues."
            ),
            "hard_trigger": (
                "Binary trigger membership remains materially less stable than the "
                "continuous CES score, so a small reference can rank cases well while "
                "still changing which cases receive an intervention."
            ),
        },
        "input_files": [
            {"path": str(path.resolve()), "sha256": file_sha256(path)}
            for path in input_files
        ],
        "fit_only": True,
        "dev_accessed": False,
        "test_accessed": False,
        "selection_or_tuning_performed": False,
    }


def _fmt_range(values: list[float], digits: int = 3) -> str:
    return f"{values[0]:.{digits}f}--{values[1]:.{digits}f}"


def render_table(report: Mapping[str, Any]) -> str:
    lines = [
        "% Generated by calibration_efficiency_reporting.py; do not edit by hand.",
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{rrrrr}",
        r"\toprule",
        r"FIT issues & Mean tokens, range & Worst KS, $p_{95}$ & Worst CES $r$, $p_{05}$ & Trigger Jaccard, $p_{05}$ range \\",
        r"\midrule",
    ]
    for size in SIZES:
        point = report["across_models"][str(size)]
        token_range = point["mean_token_count_range"]
        jaccard_range = point["q75_trigger_jaccard_p05_range"]
        lines.append(
            f"{size} & {token_range[0]:.0f}--{token_range[1]:.0f} & "
            f"{point['worst_token_ecdf_ks_p95']:.3f} & "
            f"{point['worst_ces_correlation_p05']:.3f} & "
            f"{_fmt_range(jaccard_range)} \\\\"
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\caption{How calibration size changes canonical CES across four models. Each non-full point summarizes 200 repository-stratified FIT subsamples. ``Worst'' is the conservative value across models. Trigger overlap is the Jaccard overlap with the full-90 trigger set for the prespecified 75th-percentile threshold; the table gives the across-model range of fifth-percentile overlaps. The 10/20 points are a separately frozen practical extension, while 30--90 follow the original stability plan.}",
            r"\label{tab:calibration-efficiency}",
            r"\end{table*}",
            "",
        ]
    )
    return "\n".join(lines)


def _coordinates(report: Mapping[str, Any], model: str, metric: str) -> str:
    coordinates: list[str] = []
    for size in SIZES:
        value = float(report["models"][model]["points"][str(size)][metric])
        x = size - 10
        if metric == "ces_correlation_p05":
            y = 100.0 * (value - 0.96) / 0.04
        else:
            y = 100.0 * value
        coordinates.append(f"({x:.0f},{y:.2f})")
    return " ".join(coordinates)


def render_figure(report: Mapping[str, Any]) -> str:
    lines = [
        "% Generated by calibration_efficiency_reporting.py; do not edit by hand.",
        r"\begin{figure*}[t]",
        r"\centering",
        r"\begin{tikzpicture}[x=0.058cm,y=0.034cm]",
        r"\begin{scope}",
        r"  \draw[->] (0,0) -- (84,0) node[right,font=\scriptsize] {FIT issues};",
        r"  \draw[->] (0,0) -- (0,108);",
        r"  \node[rotate=90,font=\scriptsize] at (-10,50) {CES-score agreement};",
        r"  \foreach \x/\lab in {0/10,10/20,20/30,35/45,50/60,65/75,80/90} {\draw (\x,0)--(\x,-2); \node[below,font=\scriptsize] at (\x,-2) {\lab};}",
        r"  \foreach \y/\lab in {0/.96,50/.98,100/1.00} {\draw[gray!25] (0,\y)--(80,\y); \node[left,font=\scriptsize] at (0,\y) {\lab};}",
    ]
    for model in MODEL_ORDER:
        color, style = MODEL_STYLES[model]
        coordinates = _coordinates(report, model, "ces_correlation_p05")
        lines.append(
            f"  \\draw[{color},thick,{style}] plot coordinates {{{coordinates}}};"
        )
    lines.extend(
        [
            r"  \node[font=\scriptsize] at (40,115) {(a) Continuous CES score};",
            r"\end{scope}",
            r"\begin{scope}[xshift=7.15cm]",
            r"  \draw[->] (0,0) -- (84,0) node[right,font=\scriptsize] {FIT issues};",
            r"  \draw[->] (0,0) -- (0,108);",
            r"  \node[rotate=90,font=\scriptsize] at (-10,50) {Trigger-set overlap};",
            r"  \foreach \x/\lab in {0/10,10/20,20/30,35/45,50/60,65/75,80/90} {\draw (\x,0)--(\x,-2); \node[below,font=\scriptsize] at (\x,-2) {\lab};}",
            r"  \foreach \y/\lab in {0/0,25/.25,50/.50,75/.75,100/1.0} {\draw[gray!25] (0,\y)--(80,\y); \node[left,font=\scriptsize] at (0,\y) {\lab};}",
        ]
    )
    for model in MODEL_ORDER:
        color, style = MODEL_STYLES[model]
        coordinates = _coordinates(report, model, "q75_trigger_jaccard_p05")
        lines.append(
            f"  \\draw[{color},thick,{style}] plot coordinates {{{coordinates}}};"
        )
    lines.extend(
        [
            r"  \node[font=\scriptsize] at (40,115) {(b) 75th-percentile intervention set};",
            r"\end{scope}",
            r"\begin{scope}[yshift=-0.75cm]",
        ]
    )
    legend_x = (0, 37, 78, 124)
    for index, model in enumerate(MODEL_ORDER):
        color, style = MODEL_STYLES[model]
        x = legend_x[index]
        label = MODEL_LABELS[model]
        lines.append(
            f"  \\draw[{color},thick,{style}] ({x},0)--({x + 8},0); "
            f"\\node[right,font=\\scriptsize] at ({x + 8},0) {{{label}}};"
        )
    lines.extend(
        [
            r"\end{scope}",
            r"\end{tikzpicture}",
            r"\caption{Calibration-size diagnostic. Panel (a) shows the fifth-percentile correlation between CES computed from a subsample and CES computed from all 90 FIT issues. Panel (b) shows the fifth-percentile overlap of the resulting intervention set with the full-90 set at the same prespecified quantile. Continuous CES values stabilize much earlier than the binary decision about which turns should receive evidence.}",
            r"\label{fig:calibration-efficiency}",
            r"\end{figure*}",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    report = build_report(args.calibration_root)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    sealed_report = write_sealed(args.output_dir / "summary.json", report)
    write_json(
        args.output_dir / "summary_pretty.json",
        sealed_report,
    )
    (args.output_dir / "calibration_efficiency_table.tex").write_text(
        render_table(report)
    )
    (args.output_dir / "calibration_efficiency_figure.tex").write_text(
        render_figure(report)
    )
    print(
        json.dumps(
            {
                "artifact_sha256": sealed_report["artifact_sha256"],
                "output_dir": str(args.output_dir.resolve()),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
