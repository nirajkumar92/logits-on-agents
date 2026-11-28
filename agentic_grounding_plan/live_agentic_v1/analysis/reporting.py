#!/usr/bin/env python3
"""Render the sealed LCPL TEST analysis into paper-ready artifacts.

The renderer is deliberately downstream-only: it accepts the single sealed
analysis artifact, performs no selection or refitting, and writes deterministic
CSV and LaTeX fragments.  The figures use plain TikZ so the validated runtime
does not need a plotting-library dependency.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence


HERE = Path(__file__).resolve().parent
REPORTING_SCHEMA = "lcpl-locked-test-paper-reporting-v1"


try:
    from .locked_test import TEST_ANALYSIS_SCHEMA
    from ..core.artifacts import object_sha256, verify_sealed, write_sealed
except ImportError:  # pragma: no cover
    from agentic_grounding_plan.live_agentic_v1.analysis.locked_test import (
        TEST_ANALYSIS_SCHEMA,
    )
    from agentic_grounding_plan.live_agentic_v1.core.artifacts import (
        object_sha256,
        verify_sealed,
        write_sealed,
    )


MODEL_LABELS = {
    "gemma3-1b": "Gemma 3 1B",
    "gemma2-2b": "Gemma 2 2B",
    "gemma3-4b": "Gemma 3 4B",
    "ministral3-3b": "Ministral 3 3B",
    "mistral7b": "Mistral 7B",
    "five_model_macro": "Five-model macro",
}

HEATMAP_POLICIES = (
    ("ces_unsup", "CES-U"),
    ("ces_faithful", "CES-F"),
    ("ces_action", "CES-A"),
    ("entropy_mean", "$H_{\\mathrm{mean}}$"),
    ("entropy_max", "$H_{\\max}$"),
    ("selected_nll_mean", "NLL"),
    ("choice_h", "Choice-H"),
    ("choice_h_no_note", "Choice-H$_0$"),
    ("choice_one_minus_margin", "1-margin"),
    ("rotation_js", "Rot.-JS"),
    ("note_influence_js", "Note-JS"),
    ("value_logit_only", "Logit ridge"),
    ("value_context_only", "Context"),
    ("value_context_plus_logit", "Context+logit"),
)


def _finite(value: Any, *, name: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} is non-finite")
    return number


def _latex_escape(value: Any) -> str:
    text = str(value)
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
    }
    return "".join(replacements.get(character, character) for character in text)


def _estimate(policy: Mapping[str, Any], name: str) -> Mapping[str, Any] | None:
    if policy.get("available") is not True:
        return None
    estimate = policy.get("estimates", {}).get(name)
    if not isinstance(estimate, Mapping):
        raise ValueError(f"available policy omits estimate {name}")
    _finite(estimate.get("mean"), name=f"{name}.mean")
    interval = estimate.get("percentile_95pct_interval")
    if not isinstance(interval, Sequence) or len(interval) != 2:
        raise ValueError(f"{name} omits its 95% interval")
    lower = _finite(interval[0], name=f"{name}.lower")
    upper = _finite(interval[1], name=f"{name}.upper")
    if lower > upper:
        raise ValueError(f"{name} interval is reversed")
    return estimate


def _contrast_estimate(contrast: Mapping[str, Any]) -> Mapping[str, Any] | None:
    if contrast.get("available") is not True:
        return None
    estimate = contrast.get("left_minus_right")
    if not isinstance(estimate, Mapping):
        raise ValueError("available paired contrast omits left_minus_right")
    _finite(estimate.get("mean"), name="paired_contrast.mean")
    return estimate


def _pct(value: float) -> str:
    return f"{100.0 * value:.1f}"


def _pct_interval(estimate: Mapping[str, Any] | None) -> str:
    if estimate is None:
        return "NA"
    lower, upper = estimate["percentile_95pct_interval"]
    return f"{_pct(_finite(estimate['mean'], name='mean'))} [{_pct(lower)}, {_pct(upper)}]"


def _count(value: Any, *, macro: bool = False) -> str:
    number = _finite(value, name="count")
    return f"{number:.1f}" if macro and not number.is_integer() else f"{number:.0f}"


def _ordered_units(analysis: Mapping[str, Any]) -> list[str]:
    model_keys = [str(value) for value in analysis.get("model_keys", [])]
    if not model_keys or len(set(model_keys)) != len(model_keys):
        raise ValueError("analysis model_keys must be nonempty and unique")
    expected = set(model_keys) | {"five_model_macro"}
    if set(analysis.get("headline", {})) != expected:
        raise ValueError("headline units differ from pinned models plus macro")
    return model_keys + ["five_model_macro"]


def headline_rows(analysis: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Return the prespecified headline values without changing any estimate."""

    rows: list[dict[str, Any]] = []
    for unit in _ordered_units(analysis):
        headline = analysis["headline"][unit]
        menu_only = headline["menu_only_no_note"]
        initial = headline["initial_no_guidance"]
        always = headline["always_evidence"]
        selected = headline["selected_logit"]
        if (
            menu_only.get("available") is not True
            or initial.get("available") is not True
            or always.get("available") is not True
        ):
            raise ValueError(f"{unit}: required baseline is unavailable")
        policy_accuracy = _estimate(selected, "policy_accuracy")
        uplift = _estimate(selected, "uplift_vs_no_guidance")
        information = _estimate(
            selected, "information_specific_uplift_vs_placebo"
        )
        context = _contrast_estimate(headline["selected_logit_minus_context_only"])
        note_effect = _contrast_estimate(
            headline["structured_note_minus_menu_only"]
        )
        rows.append(
            {
                "unit": unit,
                "label": MODEL_LABELS.get(unit, unit),
                "issue_count": int(initial["issue_count"]),
                "menu_only_accuracy": _finite(
                    menu_only["estimates"]["policy_accuracy"]["mean"],
                    name="menu_only_accuracy",
                ),
                "initial_accuracy": _finite(
                    initial["estimates"]["policy_accuracy"]["mean"],
                    name="initial_accuracy",
                ),
                "always_evidence_accuracy": _finite(
                    always["estimates"]["policy_accuracy"]["mean"],
                    name="always_evidence_accuracy",
                ),
                "selected_controller": (
                    "model-specific"
                    if unit == "five_model_macro"
                    else headline.get("selected_logit_controller_id") or "fail-closed"
                ),
                "trigger_count": _finite(
                    selected.get("trigger_count", 0.0), name="trigger_count"
                ),
                "selected_accuracy": (
                    None if policy_accuracy is None else float(policy_accuracy["mean"])
                ),
                "uplift": None if uplift is None else float(uplift["mean"]),
                "uplift_interval": (
                    None if uplift is None else list(uplift["percentile_95pct_interval"])
                ),
                "information_uplift": (
                    None if information is None else float(information["mean"])
                ),
                "information_interval": (
                    None
                    if information is None
                    else list(information["percentile_95pct_interval"])
                ),
                "recovery_count": _finite(
                    selected.get("recovery_count", 0.0), name="recovery_count"
                ),
                "harm_count": _finite(
                    selected.get("harm_count", 0.0), name="harm_count"
                ),
                "versus_context": (
                    None if context is None else float(context["mean"])
                ),
                "versus_context_interval": (
                    None
                    if context is None
                    else list(context["percentile_95pct_interval"])
                ),
                "structured_note_effect": (
                    None if note_effect is None else float(note_effect["mean"])
                ),
                "structured_note_effect_interval": (
                    None
                    if note_effect is None
                    else list(note_effect["percentile_95pct_interval"])
                ),
            }
        )
    return rows


def render_headline_csv(rows: Sequence[Mapping[str, Any]]) -> str:
    output = io.StringIO(newline="")
    fields = (
        "unit",
        "label",
        "issue_count",
        "menu_only_accuracy",
        "initial_accuracy",
        "always_evidence_accuracy",
        "selected_controller",
        "trigger_count",
        "selected_accuracy",
        "uplift",
        "uplift_lower",
        "uplift_upper",
        "information_uplift",
        "information_lower",
        "information_upper",
        "recovery_count",
        "harm_count",
        "versus_context",
        "versus_context_lower",
        "versus_context_upper",
        "structured_note_effect",
        "structured_note_effect_lower",
        "structured_note_effect_upper",
    )
    writer = csv.DictWriter(output, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        uplift_interval = row["uplift_interval"] or (None, None)
        information_interval = row["information_interval"] or (None, None)
        context_interval = row["versus_context_interval"] or (None, None)
        note_interval = row["structured_note_effect_interval"] or (None, None)
        writer.writerow(
            {
                **{key: row.get(key) for key in fields if key in row},
                "uplift_lower": uplift_interval[0],
                "uplift_upper": uplift_interval[1],
                "information_lower": information_interval[0],
                "information_upper": information_interval[1],
                "versus_context_lower": context_interval[0],
                "versus_context_upper": context_interval[1],
                "structured_note_effect_lower": note_interval[0],
                "structured_note_effect_upper": note_interval[1],
            }
        )
    return output.getvalue()


def render_headline_table(rows: Sequence[Mapping[str, Any]]) -> str:
    body: list[str] = []
    for row in rows:
        macro = row["unit"] == "five_model_macro"
        uplift = (
            "NA"
            if row["uplift"] is None
            else f"{_pct(row['uplift'])} [{_pct(row['uplift_interval'][0])}, {_pct(row['uplift_interval'][1])}]"
        )
        information = (
            "NA"
            if row["information_uplift"] is None
            else f"{_pct(row['information_uplift'])} [{_pct(row['information_interval'][0])}, {_pct(row['information_interval'][1])}]"
        )
        versus_context = (
            "NA"
            if row["versus_context"] is None
            else f"{_pct(row['versus_context'])} [{_pct(row['versus_context_interval'][0])}, {_pct(row['versus_context_interval'][1])}]"
        )
        note_effect = (
            "NA"
            if row["structured_note_effect"] is None
            else f"{_pct(row['structured_note_effect'])} [{_pct(row['structured_note_effect_interval'][0])}, {_pct(row['structured_note_effect_interval'][1])}]"
        )
        body.append(
            " & ".join(
                (
                    _latex_escape(row["label"]),
                    str(row["issue_count"]),
                    _pct(row["menu_only_accuracy"]),
                    _pct(row["initial_accuracy"]),
                    _pct(row["always_evidence_accuracy"]),
                    _latex_escape(row["selected_controller"]),
                    _count(row["trigger_count"], macro=macro),
                    "NA" if row["selected_accuracy"] is None else _pct(row["selected_accuracy"]),
                    uplift,
                    information,
                    f"{_count(row['recovery_count'], macro=macro)}/{_count(row['harm_count'], macro=macro)}",
                    versus_context,
                    note_effect,
                )
            )
            + r" \\"
        )
    return "\n".join(
        (
            r"\begin{table*}[t]",
            r"\centering",
            r"\small",
            r"\setlength{\tabcolsep}{3.2pt}",
            r"\begin{tabular}{lrrrrrrrrrrrr}",
            r"\toprule",
            r"Model & $n$ & Menu-only & Initial & Always-$E$ & Selected logit & Trig. & Policy & $\Delta I$ & $\Delta(E-P)$ & Rec./harm & $\Delta$ context & $\Delta$ note \\",
            r"\midrule",
            *body,
            r"\bottomrule",
            r"\end{tabular}",
            r"\caption{Headline locked-TEST results. Menu-only scores the five candidate paths without a generated decision note; Initial uses the structured note but performs no retrieval. Accuracy and effect entries are percentage points; brackets are repository-stratified 95\% bootstrap intervals. $\Delta I$ is policy uplift over Initial, $\Delta(E-P)$ isolates information-specific uplift over the token-matched neutral prompt, and $\Delta$ note is Initial minus Menu-only. Rec./harm gives recovered initial errors and damaged initial successes. The macro row gives equal weight to models.}",
            r"\label{tab:headline-locked-test}",
            r"\end{table*}",
            "",
        )
    )


def _nice_limit(values: Sequence[float]) -> float:
    maximum = max((abs(float(value)) for value in values), default=0.0)
    maximum = max(0.05, maximum * 1.08)
    step = 0.05 if maximum <= 0.25 else 0.10 if maximum <= 0.5 else 0.25
    return min(1.0, math.ceil(maximum / step) * step)


def _forest_panel(
    rows: Sequence[Mapping[str, Any]],
    *,
    field: str,
    interval_field: str,
    title: str,
    x_offset: float,
) -> list[str]:
    available = [row for row in rows if row[field] is not None]
    bounds = [
        float(value)
        for row in available
        for value in (row[field], *(row[interval_field] or ()))
    ]
    limit = _nice_limit(bounds)
    width = 5.0

    def x(value: float) -> float:
        clipped = max(-limit, min(limit, float(value)))
        return x_offset + width * (clipped + limit) / (2.0 * limit)

    lines = [
        rf"\node[font=\bfseries] at ({x_offset + width / 2:.3f},0.45) {{{title}}};",
        rf"\draw[black!55] ({x(-limit):.3f},-0.05) -- ({x(limit):.3f},-0.05);",
        rf"\draw[black!35,dashed] ({x(0):.3f},0.15) -- ({x(0):.3f},{-(len(rows) + 0.25):.3f});",
    ]
    for tick in (-limit, 0.0, limit):
        lines.extend(
            (
                rf"\draw ({x(tick):.3f},-0.10) -- ({x(tick):.3f},0.00);",
                rf"\node[anchor=north,font=\scriptsize] at ({x(tick):.3f},-0.12) {{{100*tick:.0f}}};",
            )
        )
    for index, row in enumerate(rows, start=1):
        y = -float(index)
        if x_offset == 2.2:
            lines.append(
                rf"\node[anchor=east,font=\scriptsize] at ({x_offset - 0.12:.3f},{y:.3f}) {{{_latex_escape(row['label'])}}};"
            )
        if row[field] is None:
            lines.append(
                rf"\node[font=\scriptsize,text=black!55] at ({x(0):.3f},{y:.3f}) {{NA}};"
            )
            continue
        lower, upper = row[interval_field]
        point = float(row[field])
        lines.extend(
            (
                rf"\draw[very thick,blue!65!black] ({x(lower):.3f},{y:.3f}) -- ({x(upper):.3f},{y:.3f});",
                rf"\draw[blue!65!black] ({x(lower):.3f},{y-0.08:.3f}) -- ({x(lower):.3f},{y+0.08:.3f});",
                rf"\draw[blue!65!black] ({x(upper):.3f},{y-0.08:.3f}) -- ({x(upper):.3f},{y+0.08:.3f});",
                rf"\fill[blue!75!black] ({x(point):.3f},{y:.3f}) circle (2.1pt);",
            )
        )
    lines.append(
        rf"\node[font=\scriptsize] at ({x_offset + width/2:.3f},{-(len(rows)+0.65):.3f}) {{Effect (percentage points)}};"
    )
    return lines


def render_headline_forest(rows: Sequence[Mapping[str, Any]]) -> str:
    lines = [r"\begin{figure*}[t]", r"\centering", r"\begin{tikzpicture}[x=1cm,y=0.55cm]"]
    lines.extend(
        _forest_panel(
            rows,
            field="uplift",
            interval_field="uplift_interval",
            title=r"(a) Policy minus no retrieval",
            x_offset=2.2,
        )
    )
    lines.extend(
        _forest_panel(
            rows,
            field="information_uplift",
            interval_field="information_interval",
            title=r"(b) Evidence minus matched neutral prompt",
            x_offset=9.0,
        )
    )
    lines.extend(
        (
            r"\end{tikzpicture}",
            r"\caption{Held-out effects of the frozen DEV-selected logit policy. Points are paired task means and bars are repository-stratified 95\% bootstrap intervals. Panel (a) measures total policy uplift; panel (b) removes effects shared with a token-matched but semantically neutral observation.}",
            r"\label{fig:headline-forest}",
            r"\end{figure*}",
            "",
        )
    )
    return "\n".join(lines)


def render_recovery_harm(rows: Sequence[Mapping[str, Any]]) -> str:
    maximum = max(
        1.0,
        *(float(row["recovery_count"]) for row in rows),
        *(float(row["harm_count"]) for row in rows),
    )
    limit = math.ceil(maximum * 1.15)

    def coordinate(value: float) -> float:
        return 0.8 + 6.2 * float(value) / limit

    lines = [
        r"\begin{figure*}[t]",
        r"\centering",
        r"\begin{tikzpicture}[x=1cm,y=1cm]",
        r"\draw[->] (0.8,0.8) -- (7.35,0.8) node[anchor=west,font=\scriptsize] {Harms};",
        r"\draw[->] (0.8,0.8) -- (0.8,7.35) node[anchor=south,font=\scriptsize] {Recoveries};",
        r"\draw[black!35,dashed] (0.8,0.8) -- (7.0,7.0);",
    ]
    for tick in range(0, limit + 1, max(1, math.ceil(limit / 5))):
        position = coordinate(tick)
        lines.extend(
            (
                rf"\draw ({position:.3f},0.72) -- ({position:.3f},0.88) node[anchor=north,font=\tiny] {{{tick}}};",
                rf"\draw (0.72,{position:.3f}) -- (0.88,{position:.3f}) node[anchor=east,font=\tiny] {{{tick}}};",
            )
        )
    for index, row in enumerate(rows):
        x = coordinate(float(row["harm_count"]))
        y = coordinate(float(row["recovery_count"]))
        color = "black" if row["unit"] == "five_model_macro" else "blue!70!black"
        lines.extend(
            (
                rf"\fill[{color}] ({x:.3f},{y:.3f}) circle ({2.7 if row['unit']=='five_model_macro' else 2.0}pt);",
                rf"\node[anchor=west,font=\tiny] at ({x+0.07:.3f},{y+0.07:.3f}) {{{_latex_escape(row['label'])} ($k={_count(row['trigger_count'], macro=row['unit']=='five_model_macro')}$)}};",
            )
        )
    lines.extend(
        (
            r"\end{tikzpicture}",
            r"\caption{Recovered initial errors versus damaged initial successes for the frozen selected-logit policies. Labels report the number of evidence triggers $k$; points above the diagonal have more recoveries than harms.}",
            r"\label{fig:recovery-harm}",
            r"\end{figure*}",
            "",
        )
    )
    return "\n".join(lines)


def _policy_for_unit(
    analysis: Mapping[str, Any], unit: str, controller_id: str
) -> Mapping[str, Any] | None:
    policies = (
        analysis["five_model_macro"]["policies"]
        if unit == "five_model_macro"
        else analysis["per_model"][unit]["policies"]
    )
    value = policies.get(f"admissible/{controller_id}")
    return value if isinstance(value, Mapping) else None


def render_metric_heatmap(analysis: Mapping[str, Any]) -> str:
    units = _ordered_units(analysis)
    cells: dict[tuple[str, str], float | None] = {}
    available_values: list[float] = []
    for unit in units:
        for controller_id, _ in HEATMAP_POLICIES:
            policy = _policy_for_unit(analysis, unit, controller_id)
            estimate = None if policy is None else _estimate(policy, "uplift_vs_no_guidance")
            value = None if estimate is None else float(estimate["mean"])
            cells[(unit, controller_id)] = value
            if value is not None:
                available_values.append(value)
    scale = _nice_limit(available_values)
    cell_width = 0.98
    cell_height = 0.62
    left = 2.35
    top = 0.0
    lines = [r"\begin{figure*}[t]", r"\centering", r"\begin{tikzpicture}[x=1cm,y=1cm]"]
    for column, (_, label) in enumerate(HEATMAP_POLICIES):
        x = left + (column + 0.5) * cell_width
        lines.append(
            rf"\node[font=\tiny,rotate=55,anchor=west] at ({x-0.10:.3f},{top+0.18:.3f}) {{{label}}};"
        )
    for row_index, unit in enumerate(units):
        y = top - (row_index + 0.5) * cell_height
        lines.append(
            rf"\node[anchor=east,font=\scriptsize] at ({left-0.08:.3f},{y:.3f}) {{{_latex_escape(MODEL_LABELS.get(unit, unit))}}};"
        )
        for column, (controller_id, _) in enumerate(HEATMAP_POLICIES):
            x0 = left + column * cell_width
            y0 = y - cell_height / 2
            value = cells[(unit, controller_id)]
            if value is None:
                fill = "black!8"
                label = "NA"
            else:
                intensity = min(85, max(8, round(85 * abs(value) / scale)))
                fill = f"green!{intensity}!white" if value > 0 else f"red!{intensity}!white" if value < 0 else "white"
                label = f"{100*value:.1f}"
            lines.extend(
                (
                    rf"\filldraw[fill={fill},draw=white] ({x0:.3f},{y0:.3f}) rectangle ({x0+cell_width:.3f},{y0+cell_height:.3f});",
                    rf"\node[font=\scriptsize] at ({x0+cell_width/2:.3f},{y:.3f}) {{{label}}};",
                )
            )
    lines.extend(
        (
            r"\end{tikzpicture}",
            r"\caption{Policy uplift over the structured-note, no-retrieval Initial decision in percentage points for all prespecified CES variants, standalone logit controllers, learned logit monitor, and context controls. CES-F and CES-A are separately named faithful-reference and correct-action-conditioned variants; NA means the variant was unavailable or DEV produced no admissible threshold. Green is favorable and red unfavorable. The common color scale is symmetric around zero; numbers, rather than color, carry the exact result.}",
            r"\label{fig:metric-heatmap}",
            r"\end{figure*}",
            "",
        )
    )
    return "\n".join(lines)


def build_reporting_bundle(analysis: Mapping[str, Any]) -> dict[str, str]:
    rows = headline_rows(analysis)
    return {
        "headline.csv": render_headline_csv(rows),
        "headline_table.tex": render_headline_table(rows),
        "headline_forest.tex": render_headline_forest(rows),
        "recovery_harm.tex": render_recovery_harm(rows),
        "metric_heatmap.tex": render_metric_heatmap(analysis),
    }


def _write_exact(path: Path, content: str, *, resume: bool) -> None:
    if path.exists():
        if not resume:
            raise FileExistsError(path)
        if path.read_text() != content:
            raise RuntimeError(f"existing reporting artifact differs: {path}")
        return
    path.write_text(content)


def render_reporting_bundle(
    *, analysis_path: Path, output_dir: Path, resume: bool = False
) -> dict[str, Any]:
    analysis = verify_sealed(
        json.loads(Path(analysis_path).resolve().read_text()),
        schema=TEST_ANALYSIS_SCHEMA,
    )
    bundle = build_reporting_bundle(analysis)
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, content in bundle.items():
        _write_exact(output_dir / name, content, resume=resume)
    manifest_body = {
        "schema_version": REPORTING_SCHEMA,
        "artifact_type": "paper_ready_locked_test_reporting_bundle",
        "source_analysis_artifact_sha256": analysis["artifact_sha256"],
        "renderer_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "outputs": {
            name: {
                "sha256": hashlib.sha256(content.encode()).hexdigest(),
                "bytes": len(content.encode()),
            }
            for name, content in sorted(bundle.items())
        },
        "selection_or_refit_performed": False,
        "deterministic_from_locked_analysis": True,
    }
    manifest_path = output_dir / "reporting_manifest.json"
    if manifest_path.exists():
        if not resume:
            raise FileExistsError(manifest_path)
        existing = verify_sealed(
            json.loads(manifest_path.read_text()), schema=REPORTING_SCHEMA
        )
        expected = dict(existing)
        expected.pop("artifact_sha256")
        if object_sha256(expected) != object_sha256(manifest_body):
            raise RuntimeError("existing reporting manifest differs")
        return existing
    return write_sealed(manifest_path, manifest_body)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    result = render_reporting_bundle(
        analysis_path=args.analysis,
        output_dir=args.output_dir,
        resume=args.resume,
    )
    print(json.dumps({"artifact_sha256": result["artifact_sha256"]}, sort_keys=True))


if __name__ == "__main__":
    main()
