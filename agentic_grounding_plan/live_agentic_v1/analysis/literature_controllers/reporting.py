#!/usr/bin/env python3
"""Write paper-ready outputs for the sealed literature-controller comparison."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Mapping

from ...calibration.pipeline import verify_sealed
from .comparison import SCHEMA


MODEL_ORDER = ("gemma3-1b", "gemma2-2b", "ministral3-3b", "gemma3-4b")
MODEL_LABELS = {
    "gemma3-1b": "Gemma 3 1B",
    "gemma2-2b": "Gemma 2 2B",
    "ministral3-3b": "Ministral 3 3B",
    "gemma3-4b": "Gemma 3 4B",
}
METHOD_ORDER = (
    "entropy_mean",
    "entropy_max",
    "selected_nll_mean",
    "choice_h",
    "choice_h_no_note",
    "choice_one_minus_margin",
    "rotation_js",
    "note_influence_js",
    "note_length_control",
    "ces_unsup",
    "ces_inverse",
    "ces_action",
    "targ_entropy_k20",
    "targ_margin_beta3_k20",
    "uala_minimum",
    "uala_average",
    "uala_entropy",
    "uala_logsum",
    "uala_minimum_length_residual",
    "uala_entropy_length_residual",
    "uala_logsum_length_residual",
    "flare_min_token_probability",
    "egb_action_entropy",
    "action_margin_beta3",
    "knowno_conformal_set",
    "logit_value_primary_ridge",
    "logit_value_secondary_ridge",
)

SHORT_LABELS = {
    "entropy_mean": "Mean token entropy",
    "entropy_max": "Maximum token entropy",
    "selected_nll_mean": "Mean emitted-token NLL",
    "choice_h": "Action entropy",
    "choice_h_no_note": "Action entropy, no note",
    "choice_one_minus_margin": "Action probability margin",
    "rotation_js": "Label-rotation instability",
    "note_influence_js": "Decision-note influence",
    "note_length_control": "Note length (non-logit control)",
    "ces_unsup": "CES, high",
    "ces_inverse": "CES, low (post-hoc)",
    "ces_action": "CES-action, high",
    "targ_entropy_k20": "TARG-style prefix entropy",
    "targ_margin_beta3_k20": "TARG-style prefix margin",
    "uala_minimum": "UALA minimum",
    "uala_average": "UALA average",
    "uala_entropy": "UALA entropy",
    "uala_logsum": "UALA log-sum",
    "uala_minimum_length_residual": "UALA minimum, length-adjusted",
    "uala_entropy_length_residual": "UALA entropy, length-adjusted",
    "uala_logsum_length_residual": "UALA log-sum, length-adjusted",
    "flare_min_token_probability": "FLARE-style least-token confidence",
    "egb_action_entropy": "EGB-style action entropy",
    "action_margin_beta3": "Action-space logit margin",
    "knowno_conformal_set": "KnowNo-style conformal set",
    "logit_value_primary_ridge": "Logit ridge: evidence over neutral",
    "logit_value_secondary_ridge": "Logit ridge: evidence over initial",
}

HEADLINE_METHODS = (
    "ces_unsup",
    "ces_inverse",
    "targ_entropy_k20",
    "targ_margin_beta3_k20",
    "uala_entropy",
    "uala_entropy_length_residual",
    "flare_min_token_probability",
    "egb_action_entropy",
    "action_margin_beta3",
    "knowno_conformal_set",
    "logit_value_primary_ridge",
    "note_length_control",
)

COMMON_FIGURE_METHODS = (
    "ces_unsup",
    "ces_inverse",
    "targ_entropy_k20",
    "targ_margin_beta3_k20",
    "uala_entropy",
    "uala_entropy_length_residual",
    "note_length_control",
    "flare_min_token_probability",
    "egb_action_entropy",
    "logit_value_primary_ridge",
)


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "--"
    return f"{float(value):.{digits}f}"


def _signed(value: int | float) -> str:
    number = int(value)
    return f"+{number}" if number > 0 else str(number)


def _tex(text: str) -> str:
    return (
        text.replace("\\", r"\textbackslash{}")
        .replace("&", r"\&")
        .replace("%", r"\%")
        .replace("_", r"\_")
    )


def _load(path: Path) -> dict[str, Any]:
    return verify_sealed(json.loads(path.read_text()), schema=SCHEMA)


def _csv_rows(analyses: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for model_key in MODEL_ORDER:
        analysis = analyses[model_key]
        for regime, methods in (
            ("published_or_adapted_threshold", analysis["native_threshold_methods"]),
            ("common_budget", analysis["common_budget"]["methods"]),
        ):
            for method_id in METHOD_ORDER:
                if method_id not in methods:
                    continue
                result = methods[method_id]
                policy = result["policy"]
                diagnostics = result["dev_diagnostics"]
                rows.append(
                    {
                        "model": model_key,
                        "regime": regime,
                        "method": method_id,
                        "label": SHORT_LABELS[method_id],
                        "trigger_count": policy["trigger_count"],
                        "policy_correct": policy["policy_correct_count"],
                        "uplift_vs_no_guidance": policy["uplift_correct_count"],
                        "real_minus_placebo": policy["information_specific_correct_count"],
                        "recoveries": policy["recovery_count"],
                        "harms": policy["harm_count"],
                        "paired_exact_p": result["paired_exact_p_vs_no_guidance"],
                        "holm_adjusted_p": result.get(
                            "holm_adjusted_p_across_reported_methods",
                            result.get(
                                "holm_adjusted_p_across_common_budget_methods"
                            ),
                        ),
                        "initial_error_auc": diagnostics.get("initial_error_roc_auc"),
                        "evidence_benefit_auc": diagnostics.get(
                            "evidence_benefit_roc_auc"
                        ),
                        "information_benefit_auc": diagnostics.get(
                            "information_specific_benefit_roc_auc"
                        ),
                        "note_length_spearman": diagnostics.get(
                            "note_length_spearman",
                            result.get("note_length_spearman"),
                        ),
                        "random_subset_p": result.get(
                            "random_subset_two_sided_p"
                        ),
                    }
                )
    return rows


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _headline_table(analysis: Mapping[str, Any]) -> str:
    methods = analysis["native_threshold_methods"]
    lines = [
        r"\begin{table*}[t]",
        r"\caption{Post-hoc literature-inspired controllers on Gemma~3~1B \DEV{}. $\Delta I$ is the change in correct decisions relative to no guidance; $\Delta P$ compares real evidence with the token-matched neutral prompt on the same trigger set. The unadjusted $p$ value is a two-sided exact paired sign test. Every Holm-adjusted value across the full expanded method family is 1.000. Thresholds use \FIT{} only, but the method family was assembled after earlier \DEV{} inspection, so the table is hypothesis-generating.}",
        r"\label{tab:literature-controller-headline}",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\begin{tabular}{>{\raggedright\arraybackslash}p{0.31\linewidth}rrrrrr}",
        r"\toprule",
        r"Method & Trig. & Correct & $\Delta I$ & $\Delta P$ & Rec./harm & $p$ \\",
        r"\midrule",
        r"No guidance & 0 & 19/58 & 0 & -- & -- & -- \\",
        r"Always evidence & 58 & 19/58 & 0 & $-7$ & 9/9 & 1.000 \\",
    ]
    for method_id in HEADLINE_METHODS:
        result = methods[method_id]
        policy = result["policy"]
        lines.append(
            f"{_tex(SHORT_LABELS[method_id])} & "
            f"{policy['trigger_count']} & {policy['policy_correct_count']}/58 & "
            f"{_signed(policy['uplift_correct_count'])} & "
            f"{_signed(policy['information_specific_correct_count'])} & "
            f"{policy['recovery_count']}/{policy['harm_count']} & "
            f"{_fmt(result['paired_exact_p_vs_no_guidance'])} \\\\"
        )
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}",
        "",
    ]
    return "\n".join(lines)


def _common_budget_table(analysis: Mapping[str, Any]) -> str:
    methods = analysis["common_budget"]["methods"]
    lines = [
        r"\begin{table*}[t]",
        r"\caption{Equal-budget Gemma~3~1B comparison. Every continuous score selects exactly 15 of 58 \DEV{} issues.}",
        r"\label{tab:literature-controller-common-budget}",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{>{\raggedright\arraybackslash}p{0.34\textwidth}rrrrrr}",
        r"\toprule",
        r"Method & Correct & $\Delta I$ & $\Delta P$ & Rec./harm & Error AUC & Length $\rho$ \\",
        r"\midrule",
    ]
    for method_id in METHOD_ORDER:
        if method_id not in methods:
            continue
        result = methods[method_id]
        policy = result["policy"]
        diagnostics = result["dev_diagnostics"]
        length_rho = result.get("note_length_spearman")
        lines.append(
            f"{_tex(SHORT_LABELS[method_id])} & {policy['policy_correct_count']}/58 & "
            f"{_signed(policy['uplift_correct_count'])} & "
            f"{_signed(policy['information_specific_correct_count'])} & "
            f"{policy['recovery_count']}/{policy['harm_count']} & "
            f"{_fmt(diagnostics.get('initial_error_roc_auc'))} & "
            f"{_fmt(length_rho)} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
    return "\n".join(lines)


def _figure(analysis: Mapping[str, Any]) -> str:
    methods = analysis["common_budget"]["methods"]
    lines = [
        r"\begin{figure*}[t]",
        r"\centering",
        r"\begin{tikzpicture}[x=0.72cm,y=0.58cm]",
        r"\draw[->,thick] (-5.2,0) -- (4.2,0) node[right,font=\scriptsize] {$\Delta$ correct decisions};",
        r"\draw[gray!45] (0,0.75) -- (0,10.25);",
        r"\foreach \x in {-4,-3,-2,-1,0,1,2,3} {\draw[gray!25] (\x,0.8)--(\x,10.2); \node[below,font=\scriptsize] at (\x,0.65) {\x};}",
    ]
    for index, method_id in enumerate(COMMON_FIGURE_METHODS):
        y = 10 - index
        gain = int(methods[method_id]["policy"]["uplift_correct_count"])
        color = "gray!65" if method_id == "note_length_control" else (
            "blue!60" if gain > 0 else "red!60" if gain < 0 else "gray!40"
        )
        left, right = (0, gain) if gain >= 0 else (gain, 0)
        label = _tex(SHORT_LABELS[method_id])
        text_x = gain + (0.12 if gain >= 0 else -0.12)
        anchor = "west" if gain >= 0 else "east"
        lines.extend(
            [
                f"\\node[anchor=east,font=\\scriptsize] at (-5.35,{y}) {{{label}}};",
                f"\\fill[{color}] ({left},{y - 0.22}) rectangle ({right},{y + 0.22});",
                f"\\node[anchor={anchor},font=\\scriptsize] at ({text_x},{y}) {{{_signed(gain)}}};",
            ]
        )
    lines += [
        r"\end{tikzpicture}",
        r"\caption{Change in correct Gemma~3~1B decisions when every continuous controller receives the same 15-of-58 intervention budget. Raw UALA entropy, its FIT-only length-adjusted version, and the non-logit note-length control each gain three decisions. None has a positive real-evidence-versus-neutral contrast, and none is significant after multiplicity adjustment.}",
        r"\label{fig:literature-controller-common-budget}",
        r"\end{figure*}",
        "",
    ]
    return "\n".join(lines)


def _three_model_policy_table(
    analyses: Mapping[str, Mapping[str, Any]],
) -> str:
    """Summarize detection and intervention outcomes without conflating them."""

    method_rows = (
        ("ces_unsup", "CES, high"),
        ("uala_entropy", "UALA entropy"),
        ("egb_action_entropy", "Action entropy"),
        ("choice_h_no_note", "Action entropy, no note"),
    )
    lines = [
        r"\begin{table*}[t]",
        r"\caption{Does the controller improve the agent? Four-model \DEV{} policy summary. $\Delta I$ is the change in correct decisions relative to no guidance; $\Delta P$ compares real evidence with the token-matched neutral prompt on the same trigger set. Controller thresholds use only the corresponding model's \FIT{} data. The expanded method family is post-hoc and hypothesis-generating.}",
        r"\label{tab:three-model-policy-summary}",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.2pt}",
        r"\begin{tabular}{>{\raggedright\arraybackslash}p{0.20\linewidth}>{\raggedright\arraybackslash}p{0.27\linewidth}rrrr}",
        r"\toprule",
        r"Model & Policy & Trig. & Correct & $\Delta I$ & $\Delta P$ \\",
        r"\midrule",
    ]
    for model_index, model_key in enumerate(MODEL_ORDER):
        analysis = analyses[model_key]
        baseline = analysis["baselines"]
        always = baseline["always_evidence"]
        issue_count = int(analysis["dev_issue_count"])
        lines.append(
            f"{_tex(MODEL_LABELS[model_key])} & No guidance & 0 & "
            f"{baseline['baseline_correct_count']}/{issue_count} & 0 & -- \\\\"
        )
        lines.append(
            f" & Always evidence & {always['trigger_count']} & "
            f"{always['policy_correct_count']}/{issue_count} & "
            f"{_signed(always['uplift_correct_count'])} & "
            f"{_signed(always['information_specific_correct_count'])} \\\\"
        )
        for method_id, label in method_rows:
            result = analysis["native_threshold_methods"][method_id]
            policy = result["policy"]
            lines.append(
                f" & {_tex(label)} & {policy['trigger_count']} & "
                f"{policy['policy_correct_count']}/{issue_count} & "
                f"{_signed(policy['uplift_correct_count'])} & "
                f"{_signed(policy['information_specific_correct_count'])} \\\\"
            )
        if model_index != len(MODEL_ORDER) - 1:
            lines.append(r"\addlinespace[2pt]")
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}",
        "",
    ]
    return "\n".join(lines)


def _three_model_auc_table(
    analyses: Mapping[str, Mapping[str, Any]],
) -> str:
    method_rows = (
        ("ces_unsup", "CES"),
        ("targ_entropy_k20", "TARG-style prefix entropy"),
        ("targ_margin_beta3_k20", "TARG-style prefix margin"),
        ("uala_entropy", "UALA entropy"),
        ("uala_entropy_length_residual", "UALA entropy, length-adjusted"),
        ("flare_min_token_probability", "FLARE-style least-token confidence"),
        ("egb_action_entropy", "Action entropy"),
        ("choice_h_no_note", "Action entropy, no note"),
        ("action_margin_beta3", "Action-space logit margin"),
        ("knowno_conformal_set", "KnowNo-style conformal set"),
        ("note_influence_js", "Decision-note influence"),
        ("note_length_control", "Note length (non-logit control)"),
    )
    numeric_columns = "r" * len(MODEL_ORDER)
    header = "Initial-error diagnostic & " + " & ".join(
        _tex(MODEL_LABELS[key]) for key in MODEL_ORDER
    ) + r" \\"
    lines = [
        r"\begin{table*}[t]",
        r"\caption{Can the score predict an initial error? Post-hoc \DEV{} AUROC for CES and reconstructable literature-derived scores on four models. Values above .5 indicate useful error ranking. TARG, FLARE, EGB, and KnowNo are trace-compatible adaptations described in the text, not exact end-to-end reproductions. The final row is a non-logit control. These diagnostics do not show that retrieval will improve the decision.}",
        r"\label{tab:three-model-error-auc}",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.1pt}",
        rf"\begin{{tabular}}{{>{{\raggedright\arraybackslash}}p{{0.25\linewidth}}{numeric_columns}}}",
        r"\toprule",
        header,
        r"\midrule",
    ]
    for method_id, label in method_rows:
        aucs = []
        for model_key in MODEL_ORDER:
            diagnostics = analyses[model_key]["native_threshold_methods"][method_id][
                "dev_diagnostics"
            ]
            aucs.append(_fmt(diagnostics.get("initial_error_roc_auc")))
        lines.append(f"{_tex(label)} & " + " & ".join(aucs) + r" \\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}",
        "",
    ]
    return "\n".join(lines)


def _external_method_policy_table(
    analyses: Mapping[str, Mapping[str, Any]],
) -> str:
    """Compact policy comparison for all reconstructable external methods."""

    method_rows = (
        ("ces_unsup", "CES, high"),
        ("targ_entropy_k20", "TARG-style prefix entropy"),
        ("targ_margin_beta3_k20", "TARG-style prefix margin"),
        ("uala_entropy", "UALA entropy"),
        ("uala_entropy_length_residual", "UALA entropy, length-adjusted"),
        ("flare_min_token_probability", "FLARE-style confidence"),
        ("egb_action_entropy", "EGB-style action entropy"),
        ("choice_h_no_note", "Action entropy, no note"),
        ("action_margin_beta3", "Action-space logit margin"),
        ("knowno_conformal_set", "KnowNo-style conformal set"),
        ("note_influence_js", "Decision-note influence"),
        ("note_length_control", "Note length (non-logit control)"),
    )
    numeric_columns = "r" * len(MODEL_ORDER)
    header = "Controller & " + " & ".join(
        _tex(MODEL_LABELS[key]) for key in MODEL_ORDER
    ) + r" \\"
    initial_counts = ", ".join(
        f"{int(analyses[key]['baselines']['baseline_correct_count'])}/"
        f"{int(analyses[key]['dev_issue_count'])}"
        for key in MODEL_ORDER
    )
    lines = [
        r"\begin{table*}[t]",
        rf"\caption{{Do the literature-derived controllers improve the agent? Each cell reports ``number triggered; $\Delta I/\Delta P$,'' where $\Delta I$ is the accuracy change from no guidance and $\Delta P$ compares real evidence with the matched neutral prompt. Initial correct counts, in table order, were {initial_counts}. The three non-Ministral models have no positive evidence-specific contrast; Ministral supplies one positive one-decision contrast. The final row tests whether a simple non-logit feature explains an apparent logit gain.}}",
        r"\label{tab:external-method-policy-comparison}",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.0pt}",
        rf"\begin{{tabular}}{{>{{\raggedright\arraybackslash}}p{{0.30\linewidth}}{numeric_columns}}}",
        r"\toprule",
        header,
        r"\midrule",
    ]
    for method_id, label in method_rows:
        cells = []
        for model_key in MODEL_ORDER:
            policy = analyses[model_key]["native_threshold_methods"][method_id][
                "policy"
            ]
            cells.append(
                f"{policy['trigger_count']}; "
                f"{_signed(policy['uplift_correct_count'])}/"
                f"{_signed(policy['information_specific_correct_count'])}"
            )
        lines.append(f"{_tex(label)} & " + " & ".join(cells) + r" \\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}",
        "",
    ]
    return "\n".join(lines)


def _three_model_uplift_figure(
    analyses: Mapping[str, Mapping[str, Any]],
) -> str:
    method_specs = (
        ("ces_unsup", "CES", "red!65", -0.72),
        ("uala_entropy", "UALA", "blue!65", -0.24),
        ("egb_action_entropy", "Action entropy", "green!55!black", 0.24),
        ("choice_h_no_note", "No-note action entropy", "purple!70", 0.72),
    )
    centers = (1.35, 4.25, 7.15, 10.05)
    lines = [
        r"\begin{figure*}[t]",
        r"\centering",
        r"\begin{tikzpicture}[x=0.74cm,y=0.70cm]",
        r"\foreach \y in {-2,-1,0,1,2,3} {\draw[gray!22] (0.25,\y)--(11.20,\y); \node[anchor=east,font=\scriptsize] at (0.15,\y) {\y};}",
        r"\draw[->,thick] (0.25,-2.45)--(0.25,3.55) node[above,font=\scriptsize] {$\Delta$ correct};",
        r"\draw[thick] (0.25,0)--(11.20,0);",
    ]
    for model_key, center in zip(MODEL_ORDER, centers):
        analysis = analyses[model_key]
        model_words = MODEL_LABELS[model_key].split()
        plot_label = f"{model_words[0]} {model_words[1]}\\\\ {model_words[2]}"
        for method_id, _label, color, offset in method_specs:
            gain = int(
                analysis["native_threshold_methods"][method_id]["policy"][
                    "uplift_correct_count"
                ]
            )
            x0 = center + offset - 0.24
            x1 = center + offset + 0.24
            if gain > 0:
                lines.append(
                    f"\\fill[{color}] ({x0:.2f},0) rectangle ({x1:.2f},{gain});"
                )
                label_y = gain + 0.18
                anchor = "south"
            elif gain < 0:
                lines.append(
                    f"\\fill[{color}] ({x0:.2f},{gain}) rectangle ({x1:.2f},0);"
                )
                label_y = gain - 0.18
                anchor = "north"
            else:
                lines.append(
                    f"\\draw[{color},line width=1.7pt] ({x0:.2f},0)--({x1:.2f},0);"
                )
                label_y = 0.13
                anchor = "south"
            lines.append(
                f"\\node[anchor={anchor},font=\\scriptsize] at ({center + offset:.2f},{label_y:.2f}) {{{_signed(gain)}}};"
            )
        lines.append(
            f"\\node[align=center,font=\\scriptsize,anchor=north] at ({center:.2f},-2.55) "
            f"{{{plot_label}}};"
        )
    lines += [
        r"\fill[red!65] (0.85,3.28) rectangle (1.20,3.48); \node[anchor=west,font=\scriptsize] at (1.28,3.38) {CES};",
        r"\fill[blue!65] (2.35,3.28) rectangle (2.70,3.48); \node[anchor=west,font=\scriptsize] at (2.78,3.38) {UALA};",
        r"\fill[green!55!black] (4.30,3.28) rectangle (4.65,3.48); \node[anchor=west,font=\scriptsize] at (4.73,3.38) {Action entropy};",
        r"\fill[purple!70] (7.20,3.28) rectangle (7.55,3.48); \node[anchor=west,font=\scriptsize] at (7.63,3.38) {No-note action entropy};",
        r"\end{tikzpicture}",
        r"\caption{Accuracy change on \DEV{} under four FIT-threshold logit controllers. Gemma 3 1B's UALA gain is not evidence-specific. Ministral's no-note action entropy gains one decision and has a one-decision real-minus-neutral contrast, but only one DEV issue benefits from the fixed observation. Gemma 2 2B and Gemma 3 4B are flat because neither intervention changes a top choice.}",
        r"\label{fig:three-model-controller-uplift}",
        r"\end{figure*}",
        "",
    ]
    return "\n".join(lines)


def _markdown(analyses: Mapping[str, Mapping[str, Any]]) -> str:
    one = analyses["gemma3-1b"]
    two = analyses["gemma2-2b"]
    four = analyses["ministral3-3b"]
    three = analyses["gemma3-4b"]
    uala = one["native_threshold_methods"]["uala_entropy"]
    adjusted = one["native_threshold_methods"]["uala_entropy_length_residual"]
    ces = one["native_threshold_methods"]["ces_unsup"]
    inverse = one["native_threshold_methods"]["ces_inverse"]
    action_entropy = two["native_threshold_methods"]["egb_action_entropy"]
    action_margin = two["native_threshold_methods"]["action_margin_beta3"]
    note_influence_three = three["native_threshold_methods"]["note_influence_js"]
    no_note_action_three = three["native_threshold_methods"]["choice_h_no_note"]
    no_note_action_four = four["native_threshold_methods"]["choice_h_no_note"]
    return f"""# Literature-controller amendment

This is a post-hoc, hypothesis-generating analysis of the sealed FIT and DEV
trajectories. TEST was not accessed.

## Direct answer

Three of the four evaluated models show no evidence-specific agent improvement.
The largest raw change remains UALA single-inference entropy on Gemma 3 1B: it
triggers {uala['policy']['trigger_count']} of 58 issues and moves
accuracy from 19/58 to {uala['policy']['policy_correct_count']}/58
({_signed(uala['policy']['uplift_correct_count'])} decisions). However, the same
triggered cases are {_signed(uala['policy']['information_specific_correct_count'])}
decisions worse with real evidence than with the token-matched neutral prompt.
The unadjusted paired exact p-value is {_fmt(uala['paired_exact_p_vs_no_guidance'])};
the Holm-adjusted value is 1.000. Ministral supplies the first positive
evidence-specific DEV result: no-note action entropy moves 48/58 to
{no_note_action_four['policy']['policy_correct_count']}/58 with one recovery,
no harms, and a real-minus-neutral contrast of
{_signed(no_note_action_four['policy']['information_specific_correct_count'])}.
Only one of its 58 DEV issues benefits from the fixed observation, however, so
this is a fragile model-selection result rather than confirmatory evidence.

## What the wider comparison changes

- Canonical high CES triggers {ces['policy']['trigger_count']} issues and changes
  correctness by {_signed(ces['policy']['uplift_correct_count'])}. Reversing CES
  gives {_signed(inverse['policy']['uplift_correct_count'])}, but its real-minus-
  placebo contrast is {_signed(inverse['policy']['information_specific_correct_count'])}.
- UALA average is exactly log note length under the published position-softmax
  definition. UALA entropy and log-sum correlate 0.999 and 0.998 with note length.
  At a common 15-issue budget, a non-logit note-length rule also gains three
  decisions. Therefore the raw UALA gain cannot be claimed as a logit-specific
  contribution.
- Removing a FIT-only linear prediction from log note length leaves a UALA
  entropy residual with evidence-benefit AUC
  {_fmt(adjusted['dev_diagnostics']['evidence_benefit_roc_auc'])}. At its published-
  style threshold it gains {_signed(adjusted['policy']['uplift_correct_count'])}
  decisions, but real evidence remains
  {_signed(adjusted['policy']['information_specific_correct_count'])} behind the
  placebo. At the common budget it gains three and ties, rather than beats, the
  placebo. This is a useful fresh hypothesis for a prespecified test.
- On Gemma 2 2B no intervention changes the top choice, so every controller has
  zero policy uplift. Nevertheless, action entropy detects initial errors with
  AUC {_fmt(action_entropy['dev_diagnostics']['initial_error_roc_auc'])} and the
  action-margin score reaches
  {_fmt(action_margin['dev_diagnostics']['initial_error_roc_auc'])}. This cleanly
  shows that error detection and intervention value are different problems.
- Gemma 3 4B independently reproduces that separation. No real-evidence or
  placebo prompt changes any of its 58 top choices. Decision-note influence
  nevertheless detects initial errors with AUC
  {_fmt(note_influence_three['dev_diagnostics']['initial_error_roc_auc'])}, and
  no-note action entropy reaches
  {_fmt(no_note_action_three['dev_diagnostics']['initial_error_roc_auc'])}.
  Its CES-UNSUP reference passes the full FIT size gate and remains stable under
  repository-stratified resampling, so the flat policy result is not explained
  by an unstable CES reference.
- Ministral 3 3B has 10 initial errors and only one issue on which the selected
  file helps rather than harms. No-note action entropy ranks initial errors at
  AUC {_fmt(no_note_action_four['dev_diagnostics']['initial_error_roc_auc'])} and
  the single beneficial case at AUC
  {_fmt(no_note_action_four['dev_diagnostics']['information_specific_benefit_roc_auc'])}.
  At its FIT-only threshold it selects 15 issues, captures that recovery, and
  causes no harm. The paired exact and Holm-adjusted values remain 1.000.
- TARG-style entropy/margin, FLARE-style least-token confidence, KnowNo-style
  conformal sets, action entropy, and the fitted logit ridges do not produce a
  positive evidence-specific gain on Gemma 1B. ProbeCal, DRAGIN, SAUP, full
  multi-sample UALA/TARG, and CES-FAITHFUL cannot be reconstructed from these
  traces and are explicitly marked unavailable.

## Scientific interpretation

The old runs remain valuable because they support a much sharper decomposition:

1. Can the score detect an error?
2. Can it predict that another model pass will help?
3. Can it predict that the *information content* of the tool output will help
   beyond an equally costly neutral pass?

The current data provide evidence for (1), mixed and post-hoc evidence for (2),
and one fragile one-decision signal for (3). The candidate-selection and live
sequential experiments are still required to test `reconsider`, `retrieve`,
and `retrieve a score-selected fact` as actual agent actions.
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    analyses = {
        model: _load(args.input_root / model / "analysis.json")
        for model in MODEL_ORDER
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = _csv_rows(analyses)
    _write_csv(args.output_dir / "all_method_results.csv", rows)
    (args.output_dir / "headline_table.tex").write_text(
        _headline_table(analyses["gemma3-1b"])
    )
    (args.output_dir / "common_budget_table.tex").write_text(
        _common_budget_table(analyses["gemma3-1b"])
    )
    (args.output_dir / "common_budget_figure.tex").write_text(
        _figure(analyses["gemma3-1b"])
    )
    (args.output_dir / "three_model_policy_table.tex").write_text(
        _three_model_policy_table(analyses)
    )
    (args.output_dir / "three_model_auc_table.tex").write_text(
        _three_model_auc_table(analyses)
    )
    (args.output_dir / "external_method_policy_table.tex").write_text(
        _external_method_policy_table(analyses)
    )
    (args.output_dir / "three_model_uplift_figure.tex").write_text(
        _three_model_uplift_figure(analyses)
    )
    (args.output_dir / "report.md").write_text(_markdown(analyses))
    receipt = {
        "schema_version": "lcpl-literature-controller-report-v3",
        "input_artifacts": {
            model: analysis["artifact_sha256"] for model, analysis in analyses.items()
        },
        "outputs": [
            "all_method_results.csv",
            "headline_table.tex",
            "common_budget_table.tex",
            "common_budget_figure.tex",
            "three_model_policy_table.tex",
            "three_model_auc_table.tex",
            "external_method_policy_table.tex",
            "three_model_uplift_figure.tex",
            "report.md",
        ],
    }
    (args.output_dir / "report_receipt.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n"
    )


if __name__ == "__main__":
    main()
