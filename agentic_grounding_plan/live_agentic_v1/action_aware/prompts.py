"""Prompt contracts for counterfactual file-inspection branches."""

from __future__ import annotations

from typing import Any, Mapping


MENU_LABELS = ("A", "B", "C", "D", "E")

FINAL_CHOICE_SYSTEM = """You are making one bounded decision inside a live software-agent loop.
Choose the candidate file most likely to require modification for the canonical fix.
The inspected file is only a source of evidence: it may support or rule out that file, and it
need not be the final choice. Return exactly one label: A, B, C, D, or E. Do not explain."""


def cyclic_menu(menu: Mapping[str, Any], shift: int) -> dict[str, Any]:
    """Rotate label-to-path assignments while preserving the candidate set."""

    paths = [str(row["path"]) for row in menu["candidates"]]
    if len(paths) != len(MENU_LABELS) or len(set(paths)) != len(paths):
        raise ValueError("action-aware scoring requires five distinct candidate paths")
    rotated = dict(menu)
    rotated["candidates"] = [
        {"label": label, "path": paths[(index + shift) % len(paths)]}
        for index, label in enumerate(MENU_LABELS)
    ]
    return rotated


def final_choice_messages(
    problem: str,
    menu: Mapping[str, Any],
    *,
    initial_note: str,
    initial_path: str,
    inspected_path: str,
    evidence: str,
) -> list[dict[str, str]]:
    """Build a final-choice prompt that names the actual inspection target.

    The old selected-file prompt implicitly equated ``initial_path`` with the
    evidence source.  Keeping them as separate fields is the key intervention:
    any candidate can now be inspected after the same saved initial decision.
    """

    candidate_paths = {str(row["path"]) for row in menu["candidates"]}
    if initial_path not in candidate_paths or inspected_path not in candidate_paths:
        raise ValueError("initial and inspected paths must both belong to the public menu")
    candidates = "\n".join(
        f"{row['label']}: {row['path']}" for row in menu["candidates"]
    )
    content = (
        f"Public issue:\n{problem.strip()}\n\n"
        f"Candidate files:\n{candidates}\n\n"
        f"Initial decision note: {initial_note.strip()}\n"
        f"Initial proposed path: {initial_path}\n"
        f"File inspected after that decision: {inspected_path}\n\n"
        "The read-only inspection returned:\n<repository_evidence>\n"
        f"{evidence}\n</repository_evidence>\n\n"
        "Use the evidence to update the decision. The inspected file is not "
        "automatically correct. Return exactly one label: A, B, C, D, or E."
    )
    return [
        {"role": "system", "content": FINAL_CHOICE_SYSTEM},
        {"role": "user", "content": content},
    ]
