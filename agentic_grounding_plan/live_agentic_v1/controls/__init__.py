"""Outcome-free control construction for live-agent intervention ablations."""

from .placebo import (
    ControlSpec,
    DEFAULT_CONTROL_SPECS,
    build_compatible_control_prompt,
    construct_control_span,
    replacement_span,
)

__all__ = [
    "ControlSpec",
    "DEFAULT_CONTROL_SPECS",
    "build_compatible_control_prompt",
    "construct_control_span",
    "replacement_span",
]
