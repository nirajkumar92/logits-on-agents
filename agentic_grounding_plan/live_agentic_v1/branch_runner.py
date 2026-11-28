"""Compatibility shim for :mod:`core.branches`."""

try:
    from .core import branches as _implementation
except ImportError:
    from agentic_grounding_plan.live_agentic_v1.core import branches as _implementation

globals().update(
    {
        name: value
        for name, value in vars(_implementation).items()
        if name not in {"__name__", "__package__", "__loader__", "__spec__"}
    }
)
