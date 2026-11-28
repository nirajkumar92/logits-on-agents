"""Compatibility shim for :mod:`models.mlx_adapter`."""

try:
    from .models import mlx_adapter as _implementation
except ImportError:
    from agentic_grounding_plan.live_agentic_v1.models import (
        mlx_adapter as _implementation,
    )

globals().update(
    {
        name: value
        for name, value in vars(_implementation).items()
        if name not in {"__name__", "__package__", "__loader__", "__spec__"}
    }
)
