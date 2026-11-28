"""Compatibility shim for :mod:`calibration.pipeline`."""

try:
    from .calibration import pipeline as _implementation
except ImportError:  # direct file loading used by legacy audit tests
    from agentic_grounding_plan.live_agentic_v1.calibration import (
        pipeline as _implementation,
    )

globals().update(
    {
        name: value
        for name, value in vars(_implementation).items()
        if name not in {"__name__", "__package__", "__loader__", "__spec__"}
    }
)
main = _implementation.main


if __name__ == "__main__":
    main()
