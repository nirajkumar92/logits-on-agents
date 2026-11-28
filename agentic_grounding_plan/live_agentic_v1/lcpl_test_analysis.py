"""Compatibility shim for :mod:`analysis.locked_test`.

New code must import or execute the modular path. This shim exists only for
older receipts and external scripts.
"""

try:
    from .analysis import locked_test as _implementation
except ImportError:
    from agentic_grounding_plan.live_agentic_v1.analysis import (
        locked_test as _implementation,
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
