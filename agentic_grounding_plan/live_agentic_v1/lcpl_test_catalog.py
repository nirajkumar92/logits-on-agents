"""Compatibility shim for :mod:`test_protocol.catalog`."""

try:
    from .test_protocol import catalog as _implementation
except ImportError:
    from agentic_grounding_plan.live_agentic_v1.test_protocol import catalog as _implementation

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
