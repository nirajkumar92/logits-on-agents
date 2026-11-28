"""Compatibility shim for :mod:`models.preflight`."""

from .models.preflight import *  # noqa: F401,F403
from .models.preflight import main


if __name__ == "__main__":
    main()
