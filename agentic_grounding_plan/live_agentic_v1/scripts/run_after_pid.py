#!/usr/bin/env python3
"""Wait for one process to exit, then replace this watcher with a command."""

from __future__ import annotations

import argparse
import os
import time


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pid", type=int, required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = list(args.command)
    if command and command[0] == "--":
        command = command[1:]
    if args.pid <= 0 or not command:
        raise ValueError("a positive PID and a command are required")
    while _alive(args.pid):
        time.sleep(5)
    os.execv(command[0], command)


if __name__ == "__main__":
    main()
