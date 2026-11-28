#!/usr/bin/env python3
"""Build the protected canonical-path component of CES-FAITHFUL labels."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .protocol import create_protected_path_oracle


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--key", type=Path, required=True)
    parser.add_argument("--actor-root", type=Path, required=True)
    parser.add_argument("--private-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = create_protected_path_oracle(
        packet_path=args.packet,
        key_path=args.key,
        actor_root=args.actor_root,
        private_root=args.private_root,
        output_path=args.output,
    )
    print(
        json.dumps(
            {
                "artifact_sha256": result["artifact_sha256"],
                "model_key": result["model_key"],
                "item_count": result["item_count"],
                "matching_path_count": result["matching_path_count"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
