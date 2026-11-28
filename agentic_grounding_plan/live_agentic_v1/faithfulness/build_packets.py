#!/usr/bin/env python3
"""Create a blinded FIT annotation packet for CES-FAITHFUL."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .protocol import create_blinded_packet


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--actor-root", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--stratum", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    packet, key = create_blinded_packet(
        catalog_path=args.catalog,
        actor_root=args.actor_root,
        model_key=args.model,
        stratum=args.stratum,
        output_dir=args.output_dir,
    )
    print(
        json.dumps(
            {
                "model_key": args.model,
                "item_count": packet["item_count"],
                "blinded_packet_artifact_sha256": packet["artifact_sha256"],
                "packet_key_artifact_sha256": key["artifact_sha256"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
