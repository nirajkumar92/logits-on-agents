#!/usr/bin/env python3
"""Compile complete blinded judgments into CES-FAITHFUL labels."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .protocol import compile_faithfulness_labels


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--key", type=Path, required=True)
    parser.add_argument("--judgments", type=Path, action="append", required=True)
    parser.add_argument("--adjudication", type=Path)
    parser.add_argument("--path-oracle", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = compile_faithfulness_labels(
        packet_path=args.packet,
        key_path=args.key,
        judgment_paths=args.judgments,
        adjudication_path=args.adjudication,
        path_oracle_path=args.path_oracle,
        output_path=args.output,
    )
    print(
        json.dumps(
            {
                "artifact_sha256": result["artifact_sha256"],
                "model_key": result["model_key"],
                "item_count": len(result["items"]),
                "gate": result["ces_faithful_gate_preview"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
