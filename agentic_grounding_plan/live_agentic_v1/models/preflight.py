#!/usr/bin/env python3
"""Run every pinned MLX adapter preflight sequentially and seal a summary.

Each model is launched in a fresh child process so Metal/unified-memory state is
released before the next checkpoint loads. This runner never executes a model-
generated shell command; the adapter preflight only parses the proposed check.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from typing import Any


HERE = Path(__file__).resolve().parent
PACKAGE_ROOT = HERE.parent
PROJECT = PACKAGE_ROOT.parents[1]


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def digest(value: Any) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def file_sha256(path: Path) -> str:
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def run(*, force: bool, selected: set[str] | None) -> dict[str, Any]:
    manifest_path = PACKAGE_ROOT / "model_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if not manifest.get("complete"):
        raise RuntimeError("model_manifest.json is incomplete")
    output_root = PACKAGE_ROOT / "preflights"
    adapter_source_sha256 = file_sha256(HERE / "mlx_adapter.py")
    formal_runner_source_sha256 = file_sha256(
        PACKAGE_ROOT / "runtime" / "formal_runner.py"
    )
    records: dict[str, Any] = {}
    for key, spec in manifest["models"].items():
        if selected is not None and key not in selected:
            continue
        output = output_root / f"{key}.json"
        log = output_root / "logs" / f"{key}.log"
        if output.exists() and not force:
            payload = json.loads(output.read_text())
            note_gate = payload.get("lcpl_formal_note_scoreability", {})
            reusable = bool(
                payload.get("passed")
                and payload.get("runtime", {}).get("adapter_source_sha256")
                == adapter_source_sha256
                and isinstance(note_gate, dict)
                and note_gate.get("passed") is True
                and note_gate.get("note_max_tokens") == 128
                and note_gate.get("token_trace_schema_version")
                == "lcpl-compact-native-logit-trace-v3-registry"
                and note_gate.get("expanded_logit_metrics_complete") is True
                and note_gate.get("formal_runner_source_sha256")
                == formal_runner_source_sha256
            )
            if reusable:
                records[key] = {
                    "status": "existing_current",
                    "passed": True,
                    "preflight_sha256": file_sha256(output),
                    "output": str(output),
                }
                continue
        command = [
            sys.executable,
            "-m",
            "agentic_grounding_plan.live_agentic_v1.models.mlx_adapter",
            "--model-path", spec["local_path"],
            "--model-id", spec["repository"],
            "--revision", spec["revision"],
            "--quantization",
            json.dumps(spec["quantization"], sort_keys=True, separators=(",", ":")),
            "--output", str(output),
            "--skip-weight-hashes",
        ]
        process = subprocess.run(
            command, cwd=PROJECT, text=True, capture_output=True, check=False,
        )
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text(
            "COMMAND\n" + json.dumps(command) + "\n\nSTDOUT\n" + process.stdout
            + "\nSTDERR\n" + process.stderr
        )
        record: dict[str, Any] = {
            "status": "completed" if process.returncode == 0 else "error",
            "returncode": process.returncode,
            "output": str(output),
            "log": str(log),
            "log_sha256": file_sha256(log),
        }
        if output.exists():
            payload = json.loads(output.read_text())
            record.update(
                passed=bool(payload.get("passed")),
                preflight_sha256=file_sha256(output),
                model_id=payload.get("model_id"),
                revision=payload.get("revision"),
            )
        records[key] = record
    body = {
        "schema_version": "live-agent-model-preflight-summary-v1",
        "model_manifest_artifact_sha256": manifest["artifact_sha256"],
        "model_manifest_file_sha256": file_sha256(manifest_path),
        "adapter_file_sha256": file_sha256(HERE / "mlx_adapter.py"),
        "formal_runner_file_sha256": formal_runner_source_sha256,
        "live_harness_file_sha256": file_sha256(PACKAGE_ROOT / "live_harness.py"),
        "records": records,
        "all_commands_completed": all(
            record["status"] in {"completed", "existing_current"}
            for record in records.values()
        ),
        "all_passed": bool(records) and all(
            record.get("passed", False) for record in records.values()
        ),
    }
    result = body | {"artifact_sha256": digest(body)}
    write_json(output_root / "summary.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--model", action="append",
        choices=("gemma2-2b", "gemma3-1b", "gemma3-4b", "ministral3-3b", "mistral7b"),
    )
    args = parser.parse_args()
    result = run(force=args.force, selected=set(args.model) if args.model else None)
    print(json.dumps({
        "all_commands_completed": result["all_commands_completed"],
        "all_passed": result["all_passed"],
        "records": {
            key: {"status": value["status"], "passed": value.get("passed")}
            for key, value in result["records"].items()
        },
        "artifact_sha256": result["artifact_sha256"],
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
