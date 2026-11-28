#!/usr/bin/env python3
"""Build a sealed manifest for the local live-study MLX model artifacts."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
from typing import Any


ROOT = Path(__file__).resolve().parent

MODEL_SPECS = {
    "gemma3-1b": {
        "repository": "mlx-community/gemma-3-1b-it-4bit",
        "local_dir": "gemma3-1b-it-4bit",
        "expected_revision": "2d44e83dc9e80843d22fb941d3d699a0b1351aa6",
    },
    "gemma2-2b": {
        "repository": "mlx-community/gemma-2-2b-it-4bit",
        "local_dir": "gemma2-2b-it-4bit",
        "expected_revision": "2c715097ff9c081a6ac1e5cd239e2ac756b5bd99",
    },
    "gemma3-4b": {
        "repository": "mlx-community/gemma-3-text-4b-it-4bit",
        "local_dir": "gemma3-text-4b-it-4bit",
        "expected_revision": "4f665a4c50ecfe4ecdc34056ab52fe3e3c4abf9e",
    },
    "ministral3-3b": {
        "repository": "mlx-community/Ministral-3-3B-Instruct-2512",
        "local_dir": "ministral3-3b-instruct-2512",
        "expected_revision": "059c2ffba1e15d3508907349ec158819ecf8eeee",
    },
    "mistral7b": {
        "repository": "mlx-community/Mistral-7B-Instruct-v0.3-4bit",
        "local_dir": "mistral7b-instruct-v03-4bit",
        "expected_revision": None,
    },
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_digest(value: Any) -> str:
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
        allow_nan=False,
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def relevant_files(folder: Path) -> list[Path]:
    suffixes = {".json", ".model", ".jinja", ".jinja2", ".safetensors"}
    names = {"README.md", "params.json"}
    return sorted(
        path for path in folder.iterdir()
        if path.is_file() and (path.suffix in suffixes or path.name in names)
    )


def resolve_revision(folder: Path) -> str:
    tree_dir = folder / ".cache" / "huggingface" / "trees"
    trees = sorted(tree_dir.glob("*.json")) if tree_dir.exists() else []
    if len(trees) != 1:
        raise ValueError(f"expected one Hugging Face tree receipt in {folder}, found {len(trees)}")
    revision = trees[0].stem
    if len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision):
        raise ValueError(f"invalid resolved revision {revision!r}")
    return revision


def artifact_record(key: str, spec: dict[str, Any]) -> dict[str, Any]:
    folder = ROOT / "models" / spec["local_dir"]
    if not folder.is_dir():
        raise FileNotFoundError(folder)
    revision = resolve_revision(folder)
    expected = spec.get("expected_revision")
    if expected and revision != expected:
        raise ValueError(f"{key}: resolved revision {revision} != pinned {expected}")
    files = relevant_files(folder)
    if not files or not any(path.suffix == ".safetensors" for path in files):
        raise ValueError(f"{key}: no model weights found")
    required = {"config.json", "tokenizer.json"}
    missing = required - {path.name for path in files}
    if missing:
        raise ValueError(f"{key}: missing required files {sorted(missing)}")
    file_records = {
        path.name: {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
        for path in files
    }
    config = json.loads((folder / "config.json").read_text())
    return {
        "model_key": key,
        "repository": spec["repository"],
        "revision": revision,
        "local_path": str(folder.resolve()),
        "model_type": config.get("model_type"),
        "architectures": config.get("architectures", []),
        "quantization": config.get("quantization", config.get("quantization_config", "none declared")),
        "files": file_records,
        "total_relevant_bytes": sum(item["bytes"] for item in file_records.values()),
        "weights_sha256": {
            name: item["sha256"] for name, item in file_records.items()
            if name.endswith(".safetensors")
        },
    }


def build_manifest(*, allow_incomplete: bool = False) -> dict[str, Any]:
    models: dict[str, Any] = {}
    missing: dict[str, str] = {}
    for key, spec in MODEL_SPECS.items():
        try:
            models[key] = artifact_record(key, spec)
        except (FileNotFoundError, ValueError) as exc:
            if not allow_incomplete:
                raise
            missing[key] = f"{type(exc).__name__}: {exc}"
    runtime = {
        package: importlib.metadata.version(package)
        for package in ("mlx", "mlx-lm", "transformers", "huggingface-hub")
    }
    body = {
        "schema_version": "live-agent-model-manifest-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "runtime": runtime,
        "inference_backend": "local MLX/MLX-LM; native full-vocabulary logits",
        "models": models,
        "missing": missing,
        "complete": not missing and set(models) == set(MODEL_SPECS),
    }
    return body | {"artifact_sha256": canonical_digest(body)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "model_manifest.json")
    parser.add_argument("--allow-incomplete", action="store_true")
    args = parser.parse_args()
    manifest = build_manifest(allow_incomplete=args.allow_incomplete)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    temporary.replace(args.output)
    print(json.dumps({
        "output": str(args.output),
        "complete": manifest["complete"],
        "models": sorted(manifest["models"]),
        "missing": manifest["missing"],
        "artifact_sha256": manifest["artifact_sha256"],
    }, indent=2))


if __name__ == "__main__":
    main()
