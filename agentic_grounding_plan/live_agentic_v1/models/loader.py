"""Pinned local-model receipt verification and adapter construction."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Mapping, Protocol

from ..core.artifacts import file_sha256, object_sha256
from .mlx_adapter import NativeLogitMLXModel


PACKAGE_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_MANIFEST = PACKAGE_ROOT / "model_manifest.json"


class GenerationConfig(Protocol):
    seed: int
    temperature: float
    max_tokens: int
    context_tokens: int


def load_model_receipt(
    model_key: str,
    model_manifest_path: Path = DEFAULT_MODEL_MANIFEST,
    *,
    preflight_path: Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    path = Path(model_manifest_path).resolve()
    payload = json.loads(path.read_text())
    body = dict(payload)
    claimed = body.pop("artifact_sha256", None)
    if object_sha256(body) != claimed:
        raise ValueError("model manifest artifact hash mismatch")
    if (
        payload.get("schema_version") != "live-agent-model-manifest-v1"
        or not payload.get("complete")
    ):
        raise ValueError("model manifest is not a complete live-study manifest")
    if model_key not in payload["models"]:
        raise KeyError(f"unknown or unavailable model key: {model_key}")
    model = copy.deepcopy(payload["models"][model_key])
    if preflight_path is None:
        preflight_path = PACKAGE_ROOT / "preflights" / f"{model_key}.json"
    preflight_path = Path(preflight_path).resolve()
    preflight = json.loads(preflight_path.read_text())
    if not preflight.get("passed"):
        raise PermissionError(f"model adapter preflight did not pass: {model_key}")
    if (
        preflight.get("model_id") != model["repository"]
        or preflight.get("revision") != model["revision"]
    ):
        raise ValueError("model preflight identity differs from model manifest")
    adapter_hash = file_sha256(PACKAGE_ROOT / "models" / "mlx_adapter.py")
    if preflight.get("runtime", {}).get("adapter_source_sha256") != adapter_hash:
        raise ValueError("model preflight was run with a different adapter source")
    receipt = {
        "model_manifest_path": str(path),
        "model_manifest_artifact_sha256": payload["artifact_sha256"],
        "model_manifest_file_sha256": file_sha256(path),
        "preflight_path": str(preflight_path),
        "preflight_file_sha256": file_sha256(preflight_path),
        "preflight_passed": True,
        "adapter_source_sha256": adapter_hash,
    }
    return model, receipt


def build_model(
    model_entry: Mapping[str, Any], config: GenerationConfig
) -> NativeLogitMLXModel:
    quantization = model_entry.get("quantization")
    quantization_text = (
        json.dumps(quantization, sort_keys=True)
        if not isinstance(quantization, str)
        else quantization
    )
    return NativeLogitMLXModel(
        model_path=model_entry["local_path"],
        model_id=model_entry["repository"],
        revision=model_entry["revision"],
        quantization=quantization_text,
        seed=config.seed,
        temperature=config.temperature,
        max_tokens=config.max_tokens,
        max_context_tokens=config.context_tokens,
    )
