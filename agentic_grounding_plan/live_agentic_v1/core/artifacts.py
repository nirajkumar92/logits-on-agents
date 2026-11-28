"""Canonical JSON, SHA-256, and write-once artifact helpers."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def object_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def file_sha256(path: Path, *, chunk_bytes: int = 8 << 20) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(chunk_bytes):
            digest.update(chunk)
    return digest.hexdigest()


def sealed(body: Mapping[str, Any]) -> dict[str, Any]:
    payload = copy.deepcopy(dict(body))
    return payload | {"artifact_sha256": object_sha256(payload)}


def verify_sealed(payload: Mapping[str, Any], *, schema: str) -> dict[str, Any]:
    body = copy.deepcopy(dict(payload))
    claimed = body.pop("artifact_sha256", None)
    if claimed != object_sha256(body):
        raise ValueError("artifact seal mismatch")
    if body.get("schema_version") != schema:
        raise ValueError(f"expected {schema}, observed {body.get('schema_version')}")
    return dict(payload)


def write_json(path: Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
        + "\n"
    )
    temporary.replace(path)


def write_sealed(path: Path, body: Mapping[str, Any]) -> dict[str, Any]:
    payload = sealed(body)
    write_json(path, payload)
    verify_sealed(json.loads(Path(path).read_text()), schema=str(body["schema_version"]))
    return payload


def slug(value: str) -> str:
    clean = "".join(
        character if character.isalnum() or character in "._-" else "-"
        for character in value
    ).strip(".-")
    clean = clean[:80] or "unit"
    return f"{clean}-{hashlib.sha256(value.encode()).hexdigest()[:8]}"
