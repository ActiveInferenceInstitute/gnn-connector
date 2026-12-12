"""Canonical JSON and content hashes (GC-CIR-010, GC-ARCH-004, GC-PRV-010).

Canonical form: UTF-8, sorted keys, no insignificant whitespace, ``-0.0``
normalized to ``0.0``, integral values kept as written, and non-finite floats
refused. CPython's shortest round-trip ``repr`` makes float text identical on
every platform, so hashes are stable across machines.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

HASH_PREFIX = "sha256:"


class CanonicalizationError(ValueError):
    """A value cannot be represented canonically (NaN, infinity, unknown type)."""


def _normalize(value: Any, path: str = "$") -> Any:
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise CanonicalizationError(f"non-finite number at {path}: {value!r}")
        return 0.0 if value == 0.0 else value
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise CanonicalizationError(f"non-string key at {path}: {key!r}")
            out[key] = _normalize(item, f"{path}.{key}")
        return out
    if isinstance(value, (list, tuple)):
        return [_normalize(item, f"{path}[{index}]") for index, item in enumerate(value)]
    raise CanonicalizationError(f"unsupported type at {path}: {type(value).__name__}")


def canonical_json(value: Any) -> bytes:
    """Serialize ``value`` to canonical JSON bytes."""
    normalized = _normalize(value)
    text = json.dumps(
        normalized, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )
    return text.encode("utf-8")


def sha256_bytes(payload: bytes) -> str:
    """Return ``sha256:<hex>`` for ``payload``."""
    return HASH_PREFIX + hashlib.sha256(payload).hexdigest()


def content_hash(value: Any) -> str:
    """Hash of the canonical JSON form of ``value``."""
    return sha256_bytes(canonical_json(value))


def file_hash(path: Path) -> str:
    """Stream-hash a file without loading it whole."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 16), b""):
            digest.update(chunk)
    return HASH_PREFIX + digest.hexdigest()


def pretty_json(value: Any) -> str:
    """Human-readable JSON with the same normalization (sorted keys, 2-space indent)."""
    return (
        json.dumps(_normalize(value), sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False)
        + "\n"
    )
