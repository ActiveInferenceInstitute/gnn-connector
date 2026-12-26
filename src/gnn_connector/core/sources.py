"""Connector inputs and options: the data every connector method receives.

These live in ``core`` so the round-trip engine (:mod:`core.roundtrip`) and the
interfaces can use them without importing a connector. ``connectors.base``
re-exports every name for existing imports.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from gnn_connector.core.hashing import sha256_bytes
from gnn_connector.core.results import Artifact, OperationResult

DEFAULT_MAX_BYTES = 64 * 1024 * 1024  # GC-PRF-001 input cap


class InputError(ValueError):
    pass


def max_bytes_from_config(config: Mapping[str, Any] | None) -> int:
    """Return ``limits.max_bytes`` from a config mapping, or the default cap."""
    limits = (config or {}).get("limits")
    if isinstance(limits, Mapping) and limits.get("max_bytes") is not None:
        return int(limits["max_bytes"])
    return DEFAULT_MAX_BYTES


def read_bounded_bytes(path: Path | str, *, max_bytes: int = DEFAULT_MAX_BYTES) -> bytes:
    """Read a file while enforcing the GC-PRF-001 input cap."""
    resolved = Path(os.path.realpath(path))
    if not resolved.is_file():
        raise InputError(f"not a regular file: {path}")
    size = resolved.stat().st_size
    if size > max_bytes:
        raise InputError(f"{path} is {size} bytes; cap is {max_bytes} (GC-PRF-001)")
    return resolved.read_bytes()


@dataclass(frozen=True)
class Source:
    name: str
    data: bytes
    media_type: str | None = None

    @classmethod
    def from_path(
        cls, path: Path | str, *, max_bytes: int = DEFAULT_MAX_BYTES, media_type: str | None = None
    ) -> Source:
        resolved = Path(os.path.realpath(path))
        return cls(
            resolved.name,
            read_bounded_bytes(resolved, max_bytes=max_bytes),
            media_type,
        )

    @classmethod
    def from_text(cls, name: str, text: str, media_type: str | None = None) -> Source:
        return cls(name, text.encode("utf-8"), media_type)

    @property
    def hash(self) -> str:
        return sha256_bytes(self.data)

    def text(self) -> str:
        try:
            return self.data.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise InputError(f"{self.name} is not UTF-8: {exc}") from exc

    def ref(self) -> dict[str, str]:
        return {"name": self.name, "hash": self.hash}

    def as_artifact(self) -> Artifact:
        return Artifact(self.name, self.media_type or "application/octet-stream", self.data)


@dataclass(frozen=True)
class Options:
    """``profile`` selects a mapping profile; ``params`` are declared per connector
    in its manifest's ``options`` block and validated at the API boundary.
    Only the ingest gate supplies ``leased_hosts`` and a way to draw the next page's
    lease, after drawing the initial network budget."""

    profile: str | None = None
    params: dict[str, Any] = field(default_factory=dict)
    leased_hosts: tuple[str, ...] = field(default=(), init=False)
    lease_next: Callable[[], OperationResult | None] | None = field(
        default=None, init=False, repr=False, compare=False
    )
