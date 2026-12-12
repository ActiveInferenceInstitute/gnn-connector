"""Resumable, data-only session records (SPEC 11.6, GC-IFC-002)."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from gnn_connector.core.hashing import content_hash, pretty_json

SESSION_VERSION = "0.1"


class SessionError(ValueError):
    pass


@dataclass
class SessionRecord:
    session_id: str
    model_hash: str
    beliefs: dict[str, Any] = field(default_factory=dict)
    pending_plans: list[dict[str, Any]] = field(default_factory=list)
    resource_ledger: dict[str, Any] = field(default_factory=dict)
    seeds: dict[str, int] = field(default_factory=dict)
    trust_profile_hash: str | None = None
    connector_versions: dict[str, str] = field(default_factory=dict)
    stream_cursor: dict[str, int] = field(default_factory=dict)
    step: int = 0
    session_version: str = SESSION_VERSION

    def body(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def hash(self) -> str:
        return content_hash(self.body())


def save_session(session: SessionRecord, path: Path) -> str:
    """Atomically write the session with its content hash; returns the hash."""
    document: dict[str, Any] = {"session": session.body(), "hash": session.hash}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(pretty_json(document), encoding="utf-8")
    os.replace(tmp, path)
    return str(document["hash"])


def resume_session(path: Path) -> SessionRecord:
    """Load a session and verify its hash (a tampered checkpoint is refused)."""
    import json

    document = json.loads(path.read_text(encoding="utf-8"))
    body = document.get("session")
    if not isinstance(body, dict):
        raise SessionError(f"{path}: no session body")
    if body.get("session_version") != SESSION_VERSION:
        raise SessionError(f"{path}: unsupported session version {body.get('session_version')!r}")
    session = SessionRecord(**body)
    if session.hash != document.get("hash"):
        raise SessionError(f"{path}: session hash mismatch; checkpoint was modified")
    return session
