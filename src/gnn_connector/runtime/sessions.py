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


def _validate_session_body(path: Path, body: dict[str, Any]) -> None:
    known = set(SessionRecord.__dataclass_fields__)
    unknown = sorted(set(body) - known)
    if unknown:
        raise SessionError(f"{path}: unknown session fields {unknown}")
    missing = sorted({"session_id", "model_hash"} - set(body))
    if missing:
        raise SessionError(f"{path}: missing session fields {missing}")
    if not isinstance(body["session_id"], str) or not body["session_id"]:
        raise SessionError(f"{path}: session_id must be a non-empty string")
    if not isinstance(body["model_hash"], str) or not body["model_hash"]:
        raise SessionError(f"{path}: model_hash must be a non-empty string")
    for key in ("beliefs", "resource_ledger", "seeds", "connector_versions", "stream_cursor"):
        if not isinstance(body.get(key, {}), dict):
            raise SessionError(f"{path}: {key} must be a mapping")
    if not isinstance(body.get("pending_plans", []), list):
        raise SessionError(f"{path}: pending_plans must be a list")
    if body.get("trust_profile_hash") is not None and not isinstance(
        body.get("trust_profile_hash"), str
    ):
        raise SessionError(f"{path}: trust_profile_hash must be a string or null")
    step = body.get("step", 0)
    if isinstance(step, bool) or not isinstance(step, int) or step < 0:
        raise SessionError(f"{path}: step must be a non-negative integer")


def resume_session(path: Path) -> SessionRecord:
    """Load a session and verify its hash (a tampered checkpoint is refused)."""
    import json

    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SessionError(f"{path}: cannot read session: {exc}") from exc
    if not isinstance(document, dict):
        raise SessionError(f"{path}: session document must be a JSON object")
    body = document.get("session")
    if not isinstance(body, dict):
        raise SessionError(f"{path}: no session body")
    if body.get("session_version") != SESSION_VERSION:
        raise SessionError(f"{path}: unsupported session version {body.get('session_version')!r}")
    _validate_session_body(path, body)
    try:
        session = SessionRecord(**body)
    except TypeError as exc:
        raise SessionError(f"{path}: malformed session fields: {exc}") from exc
    if session.hash != document.get("hash"):
        raise SessionError(f"{path}: session hash mismatch; checkpoint was modified")
    return session
