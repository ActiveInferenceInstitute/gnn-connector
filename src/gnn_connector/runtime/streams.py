"""Durable observation streams (SPEC 5.6 step 6, GC-OBS-014, GC-PRF-002).

Append-only JSON Lines, single writer (an exclusive ``flock`` per append),
many readers, idempotent by ``record_id``. Readers consume from an integer
cursor (records already read), which a :class:`~gnn_connector.runtime.sessions.SessionRecord`
stores so a resumed session continues exactly where it stopped.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from gnn_connector.core.hashing import canonical_json, content_hash


class StreamError(ValueError):
    """A durable observation stream cannot be read structurally."""


def _record(line: bytes, path: Path, number: int) -> dict[str, Any]:
    try:
        record = json.loads(line)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise StreamError(f"{path}: line {number}: invalid JSON: {exc}") from exc
    if not isinstance(record, dict):
        raise StreamError(f"{path}: line {number}: observation record must be a JSON object")
    if "record_id" not in record:
        raise StreamError(f"{path}: line {number}: observation record has no record_id")
    return record


def record_id(raw_hash: str, time: str, source: str) -> str:
    """Deduplication key: raw hash + time + source (GC-OBS-014)."""
    return content_hash({"raw_hash": raw_hash, "time": time, "source": source})


class ObservationStream:
    def __init__(self, path: Path) -> None:
        self.path = path

    def _ids(self) -> set[str]:
        return {r["record_id"] for r in self.read()}

    def append(self, record: dict[str, Any]) -> bool:
        """Append unless a record with the same ``record_id`` exists. Returns True if written."""
        if not isinstance(record, dict) or "record_id" not in record:
            raise ValueError("observation record has no record_id")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a+b") as handle:
            _lock(handle)
            try:
                handle.seek(0)
                for number, line in enumerate(handle, start=1):
                    if not line.strip():
                        continue
                    existing = _record(line, self.path, number)
                    if existing["record_id"] == record["record_id"]:
                        return False
                handle.seek(0, 2)
                handle.write(canonical_json(record) + b"\n")
                handle.flush()
                return True
            finally:
                _unlock(handle)

    def read(self, cursor: int = 0) -> Iterator[dict[str, Any]]:
        if isinstance(cursor, bool) or not isinstance(cursor, int) or cursor < 0:
            raise StreamError("stream cursor must be a non-negative integer")
        if not self.path.exists():
            return
        seen = 0
        with self.path.open("rb") as handle:
            for number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                seen += 1
                if seen <= cursor:
                    continue
                yield _record(line, self.path, number)

    def __len__(self) -> int:
        return sum(1 for _ in self.read())


def _lock(handle: Any) -> None:
    if sys.platform != "win32":
        import fcntl

        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)


def _unlock(handle: Any) -> None:
    if sys.platform != "win32":
        import fcntl

        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
