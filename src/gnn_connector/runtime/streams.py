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
        if "record_id" not in record:
            raise ValueError("observation record has no record_id")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a+b") as handle:
            _lock(handle)
            try:
                handle.seek(0)
                for line in handle:
                    if line.strip() and json.loads(line)["record_id"] == record["record_id"]:
                        return False
                handle.seek(0, 2)
                handle.write(canonical_json(record) + b"\n")
                handle.flush()
                return True
            finally:
                _unlock(handle)

    def read(self, cursor: int = 0) -> Iterator[dict[str, Any]]:
        if not self.path.exists():
            return
        with self.path.open("rb") as handle:
            for index, line in enumerate(handle):
                if index < cursor or not line.strip():
                    continue
                yield json.loads(line)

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
