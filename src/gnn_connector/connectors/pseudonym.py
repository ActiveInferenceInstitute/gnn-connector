"""Pseudonymous stream keys for ingest connectors that read personal records.

Health and learning records name people (patients, learners) by identifiers
that must never reach records, loss reports or attestations. A stream key is
derived instead: ``<prefix>-`` and the first 16 hex digits of the SHA-256 of
an optional salt, a separator and the identifier. The salt is a declared
option (its hash, never its value, is attested); without one, a key of a
guessable identifier (an email address) can be recovered by trying
candidates, which connectors report as a loss item.
"""

from __future__ import annotations

import hashlib
from typing import Any

from gnn_connector.core.hashing import sha256_bytes

KEY_HEX = 16


class Pseudonyms:
    """Derives keys with one salt; never stores the identifiers it sees."""

    def __init__(self, salt: Any = None) -> None:
        self.salt = None if salt in (None, "") else str(salt)
        self.count = 0
        self._seen: set[str] = set()

    @property
    def salted(self) -> bool:
        return self.salt is not None

    def key(self, prefix: str, identifier: str) -> str:
        material = f"{self.salt or ''}\x00{identifier}".encode()
        digest = hashlib.sha256(material).hexdigest()[:KEY_HEX]
        if digest not in self._seen:
            self._seen.add(digest)
            self.count += 1
        return f"{prefix}-{digest}"

    def attest(self) -> dict[str, Any]:
        return {
            "scheme": f"sha256(salt, identifier)[:{KEY_HEX}]",
            "salted": self.salted,
            **({"salt_hash": sha256_bytes(self.salt.encode())} if self.salt is not None else {}),
            "streams": self.count,
        }
