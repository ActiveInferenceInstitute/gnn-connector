"""Loss records and reports (SPEC 7.4, GC-FID-002, GC-FID-020, GC-FID-021)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from gnn_connector.core.fidelity import Level

LOSS_CODE = re.compile(r"^LOSS-[A-Z0-9]+(-[A-Z0-9]+)*$")
LOSS_REPORT_VERSION = "0.1"


class LossSeverity(StrEnum):
    INFO = "info"  # cosmetic
    WARN = "warn"  # semantic nuance lost
    ERROR = "error"  # invalidates the claimed level; the operation MUST fail


@dataclass(frozen=True)
class LossItem:
    code: str
    severity: LossSeverity
    detail: str = ""
    scope: str | None = None
    recoverable_via: str | None = None

    def __post_init__(self) -> None:
        if not LOSS_CODE.match(self.code):
            raise ValueError(f"loss code {self.code!r} does not match LOSS-<NAME>")

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"code": self.code, "severity": self.severity.value}
        if self.detail:
            out["detail"] = self.detail
        if self.scope is not None:
            out["scope"] = self.scope
        if self.recoverable_via is not None:
            out["recoverable_via"] = self.recoverable_via
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LossItem:
        return cls(
            code=data["code"],
            severity=LossSeverity(data["severity"]),
            detail=data.get("detail", ""),
            scope=data.get("scope"),
            recoverable_via=data.get("recoverable_via"),
        )


@dataclass(frozen=True)
class Sidecar:
    name: str
    hash: str
    media_type: str = "application/json"

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "hash": self.hash, "media_type": self.media_type}


@dataclass
class LossReport:
    connector: str
    direction: str
    claimed_level: Level
    items: list[LossItem] = field(default_factory=list)
    sidecars: list[Sidecar] = field(default_factory=list)
    achieved_level: Level | None = None

    def add(self, item: LossItem) -> None:
        self.items.append(item)

    def extend(self, items: list[LossItem]) -> None:
        self.items.extend(items)

    @property
    def has_errors(self) -> bool:
        return any(i.severity is LossSeverity.ERROR for i in self.items)

    @property
    def has_warnings(self) -> bool:
        return any(i.severity is LossSeverity.WARN for i in self.items)

    def resolved_level(self) -> Level:
        """Achieved level: explicit value, else claimed unless an error loss invalidates it."""
        if self.achieved_level is not None:
            return self.achieved_level
        if self.has_errors:
            return Level(f"L{max(0, self.claimed_level.rank - 1)}")
        return self.claimed_level

    def summary(self) -> dict[str, int]:
        counts = {severity.value: 0 for severity in LossSeverity}
        for item in self.items:
            counts[item.severity.value] += 1
        return counts

    def to_dict(self) -> dict[str, Any]:
        return {
            "loss_report_version": LOSS_REPORT_VERSION,
            "connector": self.connector,
            "direction": self.direction,
            "claimed_level": self.claimed_level.value,
            "achieved_level": self.resolved_level().value,
            "items": [i.to_dict() for i in sorted(self.items, key=_item_key)],
            "sidecars": [s.to_dict() for s in self.sidecars],
        }


def _item_key(item: LossItem) -> tuple[str, str, str]:
    return (item.code, item.scope or "", item.detail)
