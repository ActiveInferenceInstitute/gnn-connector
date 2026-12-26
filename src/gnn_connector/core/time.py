"""Time service (SPEC 24.4, issue #22): clocks to UTC with a drift record, time steps.

A :class:`Clock` declares how a source writes time: its zone (``UTC`` or a
fixed ``+HH:MM`` offset, applied to stamps without one), whether it is wall or
simulation time (numeric stamps are seconds since a declared epoch), what
``time_source`` it is (``system``, ``instrument``, ``simulation``,
``declared``), and an optional :class:`Drift` against a named reference clock.
:func:`normalize` turns a stamp into an :class:`Instant` in UTC and records the
correction it applied. IANA zone names are not accepted: their meaning depends
on the host's time-zone database, so outputs would no longer depend only on
inputs and configuration.

Time discretization is declared too: :class:`FixedStep` (step index from a
start and a step length) and :class:`EventDriven` (one step per distinct event
time). Every declaration has a content hash for attestations.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta, timezone
from typing import Any

from gnn_connector.core.hashing import content_hash

TIME_SOURCES = ("system", "instrument", "simulation", "declared")
_OFFSET = re.compile(r"^(?P<sign>[+-])(?P<h>[0-9]{2}):(?P<m>[0-9]{2})$")
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


class TimeError(ValueError):
    """A stamp or clock declaration cannot be read deterministically."""


def parse_zone(text: str) -> timezone:
    """``UTC``/``Z``/``+00:00`` or a fixed ``+HH:MM`` offset."""
    if text.upper() in ("UTC", "Z", "+00:00"):
        return UTC
    match = _OFFSET.match(text)
    if match is None:
        raise TimeError(f"zone {text!r} is not UTC or +HH:MM")
    delta = timedelta(hours=int(match["h"]), minutes=int(match["m"]))
    return timezone(delta if match["sign"] == "+" else -delta)


def utc_text(moment: datetime) -> str:
    """ISO 8601 in UTC with ``Z`` (microseconds only when present)."""
    return moment.astimezone(UTC).isoformat().replace("+00:00", "Z")


def parse_stamp(stamp: str, zone: timezone = UTC) -> datetime:
    """An ISO 8601 stamp; ``zone`` applies when it carries no offset."""
    try:
        moment = datetime.fromisoformat(stamp)
    except ValueError as exc:
        raise TimeError(f"{stamp!r} is not an ISO 8601 time: {exc}") from None
    return moment.replace(tzinfo=zone) if moment.tzinfo is None else moment


def to_utc_text(stamp: str, zone: timezone = UTC) -> str:
    """``stamp`` in UTC; naive stamps are read in ``zone``."""
    return utc_text(parse_stamp(stamp, zone))


@dataclass(frozen=True)
class Drift:
    """The clock reads ``offset_s`` ahead of ``reference`` at ``measured_at`` and gains
    ``rate_ppm`` microseconds per second after it."""

    reference: str
    offset_s: float = 0.0
    rate_ppm: float = 0.0
    measured_at: str | None = None

    def correction(self, moment: datetime) -> float:
        """Seconds to subtract from a reading of this clock."""
        elapsed = 0.0
        if self.rate_ppm and self.measured_at is not None:
            elapsed = (moment - parse_stamp(self.measured_at)).total_seconds()
        return self.offset_s + self.rate_ppm * 1e-6 * elapsed

    def declaration(self) -> dict[str, Any]:
        out: dict[str, Any] = {"reference": self.reference, "offset_s": self.offset_s}
        if self.rate_ppm:
            out["rate_ppm"] = self.rate_ppm
        if self.measured_at is not None:
            out["measured_at"] = self.measured_at
        return out


@dataclass(frozen=True)
class Clock:
    zone: str = "UTC"
    kind: str = "wall"  # wall | simulation
    source: str = "declared"
    epoch: str | None = None  # simulation: the UTC instant of t = 0
    drift: Drift | None = None

    def __post_init__(self) -> None:
        parse_zone(self.zone)
        if self.kind not in ("wall", "simulation"):
            raise TimeError(f"clock kind {self.kind!r} is not wall or simulation")
        if self.source not in TIME_SOURCES:
            raise TimeError(f"time source {self.source!r} not in {TIME_SOURCES}")
        if self.epoch is not None:
            parse_stamp(self.epoch)
        if self.drift is not None and self.drift.measured_at is not None:
            parse_stamp(self.drift.measured_at)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Clock:
        unknown = set(data) - {"zone", "kind", "source", "epoch", "drift"}
        if unknown:
            raise TimeError(f"unknown clock keys {sorted(unknown)}")
        drift = data.get("drift")
        if drift is not None and not isinstance(drift, Mapping):
            raise TimeError("clock drift is a mapping")
        return cls(
            zone=str(data.get("zone", "UTC")),
            kind=str(data.get("kind", "wall")),
            source=str(
                data.get("source", "simulation" if data.get("kind") == "simulation" else "declared")
            ),
            epoch=None if data.get("epoch") is None else str(data["epoch"]),
            drift=None
            if drift is None
            else Drift(
                reference=str(drift.get("reference", "unspecified")),
                offset_s=float(drift.get("offset_s", 0.0)),
                rate_ppm=float(drift.get("rate_ppm", 0.0)),
                measured_at=None if drift.get("measured_at") is None else str(drift["measured_at"]),
            ),
        )

    def declaration(self) -> dict[str, Any]:
        out: dict[str, Any] = {"zone": self.zone, "kind": self.kind, "source": self.source}
        if self.epoch is not None:
            out["epoch"] = self.epoch
        if self.drift is not None:
            out["drift"] = self.drift.declaration()
        return out

    @property
    def hash(self) -> str:
        return content_hash(self.declaration())


@dataclass(frozen=True)
class Instant:
    utc: str
    seconds: float  # since 1970-01-01T00:00:00Z
    source: str
    raw: str | float
    correction_s: float = 0.0

    @property
    def moment(self) -> datetime:
        return parse_stamp(self.utc)


def normalize(stamp: str | float | int, clock: Clock | None = None) -> Instant:
    """One reading of ``clock`` in UTC, drift corrected (rounded to microseconds)."""
    clock = clock or Clock()
    if isinstance(stamp, bool):
        raise TimeError(f"{stamp!r} is not a time")
    if isinstance(stamp, (int, float)):
        if clock.kind != "simulation" or clock.epoch is None:
            raise TimeError("a numeric time needs a simulation clock with an epoch")
        if not math.isfinite(stamp):
            raise TimeError(f"{stamp!r} is not a finite time")
        moment = parse_stamp(clock.epoch) + timedelta(seconds=float(stamp))
    else:
        moment = parse_stamp(str(stamp), parse_zone(clock.zone))
    correction = clock.drift.correction(moment) if clock.drift is not None else 0.0
    corrected = moment - timedelta(microseconds=round(correction * 1e6))
    return Instant(
        utc_text(corrected),
        (corrected - _EPOCH).total_seconds(),
        clock.source,
        stamp,
        correction,
    )


# ------------------------------------------------------------- discretization
@dataclass(frozen=True)
class FixedStep:
    """Step ``k`` covers ``[start + k*step, start + (k+1)*step)``; before ``start`` is refused."""

    start: str
    step_s: float
    kind: str = field(default="fixed_step", init=False)

    def __post_init__(self) -> None:
        if not (math.isfinite(self.step_s) and self.step_s > 0):
            raise TimeError("step_s must be a positive number of seconds")
        parse_stamp(self.start)

    def declaration(self) -> dict[str, Any]:
        return {"kind": self.kind, "start": self.start, "step_s": self.step_s}

    def steps(self, instants: Sequence[Instant]) -> list[int]:
        origin = (parse_stamp(self.start) - _EPOCH).total_seconds()
        out = []
        for instant in instants:
            offset = instant.seconds - origin
            if offset < 0:
                raise TimeError(f"{instant.utc} is before the first step ({self.start})")
            ratio = offset / self.step_s
            if math.isfinite(ratio):
                nearest = round(ratio)
                if abs(ratio - nearest) <= 16 * math.ulp(ratio):
                    ratio = float(nearest)
            out.append(math.floor(ratio))
        return out


@dataclass(frozen=True)
class EventDriven:
    """One step per distinct event time, in time order; simultaneous events share a step."""

    kind: str = field(default="event_driven", init=False)

    def declaration(self) -> dict[str, Any]:
        return {"kind": self.kind}

    def steps(self, instants: Sequence[Instant]) -> list[int]:
        order = {t: k for k, t in enumerate(sorted({i.seconds for i in instants}))}
        return [order[i.seconds] for i in instants]


TimeScheme = FixedStep | EventDriven


def scheme_from_dict(data: Mapping[str, Any]) -> TimeScheme:
    kind = data.get("kind")
    if kind == "fixed_step":
        return FixedStep(str(data["start"]), float(data["step_s"]))
    if kind == "event_driven":
        return EventDriven()
    raise TimeError(f"unknown time discretization {kind!r} (fixed_step, event_driven)")


def scheme_hash(scheme: TimeScheme) -> str:
    return content_hash(scheme.declaration())


def discretize_times(
    stamps: Iterable[str | float | int], scheme: TimeScheme, clock: Clock | None = None
) -> list[int]:
    """Normalize each stamp with ``clock``, then number the steps with ``scheme``."""
    return scheme.steps([normalize(s, clock) for s in stamps])
