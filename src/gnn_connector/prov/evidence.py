"""Typed attestation evidence (SPEC 12): what an attestation binds, record by record.

Each record is collected from an :class:`OperationResult`'s ``data`` and
serializes to the keys the attestation ``evidence`` object has always used, so
records written before these types existed read the same:

=========================  ==========================================  ===========
record                     ``evidence`` keys                           requirement
=========================  ==========================================  ===========
MappingProfileEvidence     ``mapping_profile`` {name, version, hash}   GC-MAP-004
TrustProfileEvidence       ``trust_profile``, ``trust_profile_hash``   GC-OBS-010
ApprovalEvidence           ``approval`` {approver, artifact_hash}      GC-SAF-012
GnnValidationEvidence      ``gnn_validation``, ``gnn_validated``       GC-CIR-002
ModelHashEvidence          ``model_hash``                              GC-OBS-011
UnitConversionEvidence     ``unit_conversions`` {registry, ...}        GC-CIR-013
DiscretizationEvidence     ``discretization`` {values, clock, time}    SPEC-24.6
=========================  ==========================================  ===========

Absent or null values are omitted rather than recorded as ``null``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, ClassVar

from gnn_connector.core.results import OperationResult
from gnn_connector.core.units import REGISTRY_VERSION


def _text(value: Any) -> str | None:
    return None if value is None else str(value)


def _present(**values: Any) -> dict[str, Any]:
    return {k: v for k, v in values.items() if v is not None}


@dataclass(frozen=True)
class MappingProfileEvidence:
    REQUIREMENT: ClassVar[str] = "GC-MAP-004"
    hash: str | None
    name: str | None = None
    version: str | None = None

    @classmethod
    def collect(cls, data: Mapping[str, Any]) -> MappingProfileEvidence | None:
        raw = data.get("mapping_profile")
        if not isinstance(raw, Mapping):
            return None
        return cls(_text(raw.get("hash")), _text(raw.get("name")), _text(raw.get("version")))

    def entries(self) -> dict[str, Any]:
        return {"mapping_profile": _present(name=self.name, version=self.version, hash=self.hash)}


@dataclass(frozen=True)
class TrustProfileEvidence:
    REQUIREMENT: ClassVar[str] = "GC-OBS-010"
    name: str | None
    hash: str | None

    @classmethod
    def collect(cls, data: Mapping[str, Any]) -> TrustProfileEvidence | None:
        name, digest = _text(data.get("trust_profile")), _text(data.get("trust_profile_hash"))
        return cls(name, digest) if name is not None or digest is not None else None

    def entries(self) -> dict[str, Any]:
        return _present(trust_profile=self.name, trust_profile_hash=self.hash)

    def constants(self) -> dict[str, Any] | None:
        """The attestation's ``trust_constants`` (only when the profile hash is known)."""
        return {"profile": self.name, "hash": self.hash} if self.hash is not None else None


@dataclass(frozen=True)
class ApprovalEvidence:
    REQUIREMENT: ClassVar[str] = "GC-SAF-012"
    approver: Any
    artifact_hash: str | None
    step_session_id: str | None = None
    approval_hash: str | None = None

    @classmethod
    def collect(cls, data: Mapping[str, Any]) -> ApprovalEvidence | None:
        raw = data.get("approval")
        if not isinstance(raw, Mapping):
            return None
        return cls(
            raw.get("approver"),
            _text(raw.get("artifact_hash")),
            _text(raw.get("step_session_id")),
            _text(raw.get("approval_hash")),
        )

    def entries(self) -> dict[str, Any]:
        return {
            "approval": _present(
                approver=self.approver,
                artifact_hash=self.artifact_hash,
                step_session_id=self.step_session_id,
                approval_hash=self.approval_hash,
            )
        }


@dataclass(frozen=True)
class GnnValidationEvidence:
    REQUIREMENT: ClassVar[str] = "GC-CIR-002"
    outcome: str | None = None
    reasons: tuple[str, ...] = ()
    validated: bool | None = None

    @classmethod
    def collect(cls, data: Mapping[str, Any]) -> GnnValidationEvidence | None:
        raw = data.get("gnn_validation")
        check = raw if isinstance(raw, Mapping) else {}
        validated = data.get("gnn_validated")
        if not check and validated is None:
            return None
        return cls(
            _text(check.get("outcome")),
            tuple(str(r) for r in check.get("reasons") or ()),
            None if validated is None else bool(validated),
        )

    def entries(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        if self.outcome is not None:
            out["gnn_validation"] = {"outcome": self.outcome, "reasons": list(self.reasons)}
        if self.validated is not None:
            out["gnn_validated"] = self.validated
        return out


@dataclass(frozen=True)
class ModelHashEvidence:
    REQUIREMENT: ClassVar[str] = "GC-OBS-011"
    model_hash: str

    @classmethod
    def collect(cls, data: Mapping[str, Any]) -> ModelHashEvidence | None:
        nested = data.get("filter")
        raw = data.get("model_hash") or (
            nested.get("model_hash") if isinstance(nested, Mapping) else None
        )
        return cls(str(raw)) if raw else None

    def entries(self) -> dict[str, Any]:
        return {"model_hash": self.model_hash}


@dataclass(frozen=True)
class UnitConversionEvidence:
    """The distinct unit conversions an operation applied (SPEC 24.2), by definition.

    Collected from ``data["conversions"]``: records with ``from``, ``to``,
    ``factor`` and ``offset`` (values and locations stay in the result).
    """

    REQUIREMENT: ClassVar[str] = "GC-CIR-013"
    conversions: tuple[tuple[str, str, float, float], ...]
    count: int
    registry: str = REGISTRY_VERSION

    @classmethod
    def collect(cls, data: Mapping[str, Any]) -> UnitConversionEvidence | None:
        raw = data.get("conversions")
        if not isinstance(raw, list) or not raw:
            return None
        seen = {
            (str(c["from"]), str(c["to"]), float(c["factor"]), float(c["offset"]))
            for c in raw
            if isinstance(c, Mapping) and {"from", "to", "factor", "offset"} <= set(c)
        }
        return cls(tuple(sorted(seen)), len(raw)) if seen else None

    def entries(self) -> dict[str, Any]:
        return {
            "unit_conversions": {
                "registry": self.registry,
                "count": self.count,
                "conversions": [
                    {"from": a, "to": b, "factor": f, "offset": o}
                    for a, b, f, o in self.conversions
                ],
            }
        }


@dataclass(frozen=True)
class DiscretizationEvidence:
    """Hashes of the value strategies, clock and time steps an ingest declared (SPEC 24.4-24.6).

    Collected from ``data["discretization"]`` (``{factor: {strategy, hash}}``),
    ``data["clock"]`` and ``data["time_steps"]`` (``{declaration, hash}``).
    """

    REQUIREMENT: ClassVar[str] = "SPEC-24.6"
    values: tuple[tuple[str, str, str], ...] = ()  # (factor, strategy, hash)
    clock: str | None = None
    time_steps: str | None = None

    @classmethod
    def collect(cls, data: Mapping[str, Any]) -> DiscretizationEvidence | None:
        raw = data.get("discretization")
        values = tuple(
            sorted(
                (str(factor), str(entry.get("strategy")), str(entry.get("hash")))
                for factor, entry in (raw.items() if isinstance(raw, Mapping) else ())
                if isinstance(entry, Mapping) and entry.get("hash")
            )
        )
        clock, steps = data.get("clock"), data.get("time_steps")
        clock_hash = _text(clock.get("hash")) if isinstance(clock, Mapping) else None
        steps_hash = _text(steps.get("hash")) if isinstance(steps, Mapping) else None
        if not values and clock_hash is None and steps_hash is None:
            return None
        return cls(values, clock_hash, steps_hash)

    def entries(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        if self.values:
            out["values"] = {f: {"strategy": k, "hash": h} for f, k, h in self.values}
        if self.clock is not None:
            out["clock"] = self.clock
        if self.time_steps is not None:
            out["time_steps"] = self.time_steps
        return {"discretization": out}


EvidenceRecord = (
    MappingProfileEvidence
    | TrustProfileEvidence
    | ApprovalEvidence
    | GnnValidationEvidence
    | ModelHashEvidence
    | UnitConversionEvidence
    | DiscretizationEvidence
)
EVIDENCE_KEYS = (  # every key an evidence object can hold
    "mapping_profile",
    "trust_profile",
    "trust_profile_hash",
    "approval",
    "gnn_validation",
    "gnn_validated",
    "model_hash",
    "unit_conversions",
    "discretization",
)


@dataclass(frozen=True)
class Evidence:
    """Everything an operation's attestation must bind, by kind."""

    mapping_profile: MappingProfileEvidence | None = None
    trust_profile: TrustProfileEvidence | None = None
    approval: ApprovalEvidence | None = None
    gnn_validation: GnnValidationEvidence | None = None
    model: ModelHashEvidence | None = None
    units: UnitConversionEvidence | None = None
    discretization: DiscretizationEvidence | None = None

    @classmethod
    def from_result(cls, result: OperationResult) -> Evidence:
        data = result.data
        return cls(
            MappingProfileEvidence.collect(data),
            TrustProfileEvidence.collect(data),
            ApprovalEvidence.collect(data),
            GnnValidationEvidence.collect(data),
            ModelHashEvidence.collect(data),
            UnitConversionEvidence.collect(data),
            DiscretizationEvidence.collect(data),
        )

    def records(self) -> list[EvidenceRecord]:
        candidates = (
            self.mapping_profile,
            self.trust_profile,
            self.approval,
            self.gnn_validation,
            self.model,
            self.units,
            self.discretization,
        )
        return [record for record in candidates if record is not None]

    def requirements(self) -> list[str]:
        """The SPEC requirements this evidence supports, for reports and checks."""
        return sorted({record.REQUIREMENT for record in self.records()})

    def to_dict(self) -> dict[str, Any]:
        """The attestation ``evidence`` object (same keys as before typed evidence)."""
        out: dict[str, Any] = {}
        for record in self.records():
            out.update(record.entries())
        return out
