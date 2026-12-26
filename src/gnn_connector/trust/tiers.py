"""Trust tiers and profiles (SPEC 10.2, Appendix D, GC-OBS-010..012)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

import yaml

from gnn_connector.core.hashing import content_hash
from gnn_connector.core.schemas import schema_errors

PROFILE_DIR = Path(__file__).resolve().parent.parent / "data" / "profiles"
_RANGE = re.compile(r"^(-?\d+(?:\.\d+)?)-(-?\d+(?:\.\d+)?)$")


class Tier(StrEnum):
    T0 = "T0"  # unverified / declared
    T1 = "T1"  # calibrated / corroborated
    T2 = "T2"  # verified under a controlled procedure

    @property
    def rank(self) -> int:
        return int(self.value[1])


class TrustError(ValueError):
    pass


@dataclass(frozen=True)
class TrustProfile:
    name: str
    z: dict[Tier, float]
    k: dict[Tier, float]
    unsigned_max_tier: Tier
    require_signatures: bool
    surprise_threshold_nats: float
    mappings: dict[str, dict[str, Tier]] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "profile": self.name,
            "tiers": {t.value: {"z": self.z[t], "k": self.k[t]} for t in Tier},
            "caps": {
                "unsigned_max_tier": self.unsigned_max_tier.value,
                "require_signatures": self.require_signatures,
                "anomaly_surprise_threshold_nats": self.surprise_threshold_nats,
            },
            "mappings": {
                name: {key: tier.value for key, tier in table.items()}
                for name, table in self.mappings.items()
            },
        }
        if self.provenance:
            out["provenance"] = self.provenance
        return out

    @property
    def hash(self) -> str:
        """Changing any constant changes this hash: a model change (GC-OBS-011)."""
        return content_hash(self.to_dict())

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TrustProfile:
        errors = schema_errors("trust-profile", data)
        if errors:
            raise TrustError("; ".join(errors))
        tiers = data["tiers"]
        caps = data["caps"]
        z = {t: float(tiers[t.value]["z"]) for t in Tier}
        k = {t: float(tiers[t.value]["k"]) for t in Tier}
        if not (z[Tier.T0] <= z[Tier.T1] <= z[Tier.T2]):
            raise TrustError(
                "tempering weights must be non-decreasing in tier (z(T0)<=z(T1)<=z(T2))"
            )
        if not (k[Tier.T0] >= k[Tier.T1] >= k[Tier.T2]):
            raise TrustError("covariance multipliers must be non-increasing in tier")
        return cls(
            name=data["profile"],
            z=z,
            k=k,
            unsigned_max_tier=Tier(caps["unsigned_max_tier"]),
            require_signatures=bool(caps.get("require_signatures", False)),
            surprise_threshold_nats=float(caps["anomaly_surprise_threshold_nats"]),
            mappings={
                name: {str(key): Tier(value) for key, value in table.items()}
                for name, table in data.get("mappings", {}).items()
            },
            provenance=dict(data.get("provenance", {})),
        )


def load_profile(name_or_path: str | Path = "default") -> TrustProfile:
    path = Path(name_or_path)
    if not path.is_file():  # a bare name (e.g. "bpmn.skeleton") resolves to packaged data
        path = PROFILE_DIR / f"{name_or_path}.yaml"
    text = path.read_text(encoding="utf-8")
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise TrustError(f"{path}: invalid YAML: {exc}") from exc
    if not isinstance(data, dict):
        raise TrustError(f"{path}: trust profile must be a mapping")
    return TrustProfile.from_dict(data)


@dataclass(frozen=True)
class TierAssignment:
    tier: Tier
    native: str
    signed: bool
    capped_from: Tier | None = None
    basis: tuple[str, ...] = ()


def assign_tier(
    native: str | float | int,
    mapping: str,
    profile: TrustProfile,
    *,
    signed: bool,
    basis: tuple[str, ...] = (),
) -> TierAssignment:
    """Map a domain-native trust notion to T0-T2 and apply the signature cap.

    Mapping tables accept exact keys or inclusive numeric ranges (``"30-69"``).
    Unmapped values fall to T0: unknown provenance is never promoted.
    """
    table = profile.mappings.get(mapping)
    if table is None:
        raise TrustError(f"profile {profile.name!r} has no mapping table {mapping!r}")
    text = str(native)
    tier = table.get(text)
    if tier is None and isinstance(native, (int, float)) and not isinstance(native, bool):
        for key, candidate in table.items():
            match = _RANGE.match(key)
            if match and float(match.group(1)) <= float(native) <= float(match.group(2)):
                tier = candidate
                break
    if tier is None:
        tier = Tier.T0
    capped_from: Tier | None = None
    if not signed and tier.rank > profile.unsigned_max_tier.rank:
        capped_from, tier = tier, profile.unsigned_max_tier
    if profile.require_signatures and not signed and tier is not Tier.T0:
        capped_from, tier = capped_from or tier, Tier.T0
    return TierAssignment(tier, text, signed, capped_from, basis)
