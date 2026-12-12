"""Admission contract (SPEC 5.3, GC-API-010).

``evaluate`` decides whether a (connector, direction, model kinds, backend,
safety context, environment) combination is runnable, without executing the
connector or touching external systems: tool presence is a PATH lookup, not a
version probe. Checks run in the SPEC order and stop at the first failure.
A request that names hosts records the rate-limit budgets it would draw from
(SPEC 13.1); ``evaluate`` never draws them (``runtime.lease.lease_network`` does,
when the admitted operation runs).
"""

from __future__ import annotations

import shutil
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import IntEnum
from typing import TYPE_CHECKING, Any

from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.reader_profile import (
    CALENDAR_PROFILE,
    is_calendar_version,
    qualified_calendar_reader,
)
from gnn_connector.core.units import UnitRequirement, check_requirements
from gnn_connector.runtime.lease import RateLimit, effective_rate_limits
from gnn_connector.safety.classes import SafetyPolicy, check

if TYPE_CHECKING:
    from gnn_connector.registry.manifest import ConnectorManifest


class Compliance(IntEnum):
    """Monotonic compliance contexts (BPL Research < GLP < GMP)."""

    RESEARCH = 0
    GLP = 1
    GMP = 2

    @classmethod
    def parse(cls, text: str) -> Compliance:
        return cls[text.strip().upper()]


@dataclass(frozen=True)
class ResourceEstimate:
    cpu_seconds: float = 0.0
    memory_mb: float = 0.0
    nodes: int = 0

    def to_dict(self) -> dict[str, float | int]:
        return {"cpu_seconds": self.cpu_seconds, "memory_mb": self.memory_mb, "nodes": self.nodes}


@dataclass(frozen=True)
class ResourceBounds:
    cpu_seconds: float = 120.0
    memory_mb: float = 2048.0
    max_nodes: int = 100_000  # GC-PRF-001 default cap


@dataclass(frozen=True)
class AdmissionRequest:
    connector_id: str
    direction: str
    model_kinds: tuple[str, ...] = ()
    backend: str | None = None
    backend_supports_continuous: bool | None = None
    target_is_simulation: bool = True
    policy: SafetyPolicy = field(default_factory=SafetyPolicy)
    bounds: ResourceBounds = field(default_factory=ResourceBounds)
    estimate: ResourceEstimate = field(default_factory=ResourceEstimate)
    artifact_compliance: str | None = None
    target_compliance: str | None = None
    gnn_version: str | None = None
    units: tuple[UnitRequirement, ...] = ()  # SPEC 24.2: quantities the operation will use
    network_hosts: tuple[str, ...] = ()  # SPEC 3.4: hosts this request would contact
    # The request's validated options (``Options.params``), read by connectors whose
    # admission depends on them (``gnn.render``: the framework); never executed.
    params: Mapping[str, Any] = field(default_factory=dict)
    gnn_commit: str | None = None


@dataclass
class AdmissionResult:
    outcome: Outcome
    reasons: list[str] = field(default_factory=list)
    required_approvals: list[str] = field(default_factory=list)
    resource_estimate: dict[str, Any] = field(default_factory=dict)
    checks: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "outcome": self.outcome.value,
            "reasons": self.reasons,
            "required_approvals": self.required_approvals,
            "resource_estimate": self.resource_estimate,
            "checks": self.checks,
        }


def network_budgets(manifest: ConnectorManifest, policy: SafetyPolicy) -> tuple[RateLimit, ...]:
    """The rate-limit budgets a network operation of ``manifest`` draws from (SPEC 13.1):
    its ``runtime.rate_limit``, tightened (never loosened) by the operator's limits.
    Empty when the manifest declares none."""
    declared = manifest.rate_limit
    if declared is None:
        return ()
    return effective_rate_limits(declared, policy.operator_rate_limits(manifest.id))


class _Stop(Exception):
    def __init__(self, outcome: Outcome, reason: str) -> None:
        self.outcome, self.reason = outcome, reason


def _version_tuple(text: str) -> tuple[int, ...]:
    return tuple(int(p) for p in text.split(".")[:3] if p.isdigit())


def version_in_range(version: str, spec: str) -> bool:
    """Minimal ``>=a,<b`` range check (the only form manifests use)."""
    v = _version_tuple(version)
    for clause in (c.strip() for c in spec.split(",") if c.strip()):
        for op in (">=", "<=", "==", ">", "<"):
            if clause.startswith(op):
                bound = _version_tuple(clause[len(op) :].strip())
                ok = {
                    ">=": v >= bound,
                    "<=": v <= bound,
                    "==": v == bound,
                    ">": v > bound,
                    "<": v < bound,
                }[op]
                if not ok:
                    return False
                break
        else:
            raise ValueError(f"unsupported version clause {clause!r}")
    return True


def evaluate(
    manifest: ConnectorManifest,
    request: AdmissionRequest,
    *,
    missing_tools: list[str] | None = None,
) -> AdmissionResult:
    """``missing_tools``: the connector's own presence check; ``None`` means PATH lookup."""
    result = AdmissionResult(Outcome.OK, resource_estimate=request.estimate.to_dict())

    def record(name: str, passed: bool, detail: str = "") -> None:
        result.checks.append({"check": name, "passed": passed, "detail": detail})

    try:
        # 1. manifest valid, version pins satisfied (loaded manifests are already valid)
        gnn = manifest.data.get("gnn", {})
        gnn_range = gnn.get("range")
        if request.gnn_version and is_calendar_version(request.gnn_version):
            if CALENDAR_PROFILE not in gnn.get("profiles", ()) or not qualified_calendar_reader(
                request.gnn_version, request.gnn_commit
            ):
                raise _Stop(Outcome.UNAVAILABLE, "GNN calendar reader lacks a qualified profile")
        elif (
            gnn_range
            and request.gnn_version
            and not version_in_range(request.gnn_version, gnn_range)
        ):
            raise _Stop(
                Outcome.UNAVAILABLE,
                f"GNN {request.gnn_version} outside connector range {gnn_range}",
            )
        record("manifest", True, f"manifest {manifest.hash}")
        if request.direction not in manifest.directions:
            raise _Stop(
                Outcome.UNSUPPORTED,
                f"{manifest.id} does not implement direction {request.direction!r}",
            )
        if manifest.status == "planned":
            raise _Stop(Outcome.UNSUPPORTED, f"{manifest.id} is planned, not implemented")
        # 2. external tools present
        missing = missing_tools
        if missing is None:
            missing = [
                f"{tool['name']} ({' or '.join(tool['executables'])})"
                for tool in manifest.tool_requirements
                if not any(shutil.which(exe) for exe in tool["executables"])
            ]
        if missing:
            raise _Stop(Outcome.UNAVAILABLE, "required tool(s) not found: " + ", ".join(missing))
        record("tools", True)
        # 3. model kind supported
        unsupported = [k for k in request.model_kinds if k not in manifest.model_kinds]
        if unsupported:
            raise _Stop(
                Outcome.UNSUPPORTED,
                f"model kind(s) {', '.join(unsupported)} not supported by {manifest.id}",
            )
        record("model_kind", True, ",".join(request.model_kinds))
        # 4. backend capability
        if (
            request.backend
            and "continuous" in request.model_kinds
            and request.backend_supports_continuous is False
        ):
            raise _Stop(Outcome.UNSUPPORTED, f"backend {request.backend} lacks supports_continuous")
        record("backend", True, request.backend or "no backend requested")
        # 4b. units (SPEC 24.2): every quantity measures what it claims
        if request.units:
            problems = check_requirements(request.units)
            if problems:
                first = problems[0]
                more = f" (+{len(problems) - 1} more)" if len(problems) > 1 else ""
                raise _Stop(Outcome.REFUSED, f"{first.code}: {first.message}{more}")
            record("units", True, f"{len(request.units)} quantity unit(s)")
        # 5. safety
        decision = check(
            manifest.safety_class_for(request.direction),
            request.direction,
            request.policy,
            target_is_simulation=request.target_is_simulation,
            network_needed=manifest.runtime.get("network", "none") != "none",
            network_hosts=tuple(manifest.runtime.get("network_allow", ())),
            requested_hosts=request.network_hosts,
        )
        result.required_approvals = decision.required_approvals
        if not decision.allowed:
            raise _Stop(Outcome.REFUSED, "; ".join(decision.reasons))
        hosts = f"; hosts {', '.join(request.network_hosts)}" if request.network_hosts else ""
        record("safety", True, manifest.safety_class_for(request.direction).value + hosts)
        # 5b. rate limits (SPEC 13.1): the budgets the request draws from when it runs
        if request.network_hosts:
            budgets = network_budgets(manifest, request.policy)
            if not budgets:
                raise _Stop(
                    Outcome.REFUSED,
                    f"{manifest.id} declares no rate limit (runtime.rate_limit) for the "
                    "hosts its request would contact",
                )
            record("rate_limit", True, "; ".join(budget.describe() for budget in budgets))
        # 6. resources
        est, bounds = request.estimate, request.bounds
        if (
            est.cpu_seconds > bounds.cpu_seconds
            or est.memory_mb > bounds.memory_mb
            or est.nodes > bounds.max_nodes
        ):
            raise _Stop(Outcome.REFUSED, f"resource estimate {est.to_dict()} exceeds bounds")
        record("resources", True)
        # 7. compliance monotonicity
        if request.target_compliance:
            target = Compliance.parse(request.target_compliance)
            artifact = Compliance.parse(request.artifact_compliance or "research")
            if artifact < target:
                raise _Stop(
                    Outcome.REFUSED,
                    f"compliance downgrade: {artifact.name} artifact in {target.name} context",
                )
        record("compliance", True)
    except _Stop as stop:
        result.outcome = stop.outcome
        result.reasons.append(stop.reason)
        record("stopped", False, stop.reason)
    except (ValueError, KeyError) as exc:
        result.outcome = Outcome.FAILED
        result.reasons.append(f"admission input invalid: {exc}")
    return result
