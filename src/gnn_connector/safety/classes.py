"""Safety classes S0-S3 and the safety gate (SPEC 13, GC-SAF-001..013)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum

from gnn_connector.runtime.lease import RateLimit

S2_INGEST_REFUSED = (
    "S2 ingest is not supported by policy: an ingest is read-only external input "
    "(SPEC 13.1), so its safety class is S0 or S1"
)


class SafetyClass(StrEnum):
    S0 = "S0"  # pure local data transformation
    S1 = "S1"  # read-only external ingest
    S2 = "S2"  # produces commands that could actuate systems or external communications
    S3 = "S3"  # offensive, harmful or unauthorized operational use: never implemented

    @property
    def rank(self) -> int:
        return int(self.value[1])


@dataclass(frozen=True)
class SafetyPolicy:
    """Run-level policy (SPEC 14.6 ``safety`` block)."""

    max_class: SafetyClass = SafetyClass.S1
    s2_requires_approval: bool = True
    network_default: str = "deny"
    network_allow: tuple[str, ...] = ()
    # Operator rate limits (SPEC 13.1, 14.6 ``network.rate_limit`` and
    # ``network.rate_limits.<connector id>``): they only tighten a manifest's.
    rate_limit: RateLimit | None = None
    rate_limits: Mapping[str, RateLimit] = field(default_factory=dict)

    def operator_rate_limits(self, connector_id: str) -> tuple[RateLimit, ...]:
        """The operator's limits for ``connector_id``: the run-wide one, then its own."""
        own = self.rate_limits.get(connector_id)
        return tuple(limit for limit in (self.rate_limit, own) if limit is not None)


@dataclass
class SafetyDecision:
    allowed: bool
    reasons: list[str] = field(default_factory=list)
    required_approvals: list[str] = field(default_factory=list)


def check(
    connector_class: SafetyClass,
    direction: str,
    policy: SafetyPolicy,
    *,
    target_is_simulation: bool = True,
    network_needed: bool = False,
    network_hosts: tuple[str, ...] = (),
    requested_hosts: tuple[str, ...] = (),
) -> SafetyDecision:
    """Evaluate safety gating for one operation (``safety.check`` in SPEC 5.12).

    ``network_needed`` and ``network_hosts`` are what the manifest declares
    (``runtime.network``, ``runtime.network_allow``); ``requested_hosts`` are the
    hosts this one request would contact. A requested host must be declared by
    the connector and, under the default-deny policy, be on the run allowlist
    (SPEC 3.4, 13.1).
    """
    reasons: list[str] = []
    approvals: list[str] = []
    if connector_class is SafetyClass.S3:
        return SafetyDecision(
            False, ["S3 connectors are not implemented in this project (GC-SAF-003)"]
        )
    if connector_class.rank > policy.max_class.rank:
        reasons.append(
            f"connector safety class {connector_class.value} exceeds policy maximum "
            f"{policy.max_class.value}"
        )
    if direction == "dispatch":
        if connector_class is not SafetyClass.S2:
            reasons.append("dispatch exists only for S2 connectors")
        elif policy.s2_requires_approval:
            approvals.append("signed approval artifact hash-bound to the lowered artifact")
            if not target_is_simulation:
                approvals.append("dry-run or simulation receipt for the same artifact hash")
    if direction == "step" and connector_class is SafetyClass.S2 and policy.s2_requires_approval:
        approvals.append("signed approval artifact bound to connector, target, and step session")
        if not target_is_simulation:
            approvals.append("dry-run or simulation receipt for the step session")
    if direction == "ingest" and connector_class is SafetyClass.S2:
        # Defence in depth: registration already refuses a manifest whose ingest is S2.
        reasons.append(S2_INGEST_REFUSED)
    if requested_hosts and not network_needed:
        reasons.append(
            f"request would contact {', '.join(sorted(requested_hosts))} but the connector "
            "declares no network access (runtime.network: none)"
        )
    elif requested_hosts:
        undeclared = [h for h in requested_hosts if not _host_allowed(h, network_hosts)]
        if undeclared:
            reasons.append(
                "network hosts not declared by the connector (runtime.network_allow): "
                + ", ".join(sorted(undeclared))
            )
    if network_needed and policy.network_default == "deny":
        # A requested host that passed the check above lies within a declared one,
        # so checking the declared hosts covers every host the request may contact.
        blocked = [h for h in network_hosts if not _host_allowed(h, policy.network_allow)]
        if not network_hosts:
            reasons.append("network access needed but no hosts declared (default deny)")
        elif blocked:
            reasons.append(f"network hosts not on the allowlist: {', '.join(sorted(blocked))}")
    return SafetyDecision(not reasons, reasons, approvals)


def _host_allowed(host: str, allow: tuple[str, ...]) -> bool:
    host = host.lower().rstrip(".")
    return any(host == a.lower() or host.endswith("." + a.lower()) for a in allow)
