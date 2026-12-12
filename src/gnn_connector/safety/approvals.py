"""S2 approval artifacts: signed, time-limited, hash-bound (SPEC 11.5, Appendix B).

Signatures are HMAC-SHA256 over the canonical JSON of every field except
``signature``. Keys are passed explicitly by the caller (a key file named on
the command line), never read from the ambient environment (GC-SAF-011).
Verification fails closed: any mismatch, expiry, unknown key or same-session
issuance refuses dispatch (GC-ACT-010, GC-ACT-011, SPEC 14.3).
"""

from __future__ import annotations

import hashlib
import hmac
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any

from gnn_connector.core.hashing import canonical_json, content_hash
from gnn_connector.core.schemas import schema_errors
from gnn_connector.safety.classes import SafetyDecision

APPROVAL_VERSION = "0.1"
ALG = "HMAC-SHA256"


def _parse_utc(text: str) -> datetime:
    if not text.endswith("Z"):
        raise ValueError(f"timestamp {text!r} must be UTC ISO-8601 with a trailing Z")
    return datetime.fromisoformat(text[:-1] + "+00:00")


def _mac(body: Mapping[str, Any], key: bytes) -> str:
    return hmac.new(key, canonical_json(dict(body)), hashlib.sha256).hexdigest()


def sign_approval(
    *,
    artifact_hash: str,
    connector: str,
    target: str,
    approver_id: str,
    valid_from: str,
    valid_until: str,
    key: bytes,
    key_id: str,
    dry_run_receipt: str | None = None,
    constraints: Mapping[str, Any] | None = None,
    issued_by_session: str | None = None,
    step_session_id: str | None = None,
    replay_id: str | None = None,
) -> dict[str, Any]:
    """Create an approval. Intended for the human approval path, not for agents."""
    body: dict[str, Any] = {
        "approval_version": APPROVAL_VERSION,
        "artifact_hash": artifact_hash,
        "connector": connector,
        "target": target,
        "approver": {"id": approver_id, "method": "hmac"},
        "valid_from": valid_from,
        "valid_until": valid_until,
        "dry_run_receipt": dry_run_receipt,
        "constraints": dict(constraints or {}),
    }
    if issued_by_session is not None:
        body["issued_by_session"] = issued_by_session
    if step_session_id is not None:
        body["step_session_id"] = step_session_id
    if replay_id is not None:
        body["replay_id"] = replay_id
    body["signature"] = {"alg": ALG, "key_id": key_id, "value": _mac(body, key)}
    return body


def approval_digest(approval: Mapping[str, Any]) -> str:
    """Canonical content digest for one approval artifact (replay checks and attestation)."""
    return content_hash(dict(approval))


def verify_approval(
    approval: Mapping[str, Any],
    *,
    artifact_hash: str,
    connector: str,
    target: str,
    keys: Mapping[str, bytes],
    now: datetime | None = None,
    session_id: str | None = None,
    step_session_id: str | None = None,
    used_approvals: set[str] | None = None,
    require_dry_run: bool = False,
) -> SafetyDecision:
    """Verify an approval for one dispatch. Returns a decision; never raises on bad input."""
    reasons = [f"approval schema: {e}" for e in schema_errors("approval", dict(approval))]
    if reasons:
        return SafetyDecision(False, reasons)
    signature = approval["signature"]
    key = keys.get(signature["key_id"])
    body = {k: v for k, v in approval.items() if k != "signature"}
    if key is None:
        reasons.append(f"unknown approval key id {signature['key_id']!r}")
    elif not hmac.compare_digest(_mac(body, key), signature["value"]):
        reasons.append("approval signature does not verify")
    if approval["artifact_hash"] != artifact_hash:
        reasons.append(
            "lowered artifact hash differs from the approved hash (GC-ACT-011): "
            f"approved {approval['artifact_hash']}, presented {artifact_hash}"
        )
    if approval["connector"] != connector:
        reasons.append(f"approval is for connector {approval['connector']!r}, not {connector!r}")
    if approval["target"] != target:
        reasons.append(f"approval is for target {approval['target']!r}, not {target!r}")
    moment = now or datetime.now(UTC)
    try:
        start, end = _parse_utc(approval["valid_from"]), _parse_utc(approval["valid_until"])
        if not start <= moment <= end:
            reasons.append(f"approval not valid at {moment.isoformat()}")
    except ValueError as exc:
        reasons.append(str(exc))
    if session_id is not None and approval.get("issued_by_session") == session_id:
        reasons.append("approval was issued by the same session that requests dispatch")
    if step_session_id is not None:
        bound_step = approval.get("step_session_id")
        if bound_step != step_session_id:
            reasons.append(
                f"approval step_session_id {bound_step!r} != session {step_session_id!r}"
            )
    if require_dry_run and not approval.get("dry_run_receipt"):
        reasons.append("a dry-run or simulation receipt is required for this target")
    token = str(approval.get("replay_id") or approval_digest(approval))
    if used_approvals is not None and token in used_approvals:
        reasons.append(f"approval {token!r} has already been consumed (replay refused)")
    if not reasons and used_approvals is not None:
        used_approvals.add(token)
    return SafetyDecision(not reasons, reasons)
