# SPDX-FileCopyrightText: 2026 Active Inference Institute
# SPDX-License-Identifier: Apache-2.0
"""Approval signing/verification and the safety-class decision gate."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from gnn_connector.safety.approvals import (
    approval_digest,
    sign_approval,
    verify_approval,
)
from gnn_connector.safety.classes import (
    S2_INGEST_REFUSED,
    SafetyClass,
    SafetyPolicy,
    check,
)

KEY = b"test-approval-key"
KEY_ID = "human-key"
ARTIFACT_HASH = "sha256:" + "a" * 64
DRY_RUN = "sha256:" + "b" * 64
CONNECTOR = "c2sim.message"
NOW = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)


def _approval(**overrides):
    values = {
        "artifact_hash": ARTIFACT_HASH,
        "connector": CONNECTOR,
        "target": "simulation",
        "approver_id": "human",
        "valid_from": "2026-01-01T00:00:00Z",
        "valid_until": "2026-01-02T00:00:00Z",
        "key": KEY,
        "key_id": KEY_ID,
    }
    values.update(overrides)
    return sign_approval(**values)


def _verify(approval, **overrides):
    values = {
        "artifact_hash": ARTIFACT_HASH,
        "connector": CONNECTOR,
        "target": "simulation",
        "keys": {KEY_ID: KEY},
        "now": NOW,
    }
    values.update(overrides)
    return verify_approval(approval, **values)


# ----------------------------------------------------------------- approvals
def test_signed_approval_verifies_and_binds_its_identity():
    approval = _approval()
    decision = _verify(approval)
    assert decision.allowed and decision.reasons == []
    assert approval_digest(approval) == approval_digest(dict(approval))
    assert _verify(approval, artifact_hash="sha256:" + "c" * 64).allowed is False
    assert _verify(approval, connector="other.connector").allowed is False
    assert _verify(approval, target="physical").allowed is False


def test_approval_expiry_key_signature_and_session_binding():
    approval = _approval()
    expired = _verify(approval, now=datetime(2026, 1, 3, 0, 0, tzinfo=UTC))
    assert not expired.allowed and "not valid" in expired.reasons[0]

    wrong_key = _verify(approval, keys={KEY_ID: b"different-key"})
    assert not wrong_key.allowed and "signature" in wrong_key.reasons[0]
    unknown = _verify(approval, keys={"another": KEY})
    assert not unknown.allowed and "unknown approval key" in unknown.reasons[0]

    tampered = {**approval, "target": "physical"}
    decision = _verify(tampered)
    assert not decision.allowed
    assert any("signature" in reason for reason in decision.reasons)

    same_session = _approval(issued_by_session="session-1")
    decision = _verify(same_session, session_id="session-1")
    assert not decision.allowed and "same session" in decision.reasons[0]
    assert _verify(same_session, session_id="session-2").allowed

    stepped = _approval(step_session_id="step-1")
    assert not _verify(stepped, step_session_id="step-2").allowed
    assert _verify(stepped, step_session_id="step-1").allowed

    assert not _verify(approval, require_dry_run=True).allowed
    with_receipt = _approval(dry_run_receipt=DRY_RUN)
    assert _verify(with_receipt, require_dry_run=True).allowed


def test_approval_replay_is_consumed_once_and_nonces_are_honoured():
    approval = _approval()
    used: set[str] = set()
    assert _verify(approval, used_approvals=used).allowed
    replay = _verify(approval, used_approvals=used)
    assert not replay.allowed and "already been consumed" in replay.reasons[0]

    nonce = _approval(replay_id="nonce-1")
    assert _verify(nonce, used_approvals={"nonce-1"}).allowed is False


# ------------------------------------------------------------------- classes
def test_safety_class_maximum_and_s3_refusal():
    policy = SafetyPolicy(max_class=SafetyClass.S0)
    decision = check(SafetyClass.S1, "export", policy)
    assert not decision.allowed and "exceeds policy maximum" in decision.reasons[0]
    s3 = check(SafetyClass.S3, "export", SafetyPolicy(max_class=SafetyClass.S3))
    assert not s3.allowed and "GC-SAF-003" in s3.reasons[0]


def test_dispatch_and_step_requirement_rules():
    policy = SafetyPolicy(max_class=SafetyClass.S2, s2_requires_approval=True)
    wrong = check(SafetyClass.S1, "dispatch", policy)
    assert not wrong.allowed and "dispatch exists only for S2" in wrong.reasons[0]

    simulated = check(SafetyClass.S2, "dispatch", policy, target_is_simulation=True)
    assert simulated.allowed
    assert len(simulated.required_approvals) == 1
    physical = check(SafetyClass.S2, "dispatch", policy, target_is_simulation=False)
    assert physical.allowed and len(physical.required_approvals) == 2

    no_approval = check(
        SafetyClass.S2,
        "dispatch",
        SafetyPolicy(max_class=SafetyClass.S2, s2_requires_approval=False),
    )
    assert no_approval.allowed and no_approval.required_approvals == []

    step_sim = check(SafetyClass.S2, "step", policy, target_is_simulation=True)
    assert step_sim.allowed and len(step_sim.required_approvals) == 1
    step_physical = check(SafetyClass.S2, "step", policy, target_is_simulation=False)
    assert step_physical.allowed and len(step_physical.required_approvals) == 2

    ingest = check(SafetyClass.S2, "ingest", policy)
    assert not ingest.allowed and S2_INGEST_REFUSED in ingest.reasons[0]


def test_network_hosts_must_be_declared_and_allowlisted():
    denied = SafetyPolicy(max_class=SafetyClass.S2)
    no_access = check(
        SafetyClass.S0,
        "ingest",
        denied,
        network_needed=False,
        requested_hosts=("api.example.org",),
    )
    assert not no_access.allowed and "declares no network access" in no_access.reasons[0]

    undeclared = check(
        SafetyClass.S0,
        "ingest",
        denied,
        network_needed=True,
        network_hosts=("api.example.org",),
        requested_hosts=("other.example.org",),
    )
    assert not undeclared.allowed and "not declared" in undeclared.reasons[0]

    blocked = check(
        SafetyClass.S0,
        "ingest",
        denied,
        network_needed=True,
        network_hosts=("api.example.org",),
        requested_hosts=("api.example.org",),
    )
    assert not blocked.allowed and "not on the allowlist" in blocked.reasons[0]

    missing = check(SafetyClass.S0, "ingest", denied, network_needed=True)
    assert not missing.allowed and "no hosts declared" in missing.reasons[0]

    allowed = check(
        SafetyClass.S0,
        "ingest",
        SafetyPolicy(max_class=SafetyClass.S1, network_allow=("example.org",)),
        network_needed=True,
        network_hosts=("api.example.org",),
        requested_hosts=("api.example.org",),
    )
    assert allowed.allowed


@pytest.mark.parametrize(
    ("class_", "direction", "expected"),
    [
        (SafetyClass.S0, "export", True),
        (SafetyClass.S1, "ingest", True),
        (SafetyClass.S3, "import", False),
    ],
)
def test_safety_check_simple_matrix(class_, direction, expected):
    decision = check(class_, direction, SafetyPolicy(max_class=SafetyClass.S2))
    assert decision.allowed is expected
