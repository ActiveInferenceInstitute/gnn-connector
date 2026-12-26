"""Attestations: content-addressed, append-only, redactable (SPEC 5.9, 12, Appendix C).

The ``attestation_id`` is a one-level commitment tree: the content hash of
``{field: content_hash(value)}``. Redacting a field replaces its value with
``{"redacted": true, "commitment": content_hash(value)}``; the identifier, and
so the ``previous`` chain, still verifies (GC-PRV-012). Unsalted commitments
of low-entropy values (a seed, an outcome) are guessable; redact only fields
whose values carry entropy.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

from gnn_connector.core.hashing import canonical_json, content_hash
from gnn_connector.core.results import OperationResult
from gnn_connector.core.schemas import load_schema, retained_run_validator, schema_errors
from gnn_connector.prov.evidence import EVIDENCE_KEYS, Evidence

__all__ = [
    "ATTESTATION_VERSION",
    "EVIDENCE_KEYS",
    "AttestationLog",
    "Evidence",
    "attestation_id",
    "build_attestation",
    "redact",
    "verify_attestation",
]

ATTESTATION_VERSION = "0.1"
_REDACTED = "redacted"


def utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _field_digest(value: Any) -> str:
    if isinstance(value, Mapping) and value.get(_REDACTED) is True and "commitment" in value:
        return str(value["commitment"])
    return content_hash(value)


def attestation_id(body: Mapping[str, Any]) -> str:
    fields = {k: _field_digest(v) for k, v in body.items() if k != "attestation_id"}
    return content_hash(fields)


def build_attestation(
    result: OperationResult,
    *,
    connector_version: str,
    manifest_hash: str,
    config: Mapping[str, Any],
    seed: int = 0,
    run_id: str | None = None,
    previous: str | None = None,
    trust_constants: Mapping[str, Any] | None = None,
    leases: Sequence[Mapping[str, Any]] = (),
    time_utc: str | None = None,
    evidence: Evidence | None = None,
) -> dict[str, Any]:
    """``evidence`` defaults to the typed records collected from ``result``."""
    evidence = evidence if evidence is not None else Evidence.from_result(result)
    body: dict[str, Any] = {
        "attestation_version": ATTESTATION_VERSION,
        "previous": previous,
        "run_id": run_id,
        "connector": {
            "id": result.connector,
            "version": connector_version,
            "manifest_hash": manifest_hash,
        },
        "operation": result.operation,
        "inputs": sorted(result.inputs, key=lambda r: (r["name"], r["hash"])),
        "outputs": sorted((a.ref() for a in result.artifacts), key=lambda r: r["name"]),
        "outcome": result.outcome.value,
        "reasons": list(result.reasons),
        "loss_summary": result.loss.summary()
        if result.loss
        else {"info": 0, "warn": 0, "error": 0},
        "loss_level": (
            {
                "claimed": result.loss.claimed_level.value,
                "achieved": result.loss.resolved_level().value,
            }
            if result.loss
            else None
        ),
        "tools": list(result.tools),
        "config_hash": content_hash(dict(config)),
        "seed": seed,
        "time": {"utc": time_utc or utc_now(), "source": "system"},
        "timing_ms": result.timing_ms,
        "trust_constants": dict(trust_constants) if trust_constants else None,
        "leases": list(leases),
        # Evidence the SPEC binds to attestations (prov.evidence): mapping-profile hash
        # (GC-MAP-004), effective trust profile (GC-OBS-010), approver and artifact hash
        # (GC-SAF-012), GNN validation (GC-CIR-002) and the filtered model's hash.
        "evidence": evidence.to_dict(),
    }
    body["attestation_id"] = attestation_id(body)
    return body


def _has_redaction_commitment(value: Any) -> bool:
    if not isinstance(value, Mapping) or value.get(_REDACTED) is not True:
        return False
    commitment = value.get("commitment")
    return (
        isinstance(commitment, str) and re.fullmatch(r"sha256:[0-9a-f]{64}", commitment) is not None
    )


def _redacted_fields(record: Mapping[str, Any]) -> set[str]:
    return {
        key
        for key, value in record.items()
        if isinstance(value, Mapping) and value.get(_REDACTED) is True
    }


def _schema_problems(record: Mapping[str, Any], redacted: set[str]) -> list[str]:
    if not redacted:
        return schema_errors("attestation", dict(record))
    schema = dict(load_schema("attestation"))
    properties = dict(schema.get("properties") or {})
    for key in redacted:
        if key in properties:
            properties[key] = {}  # the commitment check below validates this field instead
    schema["properties"] = properties
    errors = Draft202012Validator(schema).iter_errors(dict(record))
    return sorted(
        f"{'/'.join(str(p) for p in error.absolute_path) or '<root>'}: {error.message}"
        for error in errors
    )


def verify_attestation(record: Mapping[str, Any]) -> list[str]:
    redacted = _redacted_fields(record)
    problems = _schema_problems(record, redacted)
    for key in sorted(redacted):
        if key in ("attestation_id", "attestation_version"):
            problems.append(f"{key}: cannot be redacted")
        elif not _has_redaction_commitment(record[key]):
            problems.append(f"{key}: redaction lacks a sha256 commitment")
    run = record.get("gnn_run")
    if (
        redacted
        and "gnn_run" in record
        and not _has_redaction_commitment(run)
        and not retained_run_validator().is_valid(run)
    ):
        problems.append("gnn_run: invalid retained evidence")
    receipt = run.get("replay") if isinstance(run, Mapping) else None
    if isinstance(receipt, Mapping):
        replay_id = receipt.get("run_id")
        if (
            not isinstance(replay_id, str)
            or not replay_id
            or (_field_digest(record.get("run_id")) != content_hash(replay_id))
        ):
            problems.append("GNN replay does not match the attested run_id")
    if record.get("attestation_id") != attestation_id(record):
        problems.append("attestation_id does not match the record content")
    return problems


def _is_redacted(record: Mapping[str, Any]) -> bool:
    return any(isinstance(v, Mapping) and v.get(_REDACTED) is True for v in record.values())


def redact(record: Mapping[str, Any], fields: Sequence[str]) -> dict[str, Any]:
    out = dict(record)
    for name in fields:
        if name in ("attestation_id", "attestation_version"):
            raise ValueError(f"field {name!r} cannot be redacted")
        if name in out:
            out[name] = {_REDACTED: True, "commitment": _field_digest(out[name])}
    return out


class AttestationLog:
    """Append-only JSONL chain; each record names its predecessor (GC-PRV-010)."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def records(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        return [json.loads(line) for line in self.path.read_text("utf-8").splitlines() if line]

    def head(self) -> str | None:
        records = self.records()
        return records[-1]["attestation_id"] if records else None

    def append(self, record: Mapping[str, Any]) -> None:
        if record.get("previous") != self.head():
            raise ValueError("attestation does not chain to the log head")
        problems = verify_attestation(record)
        if problems:
            raise ValueError("; ".join(problems))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("ab") as handle:
            handle.write(canonical_json(dict(record)) + b"\n")

    def verify(self) -> list[str]:
        try:
            records = self.records()
        except (OSError, ValueError) as exc:
            return [f"log is unreadable: {exc}"]
        problems: list[str] = []
        previous: str | None = None
        for index, record in enumerate(records):
            if record.get("previous") != previous:
                problems.append(f"record {index}: chain break")
            for problem in verify_attestation(record):
                problems.append(f"record {index}: {problem}")
            previous = record.get("attestation_id")
        return problems
