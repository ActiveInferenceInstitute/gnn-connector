# SPDX-FileCopyrightText: 2026 Active Inference Institute
# SPDX-License-Identifier: Apache-2.0
"""Session checkpoints and durable observation stream reads."""

from __future__ import annotations

import json

import pytest

from gnn_connector.core.hashing import content_hash
from gnn_connector.runtime.sessions import (
    SessionError,
    SessionRecord,
    resume_session,
    save_session,
)
from gnn_connector.runtime.streams import ObservationStream, StreamError, record_id


def test_session_roundtrip_and_tamper_refusal(tmp_path):
    session = SessionRecord(
        "session-1",
        "sha256:" + "a" * 64,
        beliefs={"filter": {"t": 1}},
        pending_plans=[{"plan": 1}],
        resource_ledger={"cpu": 1.0},
        seeds={"default": 0},
        trust_profile_hash="sha256:" + "b" * 64,
        connector_versions={"observation.jsonl": "0.1.0"},
        stream_cursor={"input": 2},
        step=2,
    )
    path = tmp_path / "session.json"
    digest = save_session(session, path)
    assert digest == session.hash
    assert resume_session(path) == session

    document = json.loads(path.read_text(encoding="utf-8"))
    document["hash"] = "sha256:" + "0" * 64
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(SessionError, match="hash mismatch"):
        resume_session(path)


def _write_session(path, body, *, digest=None):
    document = {"session": body, "hash": content_hash(body) if digest is None else digest}
    path.write_text(json.dumps(document), encoding="utf-8")


def test_resume_session_reports_malformed_fields_as_session_errors(tmp_path):
    path = tmp_path / "session.json"
    base = SessionRecord("session-1", "sha256:" + "a" * 64).body()
    bad_bodies = [
        {**base, "extra": 1},
        {key: value for key, value in base.items() if key != "model_hash"},
        {**base, "step": "1"},
        {**base, "beliefs": []},
        {**base, "pending_plans": {}},
        {**base, "session_version": "9.9"},
    ]
    for body in bad_bodies:
        _write_session(path, body)
        with pytest.raises(SessionError):
            resume_session(path)

    path.write_text("{", encoding="utf-8")
    with pytest.raises(SessionError):
        resume_session(path)
    path.write_text("[]", encoding="utf-8")
    with pytest.raises(SessionError):
        resume_session(path)
    path.write_text("{}", encoding="utf-8")
    with pytest.raises(SessionError, match="no session body"):
        resume_session(path)


def _observations():
    return [
        {
            "record_id": record_id("sha256:a", "2026-01-01T00:00:00Z", "src"),
            "value": 1,
        },
        {
            "record_id": record_id("sha256:b", "2026-01-01T00:00:00Z", "src"),
            "value": 2,
        },
    ]


def test_stream_cursor_counts_records_across_blank_lines(tmp_path):
    path = tmp_path / "observations.jsonl"
    path.write_bytes(b"\n\n")
    stream = ObservationStream(path)
    first, second = _observations()
    assert stream.append(first)
    with path.open("ab") as handle:
        handle.write(b"\n\n")
    assert stream.append(second)
    assert not stream.append(first)

    assert list(stream.read()) == [first, second]
    assert list(stream.read(cursor=1)) == [second]
    assert list(stream.read(cursor=2)) == []
    assert len(stream) == 2
    with pytest.raises(StreamError, match="cursor"):
        list(stream.read(cursor=-1))


@pytest.mark.parametrize(
    ("line", "message"),
    [
        (b'{"record_id":"sha256:a"}\nnot json\n', "line 2: invalid JSON"),
        (b'{"record_id":"sha256:a"}\n[]\n', "line 2: observation record"),
        (b'{"record_id":"sha256:a"}\n{"value":1}\n', "line 2: observation record has no"),
    ],
)
def test_stream_surfaces_corrupt_lines_structurally(tmp_path, line, message):
    path = tmp_path / "observations.jsonl"
    path.write_bytes(line)
    stream = ObservationStream(path)
    with pytest.raises(StreamError, match=message):
        list(stream.read())
    with pytest.raises(StreamError, match=message):
        stream.append({"record_id": "sha256:new"})
