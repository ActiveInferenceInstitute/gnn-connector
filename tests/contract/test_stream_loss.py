# SPDX-FileCopyrightText: 2026 Active Inference Institute
# SPDX-License-Identifier: Apache-2.0
"""Losses in local observation streams, including inputs outside the gallery examples."""

import json

import pytest

from gnn_connector import ingest
from gnn_connector.connectors.xes import parse_xes, trace_report
from gnn_connector.core.config import DEFAULTS
from gnn_connector.core.hashing import content_hash
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.schemas import schema_errors

TIME = "2026-01-01T09:00:00Z"
LABELS = {"observation_labels": ["Wrap", "Post"]}


def _losses(result):
    report = result.to_dict()["loss"]
    assert not schema_errors("loss-report", report)
    assert report["connector"] == result.connector and report["direction"] == "ingest"
    assert not report["sidecars"] and result.cir is None
    return {item["code"]: item["severity"] for item in report["items"]}


def test_readings_distinguish_recorded_conversions_from_dropped_fields_and_clipping(tmp_path):
    path = tmp_path / "length.jsonl"
    reading = {"time": TIME, "factor": "length", "magnitude": 120, "units": "cm"}
    params = {"observation_map": {"length": {"units": "m", "discretize": [0, 1, 2]}}}
    path.write_text(json.dumps(reading))
    result = ingest("observation.jsonl", path, params=params, config=DEFAULTS)
    assert result.outcome is Outcome.OK and _losses(result) == {}
    row = json.loads(result.artifact("observations.jsonl").data)
    assert row["value"]["index"] == 1
    assert row["raw"]["magnitude"] == 120 and row["raw"]["units"] == "cm"
    assert [row["raw"]["conversion"]] == result.data["conversions"]

    extra = {**reading, "note": "blue marker"}
    path.write_text(json.dumps(extra))
    result = ingest("observation.jsonl", path, params=params, config=DEFAULTS)
    assert result.outcome is Outcome.OK
    assert _losses(result) == {"LOSS-OBS-FIELDS": "info"}
    assert "blue marker" not in json.dumps(result.to_dict()["loss"])
    assert json.loads(result.artifact("observations.jsonl").data)["raw"]["hash"] == content_hash(
        extra
    )

    path.write_text(json.dumps({**reading, "magnitude": 250}))
    result = ingest("observation.jsonl", path, params=params, config=DEFAULTS)
    assert result.outcome is Outcome.OK_WITH_WARNINGS
    assert [d.code for d in result.diagnostics] == ["GC-OBS-003"]
    assert _losses(result) == {"LOSS-OBS-CLIPPED": "warn"}
    assert json.loads(result.artifact("observations.jsonl").data)["raw"]["magnitude"] == 250


def test_readings_report_fields_dropped_by_the_selected_value_path(tmp_path):
    path = tmp_path / "lamp.jsonl"
    reading = {"time": TIME, "factor": "lit", "index": 0}
    path.write_text("\n" + json.dumps({**reading, "vector": [1, 0]}) + "\n" + json.dumps(reading))
    result = ingest("observation.jsonl", path, config=DEFAULTS)
    assert result.outcome is Outcome.OK and result.data["records"] == 2
    assert _losses(result) == {"LOSS-OBS-FIELDS": "info"}
    rows = [json.loads(line) for line in result.artifacts[0].data.splitlines()]
    assert [row["value"]["index"] for row in rows] == [0, 0]
    assert result.loss.items[0].scope == "1/2 readings"


def test_index_coercion_preserves_the_existing_result_and_discloses_the_change(tmp_path):
    path = tmp_path / "lamp.jsonl"
    path.write_text(json.dumps({"time": TIME, "factor": "lit", "index": 1.5}))
    result = ingest("observation.jsonl", path, config=DEFAULTS)
    assert result.outcome is Outcome.OK
    assert json.loads(result.artifacts[0].data)["value"]["index"] == 1
    assert _losses(result) == {"LOSS-OBS-FIELDS": "info"}


def test_clock_normalization_and_surprise_warning_do_not_imply_loss(tmp_path):
    path = tmp_path / "lamp.jsonl"
    reading = {
        "time": "2026-01-01T10:00:00+01:00",
        "factor": "lit",
        "index": 1,
        "native_trust": "T1",
    }
    path.write_text(json.dumps(reading))
    params = {"clock": {"zone": "UTC"}, "predictive": {"lit": [0.999, 0.001]}}
    result = ingest("observation.jsonl", path, params=params, config=DEFAULTS)
    assert result.outcome is Outcome.OK_WITH_WARNINGS and _losses(result) == {}
    assert [d.code for d in result.diagnostics] == ["GC-OBS-013"]
    row = json.loads(result.artifacts[0].data)
    assert row["time"] == TIME and row["review_flag"]
    assert row["trust"]["capped_from"] == "T1"


def test_xes_preserves_sequence_and_distinguishes_omissions_from_utc_normalization(tmp_path):
    path = tmp_path / "packing.xes"
    path.write_text("""<log><trace>
      <event><string key="concept:name" value="Wrap"/>
        <string key="lifecycle:transition" value="start"/></event>
      <event><string key="concept:name" value="Wrap"/>
        <string key="colour" value="blue marker"/>
        <date key="time:timestamp" value="2026-01-01T10:00:00+01:00"/></event>
      <event><string key="concept:name" value="Post"/></event>
    </trace></log>""")
    result = ingest("xes.log", path, params=LABELS, config=DEFAULTS)
    assert result.outcome is Outcome.OK and not result.diagnostics
    assert _losses(result) == {
        "LOSS-XES-ATTRIBUTES": "info",
        "LOSS-XES-LIFECYCLE": "info",
        "LOSS-XES-TIME": "info",
    }
    assert "blue marker" not in json.dumps(result.to_dict()["loss"])
    assert {item.code: item.scope for item in result.loss.items} == {
        "LOSS-XES-ATTRIBUTES": "1/2 observations",
        "LOSS-XES-LIFECYCLE": "1/3 events",
        "LOSS-XES-TIME": "1/2 observations",
    }
    [(case, events)] = parse_xes(path.read_bytes())
    assert len(events) == trace_report(result)[0]["events"] == 2
    rows = [json.loads(line) for line in result.artifacts[0].data.splitlines()]
    assert [row["time"] for row in rows] == [TIME, "1970-01-01T00:00:01Z"]
    assert [row["value"]["index"] for row in rows] == [0, 1]
    assert rows[0]["raw"]["hash"] == content_hash({"case": case, "position": 0, **events[0]})


def test_xes_skips_unknown_activity_before_assigning_a_time(tmp_path):
    path = tmp_path / "packing.xes"
    path.write_text("""<log><trace>
      <event><string key="concept:name" value="Sort"/></event>
      <event><string key="concept:name" value="Post"/>
        <date key="time:timestamp" value="2026-01-01T10:00:00+01:00"/></event>
    </trace></log>""")
    result = ingest("xes.log", path, params=LABELS, config=DEFAULTS)
    assert result.outcome is Outcome.OK_WITH_WARNINGS
    assert _losses(result) == {"LOSS-XES-UNKNOWN": "warn"}
    assert result.to_dict()["loss"]["claimed_level"] == "L1"
    assert result.to_dict()["loss"]["achieved_level"] == "L0"
    assert [d.code for d in result.diagnostics] == ["GC-XES-003", "GC-XES-010"]
    assert trace_report(result)[0]["unknown"] == ["Sort"]
    assert json.loads(result.artifacts[0].data)["time"] == TIME


def test_xes_distinguishes_trace_metadata_from_hashed_event_attributes(tmp_path):
    path = tmp_path / "packing.xes"
    path.write_text("""<log><trace>
      <string key="concept:name" value="box"/>
      <string key="colour" value="blue"/>
      <event><string key="concept:name" value="Post"/>
        <date key="time:timestamp" value="2026-01-01T09:00:00Z"/></event>
    </trace></log>""")
    result = ingest("xes.log", path, params=LABELS, config=DEFAULTS)
    assert result.outcome is Outcome.OK
    assert trace_report(result)[0]["case"] == "box"
    assert _losses(result) == {"LOSS-XES-TRACE-ATTRIBUTES": "info"}


def test_no_projection_on_early_failure_or_refusal(tmp_path):
    path = tmp_path / "input"
    path.write_text("<log/>")
    failed = ingest("xes.log", path, config=DEFAULTS)
    assert failed.outcome is Outcome.FAILED and failed.loss is None and not failed.artifacts
    session = tmp_path / "session"
    refused = ingest("observation.jsonl", path, params={"session": session}, config=DEFAULTS)
    assert refused.outcome is Outcome.REFUSED and refused.loss is None and not refused.artifacts
    assert not session.exists()


@pytest.mark.parametrize("name", ["observation.jsonl", "xes.log"])
def test_failed_batch_keeps_accepted_output_without_claiming_fidelity(name, tmp_path):
    path = tmp_path / "readings"
    stream = tmp_path / "accepted"
    params = {"stream": stream}
    if name == "observation.jsonl":
        path.write_text(json.dumps({"factor": "lit", "time": TIME, "index": 1}) + "\n{}")
        code = "GC-OBS-001"
    else:
        params.update(LABELS)
        path.write_text("""<log><trace>
          <event><string key="concept:name" value="Wrap"/></event>
          <event><string key="concept:name" value="Post"/>
            <date key="time:timestamp" value="bad"/></event>
        </trace></log>""")
        code = "GC-XES-002"
    result = ingest(name, path, params=params, config=DEFAULTS)
    assert result.outcome is Outcome.FAILED and result.loss is None
    assert [d.code for d in result.diagnostics] == [code]
    assert result.data["records"] == result.data["written"] == 1
    assert stream.read_bytes() == result.artifact("observations.jsonl").data
