# SPDX-FileCopyrightText: 2026 Active Inference Institute
# SPDX-License-Identifier: Apache-2.0
"""Replay exact VerifyTAPN calls. Run this file directly to capture a fresh JSON record."""

import json
import os
import platform
from pathlib import Path
from unittest.mock import patch

import pytest

from gnn_connector import ModelSource, admit, describe, export, validate_target
from gnn_connector.connectors import tapaal_queries as engine
from gnn_connector.core.hashing import file_hash
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import Artifact, OperationResult
from gnn_connector.interfaces import cli
from gnn_connector.runtime import tools

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "tests/fixtures/tapaal/runs.json"
PARCEL = ModelSource(ROOT / "tests/corpus/tools/parcel.pnml", "pnml.petri")
ORDER = ModelSource(ROOT / "examples/bpmn/order_to_cash.bpmn", "bpmn.process")
DELIVERY = [{"transition": "deliver", "min": 2, "max": 2}]
PARAMS = {"deadline": 1, "durations": DELIVERY, "evaluate_queries": True}

# Independent of the exporter. The only transition must fire strictly between
# 0 and 1 to reach 'sent'. It creates two tokens, so k=1 loses the witness.
CONTROL = Artifact(
    "model.xml",
    "application/xml",
    """<pnml><net id="control" type="P/T net">
<place id="ready" name="ready" initialMarking="1" invariant="&lt;= 1"/>
<place id="sent" name="sent" initialMarking="0" invariant="&lt; inf"/>
<place id="audit" name="audit" initialMarking="0" invariant="&lt; inf"/>
<transition id="send" name="send" urgent="false"/>
<inputArc source="ready" target="send" inscription="(0,1)" weight="1"/>
<outputArc source="send" target="sent" inscription="1" weight="1"/>
<outputArc source="send" target="audit" inscription="1" weight="1"/>
</net></pnml>
""",
)


def control(formula, bound=2):
    result = OperationResult("export", "tapaal.net", Outcome.OK)
    query = Artifact("control.q", "text/x-tapaal-query", formula + "\n")
    engine.evaluate_queries(result, CONTROL, [query], bound)
    return result


def exercise():
    for count, expected in ((1, True), (2, False)):
        result = control(f"EF (sent={count})")
        assert result.outcome is Outcome.OK, result.reasons
        assert result.data["query_results"]["control"]["satisfied"] is expected
        assert result.data["leases"]["control"]["exit_code"] == 0
    incomplete = control("EF (sent=1)", bound=1)
    assert incomplete.outcome is Outcome.REFUSED and "query_results" not in incomplete.data
    assert incomplete.data["leases"]["control"]["exit_code"] == 0
    malformed = control("EF (sent=)")
    assert malformed.outcome is Outcome.FAILED and "query_results" not in malformed.data
    assert malformed.data["leases"]["control"]["exit_code"] != 0

    for model, durations, deadline, missed in (
        (PARCEL, DELIVERY, 0, True),
        (PARCEL, DELIVERY, 1, True),
        (PARCEL, DELIVERY, 2, False),
        (ORDER, [{"transition": "Timer_restock", "min": 1, "max": 3}], 48, True),
    ):
        params = {"deadline": deadline, "durations": durations}
        plain = export("tapaal.net", model, params=params)
        checked = export("tapaal.net", model, params={**params, "evaluate_queries": True})
        assert checked.outcome is Outcome.OK, checked.reasons
        assert checked.artifacts == plain.artifacts and checked.loss == plain.loss
        assert checked.tools[-1]["version"] == "1.3.3"
        assert checked.tools[-1]["matches_pin"] is True
        assert checked.data["k_bound"] == 8
        assert set(checked.data["query_results"]) == {"completion", "deadline"}
        for name, expected in (("completion", True), ("deadline", missed)):
            answer = checked.data["query_results"][name]
            assert answer["satisfied"] is expected
            assert answer["model_hash"] == checked.artifact("model.xml").hash
            assert answer["query_hash"] == checked.artifact(f"{name}.q").hash
            assert answer["max_tokens"] <= checked.data["k_bound"]
            assert checked.data["leases"][name]["exit_code"] == 0


def capture():
    """Keep only the version, executable digest, relative arguments, input hashes and output."""
    installed = engine.locate()
    if installed is None:
        raise RuntimeError(engine.MISSING)
    location, digest = installed
    store = tools.RunStore(
        "tapaal",
        extra={
            "platform": f"{platform.system()}-{platform.machine()}",
            "executable_sha256": digest,
            "sources": {model.path.name: file_hash(model.path) for model in (PARCEL, ORDER)},
        },
    )
    execute = tools.execute

    def record(call):
        assert call.tool == store.tool and call.argv[0] == location.path
        lease = execute(call)
        assert not lease.error and not lease.timed_out and not lease.truncated
        run = tools.CapturedRun.capture(call, lease, {})
        assert store.find(call) in (None, run)
        store.add(run)
        return lease

    with patch.object(tools, "execute", record):
        exercise()
    return store


@pytest.fixture
def replay(monkeypatch):
    store = tools.RunStore.load(RUNS, "tapaal")
    pin = engine.PIN["platforms"][store.extra["platform"]]
    digest = "sha256:" + pin["sha256"]
    assert store.extra["executable_sha256"] == digest
    for model in (PARCEL, ORDER):
        assert store.extra["sources"][model.path.name] == file_hash(model.path)
    seen = set()

    def serve(call):
        assert call.tool == store.tool and call.argv[0] == "replay"
        assert call.inputs == tuple((name, file_hash(call.cwd / name)) for name, _ in call.inputs)
        recorded = store.find(call)
        assert recorded and recorded.inputs == call.inputs, call.key()
        seen.add(call.key())
        return recorded.lease(call)

    monkeypatch.setattr(engine, "locate", lambda: (tools.Location("replay", "replay"), digest))
    monkeypatch.setattr(tools, "execute", serve)
    return store, seen


def test_replay_every_call(replay):
    store, seen = replay
    exercise()
    assert seen == {run.key() for run in store.runs}


@pytest.mark.tapaal
@pytest.mark.live
@pytest.mark.skipif(
    os.getenv("GNN_CONNECTOR_TAPAAL", "").strip().lower() in tools.DISABLED,
    reason="set GNN_CONNECTOR_TAPAAL to the pinned continuous-time engine",
)
def test_live_verification_matches_replay():
    fresh = capture()
    stored = tools.RunStore.load(RUNS, "tapaal")
    assert fresh.to_dict()["runs"] == stored.to_dict()["runs"]


def test_evaluation_is_explicit(monkeypatch, tmp_path):
    monkeypatch.setattr(tools, "execute", lambda call: pytest.fail("unexpected engine call"))
    monkeypatch.setenv("GNN_CONNECTOR_TAPAAL", "none")
    plain = export("tapaal.net", PARCEL, params={"deadline": 1, "durations": DELIVERY})
    assert plain.outcome is Outcome.OK and "query_results" not in plain.data
    for name in ("model.xml", "completion.q", "deadline.q"):
        checked = validate_target("tapaal.net", plain.artifact(name))
        assert checked.outcome is Outcome.UNAVAILABLE
    assert admit("tapaal.net", "export", params=PARAMS).outcome is Outcome.UNAVAILABLE
    missing = export("tapaal.net", PARCEL, params=PARAMS)
    assert missing.outcome is Outcome.UNAVAILABLE and "query_results" not in missing.data
    assert "GNN_CONNECTOR_TAPAAL" in missing.reasons[0]

    other = tmp_path / "verifytapn64"
    other.write_text("VerifyTAPN 1.3.3\nLicensed under GPLv2.\n")
    other.chmod(0o700)
    monkeypatch.setenv("GNN_CONNECTOR_TAPAAL", str(other))
    assert describe("tapaal.net").data["tools"][0]["found"] is False
    assert export("tapaal.net", PARCEL, params=PARAMS).outcome is Outcome.UNAVAILABLE


def test_cli_returns_negative_verdict_without_failing(replay, capsys, tmp_path):
    args = [
        "export",
        "tapaal.net",
        str(PARCEL.path),
        "--model-from",
        "pnml.petri",
        "--param",
        "deadline=2",
        "--param",
        "evaluate_queries=true",
        "--param",
        f"durations={json.dumps(DELIVERY)}",
        "--out",
        str(tmp_path),
    ]
    assert cli.main(args) == 0
    answer = json.loads(capsys.readouterr().out)["data"]["query_results"]["deadline"]
    assert answer["satisfied"] is False
    assert answer["model_hash"] == file_hash(tmp_path / "model.xml")
    assert answer["query_hash"] == file_hash(tmp_path / "deadline.q")


def test_engine_change_during_export_invalidates_answers(replay, monkeypatch):
    serve = tools.execute

    def replace_after_completion(call):
        record = serve(call)
        if call.argv[-1] == "completion.q":
            monkeypatch.setattr(engine, "locate", lambda: None)
        return record

    monkeypatch.setattr(tools, "execute", replace_after_completion)
    result = export("tapaal.net", PARCEL, params=PARAMS)
    assert result.outcome is Outcome.UNAVAILABLE and "query_results" not in result.data
    assert set(result.data["leases"]) == {"version", "completion"}


@pytest.mark.parametrize(
    "failure",
    [
        "version",
        "discrete",
        "signal",
        "timeout",
        "truncated",
        "stderr",
        "empty",
        "duplicate",
        "bad_bound",
        "wrong_file",
        "extra_output",
        "overflow",
    ],
)
def test_untrusted_results_have_no_partial_verdict(replay, monkeypatch, failure):
    serve = tools.execute

    def alter(call):
        lease = serve(call)
        if call.argv[-1] == "--version":
            if failure == "version":
                lease.stdout = lease.stdout.replace(b"1.3.3", b"1.3.4")
            elif failure == "discrete":
                lease.stdout = b"VerifyDTAPN 3.6.2\nLicensed under BSD.\n"
        elif call.argv[-1] == "deadline.q":
            if failure == "signal":
                lease.exit_code = -11
            elif failure == "timeout":
                lease.timed_out = True
            elif failure == "truncated":
                lease.truncated = True
            elif failure == "stderr":
                lease.stderr = b"query rejected"
            elif failure == "empty":
                lease.stdout = b""
            elif failure == "duplicate":
                lease.stdout += b"Query is NOT satisfied.\n"
            elif failure == "bad_bound":
                lease.stdout = lease.stdout.replace(b"k-bound is: 8", b"k-bound is: 1")
            elif failure == "wrong_file":
                lease.stdout = lease.stdout.replace(b"deadline.q", b"completion.q")
            elif failure == "extra_output":
                lease.stdout = b"ERROR: syntax error\n" + lease.stdout
            elif failure == "overflow":
                lease.stdout = lease.stdout.replace(b"marking: 2", b"marking: >8")
        return lease

    monkeypatch.setattr(tools, "execute", alter)
    result = export("tapaal.net", PARCEL, params=PARAMS)
    if failure in ("discrete", "version"):
        assert result.outcome is Outcome.UNAVAILABLE and not result.tools
        assert set(result.data["leases"]) == {"version"}
    elif failure == "overflow":
        assert result.outcome is Outcome.REFUSED
    else:
        assert result.outcome is Outcome.FAILED and result.diagnostics
    assert "query_results" not in result.data and result.reasons


def test_verifier_limits_leave_native_export_available(replay, tmp_path):
    store, seen = replay
    assert store.runs
    for bound in (False, 0, -1, 257, 1.25):
        bad = export("tapaal.net", PARCEL, params={**PARAMS, "k_bound": bound})
        assert bad.outcome is Outcome.FAILED
    refused = export("tapaal.net", PARCEL, params={**PARAMS, "k_bound": 1})
    assert refused.outcome is Outcome.REFUSED and "initial marking" in refused.reasons[0]
    text = PARCEL.path.read_text()
    weighted = text.replace(
        'target="delivered"/>',
        'target="delivered"><inscription><text>2</text></inscription></arc>',
    )
    initially_done = text.replace("<text>1</text>", "<text>0</text>")
    for source, reason in ((weighted, "unit-weight"), (initially_done, "initially complete")):
        path = tmp_path / "parcel.pnml"
        path.write_text(source)
        model = ModelSource(path, "pnml.petri")
        assert export("tapaal.net", model).outcome.succeeded
        checked = export("tapaal.net", model, params=PARAMS)
        assert checked.outcome is Outcome.UNSUPPORTED and reason in checked.reasons[0]
    machine = ModelSource(ROOT / "examples/sysml/vehicle.sysml", "sysml.v2.text")
    absent = export("tapaal.net", machine, params={"evaluate_queries": True})
    assert absent.outcome is Outcome.UNSUPPORTED and "completion" in absent.reasons[0]
    assert not seen


if __name__ == "__main__":
    print(capture().dump(), end="")
