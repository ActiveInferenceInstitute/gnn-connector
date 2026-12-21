# SPDX-FileCopyrightText: 2026 Active Inference Institute
# SPDX-License-Identifier: Apache-2.0
"""Check net selection and replay VerifyTAPN. Run directly to capture a fresh JSON record."""

import json
import os
import platform
from pathlib import Path
from unittest.mock import patch

import pytest
from defusedxml.ElementTree import fromstring

from gnn_connector import ModelSource, admit, describe, export, import_, validate_target
from gnn_connector.connectors import tapaal_queries as engine
from gnn_connector.connectors.tapaal_net import check_structure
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

# Two task-to-task flows use implicit YAWL conditions. Neither is a BPMN sequence flow.
SHELVING = """<specificationSet xmlns="http://www.yawlfoundation.org/yawlschema"
    xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" version="4.0">
<specification uri="shelving">
<decomposition id="books" isRootNet="true" xsi:type="NetFactsType">
<processControlElements>
  <inputCondition id="inbox"><flowsInto><nextElementRef id="check"/></flowsInto></inputCondition>
  <task id="check"><name>Inspect</name><flowsInto><nextElementRef id="index"/></flowsInto>
    <join code="xor"/><split code="and"/><decomposesTo id="inspect"/></task>
  <task id="index"><name>Index</name><flowsInto><nextElementRef id="store"/></flowsInto>
    <join code="xor"/><split code="and"/><decomposesTo id="catalog"/></task>
  <task id="store"><name>File</name><flowsInto><nextElementRef id="shelved"/></flowsInto>
    <join code="xor"/><split code="and"/><decomposesTo id="shelve"/></task>
  <outputCondition id="shelved"/>
</processControlElements></decomposition>
<decomposition id="inspect" xsi:type="WebServiceGatewayFactsType"/>
<decomposition id="catalog" xsi:type="WebServiceGatewayFactsType"/>
<decomposition id="shelve" xsi:type="WebServiceGatewayFactsType"/>
</specification></specificationSet>"""

START = "start--a9e8b011-b845-492c-820a-000000000001"
REVIEW = "action--a9e8b011-b845-492c-820a-000000000002"
END = "end--a9e8b011-b845-492c-820a-000000000003"
LOG_REVIEW = json.dumps(
    {
        "type": "playbook",
        "spec_version": "cacao-2.0",
        "id": "playbook--a9e8b011-b845-492c-820a-000000000004",
        "name": "Archive review",
        "workflow_start": START,
        "workflow": {
            START: {"type": "start", "on_completion": REVIEW},
            REVIEW: {
                "type": "action",
                "name": "Read log",
                "commands": [{"type": "manual", "description": "Check the archive log"}],
                "on_completion": END,
            },
            END: {"type": "end"},
        },
    }
)

# The second branch of choice must not take the task's own ID.
BOOK_RETURN = """<definitions xmlns="http://www.omg.org/spec/BPMN/20100524/MODEL"
    targetNamespace="urn:example:books">
  <process id="return">
    <startEvent id="begin"/><exclusiveGateway id="choice"/>
    <task id="choice_2"/><endEvent id="shelved"/>
    <sequenceFlow id="arrival" sourceRef="begin" targetRef="choice"/>
    <sequenceFlow id="pick" sourceRef="choice" targetRef="choice_2"/>
    <sequenceFlow id="skip" sourceRef="choice" targetRef="shelved"/>
    <sequenceFlow id="done" sourceRef="choice_2" targetRef="shelved"/>
  </process>
</definitions>"""


def checked_net(result):
    assert result.outcome.succeeded, result.reasons
    xml = result.artifact("model.xml").data
    problems, counts = check_structure(xml)
    assert not problems, problems
    net = fromstring(xml).find("net")
    for tag in ("place", "transition"):
        ids = [node.get("id") for node in net.findall(tag)]
        key = tag + "s"
        assert len(ids) == counts[key] == result.data[key] == len(set(ids))
        assert set(ids) == set(result.data["identifiers"][key])
        assert "None" not in ids
    return {p.get("id"): int(p.get("initialMarking")) for p in net.findall("place")}


@pytest.mark.parametrize(
    ("connector", "text", "states", "omitted"),
    [
        ("yawl.spec", SHELVING, 4, "yawl:index"),
        ("cacao.playbook", LOG_REVIEW, 2, f"cacao:{REVIEW}"),
    ],
    ids=["yawl", "cacao"],
)
def test_flow_edges_do_not_make_a_bpmn_process(tmp_path, replay, connector, text, states, omitted):
    path = tmp_path / "input"
    path.write_text(text)
    loaded = import_(connector, path)
    assert loaded.outcome.succeeded
    auto = export("tapaal.net", loaded.cir)
    marking = checked_net(auto)
    assert marking == {f"S{i}": int(i == 0) for i in range(states)}
    assert auto.data["source"] == "model" and not auto.data["queries"]
    assert not any(a.name.endswith(".q") for a in auto.artifacts)
    losses = {item.code: item for item in auto.loss.items}
    assert "LOSS-TAPAAL-PROBABILITIES" in losses
    projection = losses["LOSS-TAPAAL-STATE-MACHINE"]
    assert omitted in projection.scope.split(",")
    assert projection.recoverable_via == "sidecar"
    assert json.loads(auto.artifact("model.cir-sidecar.json").data)["cir"] == loaded.cir.to_dict()
    explicit = export("tapaal.net", loaded.cir, params={"source": "model", "factor": "marking"})
    assert checked_net(explicit) == marking
    assert explicit.artifacts == auto.artifacts and explicit.loss == auto.loss
    for params in (
        {"source": "bpmn"},
        {"deadline": 1},
        {"factor": "absent"},
        {"evaluate_queries": True},
    ):
        rejected = export("tapaal.net", loaded.cir, params=params)
        assert rejected.outcome is Outcome.UNSUPPORTED and not rejected.artifacts
    _, seen = replay
    assert not seen


@pytest.mark.parametrize("profile", ["bpmn.skeleton", "bpmn.reactive", "bpmn.agentic"])
def test_bpmn_keeps_distinct_branches_and_initial_flow(tmp_path, profile):
    path = tmp_path / "return.bpmn"
    path.write_text(BOOK_RETURN)
    loaded = import_("bpmn.process", path, profile=profile)
    assert loaded.outcome.succeeded
    params = {"durations": [{"transition": "choice_2", "min": 1, "max": 2}]}
    auto = export("tapaal.net", loaded.cir, params=params)
    marking = checked_net(auto)
    assert marking == {"arrival": 1, "pick": 0, "skip": 0, "done": 0}
    assert auto.data["source"] == "bpmn" and auto.data["timed_arcs"] == 1
    assert auto.data["identifiers"]["transitions"]["choice_2"] == "bpmn:choice_2"
    assert list(auto.data["identifiers"]["transitions"].values()).count("bpmn:choice") == 2
    explicit = export("tapaal.net", loaded.cir, params={**params, "source": "bpmn"})
    assert explicit.artifacts == auto.artifacts
    assert checked_net(explicit) == marking
    machine = export("tapaal.net", loaded.cir, params={"source": "model"})
    assert sum(checked_net(machine).values()) == 1
    assert machine.data["source"] == "model" and not machine.data["queries"]
    rejected = export("tapaal.net", loaded.cir, params={"source": "bpmn", "factor": "absent"})
    assert rejected.outcome is Outcome.UNSUPPORTED and not rejected.artifacts


@pytest.mark.parametrize(
    "text",
    [
        BOOK_RETURN.replace('id="done"', 'id="arrival"'),
        BOOK_RETURN.replace('id="done"', 'id=" "'),
        BOOK_RETURN.replace('id="done"', ""),
        BOOK_RETURN.replace("startEvent", "task"),
    ],
    ids=["duplicate-flow", "blank-flow", "unnamed-flow", "no-initial-flow"],
)
def test_ambiguous_bpmn_workflow_does_not_produce_a_net(tmp_path, text):
    path = tmp_path / "ambiguous.bpmn"
    path.write_text(text)
    loaded = import_("bpmn.process", path)
    assert loaded.outcome.succeeded
    for source in ("auto", "bpmn"):
        rejected = export("tapaal.net", loaded.cir, params={"source": source})
        assert rejected.outcome is Outcome.UNSUPPORTED and not rejected.artifacts
        assert "BPMN" in rejected.reasons[0]


def test_native_pnml_and_explicit_model_have_different_completion_semantics():
    native = export("tapaal.net", PARCEL)
    assert checked_net(native) == {"pending": 1, "delivered": 0}
    assert native.data["source"] == "pnml" and native.data["queries"][0]["name"] == "completion"
    machine = export("tapaal.net", PARCEL, params={"source": "model"})
    assert checked_net(machine) == {"S0": 1}
    assert machine.data["source"] == "model" and not machine.data["queries"]
    for params in (
        {"source": "bpmn"},
        {"factor": "absent"},
        {"source": "model", "factor": "absent"},
        {"source": "model", "deadline": 2},
    ):
        rejected = export("tapaal.net", PARCEL, params=params)
        assert rejected.outcome is Outcome.UNSUPPORTED and not rejected.artifacts


def test_inconsistent_cir_does_not_publish_invalid_xml(replay):
    loaded = import_("pnml.petri", PARCEL.path)
    loaded.cir.nodes["pnml:pending"].attrs["initial_marking"] = -1
    for evaluate in (False, True):
        rejected = export("tapaal.net", loaded.cir, params={"evaluate_queries": evaluate})
        assert rejected.outcome is Outcome.FAILED and not rejected.artifacts
        assert any(d.code == "GC-TAPAAL-005" for d in rejected.diagnostics)
    _, seen = replay
    assert not seen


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
        assert checked_net(checked) == checked_net(plain)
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
