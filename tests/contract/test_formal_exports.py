# SPDX-FileCopyrightText: 2026 Active Inference Institute
# SPDX-License-Identifier: Apache-2.0
"""Run public models through the formal exporters and check the delivered artifacts."""

import base64
import io
import json
from pathlib import Path
from zipfile import ZipFile

import pytest

from gnn_connector import admit, export, import_, load_model, validate_target
from gnn_connector.cir.graph import CIRGraph
from gnn_connector.connectors.jani.model import MAP_KEY
from gnn_connector.connectors.prism.model import MAP_PREFIX
from gnn_connector.connectors.storm.connector import _read_artifact
from gnn_connector.connectors.storm.output import parse_output
from gnn_connector.core.hashing import sha256_bytes
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import Artifact, OperationResult
from gnn_connector.core.sources import Options
from gnn_connector.gnn_bridge.reader import gnn_identity, locate_interpreter
from gnn_connector.interfaces import api, cli, mcp_server
from gnn_connector.runtime import tools
from gnn_connector.runtime.lease import LeaseRecord

ROOT = Path(__file__).resolve().parents[2]
VEHICLE = ROOT / "examples/sysml/vehicle.sysml"
PROCESS = ROOT / "examples/bpmn/order_to_cash.bpmn"
BANDIT = ROOT / "examples/models/two_armed_bandit.gnn.md"


@pytest.fixture(scope="module")
def vehicle() -> CIRGraph:
    result = import_("sysml.v2.text", VEHICLE)
    assert result.outcome.succeeded and result.cir is not None
    return result.cir


@pytest.fixture(scope="module")
def bandit() -> CIRGraph:
    reader = locate_interpreter(ROOT)
    pin = json.loads((ROOT / ".github/gnn-pin.json").read_text())
    if reader is None or (gnn_identity(reader.python) or {}).get("commit") != pin["commit"]:
        pytest.skip("requires the pinned reader from ./run.sh gnn-env")
    result = load_model(BANDIT)
    assert result.outcome.succeeded and result.cir is not None
    return result.cir


@pytest.mark.parametrize("connector", ["prism.export", "jani.model"])
def test_storm_reads_reordered_action_maps_and_checks_digits(vehicle, connector):
    exported = export(connector, vehicle)
    assert exported.outcome.succeeded
    text = exported.artifacts[0].data.decode()
    if connector == "jani.model":
        # JSON object order can change when a consumer formats an artifact.
        text = json.dumps(json.loads(text), sort_keys=True)
        checked = validate_target(connector, Artifact("vehicle.jani", "application/json", text))
        assert checked.outcome is Outcome.OK
        assert checked.data["comparison"]["rows"] == 28
    view, _, _, _ = _read_artifact(text)
    assert view.action_digits("u_Start") == (0,)
    assert view.action_digits("u_Accelerate") == (2,)

    if connector == "jani.model":
        document = json.loads(text)
        document[MAP_KEY]["actions"]["u_Start"] = [2]
        changed = json.dumps(document)
    else:
        line = next(s for s in text.splitlines() if s.startswith(MAP_PREFIX))
        header = json.loads(line.removeprefix(MAP_PREFIX))
        header["actions"]["u_Start"] = [2]
        changed = text.replace(line, MAP_PREFIX + json.dumps(header))
    with pytest.raises(ValueError, match="action"):
        _read_artifact(changed)
    with pytest.raises(ValueError, match="action"):
        view.check_action_map({**view.action_map(), "u_Start": [False]})


def test_missing_prism_reports_the_supported_executable_override(vehicle, monkeypatch):
    monkeypatch.setenv("GNN_CONNECTOR_PRISM", "none")
    result = export("prism.export", vehicle)
    assert result.outcome.succeeded
    checked = validate_target("prism.export", result.artifact("model.prism"))
    assert checked.outcome is Outcome.UNAVAILABLE
    assert "GNN_CONNECTOR_PRISM" in checked.reasons[0] and "tool-env" not in checked.reasons[0]


def test_storm_admission_distinguishes_an_unsupported_format_from_missing_tools(monkeypatch):
    monkeypatch.setenv("GNN_CONNECTOR_STORM", "none")
    monkeypatch.setenv("GNN_CONNECTOR_STORM_POMDP", "none")
    bad = {"format": "jani", "model_type": "pomdp"}
    assert admit("storm.check", "export", params=bad).outcome is Outcome.UNSUPPORTED
    assert export("storm.check", BANDIT, params=bad).outcome is Outcome.UNSUPPORTED
    missing = export("storm.check", BANDIT)
    assert missing.outcome is Outcome.UNAVAILABLE and not missing.inputs and not missing.artifacts
    belief = admit("storm.check", "export", params={"model_type": "pomdp"})
    assert belief.outcome is Outcome.UNAVAILABLE and "storm-pomdp" in belief.reasons[0]


@pytest.mark.gnn
@pytest.mark.parametrize(
    "output",
    [
        "",
        "Result: 1/2",
        "Result: 1/2\nResult: [broken] ",
        "Result: 0.5\nResult till abort: 0.3",
        "Result: 1/2\nResult: missing",
        "Result: 1/2\nResult: [3/4, 1/2]",
        "Result: 1/2\nResult: inf",
        "Result: 1/2\nResult: 0.5. Solution bounds: [bad]",
        "Result: 1/2\nResult: . Solution bounds: [1/2, 3/4]",
        "Result: 1/2\nResult: [1/0, 3/4]",
        'Model checking property "pref_o_bounded": Pmax ...\nResult: 0.5\nResult: 0.75',
    ],
)
def test_storm_incomplete_results_cannot_attest_properties(bandit, monkeypatch, output):
    """Simulated stdout tests parsing only. No Storm executable runs."""
    model = export("jani.model", bandit).artifact("model.jani")
    assert len(json.loads(model.data)["properties"]) == 2
    lease = LeaseRecord(["storm"], None, 0, 0, None, None, False, stdout=output.encode())
    monkeypatch.setattr(tools, "run", lambda *a, **kw: tools.ToolRun("storm", (), None, lease))
    checked = api.get("storm.check").validate_target(model)
    assert checked.outcome is Outcome.FAILED
    assert "annotations" not in checked.data
    assert any(d.code == "GC-STORM-004" for d in checked.diagnostics)


def test_storm_bounds_do_not_invent_a_midpoint_for_a_one_sided_result():
    results, errors = parse_output("Result: [1/4, 3/4] (width=0.5)\nResult: ≥ 1/4\nResult: ≤ 3/4")
    assert not errors
    assert [r.value for r in results] == [0.5, None, None]
    assert [r.bounds for r in results] == [(0.25, 0.75), (0.25, None), (None, 0.75)]
    exact, errors = parse_output(
        "Result (for initial states): 1/2 (approx. 0.5). Exact solution.\n"
        "Result: 0.5. Solution bounds: [0.25, 0.75]"
    )
    assert not errors and [r.value for r in exact] == [0.5, 0.5]
    assert exact[1].bounds == (0.25, 0.75)


def test_storm_rejects_malformed_jani_properties_before_launch(monkeypatch):
    monkeypatch.setattr(tools, "run", lambda *a, **kw: pytest.fail("unexpected tool call"))
    data = json.dumps({"jani-version": 1, "properties": ["unnamed"]})
    checked = api.get("storm.check").validate_target(Artifact("bad.jani", "application/json", data))
    assert checked.outcome is Outcome.FAILED and "properties" in checked.reasons[0]


@pytest.mark.gnn
@pytest.mark.parametrize(
    ("status", "entry", "expected"),
    [
        (0, {"s": {"s": 0, "start": 1}, "c": [{"labels": ["u_0"]}]}, None),
        (1, {"s": {"s": 0, "start": 1}, "c": [{"labels": ["u_0"]}]}, "GC-STORM-006"),
        (0, {"s": {}, "c": [{"labels": ["u_0"]}]}, "GC-STORM-005"),
        (0, {"s": {"s": 0, "start": 1}, "c": [None]}, "GC-STORM-005"),
        (0, {"s": {"s": 0, "start": 1}, "c": [{"labels": ["u_0"], "prob": 2}]}, "GC-STORM-005"),
    ],
)
def test_storm_only_attaches_usable_schedulers(bandit, monkeypatch, status, entry, expected):
    def run(tool, args, **kw):
        scheduler = "--exportscheduler" in args
        files = {"scheduler.json": json.dumps([entry]).encode()} if scheduler else {}
        output = b"Result: 1\n" * (1 if scheduler else 3)
        lease = LeaseRecord(
            [tool], None, status if scheduler else 0, 0, None, None, False, stdout=output
        )
        return tools.ToolRun(tool, tuple(args), None, lease, files)

    monkeypatch.setattr(tools, "run", run)
    model = export("prism.export", bandit).artifact("model.prism")
    result = api.get("storm.check").validate_target(model)
    assert result.outcome.succeeded
    kinds = [a["kind"] for a in result.data["annotations"]["annotations"]]
    assert kinds.count("value") == 3
    assert kinds.count("strategy") == (1 if expected is None else 0)
    assert [d.code for d in result.diagnostics] == ([] if expected is None else [expected])


@pytest.mark.gnn
def test_storm_export_records_its_own_fidelity_and_values(bandit, monkeypatch):
    """A synthetic two-result transcript for the bandit's JANI properties."""
    output = b"Result (for initial states): 3/4\nResult (for initial states): 0.5\n"
    lease = LeaseRecord(["storm"], None, 0, 0, None, None, False, stdout=output)
    monkeypatch.setattr(tools, "run", lambda *a, **kw: tools.ToolRun("storm", (), None, lease))
    opts = Options(params={"format": "jani"})
    result = api.get("storm.check").export(bandit, opts)
    assert result.outcome.succeeded
    assert result.loss.to_dict()["claimed_level"] == "L0"
    assert [r["value"] for r in result.data["storm"]["results"]] == [0.75, 0.5]
    assert len(result.data["storm"]["annotations"]["annotations"]) == 2


@pytest.fixture(scope="module")
def rodin(vehicle) -> OperationResult:
    result = export("eventb.machine", vehicle)
    assert result.outcome is Outcome.OK_WITH_WARNINGS
    assert {i.code for i in result.loss.items} == {
        "LOSS-LTS-PROBABILITIES",
        "LOSS-NOT-IN-VIEW",
        "LOSS-EVENTB-REFINEMENT",
    }
    return result


def test_eventb_vehicle_refinement(rodin):
    archive = rodin.artifact("VehicleExample.zip")
    checked = validate_target("eventb.machine", archive)
    assert checked.outcome is Outcome.OK
    assert checked.data["structure"]["machines"] == {
        "M0": {"variables": 1, "events": 8, "refines": None},
        "M1": {"variables": 2, "events": 8, "refines": "M0"},
    }
    for name in ("C0.buc", "M0.bum", "M1.bum"):
        assert validate_target("eventb.machine", rodin.artifact(name)).outcome is Outcome.OK
    mislabeled = Artifact("delivery.zip", "application/zip", rodin.artifact("C0.buc").data)
    assert validate_target("eventb.machine", mislabeled).outcome is Outcome.FAILED


@pytest.mark.gnn
def test_bandit_gallery_measures_transitions_and_loss_separately(bandit):
    from scripts.connector_gallery import measure

    gallery = measure(gnn=True)
    assert (
        gallery["reader"]["commit"]
        == json.loads((ROOT / ".github/gnn-pin.json").read_text())["commit"]
    )
    case = gallery["roundtrips"]["jani.model"]
    assert case["level"] == "L2" and case["pass"] and case["differences"] == []
    emitted, imported = case["stages"]
    assert emitted["operation"] == "export" and "LOSS-JANI-OBSERVATION" in emitted["loss_codes"]
    assert imported["operation"] == "import" and imported["loss_codes"] == [
        "LOSS-JANI-NOT-IMPORTED"
    ]
    check = gallery["targets"]["jani.model"]
    assert check["input"] == emitted["artifacts"]
    assert check["comparison"] == {
        "equal": True,
        "exact": True,
        "mismatches": [],
        "rows": 13,
        "states": 7,
    }


@pytest.mark.parametrize(
    "members",
    [
        {},
        {"C0.buc": "C0.buc", "M1.bum": "M1.bum"},
        {"C0.buc": "C0.buc", "M0.buc": "M0.bum"},
        {"C0.buc": "C0.buc", "M0.bum": "M0.bum", "other/M0.bum": "M0.bum"},
        {"other/C0.buc": "C0.buc", "M0.bum": "M0.bum"},
    ],
)
def test_eventb_rejects_inconsistent_project_archives(rodin, members):
    data = io.BytesIO()
    with ZipFile(data, "w") as bundle:
        bundle.writestr("vehicle/.project", "<projectDescription/>")
        for target, original in members.items():
            bundle.writestr("vehicle/" + target, rodin.artifact(original).data)
    checked = validate_target(
        "eventb.machine", Artifact("vehicle.zip", "application/zip", data.getvalue())
    )
    assert checked.outcome is Outcome.FAILED and checked.diagnostics


def test_eventb_cli_writes_the_requested_zip_and_its_siblings(tmp_path, capsys):
    target = tmp_path / "delivery.zip"
    assert (
        cli.main(
            [
                "export",
                "eventb.machine",
                str(VEHICLE),
                "--model-from",
                "sysml.v2.text",
                "--out",
                str(target),
            ]
        )
        == 2
    )
    report = json.loads(capsys.readouterr().out)
    for artifact in report["artifacts"]:
        path = target if artifact["name"].endswith(".zip") else tmp_path / artifact["name"]
        assert sha256_bytes(path.read_bytes()) == artifact["hash"]
    assert cli.main(["validate-target", "eventb.machine", str(target)]) == 0
    assert "M1" in json.loads(capsys.readouterr().out)["data"]["structure"]["machines"]


def test_cli_avoids_ambiguous_machines_and_implicit_sidecars(tmp_path, rodin):
    with pytest.raises(ValueError, match=r"M0\.bum.*M1\.bum"):
        cli._write(rodin, str(tmp_path / "custom.bum"))
    assert not list(tmp_path.iterdir())
    cli._write(rodin, str(tmp_path / "M1.bum"))
    assert (tmp_path / "M1.bum").read_bytes() == rodin.artifact("M1.bum").data
    cli._write(rodin, str(tmp_path / "custom.json"))
    assert (tmp_path / "custom.json").read_bytes() == rodin.artifacts[0].data
    assert (tmp_path / "model.cir-sidecar.json").read_bytes() == rodin.artifacts[-1].data


@pytest.mark.gnn
def test_eventb_mcp_export_recovers_every_advertised_byte(bandit):
    result = mcp_server.gc_export("eventb.machine", str(BANDIT))
    assert result["outcome"] == "ok_with_warnings"
    assert "Two_Armed_Bandit.zip" not in result["artifacts_text"]
    for item in result["artifacts"]:
        name = item["name"]
        if name.endswith(".zip"):
            data = base64.b64decode(result["artifacts_base64"][name], validate=True)
        else:
            data = result["artifacts_text"][name].encode()
        assert sha256_bytes(data) == item["hash"]


def test_tapaal_process_duration_deadline_and_query_scope(tmp_path):
    loaded = import_("bpmn.process", PROCESS)
    result = export("tapaal.net", loaded.cir)
    assert {item.code for item in result.loss.items} == {
        "LOSS-TAPAAL-PROBABILITIES",
        "LOSS-TAPAAL-UNTIMED",
    }
    params = {"deadline": 48, "durations": [{"transition": "Timer_restock", "min": 1, "max": 3}]}
    timed = export("tapaal.net", loaded.cir, params=params)
    assert timed.outcome is Outcome.OK
    assert [item.code for item in timed.loss.items] == ["LOSS-TAPAAL-PROBABILITIES"]
    checked = validate_target("tapaal.net", timed.artifact("model.xml"))
    assert checked.outcome is Outcome.UNAVAILABLE
    assert checked.data["structure"]["timed_arcs"] == 2
    assert checked.data["structure"]["invariants"] == 1
    immediate = export("tapaal.net", loaded.cir, params={"deadline": 0})
    assert immediate.data["timed_arcs"] == 1
    net = immediate.artifact("model.xml").data.replace(b"[0,inf)", b"[0, inf)")
    assert b"(0,inf)" in net
    structure = validate_target("tapaal.net", Artifact("model.xml", "application/xml", net))
    assert structure.data["structure"]["timed_arcs"] == 1
    for name in ("completion.q", "deadline.q"):
        query = timed.artifact(name)
        assert query.data.startswith(b"EF (")
        path = tmp_path / name
        path.write_bytes(query.data)
        for source in (query, path):
            check = validate_target("tapaal.net", source)
            assert check.outcome is Outcome.UNAVAILABLE and "structure" not in check.data


def test_tapaal_does_not_promise_completion_for_state_machines(vehicle):
    plain = export("tapaal.net", vehicle)
    assert plain.outcome.succeeded and not plain.data["queries"]
    result = export("tapaal.net", vehicle, params={"deadline": 0})
    assert result.outcome is Outcome.UNSUPPORTED and not result.artifacts


def test_tapaal_empty_document_is_not_a_checked_export():
    empty = Artifact("model.xml", "application/xml", "<pnml><net/></pnml>")
    checked = validate_target("tapaal.net", empty)
    assert checked.outcome is Outcome.FAILED and not checked.data["structure_valid"]


@pytest.mark.parametrize("change", ["duplicate-place", "duplicate-transition", "empty-interval"])
def test_tapaal_rejects_invalid_structure(vehicle, change):
    xml = export("tapaal.net", vehicle).artifact("model.xml").data.decode()
    if change == "empty-interval":
        xml = xml.replace("[0,inf)", "(1,1]", 1)
    else:
        tag = change.removeprefix("duplicate-")
        element = next(line for line in xml.splitlines() if f"<{tag} " in line)
        xml = xml.replace(element, element + element)
    checked = validate_target("tapaal.net", Artifact("model.xml", "application/xml", xml))
    assert checked.outcome is Outcome.FAILED and checked.diagnostics
