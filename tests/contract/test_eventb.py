# SPDX-FileCopyrightText: 2026 Active Inference Institute
# SPDX-License-Identifier: Apache-2.0
"""The Event-B structural contract and optional headless Rodin controls."""

import io
import json
import os
import sys
import xml.etree.ElementTree as ET
from copy import deepcopy
from pathlib import Path
from zipfile import ZipFile

import pytest
from defusedxml.ElementTree import fromstring
from scripts import check_eventb as rodin

from gnn_connector import export, import_, validate_target
from gnn_connector.connectors.eventb_machine import CORE, archive
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import Artifact
from gnn_connector.runtime.lease import LeaseRecord
from gnn_connector.runtime.tools import DISABLED

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def vehicle():
    model = import_("sysml.v2.text", ROOT / "examples/sysml/vehicle.sysml")
    result = export("eventb.machine", model.cir)
    assert result.outcome.succeeded
    return result


@pytest.mark.parametrize(
    "change,code",
    [
        ("duplicate-assignment", "GC-EVENTB-008"),
        ("duplicate-variable", "GC-EVENTB-006"),
        ("empty-assignment", "GC-EVENTB-008"),
        ("uninitialised", "GC-EVENTB-008"),
        ("empty-label", "GC-EVENTB-005"),
        ("empty-name", "GC-EVENTB-004"),
        ("bare-action", "GC-EVENTB-003"),
        ("no-parent", "GC-EVENTB-010"),
    ],
)
def test_reject_incomplete_machine(vehicle, change, code):
    machine = fromstring(vehicle.artifact("M0.bum").data)
    init = machine.find(CORE + "event")
    action = init.find(CORE + "action")
    variable = machine.find(CORE + "variable")
    name = variable.get(CORE + "identifier")
    if change == "duplicate-assignment":
        other = deepcopy(action)
        other.set("name", "other")
        other.set(CORE + "label", "other")
        init.append(other)
    elif change == "duplicate-variable":
        other = deepcopy(variable)
        other.set("name", "other")
        machine.append(other)
    elif change == "empty-assignment":
        action.set(CORE + "assignment", f"{name} ≔ ")
    elif change == "uninitialised":
        init.remove(action)
    elif change == "empty-label":
        action.set(CORE + "label", " ")
    elif change == "empty-name":
        variable.set("name", "")
    elif change == "bare-action":
        action.tag = "action"
    elif change == "no-parent":
        event = machine.findall(CORE + "event")[1]
        link = ET.SubElement(event, CORE + "refinesEvent", name="ref")
        link.set(CORE + "target", event.get(CORE + "label"))
    result = validate_target(
        "eventb.machine", Artifact("M0.bum", "application/xml", ET.tostring(machine))
    )
    assert result.outcome is Outcome.FAILED
    assert code in {diagnostic.code for diagnostic in result.diagnostics}


def test_refinement_cannot_be_its_own_parent(vehicle):
    files = {name: vehicle.artifact(name).data.decode() for name in ["C0.buc", "M0.bum", "M1.bum"]}
    files["M1.bum"] = files["M1.bum"].replace('target="M0"', 'target="M1"')
    bundle = Artifact("cycle.zip", "application/zip", archive("Cycle", files))
    result = validate_target("eventb.machine", bundle)
    assert result.outcome is Outcome.FAILED
    assert any(d.code == "GC-EVENTB-010" for d in result.diagnostics)


def test_xml_structure_cannot_establish_feasibility(vehicle):
    machine = fromstring(vehicle.artifact("M0.bum").data)
    action = machine.findall(CORE + "event")[1].find(CORE + "action")
    action.set(CORE + "assignment", "VehicleStates :∈ ∅")
    checked = validate_target(
        "eventb.machine", Artifact("M0.bum", "application/xml", ET.tostring(machine))
    )
    assert checked.outcome is Outcome.OK
    assert checked.data["tool"].startswith("none: structural checks only")
    assert not checked.tools and "proofs" not in checked.data


def test_exported_control_preserves_support_and_separates_probabilities():
    artifact, expected = rodin.example("toggle")
    assert set(expected) == {"M0", "C0"}
    with ZipFile(io.BytesIO(artifact.data)) as bundle:
        context = bundle.read("Toggle/C0.buc").decode()
        machine = bundle.read("Toggle/M0.bum").decode()
    assert "T_s_0 = {idle ↦ busy, busy ↦ idle}" in context
    assert "s :∈ {idle, busy}" in machine
    assert "s :∈ T_s_0[{s}]" in machine
    assert "0.5" not in context + machine
    assert artifact.data == rodin.example("toggle")[0].data


HEADER = "runtime\t3.10.0.202607010932-881664d81\t3.8.0.202607010932-881664d81\t21"
COMPONENTS = "component\tC0\t0\t0\ncomponent\tM0\t1\t1"
ROW = "po\tM0\tstep/act1/FIS\tdischarged\t0\t1000\t1000"


@pytest.mark.parametrize(
    "text",
    [
        "",
        "exit 0",
        f"{HEADER}\n{COMPONENTS}\n{ROW}",
        f"{HEADER}\n{COMPONENTS}\nend",
        f"{HEADER}\n{COMPONENTS}\n{ROW}\n{ROW}\nend",
        f"{HEADER}\n{COMPONENTS}\n{ROW[:-4]}0\nend",
        f"{HEADER}\n{COMPONENTS}\n{ROW.replace('1000', '500')}\nend",
        f"{HEADER}\n{COMPONENTS}\n{ROW.replace('discharged', 'open')}\nend",
        f"{HEADER}\n{COMPONENTS}\n{ROW.replace('step', 'stop')}\nend",
        f"{HEADER}\n{COMPONENTS[:-1]}0\n{ROW}\nend",
        f"{HEADER}\n{COMPONENTS}\nproblem\ttype-error\n{ROW}\nend",
        f"{HEADER}\n{COMPONENTS}\n{ROW}\nunknown\nend",
        f"{HEADER.replace('3.10.', '3.9.')}\n{COMPONENTS}\n{ROW}\nend",
    ],
)
def test_reject_incomplete_or_inconsistent_native_evidence(text):
    with pytest.raises(ValueError):
        rodin.parse_report(text, {"C0": set(), "M0": {"step/act1/FIS"}})


def test_missing_rodin_installation(tmp_path):
    with pytest.raises(ValueError, match="Rodin installation"):
        rodin.measure(tmp_path, "toggle")


@pytest.mark.parametrize("exit_code,truncated", [(0, False), (1, False), (0, True)])
def test_successful_process_alone_is_insufficient(tmp_path, monkeypatch, exit_code, truncated):
    (tmp_path / "plugins").mkdir()
    (tmp_path / "plugins/org.eclipse.equinox.launcher_test.jar").touch()
    bundles = tmp_path / "configuration" / rodin.BUNDLES
    bundles.parent.mkdir(parents=True)
    bundles.touch()
    (tmp_path / "configuration/config.ini").touch()
    monkeypatch.setenv("JAVA_HOME", str(tmp_path))
    record = LeaseRecord(["java"], None, exit_code, 0, None, None, False, truncated=truncated)
    monkeypatch.setattr(rodin, "run_lease", lambda *a, **kw: record)
    with pytest.raises(ValueError, match=r"no obligation report|failed"):
        rodin.measure(tmp_path, "toggle")


@pytest.fixture(scope="module")
def installation():
    path = os.environ.get("GNN_CONNECTOR_RODIN", "")
    if path.lower() in DISABLED:
        pytest.skip("set GNN_CONNECTOR_RODIN to a separate Rodin 3.10 installation")
    return Path(path)


@pytest.mark.live
@pytest.mark.parametrize("case,count", [("toggle", 2), ("vehicle", 14)])
def test_live_rodin_rebuilds_every_expected_proof(installation, case, count):
    report = rodin.measure(installation, case)
    artifact, expected = rodin.example(case)
    assert report["project_hash"] == artifact.hash
    assert report["generated"] == report["discharged"] == count
    assert report["by_default_prover"] == (1 if case == "toggle" else 0)
    assert report["by_default_prover"] + report["by_support_tactics"] == count
    assert len(report["engine_hashes"]) == 3
    assert report["failed"] == report["open"] == 0 and not report["problems"]
    assert set(report["obligations"]) == {
        f"{machine}/{name}" for machine, names in expected.items() for name in names
    }
    for row in report["obligations"].values():
        assert row["status"] == "discharged"
        assert row["replay_confidence"] == row["saved_confidence"] == 1000


@pytest.mark.live
@pytest.mark.parametrize("case,count,automatic", [("toggle", 2, 1), ("vehicle", 14, 0)])
def test_live_default_auto_prover_leaves_goals_open(
    installation, case, count, automatic, monkeypatch, capsys
):
    monkeypatch.setattr(sys, "argv", ["check_eventb.py", "--case", case, "--auto-only"])
    assert rodin.main() == 1
    data = json.loads(capsys.readouterr().out)
    assert data["generated"] == count and data["open"] == count - automatic
    assert data["project_hash"] == rodin.example(case)[0].hash
    assert data["failed"] == 0 and data["auto_only"]
    assert data["by_default_prover"] == data["discharged"] == automatic
    assert data["by_support_tactics"] == 0
    assert all(
        p["status"] == "open" for k, p in data["obligations"].items() if "INITIALISATION" not in k
    )


@pytest.mark.live
@pytest.mark.parametrize("replacement", ["∅", "missing[{s}]"])
def test_live_open_goal_and_static_error_are_distinct(installation, monkeypatch, replacement):
    artifact, expected = rodin.example("toggle")
    with ZipFile(io.BytesIO(artifact.data)) as bundle:
        files = {Path(f).name: bundle.read(f).decode() for f in bundle.namelist()}
    files["M0.bum"] = files["M0.bum"].replace("T_s_0[{s}]", replacement)
    invalid = Artifact("Toggle.zip", "application/zip", archive("Toggle", files))
    assert invalid.hash != artifact.hash
    assert validate_target("eventb.machine", invalid).outcome is Outcome.OK
    monkeypatch.setattr(rodin, "example", lambda _: (invalid, expected))
    report = rodin.measure(installation, "toggle")
    assert report["project_hash"] == invalid.hash
    if replacement == "∅":
        assert report["generated"] == 2 and report["discharged"] == report["open"] == 1
        assert not report["problems"] and report["failed"] == 0
        assert report["obligations"]["M0/step/act1/FIS"]["status"] == "open"
    else:
        assert "org.eventb.core.UndeclaredFreeIdentifierError" in report["problems"]
        assert report["generated"] == report["failed"] > 0
        assert report["discharged"] == report["open"] == 0
