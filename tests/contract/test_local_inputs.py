# SPDX-FileCopyrightText: 2026 Active Inference Institute
# SPDX-License-Identifier: Apache-2.0
"""Small, original file inputs for the local Modelica, OPC UA and Darwin Core contracts."""

import json
import math
import os
import sys
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import pytest

from gnn_connector import import_, ingest
from gnn_connector.core.outcomes import Outcome
from gnn_connector.runtime import tools
from gnn_connector.runtime.lease import LeaseRecord

TANK = (Path(__file__).resolve().parents[2] / "examples/modelica/Tank.mo").read_text()
DUMP = """model linearized_model "Tank"
 parameter Integer n = 1;
 parameter Integer m = 1;
 parameter Integer p = 1;
 parameter Real x0[n] = zeros(n);
 parameter Real u0[m] = {0};
 parameter Real A[n,n] = [-1];
 parameter Real B[n,m] = [2];
 parameter Real C[p,n] = [1];
 parameter Real D[p,m] = [0.5];
 Real 'x_depth' = x[1];
 Real 'u_inflow' = u[1];
 Real 'y_level' = y[1];
equation
 der(x) = A * x + B * u;
 y = C * x + D * u;
end linearized_model;
"""


def test_modelica_structure_and_sampled_dynamics_are_distinct(tmp_path, monkeypatch):
    monkeypatch.setenv("GNN_CONNECTOR_MODELICA", "none")
    path = tmp_path / "Tank.mo"
    path.write_text(TANK)
    missing = import_("modelica.linearize", path)
    assert missing.outcome is Outcome.UNAVAILABLE and missing.cir is None
    assert missing.data["structure"]["states"] == ["depth"]
    schema = import_("modelica.linearize", path, params={"structure_only": True})
    assert schema.outcome is Outcome.OK_WITH_WARNINGS and "d:F" not in schema.cir.nodes
    assert [i.code for i in schema.loss.items] == ["LOSS-MODELICA-EQUATIONS"]

    path.write_text(DUMP)
    result = import_("modelica.linearize", path, params={"dt": 0.25})
    assert result.outcome is Outcome.OK_WITH_WARNINGS
    assert result.data["source"] == "openmodelica-dump" and not result.tools
    assert result.data["dump_hash"] == "sha256:" + sha256(path.read_bytes()).hexdigest()
    assert result.data["states"] == ["depth"]
    nodes = result.cir.nodes
    assert nodes["d:F"].get("values")[0][0] == pytest.approx(math.exp(-0.25))
    assert nodes["d:G"].get("values")[0][0] == pytest.approx(2 * (1 - math.exp(-0.25)))
    assert nodes["d:H"].get("values") == [[1.0]]
    assert {i.code for i in result.loss.items} == {
        "LOSS-LIN-FEEDTHROUGH-DROPPED",
        "LOSS-LIN-NOISE-ASSUMED",
        "LOSS-LIN-VALIDITY-UNMEASURED",
        "LOSS-MODELICA-DRIFT",
        "LOSS-MODELICA-OUTPUT-OFFSET-ASSUMED",
    }


def test_modelica_driver_captures_and_imports_the_requested_dump(tmp_path, monkeypatch):
    """Only simulate the process. The driver, output collection and importer are real."""
    model = tmp_path / "Tank.mo"
    model.write_text(TANK)
    monkeypatch.setenv("GNN_CONNECTOR_MODELICA", sys.executable)

    def replay(call):
        assert call.tool == "modelica"
        if call.purpose == "identity":
            return LeaseRecord(list(call.argv), None, 1, 0, None, None, False)
        assert call.argv[1:] == ("linearize.mos",)
        assert (call.cwd / "model.mo").read_text() == TANK
        assert "linearize(Tank, stopTime=0.0);" in (call.cwd / "linearize.mos").read_text()
        assert call.outputs == ("linearized_model.mo",)
        (call.cwd / "linearized_model.mo").write_bytes(DUMP.encode())
        return LeaseRecord(list(call.argv), None, 0, 0, None, None, False)

    monkeypatch.setattr(tools, "execute", replay)
    result = import_("modelica.linearize", model, params={"dt": 0.25})
    assert result.outcome is Outcome.OK_WITH_WARNINGS
    assert result.data["source"] == "openmodelica-run"
    assert not result.data["tool"]["matches_pin"]
    assert result.data["dump_hash"] == "sha256:" + sha256(DUMP.encode()).hexdigest()
    assert result.cir.nodes["d:F"].get("values")[0][0] == pytest.approx(math.exp(-0.25))
    assert result.cir.nodes["d:G"].get("values")[0][0] == pytest.approx(2 * (1 - math.exp(-0.25)))


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("zeros(n)", "zeros(3)"),
        ("[-1]", "zeros(n,9)"),
        ("[2]", "zeros(n,unknown)"),
    ],
)
def test_modelica_dump_cannot_silently_reshape_zeros(tmp_path, old, new):
    path = tmp_path / "linearized_model.mo"
    path.write_text(DUMP.replace(old, new))
    result = import_("modelica.linearize", path)
    assert result.outcome is Outcome.FAILED and result.cir is None
    assert result.diagnostics[0].code == "GC-MODELICA-002"


@pytest.mark.parametrize(("status", "data"), [(1, DUMP.encode()), (0, b"\xff")])
def test_modelica_rejects_failed_or_corrupt_compiler_output(tmp_path, monkeypatch, status, data):
    path = tmp_path / "Tank.mo"
    path.write_text(TANK)
    lease = LeaseRecord(["omc"], None, status, 0, None, None, False)
    run = tools.ToolRun("modelica", (), None, lease, {"linearized_model.mo": data})
    monkeypatch.setattr(tools, "run", lambda *a, **kw: run)
    result = import_("modelica.linearize", path)
    assert result.outcome is Outcome.FAILED and result.cir is None
    assert result.diagnostics[0].code == "GC-MODELICA-004"


NODESET = """<UANodeSet xmlns="http://opcfoundation.org/UA/2011/03/UANodeSet.xsd"
    xmlns:uax="http://opcfoundation.org/UA/2008/02/Types.xsd">
  <NamespaceUris><Uri>urn:example:tank</Uri></NamespaceUris>
  <UAObject NodeId="ns=1;i=100" BrowseName="1:Tank">
    <DisplayName>Tank</DisplayName>
    <References>
      <Reference ReferenceType="i=35" IsForward="false">i=85</Reference>
      <Reference ReferenceType="i=40">i=58</Reference>
    </References>
  </UAObject>
  <UAVariable NodeId="ns=1;i=101" BrowseName="1:Full" DataType="i=1" ValueRank="-1" AccessLevel="1">
    <DisplayName>Full</DisplayName>
    <References>
      <Reference ReferenceType="i=47" IsForward="false">ns=1;i=100</Reference>
      <Reference ReferenceType="i=40">i=63</Reference>
    </References>
    <Value><uax:Boolean>true</uax:Boolean></Value>
  </UAVariable>
</UANodeSet>"""


def test_nodeset_boolean_forms_keep_the_owner_and_value_without_a_server(tmp_path, monkeypatch):
    monkeypatch.setenv("GNN_CONNECTOR_OPCUA", "none")
    path = tmp_path / "sample.xml"
    array = '<UAVariable NodeId="ns=1;i=102" BrowseName="1:History" DataType="i=1" ValueRank="1"/>'
    data = NODESET.replace("</UANodeSet>", array + "</UANodeSet>")
    for text in (data, data.replace('"false"', '"0"').replace(">true<", ">1<")):
        path.write_text(text)
        result = import_("opcua.nodeset", path)
        assert result.outcome is Outcome.OK_WITH_WARNINGS
        assert result.cir.nodes["v:Tank_Full"].get("value") is True
        assert [i.code for i in result.loss.items] == ["LOSS-OPCUA-ARRAY"]
        assert result.data["observations"] == 1
    assert ingest("opcua.nodeset", path).outcome is Outcome.UNAVAILABLE
    path.write_text(NODESET.replace('ValueRank="-1"', 'ValueRank="1"'))
    assert import_("opcua.nodeset", path).outcome is Outcome.UNSUPPORTED


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ('ValueRank="-1"', 'ValueRank="scalar"'),
        ('AccessLevel="1"', 'AccessLevel="read"'),
        (">true<", ">missing<"),
        ('IsForward="false"', 'IsForward="maybe"'),
    ],
)
def test_nodeset_invalid_values_are_diagnostics(tmp_path, old, new):
    path = tmp_path / "sample.xml"
    path.write_text(NODESET.replace(old, new))
    result = import_("opcua.nodeset", path)
    assert result.outcome is Outcome.FAILED and result.cir is None
    assert result.diagnostics[0].code == "GC-OPCUA-003"


@pytest.mark.opcua
def test_opcua_local_sample_roundtrip(tmp_path):
    """Opt-in, using only the existing leased loopback server."""
    if os.environ.get("GNN_CONNECTOR_OPCUA", "").lower() in tools.DISABLED:
        pytest.skip("set GNN_CONNECTOR_OPCUA to the separate asyncua 2.1.0 interpreter")
    location = tools.locate("opcua")
    assert location is not None, "GNN_CONNECTOR_OPCUA must name a Python executable"
    assert tools.identity("opcua", location)["version"] == "2.1.0"
    path = tmp_path / "Tank.NodeSet2.xml"
    path.write_text(NODESET)
    samples = [
        {"time": "2026-12-11T01:00:00Z", "values": {"Tank_Full": True}},
        {"time": "2026-12-11T01:05:00Z", "values": {"Tank_Full": False}},
    ]
    result = ingest("opcua.nodeset", path, params={"samples": samples})
    assert result.outcome is Outcome.OK, result.reasons
    assert result.data["opcua"]["server"] == "local"
    assert result.data["opcua"]["asyncua"] == "2.1.0"
    rows = [json.loads(line) for line in result.artifact("observations.jsonl").data.splitlines()]
    assert [r["value"]["index"] for r in rows] == [1, 0]
    assert [r["time"] for r in rows] == [s["time"] for s in samples]
    assert [i.code for i in result.loss.items] == ["LOSS-OPCUA-READ-METADATA"]
    out_of_order = ingest("opcua.nodeset", path, params={"samples": samples[::-1]})
    assert out_of_order.outcome is Outcome.FAILED and "lease" not in out_of_order.data


META = """<archive xmlns="http://rs.tdwg.org/dwc/text/">
<core rowType="http://rs.tdwg.org/dwc/terms/Occurrence">
<files><location>data.csv</location></files>
<field index="0" term="http://rs.tdwg.org/dwc/terms/decimalLatitude"/>
<field index="1" term="http://rs.tdwg.org/dwc/terms/decimalLongitude"/>
<field index="2" term="http://rs.tdwg.org/dwc/terms/eventDate"/>
<field index="3" term="http://rs.tdwg.org/dwc/terms/occurrenceStatus"/>
<field index="4" term="http://rs.tdwg.org/dwc/terms/identificationVerificationStatus"/>
</core></archive>"""
GRID = {"kind": "latlon_grid", "cell_deg": 0.5, "bbox": [0, 0, 1, 1]}


def _occurrences(tmp_path, meta):
    path = tmp_path / "data.zip"
    with ZipFile(path, "w") as f:
        f.writestr("meta.xml", meta)
        f.writestr("data.csv", "0.6,0.2,2026-12,present,0\n0.1,0.8,2026-12-05,absent,verified\n")
    return ingest("darwincore.occ", path, params={"spatial": GRID})


def test_occurrence_archive_discloses_absence_and_month_precision(tmp_path):
    result = _occurrences(tmp_path, META)
    assert result.outcome is Outcome.OK_WITH_WARNINGS
    assert result.data["occurrences"] == 2 and result.data["records"] == 1
    assert {i.code for i in result.loss.items} == {"LOSS-DWC-ABSENCE", "LOSS-DWC-DATE-PRECISION"}
    record = json.loads(result.artifact("observations.jsonl").data)
    assert record["raw"]["position"] == [0.6, 0.2]
    assert record["time"] == "2026-12-01T00:00:00Z" and record["raw"]["date_precision"] == "month"
    assert record["value"]["index"] == 2 and record["trust"]["tier"] == "T0"
    other = _occurrences(tmp_path, META.replace("terms/Occurrence", "terms/Taxon"))
    assert other.outcome is Outcome.UNSUPPORTED and not other.artifacts


@pytest.mark.parametrize("index", ["-1", "1"])
def test_occurrence_fields_cannot_read_from_the_end_or_overwrite_a_mapping(tmp_path, index):
    result = _occurrences(tmp_path, META.replace('index="0"', f'index="{index}"'))
    assert result.outcome is Outcome.FAILED and not result.artifacts
    assert result.diagnostics[0].code == "GC-DWC-001"
