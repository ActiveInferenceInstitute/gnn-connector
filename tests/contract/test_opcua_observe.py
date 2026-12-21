# SPDX-FileCopyrightText: 2026 Active Inference Institute
# SPDX-License-Identifier: Apache-2.0
"""Separate admission and bounded observation of a local OPC UA simulation."""

import inspect
import itertools
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from gnn_connector.core.config import load_config
from gnn_connector.core.outcomes import Outcome
from gnn_connector.interfaces import api
from gnn_connector.runtime import lease, tools

ID = "opcua.observe"
URI = "urn:example:weather-station"
REQUEST = {
    "simulation": True,
    "port": 4840,
    "variables": ["Station_Raining"],
    "namespace_indexes": {URI: 2},
}


def _config(**network):
    return load_config(environ={}, overrides={"network": {"allow": ["127.0.0.1"], **network}})


def test_observation_has_its_own_s1_lease(monkeypatch):
    monkeypatch.setenv("GNN_CONNECTOR_OPCUA", sys.executable)
    original = api.get("opcua.nodeset").manifest
    assert original.safety_class.value == "S0"
    assert original.runtime["network"] == "none"
    assert tools.OPCUA.profile.network == "none"
    assert api.admit(original.id, "ingest", params=REQUEST).outcome is Outcome.FAILED
    manifest = api.get(ID).manifest
    assert manifest.directions == ("ingest",)
    assert manifest.safety_class.value == "S1"
    assert manifest.runtime["network"] == "read"
    assert manifest.runtime["network_allow"] == ["127.0.0.1"]
    assert tools.get("opcua_observe").profile.network == "read"
    prediction = api.admit(ID, "ingest", params=REQUEST, config=_config())
    assert prediction.outcome is Outcome.OK
    details = {c["check"]: c["detail"] for c in prediction.checks}
    assert details["safety"] == "S1; hosts 127.0.0.1"
    assert "manifest" in details["rate_limit"]


NODESET = f"""<UANodeSet xmlns="http://opcfoundation.org/UA/2011/03/UANodeSet.xsd">
  <NamespaceUris><Uri>{URI}</Uri></NamespaceUris>
  <UAObject NodeId="ns=1;i=10" BrowseName="1:Station"/>
  <UAVariable NodeId="ns=1;i=11" BrowseName="1:Raining" ParentNodeId="ns=1;i=10"
              DataType="i=1" AccessLevel="1"/>
  <UAVariable NodeId="ns=1;s=wind" BrowseName="1:Wind" ParentNodeId="ns=1;i=10"
              DataType="i=11"/>
  <UAVariable NodeId="ns=1;i=13" BrowseName="1:Cloud" ParentNodeId="ns=1;i=10"
              DataType="ns=1;i=30"/>
  <UADataType NodeId="ns=1;i=30" BrowseName="1:Cover">
    <References><Reference ReferenceType="i=45" IsForward="false">i=29</Reference></References>
    <Definition Name="Cover"><Field Name="Clear" Value="3"/><Field Name="Overcast" Value="8"/>
    </Definition>
  </UADataType>
  <UAVariable NodeId="ns=1;i=14" BrowseName="1:Limit" ParentNodeId="ns=1;i=10"
              DataType="i=11" AccessLevel="3"/>
  <UAVariable NodeId="ns=1;i=15" BrowseName="1:Offset" DataType="i=11">
    <References><Reference ReferenceType="i=46" IsForward="false">ns=1;i=10</Reference></References>
  </UAVariable>
  <UAMethod NodeId="ns=1;i=16" BrowseName="1:Reset" ParentNodeId="ns=1;i=10"/>
  <UAVariable NodeId="ns=1;i=17" BrowseName="1:Offline" ParentNodeId="ns=1;i=10"
              DataType="i=6"/>
</UANodeSet>"""
STAMP = "2026-12-01T10:15:00Z"


@pytest.fixture
def station(tmp_path, monkeypatch):
    monkeypatch.setattr(lease, "RATE_LIMITER", lease.RateLimiter(lambda: 0.0))
    path = tmp_path / "Station.NodeSet2.xml"
    path.write_text(NODESET)
    return path


def _serve():
    """Run in a separate interpreter with original, read-only simulation data."""
    import asyncio
    import json
    import time
    from datetime import UTC, datetime
    from pathlib import Path

    from asyncua import Server, ua
    from asyncua.common.callback import CallbackType

    async def serve():
        server = Server()
        await server.init()
        server.set_endpoint("opc.tcp://127.0.0.1:0/gnn-connector/")
        ns = await server.register_namespace("urn:example:weather-station")
        station = await server.nodes.objects.add_object(ua.NodeId(10, ns), f"{ns}:Station")
        flag = await station.add_variable(ua.NodeId(11, ns), f"{ns}:Raining", True)
        wind = await station.add_variable(ua.NodeId("wind", ns), f"{ns}:Wind", 4.25)
        stamp = datetime(2026, 12, 1, 10, 15, tzinfo=UTC)
        events = []
        times = []

        def read(node, attr):
            if node == flag.nodeid and len(times) > 4:
                return ua.DataValue(ua.Variant(False), SourceTimestamp=stamp.replace(second=1))
            value = True if node == flag.nodeid else 4.25
            return ua.DataValue(ua.Variant(value), SourceTimestamp=stamp)

        def record(event, service):
            if event.is_external:
                if event.getName() == CallbackType.PreRead:
                    times.append(time.monotonic())
                    items = event.request_params.NodesToRead
                    events.append([[item.NodeId.to_string(), item.AttributeId] for item in items])
                else:
                    events.append("unexpected write")

        for node in (flag, wind):
            server.set_attribute_value_callback(node.nodeid, read)
        server.subscribe_server_callback(CallbackType.PreRead, record)
        server.subscribe_server_callback(CallbackType.PreWrite, record)
        async with server:
            Path("ready.tmp").write_text(json.dumps([server.bserver.port, ns]))
            Path("ready.tmp").rename("ready")
            async with asyncio.timeout(30):
                while not Path("stop").exists():
                    await asyncio.sleep(0.05)
        print(json.dumps([events, times]))

    asyncio.run(serve())


def _records(result):
    return [json.loads(line) for line in result.artifact("observations.jsonl").data.splitlines()]


@pytest.mark.opcua
@pytest.mark.live
def test_observe_local_simulation(station, tmp_path):
    if os.getenv("GNN_CONNECTOR_OPCUA", "").lower() in tools.DISABLED:
        pytest.skip("set GNN_CONNECTOR_OPCUA to the separate asyncua 2.1.0 interpreter")
    tool = tools.locate("opcua_observe")
    assert tool is not None
    assert tools.identity("opcua_observe", tool)["version"] == "2.1.0"
    script = inspect.getsource(_serve) + "\n_serve()"
    with ThreadPoolExecutor(max_workers=1) as pool:
        server = pool.submit(
            lease.run_lease,
            [tool.path, "-I", "-c", script],
            cwd=tmp_path,
            limits=lease.LeaseLimits(cpu_seconds=20, memory_mb=1024, wall_seconds=45),
        )
        try:
            ready = tmp_path / "ready"
            while not ready.exists():
                assert not server.done(), server.result().stderr.decode()
                time.sleep(0.05)
            port, ns = json.loads(ready.read_text())
            params = {
                **REQUEST,
                "port": port,
                "namespace_indexes": {URI: ns},
                "variables": ["Station_Wind", "Station_Raining", "Station_Offline"],
                "sample_count": 8,
            }
            result = api.ingest(ID, station, params=params, config=_config())
        finally:
            (tmp_path / "stop").touch()
    observed = server.result()
    assert observed.ok, observed.stderr.decode()
    assert result.outcome is Outcome.OK_WITH_WARNINGS, result.to_dict()
    events, times = json.loads(observed.stdout)
    wanted = [[f"ns={ns};s=wind", 13], [f"ns={ns};i=11", 13], [f"ns={ns};i=17", 13]]
    assert events == [wanted] * 8
    assert all(b - a >= 0.20 for a, b in itertools.pairwise(times))
    assert result.tools[0]["version"] == "2.1.0"
    assert result.data["lease"]["exit_code"] == 0
    assert result.data["opcua"]["readings"] == 24
    assert result.data["opcua"]["skipped"] == 8
    assert result.data["opcua"]["repeats"] == 13
    rows = _records(result)
    assert [r["time"] for r in rows] == [STAMP, STAMP, "2026-12-01T10:15:01Z"]
    assert [r["factor"] for r in rows] == ["Station_Wind", "Station_Raining", "Station_Raining"]
    assert [r["value"] for r in rows] == [
        {"type": "continuous", "vector": [4.25]},
        {"type": "categorical", "index": 1},
        {"type": "categorical", "index": 0},
    ]


@pytest.fixture
def offline(monkeypatch):
    monkeypatch.setenv("GNN_CONNECTOR_OPCUA", sys.executable)
    monkeypatch.setattr(tools, "execute", lambda call: pytest.fail("unexpected tool execution"))


def test_denied_before_input_or_model_and_no_direct_read(offline, station, monkeypatch):
    def unread(*args, **kwargs):
        pytest.fail("input read before admission")

    monkeypatch.setattr(api, "_source", unread)
    monkeypatch.setattr(api.ModelSource, "resolve", unread)
    source = api.Source.from_text("Station.xml", NODESET)
    result = api.get(ID).ingest(source, api.Options(params=REQUEST))
    assert result.outcome is Outcome.REFUSED
    with pytest.raises(TypeError):
        api.Options(params=REQUEST, leased_hosts=("127.0.0.1",))
    for config in (
        _config(allow=[]),
        _config(default="allow", allow=[]),
        _config(allow=["localhost"]),
        load_config(
            environ={},
            overrides={"safety": {"max_class": "S0"}, "network": {"allow": ["127.0.0.1"]}},
        ),
    ):
        predicted = api.admit(ID, "ingest", params=REQUEST, config=config)
        assert predicted.outcome is Outcome.REFUSED
        for model in (None, "unread.model"):
            result = api.ingest(ID, station, params=REQUEST, model=model, config=config)
            assert result.outcome is Outcome.REFUSED
            assert result.data["admission"] == predicted.to_dict()
    assert (
        api.admit(
            ID, "ingest", params=REQUEST, config=_config(), target_is_simulation=False
        ).outcome
        is Outcome.REFUSED
    )
    monkeypatch.setenv("GNN_CONNECTOR_OPCUA", "none")
    assert api.ingest(ID, station, params=REQUEST, config=_config()).outcome is Outcome.UNAVAILABLE


def test_omitting_required_options_has_the_same_prediction(offline, station):
    predicted = api.admit(ID, "ingest", config=_config())
    result = api.ingest(ID, station, config=_config())
    assert predicted.outcome is result.outcome is Outcome.FAILED
    assert predicted.reasons == result.reasons


@pytest.mark.parametrize(
    "change",
    [
        {"simulation": False},
        {"simulation": None},
        {"port": None},
        {"port": 80},
        {"port": 65536},
        {"port": True},
        {"port": 4840.0},
        {"sample_count": 0},
        {"sample_count": 9},
        {"sample_count": True},
        {"variables": []},
        {"variables": None},
        {"variables": ["Station_Raining"] * 2},
        {"variables": [str(i) for i in range(17)]},
        {"namespace_indexes": {}},
        {"namespace_indexes": {URI: 0}},
        {"namespace_indexes": {URI: 65536}},
        {"endpoint": "unspecified"},
        {"host": "localhost"},
        {"samples": []},
        {"write": {}},
        {"method": "Reset"},
        {"signed": True},
        {"leased_hosts": ["127.0.0.1"]},
    ],
)
def test_invalid_request_never_spends_a_lease(offline, monkeypatch, change):
    def unexpected(*args):
        pytest.fail("must reject before a lease or file access")

    monkeypatch.setattr(lease, "lease_network", unexpected)
    monkeypatch.setattr(api, "_source", unexpected)
    params = {**REQUEST, **change}
    prediction = api.admit(ID, "ingest", params=params, config=_config())
    assert prediction.outcome in (Outcome.REFUSED, Outcome.FAILED)
    result = api.ingest(ID, "unread.xml", params=params, config=_config())
    assert result.outcome == prediction.outcome


@pytest.mark.parametrize(
    ("name", "change"),
    [
        ("Station_Limit", {}),
        ("Station_Offset", {}),
        ("Station_method", {}),
        ("Station_Unknown", {}),
        ("Station_Raining", {"namespace_indexes": {"urn:other": 2}}),
        ("Station_Raining", {"namespace_indexes": {URI: 2, "urn:other": 3}}),
        ("Station_Raining", {"observation_map": {"Station_Raining": {"discretize": [0, 1]}}}),
        ("Station_Wind", {"observation_map": {"Station_Wind": {"discretize": [1, 0]}}}),
    ],
)
def test_only_explicit_observations_in_mapped_namespaces(offline, station, name, change):
    params = {**REQUEST, "variables": [name], **change}
    result = api.ingest(ID, station, params=params, config=_config())
    assert result.outcome is Outcome.FAILED
    assert result.diagnostics[0].code == "GC-OPCUA-004"
    assert "lease" not in result.data


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ('AccessLevel="1"', 'AccessLevel="0"'),
        ('AccessLevel="1"', 'UserAccessLevel="0"'),
        ('AccessLevel="1"', 'ValueRank="1"'),
        ('AccessLevel="1"', 'AccessLevel="-3"'),
        ("UAObject ", "UAObjectType "),
        ("ns=1;i=11", "i=11"),
        ("ns=1;i=11", "ns=1;i=4294967296"),
        ("ns=1;i=11", "ns=2;i=11"),
        ("ns=1;i=11", "ns=1;i=10"),
    ],
)
def test_unreadable_or_unmapped_variables_fail_locally(offline, station, old, new):
    station.write_text(NODESET.replace(old, new))
    result = api.ingest(ID, station, params=REQUEST, config=_config())
    assert result.outcome is Outcome.FAILED
    assert "lease" not in result.data


def _replay(monkeypatch, payload, code=0):
    """Capture the actual lease inputs, answering only at the tool execution seam."""
    requests = []

    def execute(call):
        assert call.tool == "opcua_observe"
        if call.purpose == "identity":
            data, status = {"version": "2.1.0"}, 0
        else:
            assert call.argv[1:] == ("-I", "opcua_observe.py", "request.json")
            assert {name for name, _ in call.inputs} == {"opcua_observe.py", "request.json"}
            requests.append(json.loads((call.cwd / "request.json").read_bytes()))
            data, status = payload, code
        return lease.LeaseRecord(
            list(call.argv),
            call.argv[0],
            status,
            1,
            0.0,
            0,
            False,
            stdout=json.dumps(data).encode(),
            limits=call.limits,
        )

    monkeypatch.setattr(tools, "execute", execute)
    return requests


def _reading(node="ns=1;i=11", value=True, stamp=STAMP, status="Good"):
    return {"node": node, "value": value, "source_time": stamp, "status": status}


def _reply(*samples):
    return {"asyncua": "2.1.0", "samples": [{"readings": rows} for rows in samples]}


def test_mapping_source_time_losses_and_idempotent_stream(offline, monkeypatch, station, tmp_path):
    stream = tmp_path / "readings.jsonl"
    params = {
        **REQUEST,
        "variables": ["Station_Cloud", "Station_Wind", "Station_Raining"],
        "observation_map": {"Station_Wind": {"discretize": [0, 4, 8]}},
        "sample_count": 2,
        "stream": stream,
    }
    second = "2026-12-01T10:15:01Z"
    reply = _reply(
        [_reading("ns=1;i=13", 8), _reading("ns=1;s=wind", 4.25), _reading()],
        [
            _reading("ns=1;i=13", 99),
            _reading("ns=1;s=wind", 4.25),
            _reading(value=False, stamp=second),
        ],
    )
    requests = _replay(monkeypatch, reply)
    first = api.ingest(ID, station, params=params, config=_config())
    assert first.outcome is Outcome.OK_WITH_WARNINGS
    assert requests == [
        {
            "port": 4840,
            "count": 2,
            "read": [
                {"node": "ns=1;i=13", "namespace": 2, "identifier": 13},
                {"node": "ns=1;s=wind", "namespace": 2, "identifier": "wind"},
                {"node": "ns=1;i=11", "namespace": 2, "identifier": 11},
            ],
        }
    ]
    assert first.inputs == [api.Source.from_path(station).ref()]
    rows = _records(first)
    assert [r["value"]["index"] for r in rows] == [1, 1, 1, 0]
    assert [r["factor"] for r in rows] == [
        "Station_Cloud",
        "Station_Wind",
        "Station_Raining",
        "Station_Raining",
    ]
    assert rows[1]["raw"]["magnitude"] == 4.25
    assert rows[1]["source"] == f"nsu={URI};s=wind"
    assert [r["time"] for r in rows] == [STAMP, STAMP, STAMP, second]
    assert all(r["connector"] == ID and r["time_source"] == "simulation" for r in rows)
    assert all(r["trust"]["tier"] == "T0" and not r["trust"]["signed"] for r in rows)
    assert len({r["record_id"] for r in rows}) == first.data["written"] == 4
    assert first.data["opcua"]["skipped"] == first.data["opcua"]["repeats"] == 1
    assert [i.code for i in first.loss.items] == [
        "LOSS-OPCUA-READ-METADATA",
        "LOSS-OPCUA-READ",
        "LOSS-OPCUA-REPEAT",
    ]
    original = stream.read_bytes()
    repeated = api.ingest(ID, station, params=params, config=_config())
    assert _records(repeated) == rows
    assert repeated.data["written"] == 0 and repeated.data["duplicates"] == 4
    assert original == stream.read_bytes() == first.artifact("observations.jsonl").data


@pytest.mark.parametrize(
    "reading",
    [
        _reading(status="BadNodeIdUnknown"),
        _reading(status="Uncertain"),
        _reading(stamp=None),
        _reading(stamp="invalidZ"),
        _reading(value=1),
        _reading(value=None),
        _reading(value="unknown"),
    ],
)
def test_no_usable_observations_fails_with_loss(offline, station, monkeypatch, reading):
    _replay(monkeypatch, _reply([reading]))
    result = api.ingest(ID, station, params=REQUEST, config=_config())
    assert result.outcome is Outcome.FAILED and not result.artifacts
    assert result.data["opcua"]["skipped"] == 1
    assert result.data["lease"]["exit_code"] == 0
    assert result.loss.items[-1].code == "LOSS-OPCUA-READ"
    assert result.diagnostics[0].code == "GC-OPCUA-005"


@pytest.mark.parametrize(
    ("payload", "code", "expected"),
    [
        (_reply(), 0, Outcome.FAILED),
        (_reply([_reading("ns=1;i=12")]), 0, Outcome.FAILED),
        (_reply([_reading(), _reading()]), 0, Outcome.FAILED),
        ({"error": "simulation timed out"}, 2, Outcome.FAILED),
        ({"refused": "invalid selection"}, 3, Outcome.REFUSED),
    ],
)
def test_bad_or_incomplete_reply_never_appends(
    offline, station, monkeypatch, tmp_path, payload, code, expected
):
    stream = tmp_path / "absent.jsonl"
    _replay(monkeypatch, payload, code)
    result = api.ingest(ID, station, params={**REQUEST, "stream": stream}, config=_config())
    assert result.outcome is expected
    assert result.data["lease"]["exit_code"] == code
    assert not result.artifacts and not stream.exists()


@pytest.mark.parametrize(("allowed", "limit"), [(4, 20), (1, 1)])
def test_only_execution_draws_from_tightest_budget(offline, station, monkeypatch, allowed, limit):
    requests = _replay(monkeypatch, _reply([_reading()]))
    config = _config(rate_limit={"requests": limit, "window_seconds": 60, "scope": "host"})
    for _ in range(allowed + 1):
        assert api.admit(ID, "ingest", params=REQUEST, config=config).outcome is Outcome.OK
    assert not requests
    for _ in range(allowed):
        assert api.ingest(ID, station, params=REQUEST, config=config).outcome is Outcome.OK
    result = api.ingest(ID, "unread.xml", params=REQUEST, config=config)
    assert result.outcome is Outcome.REFUSED and "rate limit exhausted" in result.reasons[0]
    assert len(requests) == allowed
