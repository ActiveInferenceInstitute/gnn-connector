# SPDX-FileCopyrightText: 2026 Active Inference Institute
# SPDX-License-Identifier: Apache-2.0
"""Check the local examples against their inputs and the retained gallery."""

import base64
import io
import json
import socket
import subprocess
from collections import Counter
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

import pytest
import yaml
from scripts.connector_gallery import ROOT, Models, measure
from scripts.gallery_examples import INPUTS, _stage
from scripts.gallery_index import update

from gnn_connector import export, import_, ingest, load_any, roundtrip
from gnn_connector.cir.graph import CIRGraph
from gnn_connector.core.config import DEFAULTS
from gnn_connector.core.hashing import content_hash, sha256_bytes
from gnn_connector.core.schemas import schema_errors
from gnn_connector.registry.manifest import MANIFEST_DIR, load_manifest
from gnn_connector.runtime import tools
from gnn_connector.trust.tiers import load_profile


@pytest.fixture(scope="module")
def replay():
    def unexpected(*args, **kwargs):
        pytest.fail("The local examples must run without network access or external tools")

    with pytest.MonkeyPatch.context() as m:
        m.setattr(tools, "execute", unexpected)
        m.setattr(subprocess, "Popen", unexpected)
        m.setattr(socket.socket, "connect", unexpected)
        return measure(include_models=True)


def _file(replay, ref):
    file = replay["models"]["files"][ref["hash"]]
    if file["encoding"] == "base64":
        data = base64.b64decode(file["data"], validate=True)
    else:
        assert file["encoding"] == "utf-8"
        data = file["data"].encode()
    assert data and sha256_bytes(data) == ref["hash"]
    return data


def _nodes(replay, name):
    graph = replay["models"]["cir"][replay["examples"][name]["cir_graph_id"]]
    return {node["id"]: node for node in graph["nodes"]}


def test_local_cases_match_retained_evidence(replay) -> None:
    published = json.loads((ROOT / "docs/gallery-evidence.json").read_bytes())
    for key in ("example_inputs", "examples"):
        assert replay[key] == published[key]


def test_operations_and_counts(replay) -> None:
    cases = replay["examples"]
    assert len(cases) == 81
    assert Counter(c["operation"] for c in cases.values()) == {
        "roundtrip": 23,
        "import": 23,
        "ingest": 14,
        "export": 21,
    }
    trips = [c for c in cases.values() if c["operation"] == "roundtrip"]
    assert Counter(c["level"] for c in trips) == {"L0": 4, "L1": 13, "L2": 6}
    assert Counter(len(c["stages"]) for c in trips) == {3: 4, 2: 19}
    assert sum(c.get("records", 0) for c in cases.values()) == 25
    assert not {"gbif.occ", "opcua.observe", "storm.check"} & cases.keys()
    families = Counter()
    for name, case in cases.items():
        manifest = load_manifest(MANIFEST_DIR / f"{name}.yaml")
        families[manifest.family] += 1
        steps = case.get("stages", [case])
        assert {s["operation"] for s in steps} <= set(manifest.directions)
        assert case["outcome"] in {"ok", "ok_with_warnings"}
    assert families["planning"] == 7 and families["observation"] == 10
    assert families["proof"] == families["provenance"] == 2
    assert families["category-theory"] == families["embodiment"] == 1


def test_index_links_each_operation_to_its_actual_result(replay) -> None:
    page = (ROOT / "docs/gallery-index.md").read_text(encoding="utf-8")
    local = page.split("## Local examples\n", 1)[1].split("\n## ", 1)[0]
    rows = [line for line in local.splitlines() if line.startswith("| `")]
    assert sorted(row.split("`")[1] for row in rows) == sorted(replay["examples"])
    index = {
        row.split("`")[1]: row.split("|")[-2] for row in page.splitlines() if row.startswith("| [`")
    }
    for row in rows:
        name = row.split("`")[1]
        case = replay["examples"][name]
        if case["operation"] == "roundtrip":
            assert f"[{case['level']} round trip]" in index[name]
            assert f"| {case['level']} |" in row
        else:
            assert f"[{case['operation'].capitalize()}]" in index[name]
        stages = case.get("stages", [case])
        assert row.count("**Warning**") == sum(s["outcome"] == "ok_with_warnings" for s in stages)
        assert "No report" not in row
        for stage in stages:
            assert all(f"`{code}`" in row for code in stage["loss_codes"])
    assert "GC-DMN-003" in local and "25 records" in local


def test_local_files_and_archive_are_exact(replay) -> None:
    source = (ROOT / INPUTS).read_bytes()
    assert replay["example_inputs"] == {"path": INPUTS, "hash": sha256_bytes(source)}
    inputs = yaml.safe_load(source)
    for case in replay["examples"].values():
        if "input" not in case:
            continue
        (ref,) = case["input"]
        data = _file(replay, ref)
        if ref["name"] != "garden.zip":
            assert data == inputs.pop(ref["name"]).encode()
            continue
        with ZipFile(io.BytesIO(data)) as archive:
            assert archive.namelist() == ["meta.xml", "occurrences.csv"]
            for member in archive.infolist():
                assert member.date_time == (2026, 1, 1, 0, 0, 0)
                assert member.compress_type == ZIP_STORED
                assert archive.read(member) == inputs.pop(member.filename).encode()
    assert not inputs


def test_each_stage_resolves_to_measured_models_and_losses(replay) -> None:
    cases = replay["examples"]
    models = replay["models"]
    for name, case in cases.items():
        if "source" in case:
            source = case["source"]
            expected_graph = (
                replay["roundtrips"][source]["cir"]["graph_id"]
                if source in replay["roundtrips"]
                else cases[source]["cir_graph_id"]
            )
            assert case["cir_graph_id"] == expected_graph
        if "nodes" in case:
            graph = models["cir"][case["cir_graph_id"]]
            assert len(graph["nodes"]) == case["nodes"] > 0
            assert len(graph["edges"]) == case["edges"]
        if case["operation"] == "roundtrip":
            assert case["pass"] and not case["differences"]
            steps = case["stages"]
            expected = ["export", "import"]
            if "input" in case:
                expected.insert(0, "import")
                assert steps[0]["input"] == case["input"]
                assert steps[0]["cir_graph_id"] == case["cir_graph_id"]
            assert [s["operation"] for s in steps] == expected
            primary = steps[-2]["artifacts"][0]
            assert steps[-1]["input"] == [{"name": primary["name"], "hash": primary["hash"]}]
        for step in case.get("stages", [case]):
            assert step["outcome"] in {"ok", "ok_with_warnings"}
            if "cir_graph_id" in step:
                key = step["cir_graph_id"]
                assert CIRGraph.from_dict(models["cir"][key]).graph_id == key
            for ref in step["artifacts"]:
                _file(replay, ref)
            loss = models["loss_reports"][step["loss_report"]]
            assert content_hash(loss) == step["loss_report"]
            assert loss["connector"] == name and loss["direction"] == step["operation"]
            assert [i["code"] for i in loss["items"]] == step["loss_codes"]
            assert all(side in step["artifacts"] for side in loss["sidecars"])


@pytest.mark.parametrize(("name", "level"), [("observation.jsonl", "L2"), ("xes.log", "L1")])
def test_stream_reports_follow_the_measured_bytes(name, level, replay, tmp_path):
    case = replay["examples"][name]
    (ref,) = case["input"]
    path = tmp_path / ref["name"]
    path.write_bytes(_file(replay, ref))
    stream = tmp_path / "stream.jsonl"
    params = {**case["params"], "stream": stream}
    for written in (2, 0):
        result = ingest(name, path, params=params, config=DEFAULTS)
        stage = result.to_dict()
        assert stage["outcome"] == case["outcome"] == "ok"
        assert result.cir is None and "cir_graph_id" not in case
        assert result.inputs == [ref] and stage["artifacts"] == case["artifacts"]
        assert result.data["written"] == written
        if name == "observation.jsonl":
            assert result.data["duplicates"] == 2 - written
        assert stream.read_bytes() == result.artifact("observations.jsonl").data
        loss = stage["loss"]
        assert not schema_errors("loss-report", loss)
        assert loss["claimed_level"] == loss["achieved_level"] == level
        assert loss["items"] == loss["sidecars"] == case["loss_codes"] == []
        assert content_hash(loss) == case["loss_report"]
        assert loss == replay["models"]["loss_reports"][case["loss_report"]]

    del stage["loss"]
    with pytest.raises(ValueError, match="omitted its loss report"):
        _stage(Models({}, False), name, stage)
    other = "xes.log" if name == "observation.jsonl" else "observation.jsonl"
    stage["loss"] = replay["models"]["loss_reports"][replay["examples"][other]["loss_report"]]
    with pytest.raises(ValueError, match="inconsistent loss report"):
        _stage(Models({}, False), name, stage)


@pytest.mark.parametrize("name", ["mermaid.flowchart", "catlab.acset"])
def test_door_exports_survive_cir_reload(name: str, replay, tmp_path: Path) -> None:
    case = replay["examples"][name]
    ref = replay["examples"]["pomdp.cassandra"]["input"][0]
    path = tmp_path / ref["name"]
    path.write_bytes(_file(replay, ref))
    original = import_("pomdp.cassandra", path, config=DEFAULTS).cir
    assert original is not None
    saved = tmp_path / "door.cir.json"
    saved.write_text(json.dumps(original.to_dict(), sort_keys=True), encoding="utf-8")
    included = replay["models"]["cir"][case["cir_graph_id"]]
    for graph in (
        original,
        original.copy(),
        load_any(saved, config=DEFAULTS),
        CIRGraph.from_dict(json.loads(json.dumps(included, sort_keys=True))),
    ):
        assert graph.graph_id == case["cir_graph_id"]
        trip = roundtrip(name, graph, config=DEFAULTS)
        assert trip.outcome.succeeded and trip.data["pass"]
        assert [a.ref() for a in trip.artifacts] == case["stages"][0]["artifacts"]
        assert trip.data["stages"][-1]["cir_graph_id"] == case["stages"][-1]["cir_graph_id"]


def test_flowchart_preserves_numbered_links_and_reports_style_loss(tmp_path: Path) -> None:
    path = tmp_path / "styled.mmd"
    path.write_text(
        'flowchart LR\n  z["z[2]"] --> b["b[2]"]\n  a["a[2]"] --- z\n  b --> a\n'
        "  linkStyle 1 stroke:#cc3300,stroke-width:3px\n",
        encoding="utf-8",
    )
    loaded = import_("mermaid.flowchart", path, config=DEFAULTS)
    assert loaded.cir is not None and loaded.loss is not None
    assert [item.code for item in loaded.loss.items] == ["LOSS-MMD-STYLE"]
    assert "linkStyle" in loaded.loss.items[0].detail
    # The indexed style refers to the second link. Preserve the order even when style is lost.
    for graph in (loaded.cir, loaded.cir.copy()):
        result = export("mermaid.flowchart", graph, config=DEFAULTS)
        text = result.artifact("model.mmd").data.decode()
        assert "linkStyle" not in text
        assert text.splitlines()[-3:] == ["  z --> b", "  a --- z", "  b --> a"]


def test_flowchart_orders_grouped_links_before_unnumbered_links(tmp_path: Path) -> None:
    path = tmp_path / "group.mmd"
    path.write_text("flowchart LR\nz & a --> y & b\ny --> a\nb --> z\n", encoding="utf-8")
    graph = import_("mermaid.flowchart", path, config=DEFAULTS).cir
    assert graph is not None
    # A grouped CIR connection records the source position and the ordered targets.
    for edge in graph.edges[:4]:
        edge.attrs.update(
            connection=0,
            position=["v:z", "v:a"].index(edge.source),
            group_sources=["z", "a"],
            group_targets=("y", "b"),
        )
    for edge in graph.edges[4:]:
        edge.attrs.clear()
        edge.attrs["directed"] = True
    # JSON turns the ordered tuple into a list without changing the graph's identity.
    reloaded = CIRGraph.from_dict(json.loads(json.dumps(graph.to_dict())))
    for source in (graph, graph.copy(), reloaded):
        result = export("mermaid.flowchart", source, config=DEFAULTS)
        lines = result.artifact("model.mmd").data.decode().splitlines()
        assert [line.strip() for line in lines[-6:]] == [
            "z --> y",
            "z --> b",
            "a --> y",
            "a --> b",
            "b --> z",
            "y --> a",
        ]


def test_door_dynamics_and_indicator(replay) -> None:
    door = _nodes(replay, "pomdp.cassandra")
    network = _nodes(replay, "bif.bayesnet")
    assert door["v:u"]["domain"]["labels"] == ["wait", "press"]
    assert door["d:D"]["values"] == [1, 0]
    assert door["d:B"]["values"] == [[[1, 0.25], [0.25, 0]], [[0, 0.75], [0.75, 1]]]
    assert (
        door["d:A"]["values"] == network["d:P_Light"]["values"] == [[0.875, 0.125], [0.125, 0.875]]
    )
    assert network["d:D_Door"]["values"] == [0.25, 0.75]
    for name in ("aadl.model", "capella.arcadia", "uml.xmi.statemachine"):
        state = _nodes(replay, name)
        assert state["v:s"]["domain"]["labels"] == ["Closed", "Open"]
        assert state["v:u"]["domain"]["labels"] == ["press", "close"]
        assert state["d:D"]["values"] == [1, 0]
        assert state["d:B"]["values"] == [[[0, 1], [0, 1]], [[1, 0], [1, 0]]]
    assert _nodes(replay, "ssp.system")["v:Light_lit"]["domain"]["labels"] == ["false", "true"]


def test_overlapping_rules_are_a_rejection_only(replay) -> None:
    case = replay["examples"]["dmn.decision"]
    assert _nodes(replay, "dmn.decision")["d:CPT_Select"]["values"] == [[1, 0], [0, 1]]
    control = case["control"]
    assert control["outcome"] == "failed" and control["diagnostics"] == ["GC-DMN-003"]
    assert not control["artifacts"] and "pass" not in control
    valid = _file(replay, case["input"][0])
    overlap = _file(replay, control["input"][0])
    assert (
        valid != overlap == valid.replace(b'<inputEntry><text>"lit"', b'<inputEntry><text>"dark"')
    )


def test_declarations_and_provenance(replay) -> None:
    cases = replay["examples"]
    for name in ("asyncapi.events", "openapi.actions", "mcp.tools"):
        assert json.loads(_file(replay, cases[name]["artifacts"][0]))["callable"] is False
    owl = cases["owl.ontology"]
    index = json.loads(_file(replay, owl["artifacts"][0]))
    assert index["source"] == owl["input"][0] and "cir_graph_id" not in owl
    assert len(index["classes"]) == owl["classes"] == 2
    assert index["classes"][0]["parents"] == ["urn:example:Signal"]

    door = cases["pomdp.cassandra"]
    ref = door["input"][0]
    source, model = json.loads(_file(replay, cases["prov.o"]["artifacts"][0]))["@graph"]
    assert source["@id"] == "gc:entity:" + ref["hash"].removeprefix("sha256:")
    assert model["@id"] == "gc:entity:" + door["cir_graph_id"].removeprefix("sha256:")
    assert model["prov:wasDerivedFrom"]["@id"] == source["@id"]
    metadata, payload = cases["rocrate.package"]["artifacts"]
    contents = _file(replay, payload)
    record = json.loads(_file(replay, metadata))["@graph"][-1]
    assert record["@id"] == payload["name"] and record["sha256"] == payload["hash"].split(":")[1]
    assert int(record["contentSize"]) == len(contents)
    assert json.loads(contents)["provenance"]["source"] == {
        "name": ref["name"],
        "sha256": ref["hash"],
    }


def test_records_keep_their_own_provenance_and_trust(replay) -> None:
    profiles = {}
    for key, tier in (
        ("default", "T0"),
        ("biodiversity", "T0"),
        ("event_log", "T1"),
        ("task_events", "T1"),
    ):
        profile = load_profile(key)
        profiles[profile.name] = profile.hash, tier
    streams = {}
    for name, case in replay["examples"].items():
        if case["operation"] != "ingest":
            continue
        data = _file(replay, case["artifacts"][0])
        rows = streams[name] = [json.loads(line) for line in data.splitlines()]
        assert len(rows) == case["records"]
        digest, tier = profiles[case["trust_profile"]]
        assert case["trust_profile_hash"] == digest
        assert case["time_factor_value_hash"] == content_hash(
            [{k: row[k] for k in ("time", "factor", "value")} for row in rows]
        )
        for row in rows:
            assert row["connector"] == name
            assert row["provenance_ref"] == "gc:entity:" + row["raw"]["hash"].removeprefix(
                "sha256:"
            )
            assert row["trust"]["signed"] is False
            assert row["trust"]["tier"] == tier
    for factor, names in (
        ("activity", ("bpmn.engine.history", "ocel.log", "xes.log")),
        ("lit", ("frictionless.package", "observation.jsonl")),
        ("level", ("openmetrics.ingest", "sensorthings.api", "sosa.observations")),
    ):
        for name in names:
            assert [(r["factor"], r["value"]["index"]) for r in streams[name]] == [
                (factor, 0),
                (factor, 1),
            ]
    (present,) = streams["darwincore.occ"]
    assert present["source"] == "example-a" and present["raw"]["occurrenceStatus"] == "present"
    assert present["value"]["index"] == streams["geojson.features"][0]["value"]["index"] == 2
    assert replay["examples"]["darwincore.occ"]["loss_codes"] == ["LOSS-DWC-ABSENCE"]
    assert "fictional-learner" not in json.dumps(streams["xapi.statements"])


def test_example_drift_fails_without_rewriting_the_gallery() -> None:
    evidence = ROOT / "docs/gallery-evidence.json"
    original = evidence.read_bytes()
    bad_hash = "sha256:" + "0" * 64
    report = json.loads(original)
    report["example_inputs"]["hash"] = bad_hash
    with pytest.raises(ValueError, match="distributed inputs"):
        update(ROOT, report)
    report = json.loads(original)
    report["examples"]["dmn.decision"]["control"]["outcome"] = "ok"
    with pytest.raises(ValueError, match="overlapping decision rules"):
        update(ROOT, report)
    report = json.loads(original)
    report["examples"]["mermaid.er"]["stages"][-1]["outcome"] = "unavailable"
    with pytest.raises(ValueError, match="unsuccessful stage"):
        update(ROOT, report)
    report = json.loads(original)
    del report["examples"]["xes.log"]["loss_report"]
    with pytest.raises(ValueError, match="Missing loss report"):
        update(ROOT, report)
    report = json.loads(original)
    report["examples"]["darwincore.occ"]["records"] += 1
    with pytest.raises(ValueError, match="Stale gallery-evidence"):
        update(ROOT, report)
    report = json.loads(original)
    report["examples"]["prov.o"]["artifacts"][0]["hash"] = bad_hash
    with pytest.raises(ValueError, match="Stale gallery-evidence"):
        update(ROOT, report)
    assert evidence.read_bytes() == original
