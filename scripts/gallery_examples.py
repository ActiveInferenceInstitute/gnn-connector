# SPDX-FileCopyrightText: 2026 Active Inference Institute
# SPDX-License-Identifier: Apache-2.0
"""Measure small, local examples through the same admitted API as the main gallery."""

from __future__ import annotations

import io
import json
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any
from zipfile import ZipFile, ZipInfo

import yaml

from gnn_connector import export, import_, ingest, roundtrip
from gnn_connector.cir.graph import CIRGraph
from gnn_connector.core.config import DEFAULTS
from gnn_connector.core.hashing import content_hash, file_hash, sha256_bytes
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import OperationResult
from gnn_connector.core.schemas import schema_errors
from gnn_connector.runtime.tools import check_name

if TYPE_CHECKING:
    from .connector_gallery import Models

INPUTS = "examples/gallery/inputs.yaml"
DOOR = "pomdp.cassandra"
FILE_TRIPS = {
    DOOR: "entrance.pomdp",
    "bif.bayesnet": "entrance.bif",
    "cwl.workflow": "label.cwl",
    "dmn.decision": "button.dmn",
}
IMPORTS = {
    "aadl.model": "door.aadl",
    "aas.asset": "indicator.aas.json",
    "ach.matrix": "indicator.ach.json",
    "agentspeak.bdi": "door.asl",
    "asyncapi.events": "indicator.asyncapi.json",
    "capella.arcadia": "door.capella",
    "cmmn.case": "packing.cmmn",
    "dtdl.twin": "indicator.dtdl.json",
    "hed.tags": "lights_events.json",
    "jspsych.timeline": "lights.timeline.json",
    "mcp.tools": "indicator.tools.json",
    "neuroml.model": "relay.nml",
    "opcua.nodeset": "indicator.nodeset.xml",
    "openapi.actions": "indicator.openapi.json",
    "owl.ontology": "entry.ttl",
    "pnml.colored": "flags.pnml",
    "psychopy.experiment": "lights.psyexp",
    "ros2.node": "indicator.ros.yaml",
    "ssp.system": "indicator.ssd",
    "sysml.v2.api": "indicator.elements.json",
    "uml.xmi.statemachine": "door.xmi",
    "urdf.robot": "door.urdf",
    "yawl.spec": "packing.yawl",
}
PACKING = {"observation_labels": ["Wrap", "Post"]}
LEVEL = {"factor": "level", "discretize": [0, 5, 10]}
GRID = {"kind": "latlon_grid", "cell_deg": 0.5, "bbox": [0, 0, 1, 1]}
INGESTS: dict[str, tuple[str, dict[str, Any]]] = {
    "bids.events": (
        "sub-01_task-lights_events.tsv",
        {
            "observation_map": {
                "observations": {"light": {"column": "trial_type", "levels": ["red", "blue"]}}
            }
        },
    ),
    "bpmn.engine.history": ("packing.csv", PACKING),
    "darwincore.occ": ("garden.zip", {"spatial": GRID}),
    "fhir.observation": (
        "indicator.fhir.json",
        {"code_map": {"urn:example:lamp|lit": {"factor": "lit", "categories": ["false", "true"]}}},
    ),
    "frictionless.package": ("datapackage.json", {"field_map": {"lit": {"factor": "lit"}}}),
    "geojson.features": ("marker.geojson", {"index": GRID}),
    "observation.jsonl": ("indicator.jsonl", {}),
    "ocel.log": ("packing.ocel.json", PACKING),
    "openmetrics.ingest": ("indicator.om", {"metric_map": {"light_level": LEVEL}}),
    "opentelemetry.traces": ("packing.otlp.json", {**PACKING, "status_factor": "status"}),
    "sensorthings.api": (
        "indicator.sta.json",
        {"factors": {"Level": "level"}, "observation_map": {"level": {"discretize": [0, 5, 10]}}},
    ),
    "sosa.observations": ("indicator.sosa.ttl", {"property_map": {"urn:example:level": LEVEL}}),
    "xapi.statements": (
        "lesson.xapi.json",
        {
            "observation_labels": ["finished"],
            "verb_map": {"https://example.org/verbs/finished": "finished"},
            "completion_factor": "complete",
        },
    ),
    "xes.log": ("packing.xes", PACKING),
}
MATCHING_STREAMS = (
    ("bpmn.engine.history", "ocel.log", "xes.log"),
    ("frictionless.package", "observation.jsonl"),
    ("openmetrics.ingest", "sensorthings.api", "sosa.observations"),
)
# Start these comparisons from a measured graph. No sidecar is supplied on reimport.
PROJECTIONS = {
    "bpmn.process": ("plantuml.activity",),
    DOOR: (
        "catlab.acset",
        "gambit.efg",
        "jsoncanvas.board",
        "jsonld.cir",
        "lts.aut",
        "mermaid.er",
        "mermaid.flowchart",
        "mermaid.gantt",
        "mermaid.mindmap",
        "mermaid.sequence",
        "pddl.export",
        "plantuml.state",
        "pomdpx.appl",
        "rddl.ippc",
        "rdf.turtle",
        "scxml.statechart",
        "uai.pgm",
        "xstate.machine",
    ),
}
# Produce the files only. No solver, proof assistant or generated code runs.
EXPORTS: dict[str, dict[str, Any]] = {
    "alloy.export": {},
    "behaviortree.xml": {"plan": ["press", "wait"]},
    "coq.certificate": {},
    "hddl.export": {},
    "icd203.lexicon": {},
    "langgraph.export": {"plan": ["press", "wait"]},
    "lean.certificate": {},
    "lustre.kind2": {},
    "maude.spec": {},
    "mcrl2.spec": {},
    "midi.export": {"beliefs": {"s": [[1, 0], [0.25, 0.75]]}},
    "modest.model": {},
    "ppddl.export": {},
    "prismgames.export": {},
    "promela.export": {},
    "prov.o": {},
    "rocrate.package": {},
    "smtlib.check": {},
    "smv.export": {},
    "tla.export": {},
    "uppaal.xml": {},
}


def _inputs(payload: bytes) -> dict[str, bytes]:
    files = {name: text.encode() for name, text in yaml.safe_load(payload).items()}
    # Store the members verbatim in a fixed order. ZipInfo otherwise varies by host.
    buffer = io.BytesIO()
    with ZipFile(buffer, "w") as archive:
        for name in ("meta.xml", "occurrences.csv"):
            member = ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
            member.create_system = 3
            member.external_attr = 0o100644 << 16
            archive.writestr(member, files.pop(name))
    files["garden.zip"] = buffer.getvalue()
    expected = set(FILE_TRIPS.values()) | set(IMPORTS.values()) | {f for f, _ in INGESTS.values()}
    if set(files) != expected:
        raise ValueError(f"Unexpected gallery input set: {sorted(set(files) ^ expected)}")
    return files


def _stage(models: Models, name: str, stage: dict[str, Any]) -> dict[str, Any]:
    operation = stage["operation"]
    if stage["connector"] != name or not Outcome(stage["outcome"]).succeeded or stage.get("tools"):
        raise ValueError(f"{name} {operation} did not succeed locally: {stage['reasons']}")
    keep = ("operation", "outcome", "artifacts", "cir_graph_id")
    item = {k: stage[k] for k in keep if k in stage}
    if stage["inputs"]:
        item["input"] = stage["inputs"]
    if stage["diagnostics"]:
        item["diagnostics"] = [d["code"] for d in stage["diagnostics"]]
    loss = stage.get("loss")
    if loss is None:
        raise ValueError(f"{name} {operation} omitted its loss report")
    if (
        schema_errors("loss-report", loss)
        or loss["connector"] != name
        or loss["direction"] != operation
        or any(side not in stage["artifacts"] for side in loss["sidecars"])
    ):
        raise ValueError(f"{name} has an inconsistent loss report or sidecar")
    item.update(models.loss(loss))
    if profile := stage.get("data", {}).get("mapping_profile"):
        item["mapping_profile"] = profile
    return item


def _trip(models: Models, name: str, source: Path | CIRGraph) -> dict[str, Any]:
    result = roundtrip(name, source, config=DEFAULTS)
    if (
        not result.outcome.succeeded
        or not result.data.get("pass")
        or result.data["differences"]
        or result.data["level_claimed"] != result.data["level_achieved"]
    ):
        raise ValueError(f"{name} comparison failed: {result.reasons}")
    stages = [_stage(models, name, s) for s in result.data["stages"]]
    expected = ["export", "import"]
    if isinstance(source, Path):
        expected.insert(0, "import")
    artifacts = models.artifacts(result)
    primary = artifacts[0]
    if (
        [s["operation"] for s in stages] != expected
        or stages[-2]["artifacts"] != artifacts
        or stages[-1]["input"] != [{"name": primary["name"], "hash": primary["hash"]}]
        or not stages[-1].get("cir_graph_id")
        or result.tools
    ):
        raise ValueError(f"{name} did not reimport the primary export")
    models.reimport(result)
    return {
        "operation": "roundtrip",
        "outcome": result.outcome.value,
        "pass": result.data["pass"],
        "level": result.data["level_achieved"],
        "differences": result.data["differences"],
        "stages": stages,
    }


def _observations(result: OperationResult) -> dict[str, Any]:
    rows = [json.loads(line) for line in result.artifact("observations.jsonl").data.splitlines()]
    if (
        not rows
        or len(rows) != result.data["records"]
        or result.data["written"] != 0
        or any(
            row["connector"] != result.connector or schema_errors("observation", row)
            for row in rows
        )
    ):
        raise ValueError(f"Unexpected observation records from {result.connector}")
    return {
        "records": len(rows),
        "trust_profile": result.data["trust_profile"],
        "trust_profile_hash": result.data["trust_profile_hash"],
        "time_factor_value_hash": content_hash(
            [{k: row[k] for k in ("time", "factor", "value")} for row in rows]
        ),
    }


def _overlap(models: Models, path: Path) -> dict[str, Any]:
    """Give both UNIQUE rules the same input. Keep the failing bytes for replay."""
    original = path.read_bytes()
    data = original.replace(b'<inputEntry><text>"lit"', b'<inputEntry><text>"dark"')
    path.write_bytes(data)
    failed = import_("dmn.decision", path, config=DEFAULTS)
    codes = [d.code for d in failed.diagnostics]
    if (
        data == original
        or failed.outcome is not Outcome.FAILED
        or failed.inputs != [{"name": path.name, "hash": sha256_bytes(data)}]
        or failed.tools
        or failed.artifacts
        or codes != ["GC-DMN-003"]
    ):
        raise ValueError("Expected rejection of the overlapping DMN rules")
    models.file(data)
    return {
        "operation": failed.operation,
        "input": failed.inputs,
        "outcome": failed.outcome.value,
        "diagnostics": codes,
        "artifacts": [],
    }


def measure_examples(root: Path, models: Models, process: CIRGraph) -> dict[str, Any]:
    """Replay local file operations and projections of the measured source graphs."""
    payload = (root / INPUTS).read_bytes()
    files = _inputs(payload)
    cases: dict[str, Any] = {}
    graphs = {"bpmn.process": process}
    with TemporaryDirectory() as directory:
        for name, filename in {
            **FILE_TRIPS,
            **IMPORTS,
            **{k: v[0] for k, v in INGESTS.items()},
        }.items():
            path = Path(directory) / check_name(filename)
            data = files[filename]
            path.write_bytes(data)
            models.file(data)
            if name in INGESTS:
                _, params = INGESTS[name]
                result = ingest(name, path, params=params, config=DEFAULTS)
            else:
                result = import_(name, path, config=DEFAULTS)
            step = _stage(models, name, result.to_dict())
            if result.inputs != [{"name": filename, "hash": sha256_bytes(data)}]:
                raise ValueError(f"{name} read a different input")
            if result.artifacts:
                models.artifacts(result)
            if name in INGESTS:
                cases[name] = {**step, "params": params, **_observations(result)}
                continue
            if name == "owl.ontology":
                index = json.loads(result.artifact("ontology.index.json").data)
                cases[name] = {**step, "classes": len(index["classes"])}
                continue
            graph = result.cir
            if graph is None or not graph.nodes:
                raise ValueError(f"{name} import produced no model")
            graphs[name] = graph
            models.graph(graph)
            counts = {"nodes": len(graph.nodes), "edges": len(graph.edges)}
            if name in FILE_TRIPS:
                trip = _trip(models, name, path)
                if trip["stages"][0] != step:
                    raise ValueError(f"{name} failed to reproduce its first import")
                cases[name] = {
                    **trip,
                    **counts,
                    "input": result.inputs,
                    "cir_graph_id": graph.graph_id,
                }
            else:
                cases[name] = {**step, **counts}
        cases["dmn.decision"]["control"] = _overlap(
            models, Path(directory) / FILE_TRIPS["dmn.decision"]
        )

    for group in MATCHING_STREAMS:
        if len({cases[name]["time_factor_value_hash"] for name in group}) != 1:
            raise ValueError(f"Different times, factors or values for {group}")

    for source, projections in PROJECTIONS.items():
        graph = graphs[source]
        for name in projections:
            cases[name] = {
                "source": source,
                "cir_graph_id": graph.graph_id,
                **_trip(models, name, graph),
            }

    for name, params in EXPORTS.items():
        source = "ach.matrix" if name == "icd203.lexicon" else DOOR
        graph = graphs[source]
        if name in {"prov.o", "rocrate.package"}:
            # Add the measured source reference to a copy for these two provenance exports.
            graph = graph.copy()
            ref = cases[source]["input"][0]
            graph.provenance["source"] = {"name": ref["name"], "sha256": ref["hash"]}
        result = export(name, graph, params=params, config=DEFAULTS)
        models.artifacts(result)
        if result.cir is None or result.cir.graph_id != cases[source]["cir_graph_id"]:
            raise ValueError(f"{name} used a different source graph")
        cases[name] = {
            "source": source,
            **({"params": params} if params else {}),
            **_stage(models, name, result.to_dict()),
        }
    return {"example_inputs": {"path": INPUTS, "hash": sha256_bytes(payload)}, "examples": cases}


def render_examples(
    root: Path, report: dict[str, Any], losses: Callable[[dict[str, Any]], str]
) -> tuple[list[str], dict[str, str]]:
    """Link measured operations to their tables. A failed control never gets a row."""
    if report["example_inputs"] != {"path": INPUTS, "hash": file_hash(root / INPUTS)}:
        raise ValueError("Gallery examples differ from the distributed inputs")
    cases = report["examples"]
    links: dict[str, str] = {}
    sources = {name: source for source, names in PROJECTIONS.items() for name in names}
    control = cases["dmn.decision"]["control"]
    if (
        control["outcome"] != "failed"
        or control["diagnostics"] != ["GC-DMN-003"]
        or control["artifacts"]
        or control["input"] == cases["dmn.decision"]["input"]
    ):
        raise ValueError("Missing rejection of overlapping decision rules")

    def detail(stage: dict[str, Any]) -> str:
        if not Outcome(stage["outcome"]).succeeded:
            raise ValueError("An unsuccessful stage cannot count as a local example")
        if not stage.get("loss_report"):
            raise ValueError("Missing loss report for a local example")
        warning = "**Warning** · " if stage["outcome"] == "ok_with_warnings" else ""
        return warning + losses(stage)

    def trips(inputs: dict[str, str], anchor: str) -> list[str]:
        rows = []
        for name, expected in sorted(inputs.items()):
            case = cases[name]
            source = case["source"] if "source" in case else case["input"][0]["name"]
            if (
                source != expected
                or not Outcome(case["outcome"]).succeeded
                or not case["pass"]
                or case["differences"]
            ):
                raise ValueError(f"Failed local comparison for {name}")
            level = case["level"]
            links[name] = f"[{level} round trip](#{anchor})"
            details = " | ".join(detail(stage) for stage in case["stages"])
            rows.append(f"| `{name}` | `{source}` | {level} | {details} |")
        return rows

    lines = [
        "## Local examples",
        "",
        f"These {len(cases)} examples use [fictional inputs](../{INPUTS}) and the order process. "
        "The [replay code](../scripts/gallery_examples.py) writes temporary files and calls "
        "the public API. No external service, device, solver or generated program runs. "
        "**Warning** marks a stage that returned `ok_with_warnings`. "
        "“None recorded” means the report lists no losses for that input and projection. "
        "It does not establish that the original file can be reconstructed.",
        "",
        "Use `examples` in the JSON report to find a connector by ID. With `--include-models`, "
        "look up `input[0].hash` in `models.files` for a file case. For a graph case, "
        "`source` names the connector that read the input. Look up `cir_graph_id` in "
        "`models.cir` and follow `stages` to the exported files and reimported graph.",
        "",
        "### File round trips",
        "",
        "A door can close while waiting. Pressing the button opens a closed door with "
        "probability 0.75. The indicator is wrong one time in eight. The Bayesian network "
        "uses the same indicator with a different prior. The decision table maps a dark "
        "reading to a press. A separate CWL example describes the ports of an abstract task.",
        "",
        "L0 compares metadata, L1 compares structure and L2 compares parameters within each "
        "connector’s projection. Each comparison starts after the first import. The gallery "
        "reimports the primary export without a recovery sidecar.",
        "",
        "| Connector | Input | Level | Import losses | Export losses | Reimport losses |",
        "| --- | --- | --- | --- | --- | --- |",
        *trips(FILE_TRIPS, "file-round-trips"),
        "",
        "The decision table also has a negative control. Giving both UNIQUE rules "
        "the same input fails with `GC-DMN-003` and produces no artifacts. "
        "The rejected input is under `dmn.decision` → `control`.",
        "",
        "### Graph round trips",
        "",
        "Each row starts from the named source graph and compares the result of "
        "exporting and reimporting it. A passing projection can still lose information.",
        "",
        "| Connector | Source | Level | Export losses | Reimport losses |",
        "| --- | --- | --- | --- | --- |",
        *trips(sources, "graph-round-trips"),
        "",
        "### File imports",
        "",
        "AADL, Capella and UML describe the same two deterministic door actions. "
        "The API catalogs are declarations. The ROS example reads a binding only. "
        "The ontology import builds a class index.",
        "",
        "| Connector | Input | Result | Import losses |",
        "| --- | --- | --- | --- |",
    ]
    for name in sorted(IMPORTS):
        case = cases[name]
        size = (
            f"{case['classes']} classes"
            if "classes" in case
            else f"{case['nodes']} nodes, {case['edges']} edges"
        )
        links[name] = "[Import](#file-imports)"
        lines.append(f"| `{name}` | `{case['input'][0]['name']}` | {size} | {detail(case)} |")

    records = sum(cases[name]["records"] for name in INGESTS)
    lines += [
        "",
        "### Local observations",
        "",
        f"These files produce {records} records. Replay compares ordered times, factors and "
        "values for the packing events (BPMN history, OCEL, XES), the lamp (Frictionless, "
        "JSONL) and the light levels (OpenMetrics, SensorThings, SOSA). Each record keeps "
        "its own provenance and trust tier. The Darwin Core ZIP contains one presence and "
        "one absence. Only the presence becomes an observation.",
        "",
        "The JSONL example keeps the lamp indices. The XES example keeps the packing "
        "sequence under the supplied activity labels. Neither ingest produces a CIR. "
        "With `--include-models`, look up `loss_report` in `models.loss_reports`. The same "
        "example's `input` and `artifacts` hashes identify the files it describes.",
        "",
        "| Connector | Input | Records | Trust profile | Ingest losses |",
        "| --- | --- | --- | --- | --- |",
    ]
    for name in sorted(INGESTS):
        case = cases[name]
        links[name] = "[Ingest](#local-observations)"
        lines.append(
            f"| `{name}` | `{case['input'][0]['name']}` | {case['records']} | "
            f"`{case['trust_profile']}` | {detail(case)} |"
        )

    lines += [
        "",
        "### File exports",
        "",
        "These rows establish file generation only. Certificate files have no proof check. "
        "PROV-O and RO-Crate use a copy of the door graph with the measured input name and hash.",
        "",
        "| Connector | Source | Files | Export losses |",
        "| --- | --- | --- | --- |",
    ]
    for name in sorted(EXPORTS):
        case = cases[name]
        files = ", ".join(f"`{a['name']}`" for a in case["artifacts"])
        links[name] = "[Export](#file-exports)"
        lines.append(f"| `{name}` | `{case['source']}` | {files} | {detail(case)} |")
    if links.keys() != cases.keys():
        raise ValueError("Unexpected local gallery cases")
    return lines, links
