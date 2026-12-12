"""``sedml.experiment``: SED-ML experiment descriptions <-> CIR sessions (#81).

Import reads SED-ML Level 1 (Versions 1-4) in this process (:mod:`.document`)
and maps it to CIR: models -> ``Artifact`` nodes whose ``changeAttribute``
changes are parameter ``Annotation`` nodes; simulations and tasks -> ``Process``
nodes (the task is a session step over a model and a simulation); data
generators -> observation ``Variable`` nodes (the observation modalities) with
their variables' model targets; outputs -> ``Artifact`` nodes. The normalized
document is ``metadata.sedml.document``, and the session (one step per task,
with its time grid) is ``metadata.sedml.session``.

Models are linked when their source is given (``models`` or ``base_dir``):
every change and variable target must name an entity of that SBML or CellML
file, else ``GC-SEDML-010``. Export writes SED-ML Level 1 Version 4: the
document of a SED-ML import, or, for an ``sbml.model``/``petab.problem``
model, a time course over its states and outputs (the session as an
experiment). ``validate_target`` runs libSEDML's reader in the pinned
``sedml`` tool (a lease).
"""

from __future__ import annotations

import copy
from pathlib import Path, PurePosixPath
from typing import Any

from gnn_connector.cir.graph import CIRGraph, Edge, EdgeKind, Node, NodeKind, Origin, Role
from gnn_connector.connectors.base import Connector, Options, Source
from gnn_connector.connectors.sedml.document import (
    SBML_L3V2,
    TIME_SYMBOLS,
    SedmlError,
    math_ci,
    read,
    write,
)
from gnn_connector.connectors.sysbio.probe import ProbeResult, run_probe
from gnn_connector.connectors.sysbio.xml import XmlError, local, parse
from gnn_connector.core.admission import AdmissionRequest, AdmissionResult, evaluate
from gnn_connector.core.diagnostics import Span, error, warning
from gnn_connector.core.fidelity import Level
from gnn_connector.core.hashing import sha256_bytes
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import Artifact, OperationResult

TOOL = "sedml"
CHILD = Path(__file__).with_name("child.py")
TOOL_SCHEMA = "gnn-connector/sedml-tool/v1"
MEDIA_TYPE = "application/sedml+xml"
CVODE = "KISAO:0000019"
LINKED = ("species", "parameter", "compartment", "reaction", "variable", "component")


def probe(data: bytes) -> ProbeResult:
    request = {"document": "experiment.sedml"}
    return run_probe(TOOL, CHILD, request, {"experiment.sedml": data}, TOOL_SCHEMA)


def model_ids(data: bytes) -> dict[str, set[str]]:
    """Ids by element kind in an SBML (any level) or CellML file (safe XML)."""
    root = parse(data)
    out: dict[str, set[str]] = {}
    for element in root.iter():
        kind = local(element.tag)
        ident = element.get("id") or (
            element.get("name") if kind in ("variable", "component") else None
        )
        if kind in LINKED and ident:
            out.setdefault(kind, set()).add(ident)
    return out


def _resolve(name: str, given: dict[str, bytes], base: Path | None) -> bytes | None:
    if name in given:
        return given[name]
    pure = PurePosixPath(name)
    if base is None or pure.is_absolute() or ".." in pure.parts or ":" in name:
        return None
    path = (base / pure).resolve()
    if path.is_relative_to(base.resolve()) and path.is_file():
        return path.read_bytes()
    return None


def build_cir(doc: dict[str, Any], origin: Origin) -> CIRGraph:
    graph = CIRGraph()

    def node(node_id: str, kind: NodeKind, attrs: dict[str, Any]) -> None:
        graph.add_node(
            Node(node_id, kind, origin, {k: v for k, v in attrs.items() if v is not None})
        )

    def edge(a: str, b: str, kind: EdgeKind, attrs: dict[str, Any] | None = None) -> None:
        graph.add_edge(Edge(a, b, kind, origin, attrs or {}))

    for model in doc["models"]:
        node(
            f"m:{model['id']}",
            NodeKind.ARTIFACT,
            {
                "name": model.get("name") or model["id"],
                "language": model.get("language"),
                "source": model.get("source"),
                "sedml_class": "model",
            },
        )
        for index, change in enumerate(model["changes"]):
            entity = change.get("entity") or {}
            cid = f"chg:{model['id']}/{index}"
            node(
                cid,
                NodeKind.ANNOTATION,
                {
                    "name": entity.get("id") or change["target"],
                    "target": change["target"],
                    "value": change["new_value"],
                    "entity": entity or None,
                    "sedml_class": "changeAttribute",
                },
            )
            edge(f"m:{model['id']}", cid, EdgeKind.ANNOTATED_BY)
    for sim in doc["simulations"]:
        node(
            f"s:{sim['id']}",
            NodeKind.PROCESS,
            {
                "name": sim.get("name") or sim["id"],
                "sedml_class": sim["class"],
                "algorithm": sim["algorithm"].get("kisaoID"),
            },
        )
    for task in doc["tasks"]:
        tid = f"t:{task['id']}"
        node(tid, NodeKind.PROCESS, {"name": task.get("name") or task["id"], "sedml_class": "task"})
        edge(tid, f"m:{task['modelReference']}", EdgeKind.DEPENDS_ON, {"role": "model"})
        edge(tid, f"s:{task['simulationReference']}", EdgeKind.DEPENDS_ON, {"role": "simulation"})
    for order, generator in enumerate(doc["data_generators"]):
        gid = f"dg:{generator['id']}"
        node(
            gid,
            NodeKind.VARIABLE,
            {
                "name": generator["id"],
                "role": Role.OBSERVATION.value,
                "dimensions": [1],
                "dtype": "float",
                "domain": {"type": "continuous", "dim": 1},
                "description": generator.get("name"),
                "math": generator.get("math"),
                "observes": [
                    (v.get("entity") or {}).get("id") or v.get("symbol")
                    for v in generator["variables"]
                ],
                "order": order,
            },
        )
        for task in sorted(
            {v["taskReference"] for v in generator["variables"] if v.get("taskReference")}
        ):
            edge(gid, f"t:{task}", EdgeKind.OBSERVES)
    for output in doc["outputs"]:
        oid = f"o:{output['id']}"
        node(
            oid,
            NodeKind.ARTIFACT,
            {"name": output.get("name") or output["id"], "sedml_class": output["class"]},
        )
        refs = sorted(
            {
                item[key]
                for item in output["items"]
                for key in ("dataReference", "xDataReference", "yDataReference", "zDataReference")
                if key in item
            }
        )
        for ref in refs:
            edge(oid, f"dg:{ref}", EdgeKind.DEPENDS_ON)
    sims = {s["id"]: s for s in doc["simulations"]}
    session = []
    for task in doc["tasks"]:
        sim = sims[task["simulationReference"]]
        step: dict[str, Any] = {
            "task": task["id"],
            "model": task["modelReference"],
            "simulation": sim["id"],
            "kind": sim["class"],
            "algorithm": sim["algorithm"].get("kisaoID"),
        }
        if sim["class"] == "uniformTimeCourse":
            span = sim["outputEndTime"] - sim["outputStartTime"]
            step["grid"] = {
                "start": sim["initialTime"],
                "output_start": sim["outputStartTime"],
                "end": sim["outputEndTime"],
                "steps": sim["numberOfSteps"],
                "interval": span / sim["numberOfSteps"] if sim["numberOfSteps"] else None,
            }
        elif sim["class"] == "oneStep":
            step["grid"] = {"step": sim.get("step")}
        session.append(step)
    graph.metadata.update(
        {
            "model_name": "SED-ML experiment",
            "model_kind": "structural",
            "sedml": {"document": doc, "session": session},
        }
    )
    return graph


def experiment_for(cir: CIRGraph, params: dict[str, Any]) -> dict[str, Any] | None:
    """A time course over a linearized model's states and outputs (sbml.model, petab.problem)."""
    record = cir.metadata.get("sbml") or cir.metadata.get("petab")
    if not isinstance(record, dict) or not record.get("states"):
        return None
    paths = {
        "species amount": "listOfSpecies/sbml:species",
        "species (rate rule)": "listOfSpecies/sbml:species",
        "species": "listOfSpecies/sbml:species",
        "compartment size (rate rule)": "listOfCompartments/sbml:compartment",
        "compartment size": "listOfCompartments/sbml:compartment",
        "parameter (rate rule)": "listOfParameters/sbml:parameter",
        "parameter": "listOfParameters/sbml:parameter",
    }
    quantities = list(record["states"])
    quantities += [
        o
        for o in record.get("outputs") or []
        if o.get("kind") in paths and o["id"] not in {q["id"] for q in quantities}
    ]
    generators = [
        {
            "id": "dg_time",
            "name": "time",
            "variables": [{"id": "time", "symbol": TIME_SYMBOLS[0], "taskReference": "task"}],
            "parameters": [],
            "math": "time",
            "mathml": math_ci("time"),
        }
    ]
    for quantity in quantities:
        path = paths.get(str(quantity.get("kind")))
        if path is None:
            continue
        ident = quantity["id"]
        generators.append(
            {
                "id": f"dg_{ident}",
                "name": quantity.get("name") or ident,
                "variables": [
                    {
                        "id": f"v_{ident}",
                        "target": f"/sbml:sbml/sbml:model/sbml:{path}[@id='{ident}']",
                        "taskReference": "task",
                    }
                ],
                "parameters": [],
                "math": f"v_{ident}",
                "mathml": math_ci(f"v_{ident}"),
            }
        )
    end = float(params.get("end", 10.0))
    steps = int(params.get("steps", 100))
    return {
        "level": 1,
        "version": 4,
        "namespaces": {"sbml": SBML_L3V2},
        "models": [
            {
                "id": "model",
                "name": cir.metadata.get("model_name"),
                "language": "urn:sedml:language:sbml",
                "source": str(params.get("model_source", "model.xml")),
                "changes": [],
            }
        ],
        "simulations": [
            {
                "id": "time_course",
                "class": "uniformTimeCourse",
                "initialTime": 0.0,
                "outputStartTime": 0.0,
                "outputEndTime": end,
                "numberOfSteps": steps,
                "algorithm": {"kisaoID": str(params.get("kisao", CVODE)), "parameters": []},
            }
        ],
        "tasks": [{"id": "task", "modelReference": "model", "simulationReference": "time_course"}],
        "data_generators": generators,
        "outputs": [
            {
                "id": "report",
                "class": "report",
                "name": "states and outputs",
                "items": [
                    {"id": f"ds_{g['id'][3:]}", "label": g["name"], "dataReference": g["id"]}
                    for g in generators
                ],
            }
        ],
        "skipped": [],
    }


class SedmlExperimentConnector(Connector):
    def admit(self, request: AdmissionRequest) -> AdmissionResult:
        return evaluate(self.manifest, request, missing_tools=[])  # libSEDML only validates

    def import_(self, src: Source, opts: Options | None = None) -> OperationResult:
        params = dict(opts.params) if opts else {}
        try:
            doc = read(src.data)
        except SedmlError as exc:
            return OperationResult.failed(
                "import", self.id, str(exc), [error("GC-SEDML-001", str(exc), span=Span(src.name))]
            )
        graph = build_cir(doc, Origin(self.id, src.hash))
        loss = LossReport(self.id, "import", self.claimed_level("import"))
        if doc["skipped"]:
            loss.add(
                LossItem(
                    "LOSS-SEDML-UNMAPPED",
                    LossSeverity.WARN,
                    "not mapped: " + "; ".join(doc["skipped"]),
                )
            )
        result = OperationResult(
            "import", self.id, Outcome.OK, cir=graph, loss=loss, inputs=[src.ref()]
        )
        given = {a.name: a.data for a in params.get("models") or []}
        base = Path(params["base_dir"]) if params.get("base_dir") else None
        linked: dict[str, Any] = {}
        for model in doc["models"]:
            source = str(model.get("source") or "")
            data = _resolve(source, given, base) if source and not source.startswith("#") else None
            if data is None:
                linked[model["id"]] = {"source": source, "resolved": False}
                continue
            try:
                ids = model_ids(data)
            except XmlError as exc:
                result.diagnostics.append(
                    error("GC-SEDML-011", f"model {model['id']} ({source}): {exc}")
                )
                continue
            unknown = []
            targets = [c.get("entity") for c in model["changes"]]
            targets += [
                v.get("entity")
                for g in doc["data_generators"]
                for v in g["variables"]
                if _task_model(doc, v.get("taskReference")) == model["id"]
            ]
            for entity in targets:
                if entity and not any(entity["id"] in group for group in ids.values()):
                    unknown.append(entity["id"])
            for ident in sorted(set(unknown)):
                result.diagnostics.append(
                    warning(
                        "GC-SEDML-010",
                        f"model {model['id']} ({source}) has no entity {ident!r}",
                        span=Span(src.name),
                    )
                )
            linked[model["id"]] = {
                "source": source,
                "resolved": True,
                "sha256": sha256_bytes(data),
                "targets": len([t for t in targets if t]),
                "unknown": sorted(set(unknown)),
            }
            graph.nodes[f"m:{model['id']}"].attrs["source_hash"] = sha256_bytes(data)
        result.data = {
            "models": [m["id"] for m in doc["models"]],
            "tasks": [t["id"] for t in doc["tasks"]],
            "observations": [g["id"] for g in doc["data_generators"]],
            "outputs": [o["id"] for o in doc["outputs"]],
            "linked": linked,
        }
        return result.settle()

    def export(self, cir: CIRGraph, opts: Options | None = None) -> OperationResult:
        params = dict(opts.params) if opts else {}
        loss = LossReport(self.id, "export", self.claimed_level("export"))
        record = cir.metadata.get("sedml")
        if isinstance(record, dict) and isinstance(record.get("document"), dict):
            doc = copy.deepcopy(record["document"])
        else:
            generated = experiment_for(cir, params)
            if generated is None:
                return OperationResult.unsupported(
                    "export",
                    self.id,
                    "sedml.experiment exports SED-ML imports and linearized models "
                    "(sbml.model, petab.problem); this CIR is neither",
                )
            doc = generated
            loss.add(
                LossItem(
                    "LOSS-SEDML-LINEARIZATION-NOT-ENCODED",
                    LossSeverity.INFO,
                    "the experiment simulates the source model; the linearization (F, H, Q, R) is "
                    "not part of SED-ML",
                )
            )
        if doc.get("version") != 4:
            loss.add(
                LossItem(
                    "LOSS-SEDML-VERSION",
                    LossSeverity.INFO,
                    f"SED-ML Level 1 Version {doc.get('version')} is written as Version 4",
                )
            )
        try:
            text = write(doc)
        except (XmlError, KeyError) as exc:
            return OperationResult.failed("export", self.id, f"cannot write SED-ML: {exc}")
        return OperationResult(
            "export",
            self.id,
            Outcome.OK,
            loss=loss,
            artifacts=[Artifact("experiment.sedml", MEDIA_TYPE, text)],
            data={
                "tasks": [t["id"] for t in doc["tasks"]],
                "data_generators": len(doc["data_generators"]),
            },
        ).settle()

    def projection(self, graph: CIRGraph, level: Level) -> dict[str, Any]:
        doc = copy.deepcopy((graph.metadata.get("sedml") or {}).get("document") or {})
        doc.pop("skipped", None)
        doc.pop("version", None)  # written as Version 4
        return doc

    def validate_target(self, artifact: Artifact) -> OperationResult:
        """libSEDML's reader on a SED-ML document (``unavailable`` without the tool)."""
        checked = probe(artifact.data)
        if checked.outcome is Outcome.UNAVAILABLE:
            return OperationResult.unavailable("validate_target", self.id, str(checked.reason))
        if not checked.ok:
            return OperationResult.failed("validate_target", self.id, str(checked.reason))
        diagnostics = [
            (error if m.get("severity") in ("error", "fatal") else warning)(
                "GC-SEDML-020",
                f"libSEDML {m.get('id')}: {m.get('message')}",
                span=Span(file=artifact.name, line=m.get("line") or None),
                origin="libsedml",
                upstream=m,
            )
            for m in checked.data.get("errors") or []
        ]
        return OperationResult(
            "validate_target",
            self.id,
            Outcome.OK,
            diagnostics=diagnostics,
            inputs=[artifact.ref()],
            data={k: checked.data.get(k) for k in ("level", "version", "libsedml")},
            tools=[checked.tool] if checked.tool else [],
        ).settle()


def _task_model(doc: dict[str, Any], task: str | None) -> str | None:
    for item in doc["tasks"]:
        if item["id"] == task:
            return str(item["modelReference"])
    return None
