"""``cwl.workflow``: CWL workflows as process CIR, and process CIR as CWL (SPEC 23.10, W8).

Common Workflow Language v1.0-v1.2 (YAML or JSON). Nothing is executed: this
connector reads and writes descriptions; ``validate_target`` runs the pinned
``cwltool --validate`` in a lease.

* **Import**: every workflow step becomes a ``Process`` node ``cwl:<step>``
  (its ``run`` class, ``doc`` and, for a command-line tool, its base command
  as text), every workflow input and output an ``Artifact`` node
  (``cwl:input:<id>``, ``cwl:output:<id>``) with its CWL type, and every data
  link a ``flows_to`` edge from the producer (an input or a step) to the
  consumer, keeping both port names. Scatter, conditions (``when``),
  ``valueFrom``/default values, requirements and hints are reported, never
  evaluated.
* **Export**: the ``Process`` nodes of a process CIR become steps running an
  abstract CWL v1.2 ``Operation`` (no implementation is invented); their
  dependencies (``flows_to`` paths through events, gateways and artifacts)
  become data links, with the port names and types an import recorded, or a
  ``done`` port per producer. ``run_plan: true`` exports the GNN-Connector
  pipeline C0-C10 (:func:`run_plan`) instead of the model.

YAML is read with ``yaml.safe_load`` after counting aliases (alias bombs are
refused); ``$import``, ``$include`` and ``$mixin`` are refused (no file or
network access), ``run`` references to other files are kept as names.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Iterable, Mapping
from typing import Any

import yaml

from gnn_connector.cir.graph import CIRGraph, Edge, EdgeKind, Node, NodeKind, Origin
from gnn_connector.connectors.base import Connector, Options, Source
from gnn_connector.core.diagnostics import Diagnostic, error, warning
from gnn_connector.core.fidelity import Level
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import Artifact, OperationResult
from gnn_connector.runtime import tools

TOOL = "cwl"
MEDIA_TYPE = "application/x-yaml"
VERSIONS = ("v1.0", "v1.1", "v1.2")
MAX_ALIASES = 100
MAX_STEPS = 10_000
FORBIDDEN = ("$import", "$include", "$mixin")
_ID = re.compile(r"[^A-Za-z0-9_]")

# SPEC 15.2: the connector run C0-C10, with the data each step reads and writes.
PIPELINE = (
    (
        "C0",
        "preflight",
        "Check tools, versions, network policy",
        ["models", "connectors"],
        ["preflight"],
    ),
    ("C1", "import", "Target to CIR to GNN", ["models", "preflight"], ["cir"]),
    ("C2", "validate", "GNN validate and CIR checks", ["cir"], ["validation"]),
    ("C3", "admit", "Admission matrix", ["cir", "validation", "connectors"], ["admission"]),
    ("C4", "export", "GNN to target(s)", ["cir", "admission"], ["artifacts"]),
    ("C5", "roundtrip", "Fidelity checks", ["cir", "artifacts"], ["fidelity"]),
    ("C6", "ingest", "Observation streams", ["cir", "observations"], ["streams"]),
    ("C7", "plan", "Policies to artifacts and masks", ["cir", "streams"], ["plans"]),
    ("C8", "simulate", "Co-simulation or simulation backend", ["plans"], ["traces"]),
    (
        "C9",
        "attest",
        "Provenance bundle",
        ["artifacts", "fidelity", "streams", "traces"],
        ["attestation"],
    ),
    (
        "C10",
        "report",
        "Connector report with loss and evidence",
        ["attestation", "fidelity", "admission"],
        ["report"],
    ),
)
PIPELINE_INPUTS = {"models": "File[]", "connectors": "string[]", "observations": "File[]"}


class CwlError(ValueError):
    pass


# ------------------------------------------------------------------ reading
def load_document(data: bytes) -> Any:
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise CwlError(f"not UTF-8: {exc}") from None
    try:
        aliases = sum(1 for event in yaml.parse(text) if isinstance(event, yaml.AliasEvent))
        if aliases > MAX_ALIASES:
            raise CwlError(f"more than {MAX_ALIASES} YAML aliases (alias expansion refused)")
        document = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise CwlError(f"malformed YAML/JSON: {str(exc)[:200]}") from None
    except RecursionError:
        raise CwlError("document nested too deeply") from None
    _forbid(document, 0)
    return document


def _forbid(node: Any, depth: int) -> None:
    if depth > 64:
        raise CwlError("document nested deeper than 64")
    if isinstance(node, dict):
        bad = [k for k in node if k in FORBIDDEN]
        if bad:
            raise CwlError(f"{bad[0]} is refused: no file or network access")
        for value in node.values():
            _forbid(value, depth + 1)
    elif isinstance(node, list):
        for value in node:
            _forbid(value, depth + 1)


def _items(value: Any, key: str = "id") -> list[dict[str, Any]]:
    """CWL's map or list forms of inputs, outputs, steps and step inputs, as a list."""
    if value is None:
        return []
    if isinstance(value, Mapping):
        out = []
        for name, body in value.items():
            entry = dict(body) if isinstance(body, Mapping) else {"_short": body}
            entry[key] = str(name)
            out.append(entry)
        return out
    if isinstance(value, list):
        return [dict(v) if isinstance(v, Mapping) else {key: str(v)} for v in value]
    raise CwlError(f"expected a list or map, found {type(value).__name__}")


def _local(ref: str) -> str:
    """``#main/step/out`` or ``step/out`` -> ``step/out``; ``#x`` -> ``x``."""
    ref = ref.split("#", 1)[-1]
    return ref.removeprefix("main/")


def _type_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, sort_keys=True)


def main_process(document: Any) -> dict[str, Any]:
    if isinstance(document, dict) and "$graph" in document:
        graph = document["$graph"]
        if not isinstance(graph, list):
            raise CwlError("$graph is not a list")
        mains = [p for p in graph if isinstance(p, dict) and _local(str(p.get("id", ""))) == "main"]
        workflows = [p for p in graph if isinstance(p, dict) and p.get("class") == "Workflow"]
        chosen = mains or workflows[:1]
        if not chosen:
            raise CwlError("$graph has no #main and no Workflow")
        process = dict(chosen[0])
        process.setdefault("cwlVersion", document.get("cwlVersion"))
        return process
    if not isinstance(document, dict):
        raise CwlError("a CWL document is an object")
    return document


# ------------------------------------------------------------------ connector
class CwlWorkflowConnector(Connector):
    """Implements the directions declared in ``cwl.workflow.yaml``."""

    def admit(self, request: Any) -> Any:
        from gnn_connector.core.admission import evaluate

        # Reading and writing CWL needs no tool; validate_target reports `unavailable` itself.
        return evaluate(self.manifest, request, missing_tools=[])

    # ---------------------------------------------------------------- import
    def import_(self, src: Source, opts: Options | None = None) -> OperationResult:
        try:
            process = main_process(load_document(src.data))
            graph, loss_items, diagnostics = self._to_cir(process, src)
        except CwlError as exc:
            return OperationResult.failed(
                "import", self.id, str(exc), [error("GC-CWL-001", str(exc))]
            )
        loss = LossReport(self.id, "import", self.claimed_level("import"))
        loss.extend(loss_items)
        result = OperationResult(
            "import",
            self.id,
            Outcome.OK,
            diagnostics=diagnostics,
            inputs=[src.ref()],
            cir=graph,
            loss=loss,
            data={
                "cwlVersion": process.get("cwlVersion"),
                "steps": sum(1 for n in graph.nodes.values() if n.kind is NodeKind.PROCESS),
                "links": len(graph.edges),
            },
        )
        return result.settle()

    def _to_cir(
        self, process: dict[str, Any], src: Source
    ) -> tuple[CIRGraph, list[LossItem], list[Diagnostic]]:
        version = process.get("cwlVersion")
        if version not in VERSIONS:
            raise CwlError(f"cwlVersion {version!r} is not one of {', '.join(VERSIONS)}")
        if process.get("class") != "Workflow":
            raise CwlError(f"class {process.get('class')!r} is not Workflow")
        origin = Origin(self.id, src.hash)
        graph = CIRGraph()
        diagnostics: list[Diagnostic] = []
        counts: dict[str, int] = {}

        def count(key: str) -> None:
            counts[key] = counts.get(key, 0) + 1

        order = 0
        for role, items in (("input", process.get("inputs")), ("output", process.get("outputs"))):
            for item in _items(items):
                ident = _local(str(item["id"]))
                cwl_type = item.get("type", item.get("_short", "Any"))
                attrs: dict[str, Any] = {
                    "name": ident,
                    "cwl_role": role,
                    "cwl_type": _type_text(cwl_type),
                    "order": order,
                }
                for key in ("doc", "label"):
                    if isinstance(item.get(key), str):
                        attrs[key] = item[key]
                if role == "output":
                    source = item.get("outputSource")
                    attrs["output_source"] = (
                        [_local(s) for s in (source if isinstance(source, list) else [source])]
                        if source
                        else []
                    )
                graph.add_node(Node(f"cwl:{role}:{ident}", NodeKind.ARTIFACT, origin, attrs))
                order += 1
        steps = _items(process.get("steps"))
        if len(steps) > MAX_STEPS:
            raise CwlError(f"more than {MAX_STEPS} steps (GC-PRF-001)")
        for step in steps:
            ident = _local(str(step["id"]))
            run = step.get("run")
            attrs = {"name": ident, "order": order, "cwl_step": True}
            if isinstance(run, Mapping):
                attrs["run_class"] = str(run.get("class"))
                if run.get("class") == "CommandLineTool" and run.get("baseCommand") is not None:
                    base = run["baseCommand"]
                    attrs["base_command"] = (
                        " ".join(map(str, base)) if isinstance(base, list) else str(base)
                    )
                    count("commands")
                if run.get("class") == "Workflow":
                    count("subworkflows")
                if run.get("class") == "ExpressionTool":
                    count("expressions")
                if run.get("requirements") or run.get("hints"):
                    count("requirements")
            elif isinstance(run, str):
                attrs["run"] = run
                count("references")
            else:
                diagnostics.append(warning("GC-CWL-002", f"step {ident}: no run"))
            for key in ("doc", "label"):
                if isinstance(step.get(key), str):
                    attrs[key] = step[key]
            outs = [
                _local(str(o.get("id") if isinstance(o, Mapping) else o))
                for o in _items(step.get("out"))
            ]
            attrs["outputs"] = [o.split("/")[-1] for o in outs]
            if step.get("scatter"):
                attrs["scatter"] = (
                    step["scatter"] if isinstance(step["scatter"], str) else list(step["scatter"])
                )
                count("scatter")
            if step.get("when"):
                attrs["when"] = str(step["when"])
                count("when")
            if step.get("requirements") or step.get("hints"):
                count("requirements")
            graph.add_node(Node(f"cwl:{ident}", NodeKind.PROCESS, origin, attrs))
            order += 1
        for step in steps:
            ident = _local(str(step["id"]))
            for entry in _items(step.get("in")):
                port = _local(str(entry["id"])).split("/")[-1]
                sources = entry.get("source", entry.get("_short"))
                if entry.get("valueFrom") is not None or entry.get("default") is not None:
                    count("values")
                for source in (
                    sources if isinstance(sources, list) else [sources] if sources else []
                ):
                    self._link(graph, str(source), f"cwl:{ident}", port, origin, diagnostics)
        for node in list(graph.nodes.values()):
            if node.get("cwl_role") == "output":
                for source in node.get("output_source") or []:
                    self._link_output(graph, str(source), node.id, origin, diagnostics)
        if process.get("requirements") or process.get("hints"):
            count("requirements")
        graph.metadata = {
            "model_kind": "process",
            "model_kinds": ["structural"],
            "cwl": {
                "cwlVersion": version,
                **{k: process[k] for k in ("label", "doc") if isinstance(process.get(k), str)},
            },
        }
        return graph, self._import_loss(counts), diagnostics

    @staticmethod
    def _link(
        graph: CIRGraph,
        source: str,
        target: str,
        port: str,
        origin: Origin,
        diagnostics: list[Diagnostic],
    ) -> None:
        local = _local(source)
        if "/" in local:
            step, out = local.split("/", 1)
            producer, attrs = f"cwl:{step}", {"source_port": out, "target_port": port}
        else:
            producer, attrs = f"cwl:input:{local}", {"source_port": local, "target_port": port}
        if producer not in graph.nodes:
            diagnostics.append(error("GC-CWL-003", f"{target}.{port}: unknown source {source!r}"))
            return
        graph.add_edge(Edge(producer, target, EdgeKind.FLOWS_TO, origin, attrs))

    @staticmethod
    def _link_output(
        graph: CIRGraph, source: str, target: str, origin: Origin, diagnostics: list[Diagnostic]
    ) -> None:
        local = _local(source)
        step, _, out = local.partition("/")
        producer = f"cwl:{step}" if out else f"cwl:input:{step}"
        if producer not in graph.nodes:
            diagnostics.append(error("GC-CWL-003", f"{target}: unknown outputSource {source!r}"))
            return
        attrs = {"source_port": out or step, "target_port": graph.nodes[target].get("name")}
        graph.add_edge(Edge(producer, target, EdgeKind.FLOWS_TO, origin, attrs))

    def _import_loss(self, counts: Mapping[str, int]) -> list[LossItem]:
        table = {
            "commands": (
                "LOSS-CWL-COMMAND",
                "command-line tool(s): base command kept as text, "
                "arguments, bindings and containers dropped",
            ),
            "subworkflows": ("LOSS-CWL-SUBWORKFLOW", "sub-workflow(s) read as one step"),
            "expressions": ("LOSS-CWL-EXPRESSION", "expression tool(s) never evaluated"),
            "references": ("LOSS-CWL-RUN-REF", "step(s) running another file, not resolved"),
            "scatter": ("LOSS-CWL-SCATTER", "scattered step(s): scatter kept as text"),
            "when": ("LOSS-CWL-WHEN", "conditional step(s): when kept as text, not evaluated"),
            "values": ("LOSS-CWL-VALUES", "step input(s) with default or valueFrom"),
            "requirements": ("LOSS-CWL-REQUIREMENTS", "requirement/hint block(s) dropped"),
        }
        return [
            LossItem(code, LossSeverity.INFO, f"{counts[key]} {what}")
            for key, (code, what) in table.items()
            if counts.get(key)
        ]

    # ---------------------------------------------------------------- export
    def export(self, cir: CIRGraph, opts: Options | None = None) -> OperationResult:
        params = dict(opts.params) if opts else {}
        source = run_plan() if params.get("run_plan") else cir
        steps = sorted(
            (n for n in source.nodes.values() if n.kind is NodeKind.PROCESS),
            key=lambda n: (n.get("order", 1 << 30), n.id),
        )
        if not steps:
            return OperationResult.unsupported(
                "export", self.id, "no Process nodes: CWL describes process structure, not a model"
            )
        names = _unique_ids([str(n.get("name", n.id)) for n in steps])
        step_of = {n.id: name for n, name in zip(steps, names, strict=True)}
        loss = LossReport(self.id, "export", self.claimed_level("export"))
        links, back_edges = self._dependencies(source, step_of)
        if back_edges:
            loss.add(
                LossItem(
                    "LOSS-CWL-CYCLE",
                    LossSeverity.WARN,
                    f"{back_edges} dependenc(ies) closing a cycle dropped (CWL is acyclic)",
                )
            )
        document = self._document(source, steps, step_of, links)
        others = Counter(
            n.kind.value
            for n in source.nodes.values()
            if n.kind not in (NodeKind.PROCESS, NodeKind.ARTIFACT)
        )
        if others:
            loss.add(
                LossItem(
                    "LOSS-CWL-NOT-STEPS",
                    LossSeverity.INFO,
                    "nodes that are not steps (dependencies through them kept): "
                    + ", ".join(f"{n} {k}" for k, n in sorted(others.items())),
                )
            )
        loss.add(
            LossItem(
                "LOSS-CWL-ABSTRACT",
                LossSeverity.INFO,
                f"{len(steps)} step(s) as abstract Operations: no implementation is invented",
            )
        )
        text = yaml.safe_dump(document, sort_keys=False, allow_unicode=True, width=100)
        return OperationResult(
            "export",
            self.id,
            Outcome.OK,
            artifacts=[Artifact("workflow.cwl", MEDIA_TYPE, "#!/usr/bin/env cwl-runner\n" + text)],
            loss=loss,
            data={
                "steps": len(steps),
                "links": len(links),
                "run_plan": bool(params.get("run_plan")),
            },
        ).settle()

    @staticmethod
    def _dependencies(
        graph: CIRGraph, step_of: dict[str, str]
    ) -> tuple[list[tuple[str, str, str, str]], int]:
        """(producer node, consumer node, source port, target port) between steps and artifacts."""
        flows: dict[str, list[Edge]] = {}
        for edge in sorted(graph.edges_of(EdgeKind.FLOWS_TO), key=Edge.sort_key):
            flows.setdefault(edge.source, []).append(edge)
        artifacts = {n.id for n in graph.nodes.values() if n.kind is NodeKind.ARTIFACT}
        ends = set(step_of) | artifacts
        links: list[tuple[str, str, str, str]] = []
        seen: set[tuple[str, str, str, str]] = set()
        for start in sorted(ends):
            stack = [(e, e.get("source_port")) for e in flows.get(start, [])]
            visited: set[str] = set()
            while stack:
                edge, port = stack.pop()
                if edge.target in ends:
                    link = (
                        start,
                        edge.target,
                        str(port or "done"),
                        str(edge.get("target_port") or ""),
                    )
                    if link not in seen:
                        seen.add(link)
                        links.append(link)
                    continue
                if edge.target in visited:
                    continue
                visited.add(edge.target)
                stack.extend((e, port) for e in flows.get(edge.target, []))
        order = {node: i for i, node in enumerate(_topological(ends, links))}
        kept = [link for link in links if order.get(link[0], 0) < order.get(link[1], 0)]
        return sorted(kept), len(links) - len(kept)

    def _document(
        self,
        graph: CIRGraph,
        steps: list[Node],
        step_of: dict[str, str],
        links: list[tuple[str, str, str, str]],
    ) -> dict[str, Any]:
        inputs: dict[str, Any] = {}
        outputs: dict[str, Any] = {}
        artifact_ids: dict[str, str] = {}
        for node in sorted(graph.nodes.values(), key=lambda n: (n.get("order", 1 << 30), n.id)):
            if node.kind is not NodeKind.ARTIFACT:
                continue
            name = _sanitize(str(node.get("name", node.id)))
            artifact_ids[node.id] = name
            body = {"type": _type_value(node.get("cwl_type", "Any"))}
            if node.get("doc"):
                body["doc"] = node.get("doc")
            if node.get("cwl_role") == "output" or (
                node.get("cwl_role") is None and any(link[1] == node.id for link in links)
            ):
                outputs[name] = body
            else:
                inputs[name] = body
        step_ids = _unique_ids(list(step_of.values()), taken=set(inputs) | set(outputs))
        rename = dict(zip(step_of.values(), step_ids, strict=True))
        body_steps: dict[str, Any] = {}
        multiple = False
        for node in steps:
            sid = rename[step_of[node.id]]
            ports: dict[str, list[str]] = {}
            for link in links:
                if link[1] != node.id:
                    continue
                port = link[3] or _sanitize(
                    f"{self._name(link[0], step_of, artifact_ids)}_{link[2]}"
                )
                source = self._source(link[0], link[2], step_of, rename, artifact_ids)
                ports.setdefault(port, []).append(source)
            outs = sorted(
                {link[2] for link in links if link[0] == node.id} | set(node.get("outputs") or [])
            )
            run_inputs = {port: {"type": "Any"} for port in sorted(ports)}
            run_outputs = {port: {"type": "Any"} for port in outs}
            step_in: dict[str, Any] = {}
            for port in sorted(ports):
                sources = sorted(set(ports[port]))
                step_in[port] = sources[0] if len(sources) == 1 else {"source": sources}
                if len(sources) > 1:
                    multiple = True
            run: dict[str, Any] = {
                "class": "Operation",
                "inputs": run_inputs,
                "outputs": run_outputs,
            }
            if node.get("description") or node.get("doc"):
                run["doc"] = str(node.get("doc") or node.get("description"))
            body_steps[sid] = {"run": run, "in": step_in, "out": outs}
            if node.get("label"):
                body_steps[sid]["label"] = node.get("label")
        for name, body in outputs.items():
            node_id = next(k for k, v in artifact_ids.items() if v == name)
            feeding = [link for link in links if link[1] == node_id and link[0] in step_of]
            if feeding:
                body["outputSource"] = f"{rename[step_of[feeding[0][0]]]}/{feeding[0][2]}"
        if not outputs:
            sinks = [
                n
                for n in steps
                if not any(link[0] == n.id and link[1] in step_of for link in links)
            ]
            for node in sinks:
                sid = rename[step_of[node.id]]
                for port in body_steps[sid]["out"] or []:
                    outputs[
                        _unique_ids([f"{sid}_{port}"], taken=set(inputs) | set(step_ids))[0]
                    ] = {
                        "type": "Any",
                        "outputSource": f"{sid}/{port}",
                    }
        for name, body in list(outputs.items()):
            if "outputSource" not in body:
                del outputs[name]
        document: dict[str, Any] = {"cwlVersion": "v1.2", "class": "Workflow"}
        if multiple:
            document["requirements"] = [{"class": "MultipleInputFeatureRequirement"}]
        cwl_meta = graph.metadata.get("cwl") or {}
        label = cwl_meta.get("label") or graph.metadata.get("model_name")
        if label:
            document["label"] = str(label)
        if cwl_meta.get("doc"):
            document["doc"] = str(cwl_meta["doc"])
        document.update(inputs=inputs, outputs=outputs, steps=body_steps)
        return document

    @staticmethod
    def _name(node_id: str, step_of: dict[str, str], artifacts: dict[str, str]) -> str:
        return step_of.get(node_id) or artifacts.get(node_id) or node_id

    @staticmethod
    def _source(
        producer: str,
        port: str,
        step_of: dict[str, str],
        rename: dict[str, str],
        artifacts: dict[str, str],
    ) -> str:
        if producer in step_of:
            return f"{rename[step_of[producer]]}/{port}"
        return artifacts[producer]

    # ------------------------------------------------------------- validation
    def validate_target(self, artifact: Artifact) -> OperationResult:
        run = tools.run(
            TOOL, ["--validate", "workflow.cwl"], inputs={"workflow.cwl": artifact.data}
        )
        if run.outcome is not Outcome.OK or run.location is None:
            return OperationResult(
                "validate_target", self.id, run.outcome, reasons=[str(run.problem())]
            )
        record = [tools.tool_record(TOOL, run.location)]
        text = re.sub(r"\x1b\[[0-9;]*m", "", run.stdout + "\n" + run.stderr)
        valid = run.exit_code == 0 and "is valid CWL" in text
        diagnostics: list[Diagnostic] = []
        if not valid:
            lines = [x.strip() for x in text.splitlines() if x.strip() and "INFO" not in x]
            diagnostics.append(
                error("GC-CWL-010", " | ".join(lines[-5:]) or f"exit {run.exit_code}")
            )
        warnings = [x.strip() for x in text.splitlines() if "WARNING" in x]
        diagnostics.extend(warning("GC-CWL-011", w[:300]) for w in warnings[:20])
        return OperationResult(
            "validate_target",
            self.id,
            Outcome.OK,
            diagnostics=diagnostics,
            tools=record,
            data={"valid": valid, "exit_code": run.exit_code},
        ).settle()

    def projection(self, graph: CIRGraph, level: Level) -> dict[str, Any]:
        """L1: step names and the data links between steps and workflow inputs/outputs."""

        def name(node_id: str) -> str:
            node = graph.nodes[node_id]
            prefix = "step" if node.kind is NodeKind.PROCESS else str(node.get("cwl_role", "data"))
            return f"{prefix}:{node.get('name', node_id)}"

        return {
            "steps": sorted(
                str(n.get("name")) for n in graph.nodes.values() if n.kind is NodeKind.PROCESS
            ),
            "data": sorted(
                f"{n.get('cwl_role')}:{n.get('name')}:{n.get('cwl_type')}"
                for n in graph.nodes.values()
                if n.kind is NodeKind.ARTIFACT
            ),
            "links": sorted(
                f"{name(e.source)}.{e.get('source_port')}->{name(e.target)}.{e.get('target_port')}"
                for e in graph.edges_of(EdgeKind.FLOWS_TO)
            ),
        }


# ------------------------------------------------------------------ helpers
def _sanitize(name: str) -> str:
    cleaned = _ID.sub("_", name).strip("_") or "x"
    return cleaned if not cleaned[0].isdigit() else f"n_{cleaned}"


def _unique_ids(names: list[str], taken: set[str] | None = None) -> list[str]:
    used = set(taken or ())
    out = []
    for name in names:
        base = _sanitize(name)
        candidate, index = base, 2
        while candidate in used:
            candidate, index = f"{base}_{index}", index + 1
        used.add(candidate)
        out.append(candidate)
    return out


def _type_value(text: Any) -> Any:
    if isinstance(text, str) and text.startswith(("{", "[")):
        try:
            return json.loads(text)
        except ValueError:
            return text
    return text


def _topological(nodes: Iterable[str], links: list[tuple[str, str, str, str]]) -> list[str]:
    """Nodes in a deterministic DFS order; edges against it close a cycle."""
    successors: dict[str, list[str]] = {}
    for producer, consumer, _, _ in links:
        successors.setdefault(producer, []).append(consumer)
    state: dict[str, int] = {}
    order: list[str] = []

    def visit(node: str) -> None:
        stack = [(node, iter(sorted(set(successors.get(node, [])))))]
        state[node] = 1
        while stack:
            current, children = stack[-1]
            child = next(children, None)
            if child is None:
                stack.pop()
                state[current] = 2
                order.append(current)
            elif state.get(child, 0) == 0:
                state[child] = 1
                stack.append((child, iter(sorted(set(successors.get(child, []))))))

    for node in sorted(nodes):
        if state.get(node, 0) == 0:
            visit(node)
    return list(reversed(order))


def run_plan() -> CIRGraph:
    """The GNN-Connector run C0-C10 (SPEC 15.2) as a process CIR."""
    origin = Origin("cwl.workflow")
    graph = CIRGraph()
    order = 0
    for name, cwl_type in PIPELINE_INPUTS.items():
        graph.add_node(
            Node(
                f"run:input:{name}",
                NodeKind.ARTIFACT,
                origin,
                {"name": name, "cwl_role": "input", "cwl_type": cwl_type, "order": order},
            )
        )
        order += 1
    graph.add_node(
        Node(
            "run:output:report",
            NodeKind.ARTIFACT,
            origin,
            {"name": "report", "cwl_role": "output", "cwl_type": "Any", "order": order},
        )
    )
    order += 1
    producer: dict[str, str] = {f"{name}": f"run:input:{name}" for name in PIPELINE_INPUTS}
    for code, name, role, reads, writes in PIPELINE:
        node_id = f"run:{code}"
        graph.add_node(
            Node(
                node_id,
                NodeKind.PROCESS,
                origin,
                {
                    "name": f"{code}_{name}",
                    "doc": f"{code} {name}: {role}",
                    "outputs": writes,
                    "order": order,
                },
            )
        )
        order += 1
        for data in reads:
            source = producer[data]
            graph.add_edge(
                Edge(
                    source,
                    node_id,
                    EdgeKind.FLOWS_TO,
                    origin,
                    {"source_port": data, "target_port": data},
                )
            )
        for data in writes:
            producer[data] = node_id
    graph.add_edge(
        Edge(
            "run:C10",
            "run:output:report",
            EdgeKind.FLOWS_TO,
            origin,
            {"source_port": "report", "target_port": "report"},
        )
    )
    graph.metadata = {
        "model_kind": "process",
        "model_kinds": ["structural"],
        "cwl": {
            "label": "GNN-Connector run C0-C10",
            "doc": "SPEC 15.2 connector steps as abstract operations",
        },
    }
    return graph
