"""``catlab.acset``: GNN connection graphs as Catlab wiring diagrams in ACSets JSON.

Catlab.jl implements directed wiring diagrams as attributed C-sets on the
schema ``SchAttributedWiringDiagram`` (``Catlab/src/wiring_diagrams/Directed.jl``)
and ACSets.jl serializes any acset as JSON (``generate_json_acset``,
``ACSets/src/serialization/JSONACSets.jl``): one key per object (then per
attribute type), each a list of rows ``{"_id": n, <hom>: <row id>, <attr>:
<value>}`` with 1-based ids. The schema::

    Box, InPort, OutPort, OuterInPort, OuterOutPort, Wire, InWire, OutWire, PassWire
    src: Wire -> OutPort        tgt: Wire -> InPort
    in_src: InWire -> OuterInPort    in_tgt: InWire -> InPort
    out_src: OutWire -> OutPort      out_tgt: OutWire -> OuterOutPort
    pass_src: PassWire -> OuterInPort  pass_tgt: PassWire -> OuterOutPort
    in_port_box: InPort -> Box  out_port_box: OutPort -> Box
    PortValue: in_port_type, out_port_type, outer_in_port_type, outer_out_port_type
    WireValue: wire_value, in_wire_value, out_wire_value, pass_wire_value
    BoxValue: value      BoxType: box_type

Mapping (L1, the connection graph): every CIR variable, distribution and agent
is a box whose ``value`` is a record (name, kind, role, domain, family, shape
and, with ``tensors``, the values); every structural edge is a wire from a new
output port of its source box to a new input port of its target box, both
typed by the source's name (Catlab's typed diagrams need equal types at the
two ends); the wire's value records the edge kind and direction. The outer box
has no ports (GNN declares no interface). Catlab itself is not run here (no
Julia environment could be built): the JSON is checked against the structural
schema below and its referential integrity, and ``validate_target`` reports
Catlab as ``unavailable``.
"""

from __future__ import annotations

import json
import time
from typing import Any

from jsonschema import Draft202012Validator

from gnn_connector.cir.graph import CIRGraph, Edge, EdgeKind, Node, NodeKind, Origin, Role
from gnn_connector.cir.projections import STRUCTURAL_EDGES, variable_graph_projection
from gnn_connector.cir.validate import UNSPECIFIED, validate
from gnn_connector.connectors.base import Connector, Options, Source
from gnn_connector.core.diagnostics import error
from gnn_connector.core.fidelity import Level
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import Artifact, OperationResult

ACSETS_VERSION = "0.2.29"  # ACSets.jl Project.toml read for the audit
OBJECTS = (
    "Box",
    "InPort",
    "OutPort",
    "OuterInPort",
    "OuterOutPort",
    "Wire",
    "InWire",
    "OutWire",
    "PassWire",
)
HOMS = {  # name: (dom, codom)
    "src": ("Wire", "OutPort"),
    "tgt": ("Wire", "InPort"),
    "in_src": ("InWire", "OuterInPort"),
    "in_tgt": ("InWire", "InPort"),
    "out_src": ("OutWire", "OutPort"),
    "out_tgt": ("OutWire", "OuterOutPort"),
    "pass_src": ("PassWire", "OuterInPort"),
    "pass_tgt": ("PassWire", "OuterOutPort"),
    "in_port_box": ("InPort", "Box"),
    "out_port_box": ("OutPort", "Box"),
}
ATTR_TYPES = ("PortValue", "WireValue", "BoxValue", "BoxType")
ATTRS = {  # name: (dom, attribute type)
    "in_port_type": ("InPort", "PortValue"),
    "out_port_type": ("OutPort", "PortValue"),
    "outer_in_port_type": ("OuterInPort", "PortValue"),
    "outer_out_port_type": ("OuterOutPort", "PortValue"),
    "value": ("Box", "BoxValue"),
    "box_type": ("Box", "BoxType"),
    "wire_value": ("Wire", "WireValue"),
    "in_wire_value": ("InWire", "WireValue"),
    "out_wire_value": ("OutWire", "WireValue"),
    "pass_wire_value": ("PassWire", "WireValue"),
}
MEDIA_TYPE = "application/json"
DEFAULT_MAX_BYTES = 16 * 1024 * 1024
MAX_ROWS = 200_000
BOX_KINDS = {"Variable": NodeKind.VARIABLE, "Distribution": NodeKind.DISTRIBUTION}
BOX_KINDS["Agent"] = NodeKind.AGENT
# The node attributes a box value carries (besides name, kind and the tensor).
BOX_KEYS = (
    "role",
    "dtype",
    "dimensions",
    "declaration",
    "domain",
    "family",
    "normalization",
    "shape",
    "orientation",
)


def _row_schema(table: str) -> dict[str, Any]:
    props: dict[str, Any] = {"_id": {"type": "integer", "minimum": 1}}
    for hom, (dom, _) in HOMS.items():
        if dom == table:
            props[hom] = {"type": "integer", "minimum": 1}
    for attr, (dom, _) in ATTRS.items():
        if dom == table:
            props[attr] = {}
    required = ["_id", *(h for h, (d, _) in HOMS.items() if d == table)]
    return {
        "type": "object",
        "required": required,
        "properties": props,
        "additionalProperties": False,
    }


STRUCTURAL_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "ACSets JSON of Catlab's SchAttributedWiringDiagram (structural)",
    "type": "object",
    "additionalProperties": False,
    "properties": {
        **{ob: {"type": "array", "maxItems": MAX_ROWS, "items": _row_schema(ob)} for ob in OBJECTS},
        **{
            t: {
                "type": "array",
                "maxItems": MAX_ROWS,
                "items": {
                    "type": "object",
                    "required": ["_id"],
                    "properties": {"_id": {"type": "integer", "minimum": 1}},
                    "additionalProperties": False,
                },
            }
            for t in ATTR_TYPES
        },
    },
}


def acset_schema_json() -> dict[str, Any]:
    """``SchAttributedWiringDiagram`` as ACSets.jl's ``generate_json_acset_schema`` writes it."""
    return {
        "version": {"ACSetSchema": "0.0.1", "ACSets": ACSETS_VERSION},
        "Ob": [{"name": ob} for ob in OBJECTS],
        "Hom": [{"name": h, "dom": d, "codom": c} for h, (d, c) in HOMS.items()],
        "AttrType": [{"name": t} for t in ATTR_TYPES],
        "Attr": [{"name": a, "dom": d, "codom": c} for a, (d, c) in ATTRS.items()],
        "equations": [],
    }


def check_acset(data: Any) -> list[str]:
    """Problems with ``data`` as a wiring-diagram acset: schema, ids, references, port types."""
    validator = Draft202012Validator(STRUCTURAL_SCHEMA)
    problems = [
        f"{'/'.join(str(p) for p in e.absolute_path) or '<root>'}: {e.message}"
        for e in sorted(validator.iter_errors(data), key=lambda e: list(e.absolute_path))
    ][:20]
    if problems:
        return problems
    sizes = {table: len(data.get(table) or []) for table in (*OBJECTS, *ATTR_TYPES)}
    for table in (*OBJECTS, *ATTR_TYPES):
        for number, row in enumerate(data.get(table) or [], start=1):
            if row["_id"] != number:
                problems.append(f"{table}[{number}]: _id {row['_id']} is not its row number")
    for hom, (dom, codom) in HOMS.items():
        for number, row in enumerate(data.get(dom) or [], start=1):
            if not 1 <= row[hom] <= sizes[codom]:
                problems.append(f"{dom}[{number}].{hom} = {row[hom]}: no {codom} with that id")
    ports = {
        ("OutPort", "out_port_type"): data.get("OutPort") or [],
        ("InPort", "in_port_type"): data.get("InPort") or [],
    }
    out_types = [r.get("out_port_type") for r in ports[("OutPort", "out_port_type")]]
    in_types = [r.get("in_port_type") for r in ports[("InPort", "in_port_type")]]
    for number, wire in enumerate(data.get("Wire") or [], start=1):
        if problems:
            break
        source, target = out_types[wire["src"] - 1], in_types[wire["tgt"] - 1]
        if source is not None and target is not None and source != target:
            problems.append(f"Wire[{number}] joins ports of types {source!r} and {target!r}")
    return problems


# ----------------------------------------------------------------- export
def _box_value(node: Node, tensors: bool) -> dict[str, Any]:
    value: dict[str, Any] = {"name": str(node.get("name", node.id)), "kind": node.kind.value}
    for key in BOX_KEYS:
        if node.get(key) is not None:
            value[key] = node.get(key)
    if node.kind is NodeKind.DISTRIBUTION and tensors and node.get("values") is not None:
        value["values"] = node.get("values")
    return value


def to_acset(graph: CIRGraph, *, tensors: bool = True) -> tuple[dict[str, Any], list[LossItem]]:
    loss: list[LossItem] = []
    kinds = (NodeKind.VARIABLE, NodeKind.DISTRIBUTION, NodeKind.AGENT)
    boxes = sorted(
        (n for n in graph.nodes.values() if n.kind in kinds),
        key=lambda n: (n.get("order", 1 << 30), n.id),
    )
    box_id = {n.id: i for i, n in enumerate(boxes, start=1)}
    tables: dict[str, list[dict[str, Any]]] = {ob: [] for ob in OBJECTS}
    for node in boxes:
        tables["Box"].append(
            {"_id": box_id[node.id], "value": _box_value(node, tensors), "box_type": "Box"}
        )
    edges = sorted(
        (
            e
            for e in graph.edges
            if e.kind in STRUCTURAL_EDGES and e.source in box_id and e.target in box_id
        ),
        key=Edge.sort_key,
    )
    for edge in edges:
        port_type = str(graph.nodes[edge.source].get("name", edge.source))
        out_id = len(tables["OutPort"]) + 1
        in_id = len(tables["InPort"]) + 1
        tables["OutPort"].append(
            {"_id": out_id, "out_port_box": box_id[edge.source], "out_port_type": port_type}
        )
        tables["InPort"].append(
            {"_id": in_id, "in_port_box": box_id[edge.target], "in_port_type": port_type}
        )
        wire = {"kind": edge.kind.value, "directed": bool(edge.get("directed", True))}
        for key in ("gnn_op", "connection", "group_sources", "group_targets", "derived"):
            if edge.get(key) is not None:
                wire[key] = edge.get(key)
        tables["Wire"].append(
            {"_id": len(tables["Wire"]) + 1, "src": out_id, "tgt": in_id, "wire_value": wire}
        )
    out: dict[str, Any] = {**tables, **{t: [] for t in ATTR_TYPES}}
    others = sorted(n.id for n in graph.nodes.values() if n.kind not in kinds)
    if others:
        loss.append(
            LossItem(
                "LOSS-CATLAB-NODES",
                LossSeverity.INFO,
                f"{len(others)} process, event or annotation nodes are not boxes",
                ",".join(others),
            )
        )
    dropped = sum(
        1 for e in graph.edges if e.kind not in STRUCTURAL_EDGES or e.source not in box_id
    )
    if dropped:
        loss.append(
            LossItem(
                "LOSS-CATLAB-EDGES",
                LossSeverity.INFO,
                f"{dropped} non-structural edges (provenance, annotation, mapping) are not wires",
            )
        )
    distributions = [n for n in boxes if n.kind is NodeKind.DISTRIBUTION]
    if not tensors and distributions:
        loss.append(
            LossItem(
                "LOSS-CATLAB-ATTRIBUTES",
                LossSeverity.WARN,
                f"tensors of {len(distributions)} distributions are not written (tensors=false)",
            )
        )
    meta = sorted(k for k in graph.metadata if graph.metadata.get(k))
    if meta:
        loss.append(
            LossItem(
                "LOSS-CATLAB-METADATA",
                LossSeverity.INFO,
                "model metadata (" + ", ".join(meta) + "), descriptions and ontology annotations "
                "have no place in the wiring diagram",
            )
        )
    return out, loss


# ----------------------------------------------------------------- import
def from_acset(data: dict[str, Any], origin: Origin) -> tuple[CIRGraph, list[LossItem]]:
    graph = CIRGraph()
    loss: list[LossItem] = []
    names: dict[int, str] = {}
    untyped = []
    missing_values = []
    taken: set[str] = set()
    for order, row in enumerate(data.get("Box") or []):
        value = row.get("value")
        record = value if isinstance(value, dict) else {"name": str(value or f"box{row['_id']}")}
        name = str(record.get("name") or f"box{row['_id']}")
        while name in taken:
            name += "_"
        taken.add(name)
        names[row["_id"]] = name
        kind = BOX_KINDS.get(str(record.get("kind")))
        attrs: dict[str, Any] = {"name": name, "order": order}
        if kind is None:
            untyped.append(name)
            kind = NodeKind.VARIABLE
            attrs.update(
                {"role": Role.AUXILIARY.value, "domain": {"type": "categorical", "size": None}}
            )
        for key in BOX_KEYS:
            if record.get(key) is not None:
                attrs[key] = record[key]
        if kind is NodeKind.DISTRIBUTION:
            if "values" in record:
                attrs["values"] = record["values"]
            else:
                attrs["values"] = UNSPECIFIED
                missing_values.append(name)
        prefix = {NodeKind.VARIABLE: "v", NodeKind.DISTRIBUTION: "d", NodeKind.AGENT: "agent"}
        graph.add_node(Node(f"{prefix[kind]}:{name}", kind, origin, attrs))
    ids = {name: node_id for node_id, name in ((n.id, n.get("name")) for n in graph.nodes.values())}
    out_ports = data.get("OutPort") or []
    in_ports = data.get("InPort") or []
    for row in data.get("Wire") or []:
        source = names[out_ports[row["src"] - 1]["out_port_box"]]
        target = names[in_ports[row["tgt"] - 1]["in_port_box"]]
        wire = row.get("wire_value") if isinstance(row.get("wire_value"), dict) else {}
        try:
            edge_kind = EdgeKind(str(wire.get("kind") or "depends_on"))
        except ValueError:
            edge_kind = EdgeKind.DEPENDS_ON
        attrs = {
            key: wire[key]
            for key in ("gnn_op", "connection", "group_sources", "group_targets", "derived")
            if key in wire
        }
        attrs["directed"] = bool(wire.get("directed", True))
        graph.add_edge(Edge(ids[source], ids[target], edge_kind, origin, attrs))
    outer = sum(len(data.get(t) or []) for t in ("OuterInPort", "OuterOutPort"))
    outer += sum(len(data.get(t) or []) for t in ("InWire", "OutWire", "PassWire"))
    if outer:
        loss.append(
            LossItem(
                "LOSS-CATLAB-OUTER",
                LossSeverity.WARN,
                f"{outer} outer ports and wires to them: GNN declares no interface",
            )
        )
    if untyped:
        loss.append(
            LossItem(
                "LOSS-CATLAB-UNTYPED",
                LossSeverity.WARN,
                "boxes without a GNN record become auxiliary variables: " + ", ".join(untyped),
                ",".join(untyped),
            )
        )
    if missing_values:
        loss.append(
            LossItem(
                "LOSS-CATLAB-ATTRIBUTES",
                LossSeverity.WARN,
                "distribution boxes without tensors: " + ", ".join(missing_values),
                ",".join(missing_values),
            )
        )
    graph.metadata = {"model_name": "Catlab wiring diagram", "gnn_section": "ActInfPOMDP"}
    return graph, loss


def _depth(value: Any, limit: int = 64) -> int:
    stack = [(value, 1)]
    deepest = 0
    while stack:
        item, depth = stack.pop()
        deepest = max(deepest, depth)
        if depth > limit:
            return depth
        if isinstance(item, dict):
            stack.extend((v, depth + 1) for v in item.values())
        elif isinstance(item, list):
            stack.extend((v, depth + 1) for v in item)
    return deepest


class CatlabAcsetConnector(Connector):
    def export(self, cir: CIRGraph, opts: Options | None = None) -> OperationResult:
        params = dict(opts.params) if opts else {}
        data, items = to_acset(cir, tensors=bool(params.get("tensors", True)))
        if not data["Box"]:
            return OperationResult.unsupported(
                "export", self.id, "the model has no variables, distributions or agents"
            )
        problems = check_acset(data)
        if problems:  # pragma: no cover - the writer is checked against the same schema
            return OperationResult.failed("export", self.id, "; ".join(problems))
        loss = LossReport(self.id, "export", self.claimed_level("export"), items)
        name = str(params.get("name") or "model.acset.json")
        # Nested box attributes can arrive in a different key order after a CIR reload.
        text = (
            json.dumps(data, indent=1, ensure_ascii=False, allow_nan=False, sort_keys=True) + "\n"
        )
        schema = json.dumps(acset_schema_json(), indent=1) + "\n"
        return OperationResult(
            "export",
            self.id,
            Outcome.OK,
            artifacts=[
                Artifact(name, MEDIA_TYPE, text),
                Artifact("wiring_diagram.schema.json", MEDIA_TYPE, schema),
            ],
            loss=loss,
            data={
                "boxes": len(data["Box"]),
                "wires": len(data["Wire"]),
                "ports": len(data["InPort"]) + len(data["OutPort"]),
            },
        ).settle()

    def import_(self, src: Source, opts: Options | None = None) -> OperationResult:
        started = time.monotonic()
        params = dict(opts.params) if opts else {}
        limit = int(params.get("max_bytes") or DEFAULT_MAX_BYTES)
        if len(src.data) > limit:
            return OperationResult.refused(
                "import", self.id, [f"{src.name} is {len(src.data)} bytes; the cap is {limit}"]
            )
        result = OperationResult("import", self.id, Outcome.OK, inputs=[src.ref()])
        try:
            data = json.loads(src.text())
        except (ValueError, RecursionError) as exc:
            return OperationResult.failed("import", self.id, f"{src.name}: not JSON: {exc}")
        if _depth(data) > 64:
            return OperationResult.failed("import", self.id, f"{src.name}: nested too deeply")
        problems = check_acset(data)
        if problems:
            result.outcome = Outcome.FAILED
            result.reasons.extend(problems)
            result.diagnostics.extend(error("GC-CATLAB-001", p) for p in problems)
            return result
        graph, items = from_acset(data, Origin(self.id, src.hash))
        if params.get("model_name"):
            graph.metadata["model_name"] = str(params["model_name"])
        result.cir = graph
        result.loss = LossReport(self.id, "import", self.claimed_level("import"), items)
        result.diagnostics.extend(validate(graph))
        result.data = {"boxes": len(data.get("Box") or []), "wires": len(data.get("Wire") or [])}
        result.timing_ms = int((time.monotonic() - started) * 1000)
        return result.settle()

    def validate_target(self, artifact: Artifact) -> OperationResult:
        """Structural check here; Catlab.jl itself is not available (see the audit)."""
        try:
            data = json.loads(artifact.data.decode("utf-8"))
        except (ValueError, UnicodeDecodeError) as exc:
            return OperationResult.failed("validate_target", self.id, f"not JSON: {exc}")
        problems = check_acset(data)
        if problems:
            return OperationResult.failed("validate_target", self.id, "; ".join(problems))
        result = OperationResult.unavailable(
            "validate_target",
            self.id,
            "Catlab.jl is not pinned here (no Julia environment could be built); the file "
            "passed the structural schema and referential checks only",
        )
        result.data = {"structural": "ok"}
        return result

    def projection(self, graph: CIRGraph, level: Level) -> dict[str, Any]:
        """The connection graph: boxes (variables with role and domain, distributions, agents),
        wires and agent groups; the model name has no place in an acset."""
        view = variable_graph_projection(graph)
        view.pop("model_name", None)
        agents = sorted(str(n.get("name")) for n in graph.nodes_of(NodeKind.AGENT))
        if agents:
            view["agents"] = agents
        return view
