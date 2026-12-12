"""``graphml.graph``: the GNN connection graph as GraphML (W1).

GraphML (``http://graphml.graphdrawing.org/xmlns``) is read by yEd, Gephi,
NetworkX and others. Export writes one top-level ``<graph>`` with typed
``<key>`` declarations: per node ``kind``, ``name``, ``role``,
``declaration``, ``domain``, ``size``, ``dtype``, ``family``, ``description``
and ``agent`` (the containing Agent's node id); per edge ``kind``,
``directed`` and ``gnn_op``; per graph ``model_name`` and the
``gnn_connector`` header. Agents are nodes of ``kind`` ``Agent``.

Two choices keep the file loadable by NetworkX, whose GraphML reader rejects
mixed directed/undirected edges and ignores nested graphs (checked in its
source): the graph is ``edgedefault="directed"`` and an undirected GNN
connection is a ``directed=false`` *data* value, and containment is the
``agent`` data value rather than a nested graph. Import reads both those and
the GraphML-native forms (``directed`` attributes, ``edgedefault``, nested
graphs inside nodes). Tensors, ontology and metadata travel in the
hash-bound sidecar.
"""

from __future__ import annotations

from typing import Any
from xml.etree.ElementTree import Element, SubElement, indent, tostring

from gnn_connector.cir import sidecar
from gnn_connector.cir.graph import CIRGraph, Edge, EdgeKind, Node, NodeKind, Origin
from gnn_connector.cir.projections import variable_graph_projection
from gnn_connector.cir.validate import validate
from gnn_connector.connectors import graphview, xmlsafe
from gnn_connector.connectors.base import Connector, Options, Source
from gnn_connector.connectors.mermaid.common import declaration_text
from gnn_connector.connectors.xmlsafe import local, namespace
from gnn_connector.core.diagnostics import Diagnostic, Span, error
from gnn_connector.core.fidelity import Level
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import Artifact, OperationResult

MEDIA_TYPE = "application/graphml+xml"
GRAPHML_NS = "http://graphml.graphdrawing.org/xmlns"
NODE_KEYS = (
    ("kind", "string"),
    ("name", "string"),
    ("role", "string"),
    ("declaration", "string"),
    ("domain", "string"),
    ("size", "int"),
    ("dtype", "string"),
    ("family", "string"),
    ("description", "string"),
    ("agent", "string"),
)
EDGE_KEYS = (("kind", "string"), ("directed", "boolean"), ("gnn_op", "string"))
GRAPH_KEYS = (("model_name", "string"), ("gnn_connector", "string"))
TYPES = {"boolean", "int", "long", "float", "double", "string"}


def _data(parent: Element, key: str, value: Any) -> None:
    if value is None or value == "":
        return
    element = SubElement(parent, "data", {"key": key})
    element.text = ("true" if value else "false") if isinstance(value, bool) else str(value)


def write_graphml(cir: CIRGraph, header: str) -> tuple[str, set[str], set[str]]:
    root = Element("graphml", {"xmlns": GRAPHML_NS})
    for scope, keys in (("graph", GRAPH_KEYS), ("node", NODE_KEYS), ("edge", EDGE_KEYS)):
        for name, kind in keys:
            SubElement(
                root,
                "key",
                {"id": f"{scope[0]}_{name}", "for": scope, "attr.name": name, "attr.type": kind},
            )
    graph = SubElement(root, "graph", {"id": "G", "edgedefault": "directed"})
    _data(graph, "g_model_name", cir.metadata.get("model_name"))
    _data(graph, "g_gnn_connector", header)
    drawn = graphview.drawn_nodes(cir)
    owner = graphview.containers(cir)
    agents = sorted({owner[n.id] for n in drawn if n.id in owner})
    for agent_id in agents:
        element = SubElement(graph, "node", {"id": agent_id})
        _data(element, "n_kind", NodeKind.AGENT.value)
        _data(element, "n_name", cir.nodes[agent_id].get("name") or agent_id)
    for node in drawn:
        element = SubElement(graph, "node", {"id": node.id})
        domain = node.get("domain") or {}
        _data(element, "n_kind", node.kind.value)
        _data(element, "n_name", node.get("name", node.id))
        if node.kind is NodeKind.VARIABLE:
            _data(element, "n_role", node.get("role"))
            _data(element, "n_domain", domain.get("type"))
            size = domain.get("size", domain.get("dim"))
            _data(element, "n_size", size if isinstance(size, int) else None)
        else:
            _data(element, "n_family", node.get("family"))
        decl = declaration_text(node)
        _data(element, "n_declaration", decl)
        _data(element, "n_dtype", node.get("dtype"))
        _data(element, "n_description", node.get("description"))
        _data(element, "n_agent", owner.get(node.id))
    shown = {n.id for n in drawn}
    for k, edge in enumerate(graphview.drawn_edges(cir, shown)):
        element = SubElement(
            graph, "edge", {"id": f"e{k}", "source": edge.source, "target": edge.target}
        )
        _data(element, "e_kind", edge.kind.value)
        _data(element, "e_directed", edge.directed)
        if edge.kind is EdgeKind.DEPENDS_ON:
            _data(element, "e_gnn_op", ">" if edge.directed else "-")
    indent(root)
    text = tostring(root, encoding="unicode", xml_declaration=True) + "\n"
    return text, shown, set(agents)


def _value(text: str | None, kind: str) -> Any:
    raw = (text or "").strip()
    if kind == "boolean":
        return raw.lower() == "true"
    if kind in ("int", "long"):
        try:
            return int(raw)
        except ValueError:
            return None
    if kind in ("float", "double"):
        try:
            return float(raw)
        except ValueError:
            return None
    return text or ""


class _Reader:
    def __init__(self, file: str) -> None:
        self.file = file
        self.keys: dict[str, tuple[str, str, str]] = {}  # id -> (for, name, type)
        self.nodes: list[tuple[str, dict[str, Any], str | None]] = []  # id, data, parent agent
        self.edges: list[tuple[str, str, bool, dict[str, Any]]] = []
        self.graph_data: dict[str, Any] = {}
        self.diagnostics: list[Diagnostic] = []
        self.unmapped: dict[str, int] = {}
        self.foreign_data = 0
        self.nested = 0

    def count(self, what: str) -> None:
        self.unmapped[what] = self.unmapped.get(what, 0) + 1

    def data(self, element: Element) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for child in element:
            if local(child.tag) != "data" or namespace(child.tag) != GRAPHML_NS:
                continue
            key = self.keys.get(str(child.get("key")))
            if key is None:
                self.diagnostics.append(
                    error("GC-GRAPHML-002", f"data references undeclared key {child.get('key')!r}")
                )
                continue
            if len(child):
                self.foreign_data += 1  # yFiles and other extension content
                continue
            out[key[1]] = _value(child.text, key[2])
        return out

    def graph(self, element: Element, parent: str | None, default_directed: bool) -> None:
        directed_default = {"directed": True, "undirected": False}.get(
            str(element.get("edgedefault")), default_directed
        )
        for child in element:
            if namespace(child.tag) != GRAPHML_NS:
                self.count(f"foreign element {local(child.tag)}")
                continue
            tag = local(child.tag)
            if tag == "node":
                ident = str(child.get("id") or "")
                self.nodes.append((ident, self.data(child), parent))
                for inner in child:
                    if local(inner.tag) == "graph" and namespace(inner.tag) == GRAPHML_NS:
                        self.nested += 1
                        self.graph(inner, ident, directed_default)
                    elif local(inner.tag) == "port":
                        self.count("port")
            elif tag == "edge":
                attr = child.get("directed")
                directed = directed_default if attr is None else attr == "true"
                data = self.data(child)
                if isinstance(data.get("directed"), bool):
                    directed = data["directed"]
                self.edges.append(
                    (str(child.get("source")), str(child.get("target")), directed, data)
                )
            elif tag == "hyperedge":
                self.count("hyperedge")
            elif tag == "data":
                pass
            elif tag != "desc":
                self.count(tag)


def read_graphml(data: bytes, file: str) -> _Reader:
    root = xmlsafe.parse(data)
    if local(root.tag) != "graphml" or namespace(root.tag) != GRAPHML_NS:
        raise xmlsafe.XmlError(f"root element is not {{{GRAPHML_NS}}}graphml")
    reader = _Reader(file)
    for key in root:
        if local(key.tag) == "key" and namespace(key.tag) == GRAPHML_NS:
            kind = str(key.get("attr.type") or "string")
            reader.keys[str(key.get("id"))] = (
                str(key.get("for") or "all"),
                str(key.get("attr.name") or key.get("id")),
                kind if kind in TYPES else "string",
            )
    graphs = [g for g in root if local(g.tag) == "graph" and namespace(g.tag) == GRAPHML_NS]
    if not graphs:
        raise xmlsafe.XmlError("no graph element")
    if len(graphs) > 1:
        reader.count("further top-level graph")
    reader.graph_data = reader.data(graphs[0])
    reader.graph(graphs[0], None, True)
    return reader


class GraphmlConnector(Connector):
    def export(self, cir: CIRGraph, opts: Options | None = None) -> OperationResult:
        loss = LossReport(self.id, "export", self.claimed_level("export"))
        side = sidecar.build(cir)
        header = sidecar.header_fields(
            cir=cir.graph_id, domain=graphview.domain_kind(cir), sidecar=side.hash
        )
        text, shown, agents = write_graphml(cir, header)
        loss.extend(graphview.export_loss(cir, shown, agents, "GraphML"))
        loss.sidecars.append(sidecar.ref(side))
        return OperationResult(
            "export",
            self.id,
            Outcome.OK,
            loss=loss,
            artifacts=[Artifact("model.graphml", MEDIA_TYPE, text), side],
        ).settle()

    def import_(self, src: Source, opts: Options | None = None) -> OperationResult:
        try:
            reader = read_graphml(src.data, src.name)
        except xmlsafe.XmlError as exc:
            return OperationResult.failed(
                "import",
                self.id,
                str(exc),
                [error("GC-GRAPHML-001", str(exc), span=Span(src.name))],
            )
        result = OperationResult(
            "import", self.id, Outcome.OK, inputs=[src.ref()], diagnostics=reader.diagnostics
        )
        loss = LossReport(self.id, "import", self.claimed_level("import"))
        head = sidecar.decode_header(str(reader.graph_data.get("gnn_connector") or ""))
        continuous = head.get("domain") == "continuous"
        origin = Origin(self.id, src.hash)
        graph = CIRGraph(
            metadata={
                "model_name": reader.graph_data.get("model_name") or None,
                "model_kind": "continuous" if continuous else "discrete",
            }
        )
        ids: dict[str, str] = {}
        agents: dict[str, str] = {}
        defaulted = []
        known = {"kind", "name", "role", "declaration", "domain", "size", "dtype", "family"}
        known |= {"description", "agent"}
        extra_keys: set[str] = set()
        for position, (ident, data, _) in enumerate(reader.nodes):
            extra_keys |= set(data) - known - {"label"}
            if data.get("kind") == NodeKind.AGENT.value or any(
                p == ident for _, _, p in reader.nodes
            ):
                agent_id = f"agent:{ident}" if not ident.startswith("agent:") else ident
                graph.add_node(
                    Node(
                        agent_id,
                        NodeKind.AGENT,
                        origin,
                        {
                            "name": str(data.get("name") or ident),
                            "variant": "group",
                            "graphml_id": ident,
                            "order": position,
                        },
                    )
                )
                agents[ident] = agent_id
                continue
            name = str(data.get("name") or data.get("label") or ident)
            decl = data.get("declaration")
            label = f"{name}[{decl}]" if decl else name
            role = (
                "distribution"
                if data.get("kind") == NodeKind.DISTRIBUTION.value
                else data.get("role")
            )
            extra: dict[str, Any] = {"graphml_id": ident}
            if data.get("description"):
                extra["description"] = data["description"]
            built, problem = graphview.make_node(
                label, role, continuous=continuous, origin=origin, order=position, extra=extra
            )
            if problem:
                defaulted.append(ident)
            if built.kind is NodeKind.VARIABLE and not decl and isinstance(data.get("size"), int):
                key = "dim" if continuous else "size"
                built.attrs["domain"] = {**built.attrs["domain"], key: data["size"]}
            if data.get("dtype") and "dtype" not in built.attrs:
                built.attrs["dtype"] = data["dtype"]
            if built.id in graph.nodes:
                result.diagnostics.append(
                    error("GC-GRAPHML-003", f"duplicate name {built.get('name')!r} (node {ident})")
                )
                continue
            graph.add_node(built)
            ids[ident] = built.id
        dropped = 0
        for index, (a, b, directed, data) in enumerate(reader.edges):
            if a not in ids or b not in ids:
                dropped += 1
                continue
            kinds = {k.value: k for k in EdgeKind}
            kind = kinds.get(str(data.get("kind") or ""), EdgeKind.DEPENDS_ON)
            graphview.connect(graph, ids[a], ids[b], kind, directed, index, origin)
        contained: set[tuple[str, str]] = set()
        for ident, data, parent in reader.nodes:
            owner = parent if parent in agents else data.get("agent")
            if not (ident in ids and isinstance(owner, str) and owner in agents):
                continue
            if (agents[owner], ids[ident]) not in contained:
                contained.add((agents[owner], ids[ident]))
                graph.add_edge(Edge(agents[owner], ids[ident], EdgeKind.CONTAINS, origin))
        if dropped:
            loss.add(
                LossItem(
                    "LOSS-GRAPHML-EDGE", LossSeverity.INFO, f"{dropped} edge(s) to unknown nodes"
                )
            )
        if defaulted:
            loss.add(
                LossItem(
                    "LOSS-GRAPHML-ROLE",
                    LossSeverity.INFO,
                    "no known role; read as hidden_state",
                    scope=",".join(defaulted),
                )
            )
        if extra_keys:
            loss.add(
                LossItem(
                    "LOSS-GRAPHML-ATTRIBUTES",
                    LossSeverity.INFO,
                    f"node data not modeled: {', '.join(sorted(extra_keys))}",
                )
            )
        if reader.foreign_data:
            loss.add(
                LossItem(
                    "LOSS-GRAPHML-EXTENSION",
                    LossSeverity.INFO,
                    f"{reader.foreign_data} data value(s) with extension markup (e.g. yFiles)",
                )
            )
        if reader.nested:
            loss.add(
                LossItem(
                    "LOSS-GRAPHML-NESTED",
                    LossSeverity.INFO,
                    f"{reader.nested} nested graph(s) read as agent containment, flattened",
                )
            )
        for what, count in sorted(reader.unmapped.items()):
            loss.add(LossItem("LOSS-GRAPHML-UNMAPPED", LossSeverity.INFO, f"{count} {what}"))
        graphview.completion(graph)
        graph = self.reattach_sidecar(graph, head, opts, result, loss)
        result.cir, result.loss = graph, loss
        result.diagnostics.extend(validate(graph))
        return result.settle()

    def projection(self, graph: CIRGraph, level: Level) -> dict[str, Any]:
        return variable_graph_projection(graph)
