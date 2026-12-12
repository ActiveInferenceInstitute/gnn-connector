"""``jsoncanvas.board``: the GNN connection graph as a JSON Canvas 1.0 board (W8).

JSON Canvas (MIT, ``github.com/obsidianmd/jsoncanvas``, spec 1.0) has text,
file, link and group nodes and edges with optional arrow ends. Convention
(export writes it, import reads it):

* a declared variable or distribution is a ``text`` node whose first line is
  ``name[declaration]``, second line ``role: <role>`` (``hidden_state``,
  ``observation``, ``action``, ``auxiliary``, ``parameter`` or
  ``distribution``), then the description; the node id is the CIR id and
  the preset color follows the role;
* an ``Agent`` container is a ``group`` node (``label`` = name) whose box
  contains its members (JSON Canvas groups contain by geometry);
* a directed GNN connection is an edge with the default ``toEnd: arrow``;
  an undirected one has ``toEnd: none``; other structural edge kinds carry
  the kind as ``label``;
* the ``gnn-connector v=1 ...`` header is a small text node at the top.

The layout is a deterministic grid. Tensors, ontology and model metadata
travel in the hash-bound sidecar; positions, sizes, colors and sides of an
imported board are layout and are reported, not kept.
"""

from __future__ import annotations

import json
from typing import Any

from gnn_connector.cir import sidecar
from gnn_connector.cir.graph import CIRGraph, Edge, EdgeKind, Node, NodeKind, Origin
from gnn_connector.cir.projections import variable_graph_projection
from gnn_connector.cir.validate import validate
from gnn_connector.connectors import graphview
from gnn_connector.connectors.base import Connector, InputError, Options, Source
from gnn_connector.core.diagnostics import Diagnostic, error
from gnn_connector.core.fidelity import Level
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import Artifact, OperationResult

MEDIA_TYPE = "application/json"
HEADER_ID = "gnn-connector"
NODE_TYPES = ("text", "file", "link", "group")
COLORS = {"hidden_state": "4", "observation": "5", "action": "1", "distribution": "6"}
COLORS["parameter"] = "3"
W, H, GAP, COLS, PAD = 240, 80, 40, 4, 40
MAX_NODES = 10_000


class CanvasError(ValueError):
    pass


def _text(node: Node) -> str:
    lines = [graphview.label(node), f"role: {graphview.role_of(node)}"]
    if node.get("description"):
        lines.append(str(node.get("description")))
    return "\n".join(lines)


def _grid(items: list[Node], x0: int, y0: int) -> tuple[list[dict[str, Any]], int, int]:
    """Text nodes on a COLS-wide grid from (x0, y0); returns (nodes, width, height)."""
    out = []
    for k, node in enumerate(items):
        row, col = divmod(k, COLS)
        entry: dict[str, Any] = {
            "id": node.id,
            "type": "text",
            "text": _text(node),
            "x": x0 + col * (W + GAP),
            "y": y0 + row * (H + GAP),
            "width": W,
            "height": H,
        }
        color = COLORS.get(graphview.role_of(node))
        if color:
            entry["color"] = color
        out.append(entry)
    cols = min(len(items), COLS) or 1
    rows = (len(items) + COLS - 1) // COLS or 1
    return out, cols * (W + GAP) - GAP, rows * (H + GAP) - GAP


def write_canvas(cir: CIRGraph, header: str) -> tuple[str, set[str], set[str]]:
    drawn = graphview.drawn_nodes(cir)
    owner = graphview.containers(cir)
    free = [n for n in drawn if n.id not in owner]
    nodes: list[dict[str, Any]] = [
        {
            "id": HEADER_ID,
            "type": "text",
            "text": header,
            "x": 0,
            "y": 0,
            "width": 4 * W,
            "height": 60,
        }
    ]
    placed, _, height = _grid(free, 0, 60 + GAP)
    y = 60 + GAP + (height + GAP if free else 0)
    groups = []
    agents = sorted(
        {owner[n.id] for n in drawn if n.id in owner},
        key=lambda a: (cir.nodes[a].get("order", 0), a),
    )
    for agent in agents:
        members = [n for n in drawn if owner.get(n.id) == agent]
        inner, width, height = _grid(members, PAD, y + PAD)
        groups.append(
            {
                "id": agent,
                "type": "group",
                "x": 0,
                "y": y,
                "width": width + 2 * PAD,
                "height": height + 2 * PAD,
                "label": str(cir.nodes[agent].get("name") or agent),
            }
        )
        placed += inner
        y += height + 2 * PAD + GAP
    nodes += groups + placed  # groups first: drawn below their members (z-order)
    shown = {n.id for n in drawn}
    edges = []
    for k, edge in enumerate(graphview.drawn_edges(cir, shown)):
        entry: dict[str, Any] = {"id": f"e{k}", "fromNode": edge.source, "toNode": edge.target}
        if not edge.directed:
            entry["toEnd"] = "none"
        if edge.kind is not EdgeKind.DEPENDS_ON:
            entry["label"] = edge.kind.value
        edges.append(entry)
    text = json.dumps({"nodes": nodes, "edges": edges}, indent="\t", ensure_ascii=False)
    return text + "\n", shown, set(agents)


def _number(value: Any, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CanvasError(f"{what} must be a number")
    return float(value)


def read_canvas(text: str) -> dict[str, Any]:
    try:
        data = json.loads(text)
    except (ValueError, RecursionError) as exc:
        raise CanvasError(f"not JSON: {type(exc).__name__}") from exc
    if not isinstance(data, dict):
        raise CanvasError("a canvas is a JSON object with nodes and edges")
    nodes, edges = data.get("nodes", []), data.get("edges", [])
    if not isinstance(nodes, list) or not isinstance(edges, list):
        raise CanvasError("nodes and edges must be arrays")
    if len(nodes) > MAX_NODES or len(edges) > 4 * MAX_NODES:
        raise CanvasError(f"more than {MAX_NODES} nodes (GC-PRF-001)")
    seen: set[str] = set()
    for node in nodes:
        if not isinstance(node, dict) or not isinstance(node.get("id"), str):
            raise CanvasError("every node is an object with a string id")
        if node["id"] in seen:
            raise CanvasError(f"duplicate node id {node['id']!r}")
        seen.add(node["id"])
        if node.get("type") not in NODE_TYPES:
            raise CanvasError(f"node {node['id']!r}: type {node.get('type')!r} not in {NODE_TYPES}")
        for key in ("x", "y", "width", "height"):
            _number(node.get(key), f"node {node['id']!r}: {key}")
    for edge in edges:
        if not isinstance(edge, dict) or not all(
            isinstance(edge.get(k), str) for k in ("id", "fromNode", "toNode")
        ):
            raise CanvasError("every edge has string id, fromNode and toNode")
    return data


def _inside(node: dict[str, Any], group: dict[str, Any]) -> bool:
    return bool(
        node["x"] >= group["x"]
        and node["y"] >= group["y"]
        and node["x"] + node["width"] <= group["x"] + group["width"]
        and node["y"] + node["height"] <= group["y"] + group["height"]
    )


class JsonCanvasConnector(Connector):
    def export(self, cir: CIRGraph, opts: Options | None = None) -> OperationResult:
        loss = LossReport(self.id, "export", self.claimed_level("export"))
        side = sidecar.build(cir)
        header = sidecar.header_fields(
            cir=cir.graph_id,
            domain=graphview.domain_kind(cir),
            title=cir.metadata.get("model_name"),
            sidecar=side.hash,
        )
        text, shown, agents = write_canvas(cir, header)
        loss.extend(graphview.export_loss(cir, shown, agents, "JSON Canvas"))
        loss.sidecars.append(sidecar.ref(side))
        return OperationResult(
            "export",
            self.id,
            Outcome.OK,
            loss=loss,
            artifacts=[Artifact("model.canvas", MEDIA_TYPE, text), side],
        ).settle()

    def import_(self, src: Source, opts: Options | None = None) -> OperationResult:
        try:
            data = read_canvas(src.text())
        except (CanvasError, InputError) as exc:
            return OperationResult.failed(
                "import", self.id, str(exc), [error("GC-CANVAS-001", str(exc))]
            )
        result = OperationResult("import", self.id, Outcome.OK, inputs=[src.ref()])
        loss = LossReport(self.id, "import", self.claimed_level("import"))
        head = sidecar.Header()
        nodes = data.get("nodes", [])
        for node in nodes:
            if node["type"] == "text" and str(node.get("text", "")).startswith(sidecar.HEADER_TAG):
                head = sidecar.decode_header(str(node["text"]))
        continuous = head.get("domain") == "continuous"
        origin = Origin(self.id, src.hash)
        graph = CIRGraph(
            metadata={
                "model_name": head.get("title"),
                "model_kind": "continuous" if continuous else "discrete",
            }
        )
        ids: dict[str, str] = {}
        skipped: dict[str, int] = {}
        defaulted = []
        diagnostics: list[Diagnostic] = []
        groups = [n for n in nodes if n["type"] == "group"]
        for position, node in enumerate(nodes):
            if node["type"] in ("file", "link"):
                skipped[node["type"]] = skipped.get(node["type"], 0) + 1
                continue
            if node["type"] != "text" or node["id"] == HEADER_ID:
                continue
            if str(node.get("text", "")).startswith(sidecar.HEADER_TAG):
                continue
            lines = [ln.strip() for ln in str(node.get("text") or "").splitlines()]
            lines = [ln for ln in lines if ln]
            if not lines:
                skipped["empty text"] = skipped.get("empty text", 0) + 1
                continue
            role = next((ln[5:].strip() for ln in lines[1:] if ln.startswith("role:")), None)
            rest = [ln for ln in lines[1:] if not ln.startswith("role:")]
            extra: dict[str, Any] = {"canvas_id": node["id"]}
            if rest:
                extra["description"] = " ".join(rest)
            built, problem = graphview.make_node(
                lines[0], role, continuous=continuous, origin=origin, order=position, extra=extra
            )
            if problem:
                defaulted.append(node["id"])
            if built.id in graph.nodes:
                diagnostics.append(
                    error("GC-CANVAS-002", f"duplicate name {built.get('name')!r} ({node['id']})")
                )
                continue
            graph.add_node(built)
            ids[node["id"]] = built.id
        dropped_edges = 0
        for index, edge in enumerate(data.get("edges", [])):
            a, b = edge["fromNode"], edge["toNode"]
            if a not in ids or b not in ids:
                dropped_edges += 1
                continue
            to_arrow = edge.get("toEnd", "arrow") != "none"
            from_arrow = edge.get("fromEnd", "none") == "arrow"
            if from_arrow and not to_arrow:
                a, b = b, a
            directed = to_arrow != from_arrow
            label = str(edge.get("label") or "")
            kinds = {k.value: k for k in EdgeKind}
            kind = kinds.get(label, EdgeKind.DEPENDS_ON)
            graphview.connect(graph, ids[a], ids[b], kind, directed, index, origin)
            if label and label not in kinds:
                graph.edges[-1].attrs["label"] = label
        nested = 0
        for position, group in enumerate(groups):
            agent_id = f"agent:{group['id']}"
            graph.add_node(
                Node(
                    agent_id,
                    NodeKind.AGENT,
                    origin,
                    {
                        "name": str(group.get("label") or group["id"]),
                        "variant": "group",
                        "canvas_id": group["id"],
                        "order": position,
                    },
                )
            )
            nested += sum(1 for g in groups if g is not group and _inside(group, g))
        for node in nodes:
            if node["id"] not in ids:
                continue
            around = [g for g in groups if _inside(node, g)]
            if around:  # the smallest box that holds the node
                inner = min(around, key=lambda g: (g["width"] * g["height"], g["id"]))
                graph.add_edge(
                    Edge(f"agent:{inner['id']}", ids[node["id"]], EdgeKind.CONTAINS, origin)
                )
        if nested:
            loss.add(
                LossItem(
                    "LOSS-CANVAS-NESTED-GROUP",
                    LossSeverity.INFO,
                    f"{nested} group(s) inside other groups; members belong to the innermost",
                )
            )
        for what, count in sorted(skipped.items()):
            loss.add(
                LossItem(
                    "LOSS-CANVAS-NODE-TYPE", LossSeverity.INFO, f"{count} {what} node(s) not mapped"
                )
            )
        if dropped_edges:
            loss.add(
                LossItem(
                    "LOSS-CANVAS-EDGE",
                    LossSeverity.INFO,
                    f"{dropped_edges} edge(s) to unmapped nodes dropped",
                )
            )
        if defaulted:
            loss.add(
                LossItem(
                    "LOSS-CANVAS-ROLE",
                    LossSeverity.INFO,
                    "no known 'role:' line; read as hidden_state",
                    scope=",".join(defaulted),
                )
            )
        if nodes:
            loss.add(
                LossItem(
                    "LOSS-LAYOUT", LossSeverity.INFO, "positions, sizes, colors and edge sides"
                )
            )
        graphview.completion(graph)
        result.diagnostics.extend(diagnostics)
        graph = self.reattach_sidecar(graph, head, opts, result, loss)
        result.cir, result.loss = graph, loss
        result.diagnostics.extend(validate(graph))
        return result.settle()

    def projection(self, graph: CIRGraph, level: Level) -> dict[str, Any]:
        return variable_graph_projection(graph)
