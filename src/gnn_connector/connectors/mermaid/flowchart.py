"""``mermaid.flowchart``: the GNN connection graph as a Mermaid flowchart (SPEC 23.3).

Shape convention (export writes it, import reads it):

============  =========================  ======================
Mermaid       syntax                     CIR
============  =========================  ======================
rectangle     ``id["s[4,1,type=float]"]``  hidden-state Variable
stadium       ``id(["..."])``            observation Variable
hexagon       ``id{{"..."}}``            action Variable
round         ``id("...")``              auxiliary Variable
cylinder      ``id[("...")]``            Distribution
============  =========================  ======================

``-->`` / ``==>`` / ``-.->`` (and ``--o``, ``--x`` and the text forms
``-- text -->``, ``== text ==>``, ``-. text .->``) are directed GNN connections
(``>``); ``---`` / ``===`` / ``-.-`` and two-headed ``<-->`` are undirected
(``-``); the invisible ``~~~`` link is layout and is reported, not drawn.
Labels carry ``name[declaration]`` so variable sizes survive (L1).
``subgraph`` blocks are CIR ``Agent`` containers (``contains`` edges), so
groupings round-trip. Tensors, ontology and model metadata go to the
hash-bound CIR sidecar (:mod:`cir.sidecar`). Statements may be separated by
``;``; ``:::class`` suffixes and style statements are reported as style loss.
"""

from __future__ import annotations

import re
from math import inf
from typing import Any

from gnn_connector.cir import sidecar
from gnn_connector.cir.graph import CIRGraph, Edge, EdgeKind, Node, NodeKind, Origin, Role
from gnn_connector.cir.projections import variable_graph_projection
from gnn_connector.cir.validate import UNSPECIFIED, validate
from gnn_connector.connectors.base import Connector, Options, Source
from gnn_connector.connectors.mermaid import common
from gnn_connector.core.diagnostics import Span, error
from gnn_connector.core.fidelity import Level
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import Artifact, OperationResult
from gnn_connector.gnn_bridge.to_cir import family_of

MEDIA_TYPE = "text/vnd.mermaid"
_ROLE_SHAPE = {
    "hidden_state": ('["', '"]'),
    "observation": ('(["', '"])'),
    "action": ('{{"', '"}}'),
    "auxiliary": ('("', '")'),
    "parameter": ('("', '")'),
}
_DIST_SHAPE = ('[("', '")]')
# (open, close, shape) longest openers first
_SHAPES = [
    ("[(", ")]", "cylinder"),
    ("([", "])", "stadium"),
    ("((", "))", "circle"),
    ("{{", "}}", "hexagon"),
    ("[[", "]]", "subroutine"),
    ("[", "]", "rect"),
    ("(", ")", "round"),
    ("{", "}", "rhombus"),
    (">", "]", "asymmetric"),
]
_SHAPE_ROLE = {
    "rect": Role.HIDDEN_STATE,
    "stadium": Role.OBSERVATION,
    "hexagon": Role.ACTION,
    "round": Role.AUXILIARY,
}
_LINK = re.compile(
    r"\s*(?P<op>"
    r"<?(?:--|==|-\.)\s+(?P<text>[^|]+?)\s+(?:-{2,}|={2,}|\.+-)[>ox]?"  # -- text -->
    r"|<?(?:-\.+-|-{2,}|={2,})[>ox]?"  # -->, ---, -.->, ==>, --o, --x, <-->
    r"|~~~"
    r")\s*(?:\|(?P<label>[^|]*)\|)?\s*"
)
_NODE = re.compile(r"^(?P<id>[A-Za-z_][\w-]*)(?P<rest>.*)$")
_CLASS = re.compile(r":::[\w-]+$")
_NORMALIZATION = {"A": "column", "B": "column", "D": "sum", "E": "sum"}


def _statements(line: str) -> list[str]:
    """Split a line on ``;`` outside quotes and brackets (Mermaid statement separators)."""
    out: list[str] = []
    current: list[str] = []
    depth, quoted = 0, False
    for char in line:
        if char == '"':
            quoted = not quoted
        elif not quoted and char in "[({":
            depth += 1
        elif not quoted and char in "])}":
            depth = max(0, depth - 1)
        elif char == ";" and not quoted and depth == 0:
            out.append("".join(current))
            current = []
            continue
        current.append(char)
    out.append("".join(current))
    return [part.strip() for part in out if part.strip()]


def _links(statement: str) -> tuple[list[str], list[tuple[str, str | None]]]:
    """Node groups and the (operator, label) links between them; labels in text form
    (``-- text -->``) and pipe form (``-->|text|``) are both read."""
    groups, links, position = [], [], 0
    for match in _LINK.finditer(statement):
        if not statement[position : match.start()].strip():
            continue  # an operator with no node before it is part of a label or noise
        groups.append(statement[position : match.start()])
        links.append((match.group("op"), match.group("label") or match.group("text")))
        position = match.end()
    groups.append(statement[position:])
    return groups, links


def _directed(op: str) -> bool:
    return not op.startswith("<") and op[-1] in ">ox"


def _parse_node(token: str) -> tuple[str, str | None, str | None] | None:
    match = _NODE.match(_CLASS.sub("", token.strip()))
    if not match:
        return None
    node_id, rest = match.group("id"), match.group("rest").strip()
    if not rest:
        return node_id, None, None
    for opener, closer, shape in _SHAPES:
        if rest.startswith(opener) and rest.endswith(closer):
            text = rest[len(opener) : len(rest) - len(closer)].strip()
            if len(text) >= 2 and text[0] == '"' and text[-1] == '"':
                text = text[1:-1]
            return node_id, shape, text
    return None


def _link_order(cir: CIRGraph, edge: Edge) -> tuple[float, float, int, tuple[str, str, str, bytes]]:
    """Preserve link indices and grouped connections across canonical CIR serialization."""
    connection = edge.get("connection")
    position = edge.get("position")
    targets = edge.get("group_targets")
    target = cir.nodes[edge.target].get("name", edge.target)
    # Position indexes the source in a group. Each source can have several targets.
    return (
        connection if isinstance(connection, int) else inf,
        position if isinstance(position, int) else inf,
        targets.index(target) if isinstance(targets, (list, tuple)) and target in targets else 0,
        edge.sort_key(),
    )


class MermaidFlowchartConnector(Connector):
    # ------------------------------------------------------------ export
    def export(self, cir: CIRGraph, opts: Options | None = None) -> OperationResult:
        loss = LossReport(self.id, "export", self.claimed_level("export"))
        side = sidecar.build(cir)
        nodes = sorted(
            (
                n
                for n in cir.nodes.values()
                if n.kind in (NodeKind.VARIABLE, NodeKind.DISTRIBUTION) and not n.get("undeclared")
            ),
            key=lambda n: (n.get("order", 1 << 30), n.id),
        )
        domain = (
            "continuous"
            if any((n.get("domain") or {}).get("type") == "continuous" for n in nodes)
            else "categorical"
        )
        lines = [
            *common.frontmatter(cir.metadata.get("model_name")),
            "flowchart LR",
            common.header(cir=cir.graph_id, domain=domain, sidecar=side.hash),
        ]
        ids: dict[str, str] = {}
        used: set[str] = set()
        container = {
            e.target: e.source
            for e in cir.edges_of(EdgeKind.CONTAINS)
            if cir.nodes[e.source].kind is NodeKind.AGENT
        }
        rendered: dict[str | None, list[str]] = {}
        for index, node in enumerate(nodes):
            name = str(node.get("name", node.id))
            ids[node.id] = common.mermaid_id(name, index, used)
            decl = common.declaration_text(node)
            label = f"{name}[{decl}]" if decl else name
            opener, closer = (
                _DIST_SHAPE
                if node.kind is NodeKind.DISTRIBUTION
                else _ROLE_SHAPE.get(str(node.get("role")), _ROLE_SHAPE["auxiliary"])
            )
            text = f"{ids[node.id]}{opener}{label.replace(chr(34), '#quot;')}{closer}"
            rendered.setdefault(container.get(node.id), []).append(text)
            if node.kind is NodeKind.DISTRIBUTION and node.get("values") not in (None, UNSPECIFIED):
                loss.add(
                    LossItem(
                        "LOSS-TENSOR-DROPPED",
                        LossSeverity.INFO,
                        "tensor values are not representable in Mermaid",
                        scope=node.id,
                        recoverable_via="sidecar",
                    )
                )
            if node.get("ontology"):
                loss.add(
                    LossItem(
                        "LOSS-ONTOLOGY-DROPPED",
                        LossSeverity.INFO,
                        "ontology term kept only in the sidecar",
                        scope=node.id,
                        recoverable_via="sidecar",
                    )
                )
        lines.extend(f"  {t}" for t in rendered.pop(None, []))
        groups = sorted(str(a) for a in rendered if a is not None)
        for agent_id in sorted(groups, key=lambda a: (cir.nodes[a].get("order", 0), a)):
            agent = cir.nodes[agent_id]
            title = str(agent.get("name") or agent_id).replace('"', "#quot;")
            sub_id = common.mermaid_id(str(agent.get("mermaid_id") or agent_id), len(used), used)
            lines.append(f'  subgraph {sub_id} ["{title}"]')
            lines.extend(f"    {t}" for t in rendered[agent_id])
            lines.append("  end")
        dropped = [
            n.id
            for n in cir.nodes.values()
            if n.kind not in (NodeKind.VARIABLE, NodeKind.DISTRIBUTION)
            and not (n.kind is NodeKind.AGENT and n.id in rendered)
        ]
        if dropped:
            loss.add(
                LossItem(
                    "LOSS-MMD-NODES-DROPPED",
                    LossSeverity.INFO,
                    f"{len(dropped)} non-variable node(s) not drawn",
                    scope=",".join(sorted(dropped)),
                )
            )
        seen: set[tuple[str, str, str]] = set()
        links = (e for e in cir.edges if e.source in ids and e.target in ids)
        for edge in sorted(links, key=lambda e: _link_order(cir, e)):
            directed = bool(edge.get("directed", edge.kind is not EdgeKind.DEPENDS_ON))
            key = (edge.source, edge.target, "d" if directed else "u")
            if key in seen:
                continue
            seen.add(key)
            arrow = "-->" if directed else "---"
            lines.append(f"  {ids[edge.source]} {arrow} {ids[edge.target]}")
        loss.sidecars.append(sidecar.ref(side))
        text = "\n".join(lines) + "\n"
        return OperationResult(
            "export",
            self.id,
            Outcome.OK,
            loss=loss,
            artifacts=[Artifact("model.mmd", MEDIA_TYPE, text), side],
        ).settle()

    # ------------------------------------------------------------ import
    def import_(self, src: Source, opts: Options | None = None) -> OperationResult:
        result = OperationResult("import", self.id, Outcome.OK, inputs=[src.ref()])
        loss = LossReport(self.id, "import", self.claimed_level("import"))
        meta, lines, problem = common.read_frontmatter(src.text())
        loss.extend(common.frontmatter_loss(problem))
        loss.extend(common.directive_loss(lines))
        head = common.parse_header(lines)
        body = [ln.split("%%", 1)[0].rstrip() for ln in lines]
        body = [ln for ln in body if ln.strip()]
        if not body or not re.match(r"^\s*(flowchart|graph)\b", body[0]):
            return OperationResult.failed("import", self.id, "not a Mermaid flowchart")
        origin = Origin(self.id, src.hash)
        continuous = head.get("domain") == "continuous"
        shapes: dict[str, tuple[str | None, str | None]] = {}
        order: list[str] = []
        edges: list[tuple[str, str, str, str | None]] = []
        subgraphs: list[tuple[str, str]] = []  # (id, title) in order
        group_of: dict[str, str] = {}  # mermaid node id -> outermost subgraph id
        stack: list[str] = []
        statements = [
            (number, statement)
            for number, line in enumerate(body, start=1)
            for statement in _statements(line)
        ][1:]  # the first statement is the flowchart header
        for number, stripped in statements:
            keyword = stripped.split()[0]
            if keyword in ("style", "classDef", "class", "linkStyle", "click", "direction"):
                loss.add(LossItem("LOSS-MMD-STYLE", LossSeverity.INFO, f"line {number}: {keyword}"))
                continue
            if keyword == "subgraph":
                sub_id, title = _parse_subgraph(stripped[len("subgraph") :].strip(), number)
                if stack:
                    loss.add(
                        LossItem(
                            "LOSS-MMD-NESTED-SUBGRAPH",
                            LossSeverity.INFO,
                            f"line {number}: {sub_id} kept under its outermost group",
                        )
                    )
                elif any(sub_id == known for known, _ in subgraphs):
                    loss.add(
                        LossItem(
                            "LOSS-MMD-SUBGRAPH-REPEATED",
                            LossSeverity.INFO,
                            f"line {number}: {sub_id} reopened; members merged",
                        )
                    )
                else:
                    subgraphs.append((sub_id, title))
                stack.append(sub_id)
                continue
            if keyword == "end":
                if stack:
                    stack.pop()
                continue
            groups, links = _links(stripped)
            node_groups: list[list[str]] = []
            for group in groups:
                members = []
                for token in group.split("&"):
                    if _CLASS.search(token.strip()):
                        loss.add(
                            LossItem("LOSS-MMD-STYLE", LossSeverity.INFO, f"line {number}: :::")
                        )
                    parsed = _parse_node(token)
                    if parsed is None:
                        result.diagnostics.append(
                            error(
                                "GC-MMD-001",
                                f"cannot parse node {token.strip()!r}",
                                span=Span(file=src.name, line=number),
                            )
                        )
                        continue
                    node_id, shape, text = parsed
                    if node_id not in shapes:
                        order.append(node_id)
                        shapes[node_id] = (None, None)
                        if stack:
                            group_of[node_id] = stack[0]
                    if shape is not None:
                        shapes[node_id] = (shape, text)
                    members.append(node_id)
                node_groups.append(members)
            for k, (op, label) in enumerate(links):
                if op == "~~~":
                    loss.add(
                        LossItem("LOSS-MMD-STYLE", LossSeverity.INFO, f"line {number}: ~~~ link")
                    )
                    continue
                for a in node_groups[k]:
                    for b in node_groups[k + 1]:
                        edges.append((a, b, op, label.strip() if label else None))
        graph = CIRGraph()
        names: dict[str, str] = {}
        for position, node_id in enumerate(order):
            shape, text = shapes[node_id]
            name, dims, dtype, decl = common.parse_label(text or node_id)
            attrs: dict[str, Any] = {"order": position, "mermaid_id": node_id}
            if not decl and re.search(r"\s", name):
                # A hand-written label is prose, not a GNN identifier: the node id names it.
                attrs["description"] = name
                name = node_id
            attrs["name"] = name
            if decl:
                attrs.update(declaration=decl, dimensions=dims)
            if dtype:
                attrs["dtype"] = "integer" if dtype == "int" else dtype
            first = dims[0] if dims and isinstance(dims[0], int) else None
            if shape == "cylinder":
                family = family_of(name)
                attrs.update(
                    family=family,
                    values=UNSPECIFIED,
                    normalization=_NORMALIZATION.get(family, "none"),
                    shape=[d for d in dims if isinstance(d, int)] or None,
                )
                node = Node(f"d:{name}", NodeKind.DISTRIBUTION, origin, attrs)
            else:
                role = _SHAPE_ROLE.get(shape or "rect")
                if role is None:
                    loss.add(
                        LossItem(
                            "LOSS-MMD-SHAPE",
                            LossSeverity.INFO,
                            f"shape {shape} read as auxiliary",
                            scope=node_id,
                        )
                    )
                    role = Role.AUXILIARY
                attrs.update(
                    role=role.value,
                    domain={"type": "continuous", "dim": first}
                    if continuous
                    else {"type": "categorical", "size": first},
                )
                node = Node(f"v:{name}", NodeKind.VARIABLE, origin, attrs)
            if node.id in graph.nodes:
                result.diagnostics.append(error("GC-MMD-002", f"duplicate variable name {name!r}"))
                continue
            graph.add_node(node)
            names[node_id] = node.id
        for index, (a, b, op, label) in enumerate(edges):
            if a not in names or b not in names:
                continue
            directed = _directed(op)
            attrs = {
                "gnn_op": ">" if directed else "-",
                "directed": directed,
                "connection": index,
                "group_sources": [graph.nodes[names[a]].get("name")],
                "group_targets": [graph.nodes[names[b]].get("name")],
                "position": 0,
            }
            if label:
                attrs["label"] = label
            graph.add_edge(Edge(names[a], names[b], EdgeKind.DEPENDS_ON, origin, attrs))
        for position, (sub_id, title) in enumerate(subgraphs):
            agent = graph.add_node(
                Node(
                    f"agent:{sub_id}",
                    NodeKind.AGENT,
                    origin,
                    {"name": title, "variant": "group", "mermaid_id": sub_id, "order": position},
                )
            )
            for node_id, owner in group_of.items():
                if owner == sub_id and node_id in names:
                    graph.add_edge(Edge(agent.id, names[node_id], EdgeKind.CONTAINS, origin))
        graph.metadata = {
            "model_name": meta.get("title"),
            "model_kind": "continuous" if continuous else "discrete",
        }
        _completion(graph)
        graph = self.reattach_sidecar(graph, head, opts, result, loss)
        result.cir, result.loss = graph, loss
        result.diagnostics.extend(validate(graph))
        return result.settle()

    def projection(self, graph: CIRGraph, level: Level) -> dict[str, Any]:
        return variable_graph_projection(graph)


def _parse_subgraph(rest: str, number: int) -> tuple[str, str]:
    """``id ["title"]``, ``id[title]``, ``"title"`` or ``title`` -> (id, title)."""
    match = re.match(r'^(?P<id>[A-Za-z_][\w-]*)\s*\[\s*"?(?P<title>[^"\]]*)"?\s*\]$', rest)
    if match:
        return match.group("id"), match.group("title")
    title = rest.strip().strip('"') or f"group_{number}"
    ident = re.sub(r"\W+", "_", title).strip("_") or f"group_{number}"
    return ident, title


def _completion(graph: CIRGraph) -> None:
    unsized = sorted(
        str(n.get("name"))
        for n in graph.nodes_of(NodeKind.VARIABLE)
        if (n.get("domain") or {}).get("size", (n.get("domain") or {}).get("dim")) is None
    )
    unspecified = sorted(
        str(n.get("name"))
        for n in graph.nodes_of(NodeKind.DISTRIBUTION)
        if n.get("values") == UNSPECIFIED
    )
    needed = ([f"domain size of {', '.join(unsized)}"] if unsized else []) + [
        f"{name} values" for name in unspecified
    ]
    if needed:
        graph.metadata["completion_required"] = needed
