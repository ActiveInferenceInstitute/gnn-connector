"""``dot.graph``: CIR <-> Graphviz DOT dependency graphs (SPEC 23.3, W1).

Export draws declared variables and distributions with a shape per role
(ellipse hidden state, doubleoctagon observation, hexagon action, plaintext
auxiliary, box parameter, cylinder distribution), labels ``name[declaration]``
so sizes survive, ``cluster_*`` subgraphs for CIR ``Agent`` containers, and
``dir=none`` for undirected GNN connections. Import reads that convention and
general DOT (comments, quoted IDs, attribute lists, edge chains, subgraphs,
``graph``/``node``/``edge`` defaults). Tensors and ontology travel in the
hash-bound sidecar named in the ``// gnn-connector`` header.
"""

from __future__ import annotations

import html
import itertools
import re
from dataclasses import dataclass, field
from typing import Any

from gnn_connector.cir import sidecar
from gnn_connector.cir.graph import CIRGraph, Edge, EdgeKind, Node, NodeKind, Origin, Role
from gnn_connector.cir.projections import STRUCTURAL_EDGES, variable_graph_projection
from gnn_connector.cir.validate import UNSPECIFIED, validate
from gnn_connector.connectors.base import Connector, Options, Source
from gnn_connector.connectors.mermaid.common import declaration_text, parse_label
from gnn_connector.core.diagnostics import Span, error
from gnn_connector.core.fidelity import Level
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import Artifact, OperationResult
from gnn_connector.gnn_bridge.to_cir import family_of

MEDIA_TYPE = "text/vnd.graphviz"
COMMENT = "//"
SHAPES = {
    "hidden_state": "ellipse",
    "observation": "doubleoctagon",
    "action": "hexagon",
    "parameter": "box",
    "auxiliary": "plaintext",
}
SHAPE_ROLE = {v: Role(k) for k, v in SHAPES.items()}
_NORMALIZATION = {"A": "column", "B": "column", "D": "sum", "E": "sum"}
_TOKEN = re.compile(
    r'\s*(?:(?P<comment>//[^\n]*|/\*.*?\*/|#[^\n]*)|(?P<str>"(?:\\.|[^"\\])*")'
    r"|(?P<op>->|--|[{}\[\]=;,:])|(?P<id>[A-Za-z_\x80-￿][\w.\x80-￿]*"
    r"|-?(?:\.\d+|\d+(?:\.\d*)?)))",
    re.S,
)
QUOTED, HTML = "\x00", "\x01"  # token prefixes: a quoted string, an HTML-like label


def quote(text: str) -> str:
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _domain(cir: CIRGraph) -> str:
    continuous = any(
        (n.get("domain") or {}).get("type") == "continuous" for n in cir.nodes_of(NodeKind.VARIABLE)
    )
    return "continuous" if continuous else "categorical"


class DotError(ValueError):
    pass


def _html(text: str, start: int) -> int:
    """End (exclusive) of the HTML-like string ``<...>`` starting at ``start``; nested
    ``<`` ``>`` pairs (tags) belong to it, as in Graphviz."""
    depth = 0
    for index in range(start, len(text)):
        if text[index] == "<":
            depth += 1
        elif text[index] == ">":
            depth -= 1
            if depth == 0:
                return index + 1
    line = text.count("\n", 0, start) + 1
    raise DotError(f"unterminated HTML-like label on line {line}")


def tokenize(text: str) -> list[str]:
    tokens, position = [], 0
    while position < len(text):
        if text[position:].strip() == "":
            break
        stripped = len(text[position:]) - len(text[position:].lstrip())
        if text.startswith("<", position + stripped):
            begin = position + stripped
            position = _html(text, begin)
            inner = text[begin + 1 : position - 1]
            tokens.append(HTML + html.unescape(re.sub(r"<[^>]*>", "", inner)).strip())
            continue
        match = _TOKEN.match(text, position)
        if match is None:
            line = text.count("\n", 0, position) + 1
            raise DotError(f"unexpected character {text[position]!r} on line {line}")
        position = match.end()
        if match.group("comment"):
            continue
        value = match.group("str")
        if value is not None:
            tokens.append(QUOTED + re.sub(r'\\(["\\])', r"\1", value[1:-1]))
        else:
            tokens.append(match.group("op") or match.group("id"))
    return tokens


def _value(tok: str) -> str:
    return tok[1:] if tok.startswith((QUOTED, HTML)) else tok


@dataclass
class DotGraph:
    directed: bool
    name: str | None
    nodes: dict[str, dict[str, str]] = field(default_factory=dict)
    edges: list[tuple[str, str, dict[str, str]]] = field(default_factory=list)
    clusters: list[tuple[str, str, list[str]]] = field(default_factory=list)  # id, label, members
    html_labels: int = 0  # HTML-like labels read as their text
    ports: int = 0  # node ports (layout) dropped
    graph_attrs: dict[str, str] = field(default_factory=dict)  # top-level graph attributes
    subgraph_attrs: set[str] = field(default_factory=set)  # subgraph attributes but label


_SYNTAX = frozenset({"{", "}", "[", "]", "=", ";", ",", ":", "->", "--"})


class _Parser:
    def __init__(self, tokens: list[str]) -> None:
        self.tokens, self.i = tokens, 0

    def peek(self, ahead: int = 0) -> str | None:
        index = self.i + ahead
        return self.tokens[index] if index < len(self.tokens) else None

    def take(self, expected: str | None = None) -> str:
        tok = self.peek()
        if tok is None or (expected is not None and tok != expected):
            raise DotError(f"expected {expected or 'a token'}, found {tok!r}")
        self.i += 1
        return tok

    def ident(self) -> str:
        """An ID (name, numeral, quoted or HTML string); syntax tokens are not IDs."""
        tok = self.take()
        if tok in _SYNTAX:
            raise DotError(f"expected an ID, found {tok!r}")
        return tok

    def graph(self) -> DotGraph:
        if self.peek() == "strict":
            self.take()
        kind = self.take()
        if kind not in ("graph", "digraph"):
            raise DotError("a DOT document starts with graph or digraph")
        name = None if self.peek() == "{" else _value(self.ident())
        out = DotGraph(kind == "digraph", name)
        self.block(out, {}, {}, out.graph_attrs)
        return out

    def attrs(self, out: DotGraph) -> dict[str, str]:
        found: dict[str, str] = {}
        while self.peek() == "[":
            self.take("[")
            while self.peek() != "]":
                key = _value(self.ident())
                value = "true"
                if self.peek() == "=":
                    self.take("=")
                    raw = self.ident()
                    out.html_labels += raw.startswith(HTML)
                    value = _value(raw)
                found[key] = value
                if self.peek() in (",", ";"):
                    self.take()
            self.take("]")
        return found

    def node_ref(self, out: DotGraph) -> str:
        """``ID [: port [: compass]]``; ports are layout and are dropped (counted)."""
        node = _value(self.ident())
        while self.peek() == ":":
            self.take(":")
            self.ident()
            out.ports += 1
        return node

    def operand(
        self, out: DotGraph, node_defaults: dict[str, str], edge_defaults: dict[str, str]
    ) -> list[str]:
        """One end of an edge: a node, or every node of a subgraph."""
        if self.peek() in ("subgraph", "{"):
            return self.subgraph(out, node_defaults, edge_defaults)
        return [self.node_ref(out)]

    def block(
        self,
        out: DotGraph,
        node_defaults: dict[str, str],
        edge_defaults: dict[str, str],
        graph_attrs: dict[str, str],
    ) -> list[str]:
        """Statements up to the closing brace; graph attributes land in ``graph_attrs``."""
        self.take("{")
        members: list[str] = []
        node_defaults, edge_defaults = dict(node_defaults), dict(edge_defaults)
        while self.peek() != "}":
            tok = self.peek()
            if tok is None:
                raise DotError("unterminated block")
            if tok == ";":
                self.take()
                continue
            if tok in ("graph", "node", "edge") and self.peek(1) == "[":
                self.take()
                attrs = self.attrs(out)
                {"node": node_defaults, "edge": edge_defaults, "graph": graph_attrs}[tok].update(
                    attrs
                )
                continue
            if tok not in ("subgraph", "{") and self.peek(1) == "=":
                key = _value(self.ident())
                self.take("=")
                raw = self.ident()
                out.html_labels += raw.startswith(HTML)
                graph_attrs[key] = _value(raw)
                continue
            chain = [self.operand(out, node_defaults, edge_defaults)]
            while self.peek() in ("->", "--"):
                self.take()
                chain.append(self.operand(out, node_defaults, edge_defaults))
            attrs = self.attrs(out)
            for group in chain:
                for node in group:
                    if node not in out.nodes:
                        out.nodes[node] = dict(node_defaults)
                    if node not in members:
                        members.append(node)
            if len(chain) == 1 and tok not in ("subgraph", "{"):
                out.nodes[chain[0][0]].update(attrs)
            for tails, heads in itertools.pairwise(chain):
                for a in tails:
                    for b in heads:
                        out.edges.append((a, b, {**edge_defaults, **attrs}))
        self.take("}")
        return members

    def subgraph(
        self, out: DotGraph, node_defaults: dict[str, str], edge_defaults: dict[str, str]
    ) -> list[str]:
        name = None
        if self.peek() == "subgraph":
            self.take()
            if self.peek() != "{":
                name = _value(self.ident())
        attrs: dict[str, str] = {}
        members = self.block(out, node_defaults, edge_defaults, attrs)
        out.subgraph_attrs.update(set(attrs) - {"label"})
        if name and name.startswith("cluster"):
            out.clusters.append((name, attrs.get("label") or name, members))
        return members


def parse_dot(text: str) -> DotGraph:
    return _Parser(tokenize(text)).graph()


def label_text(label: str, node_id: str, graph_name: str | None) -> str:
    """Graphviz label escapes: ``\\N`` is the node name, ``\\G`` the graph name."""
    return label.replace("\\N", node_id).replace("\\G", graph_name or "")


class DotConnector(Connector):
    def export(self, cir: CIRGraph, opts: Options | None = None) -> OperationResult:
        loss = LossReport(self.id, "export", self.claimed_level("export"))
        side = sidecar.build(cir)
        name = cir.metadata.get("model_name")
        lines = [
            f"digraph {quote(str(name)) + ' ' if name else ''}{{",
            f"  {COMMENT} "
            + sidecar.header_fields(cir=cir.graph_id, domain=_domain(cir), sidecar=side.hash),
            "  rankdir=LR;",
        ]
        drawn = [
            n
            for n in cir.nodes.values()
            if n.kind in (NodeKind.VARIABLE, NodeKind.DISTRIBUTION) and not n.get("undeclared")
        ]
        container = {
            e.target: e.source
            for e in cir.edges_of(EdgeKind.CONTAINS)
            if cir.nodes[e.source].kind is NodeKind.AGENT
        }
        groups: dict[str | None, list[str]] = {}
        for node in sorted(drawn, key=lambda n: (n.get("order", 1 << 30), n.id)):
            name = str(node.get("name", node.id))
            decl = declaration_text(node)
            if node.kind is NodeKind.DISTRIBUTION:
                shape = "cylinder"
                if node.get("values") not in (None, UNSPECIFIED):
                    loss.add(
                        LossItem(
                            "LOSS-TENSOR-DROPPED",
                            LossSeverity.INFO,
                            "DOT carries no tensor values",
                            scope=node.id,
                            recoverable_via="sidecar",
                        )
                    )
            else:
                shape = SHAPES.get(str(node.get("role")), "ellipse")
            label = f"{name}[{decl}]" if decl else name
            groups.setdefault(container.get(node.id), []).append(
                f"{quote(node.id)} [label={quote(label)}, shape={shape}];"
            )
        lines += [f"  {line}" for line in groups.pop(None, [])]
        for agent_id in sorted(str(a) for a in groups if a is not None):
            agent = cir.nodes[agent_id]
            lines.append(f"  subgraph {quote('cluster_' + str(agent_id))} {{")
            lines.append(f"    label={quote(str(agent.get('name') or agent_id))};")
            lines += [f"    {line}" for line in groups[agent_id]]
            lines.append("  }")
        shown = {n.id for n in drawn}
        others = sorted(set(cir.nodes) - shown - {str(a) for a in groups})
        if others:
            loss.add(
                LossItem(
                    "LOSS-DOT-NODES-DROPPED",
                    LossSeverity.INFO,
                    f"{len(others)} non-variable node(s) not drawn",
                    scope=",".join(others),
                    recoverable_via="sidecar",
                )
            )
        seen = set()
        for edge in sorted(cir.edges, key=lambda e: e.sort_key()):
            if edge.kind not in STRUCTURAL_EDGES or edge.kind is EdgeKind.CONTAINS:
                continue
            if edge.source not in shown or edge.target not in shown:
                continue
            directed = bool(edge.get("directed", edge.kind is not EdgeKind.DEPENDS_ON))
            key = (edge.source, edge.target, edge.kind, directed)
            if key in seen:
                continue
            seen.add(key)
            attrs = [] if directed else ["dir=none"]
            if edge.kind is not EdgeKind.DEPENDS_ON:
                attrs.append(f"label={quote(edge.kind.value)}")
            suffix = f" [{', '.join(attrs)}]" if attrs else ""
            lines.append(f"  {quote(edge.source)} -> {quote(edge.target)}{suffix};")
        lines.append("}")
        loss.sidecars.append(sidecar.ref(side))
        return OperationResult(
            "export",
            self.id,
            Outcome.OK,
            loss=loss,
            artifacts=[Artifact("model.dot", MEDIA_TYPE, "\n".join(lines) + "\n"), side],
        ).settle()

    def import_(self, src: Source, opts: Options | None = None) -> OperationResult:
        result = OperationResult("import", self.id, Outcome.OK, inputs=[src.ref()])
        loss = LossReport(self.id, "import", self.claimed_level("import"))
        text = src.text()
        head = sidecar.parse_header(text.splitlines(), COMMENT)
        try:
            dot = parse_dot(text)
        except (DotError, IndexError) as exc:
            return OperationResult.failed(
                "import",
                self.id,
                f"DOT: {exc}",
                [error("GC-DOT-001", str(exc), span=Span(file=src.name))],
            )
        origin = Origin(self.id, src.hash)
        continuous = head.get("domain") == "continuous"
        graph = CIRGraph(
            metadata={
                "model_name": dot.name,
                "model_kind": "continuous" if continuous else "discrete",
            }
        )
        ids: dict[str, str] = {}
        for position, (dot_id, attrs) in enumerate(dot.nodes.items()):
            shape = attrs.get("shape", "ellipse")
            raw_label = label_text(attrs.get("label", dot_id), dot_id, dot.name)
            name, dims, dtype, decl = parse_label(raw_label)
            if not decl and re.search(r"\s", name):
                name = re.sub(r"\W+", "_", dot_id).strip("_") or f"n{position}"
            node_attrs: dict[str, Any] = {"name": name, "order": position, "dot_id": dot_id}
            if decl:
                node_attrs.update(declaration=decl, dimensions=dims)
            if dtype:
                node_attrs["dtype"] = "integer" if dtype == "int" else dtype
            first = dims[0] if dims and isinstance(dims[0], int) else None
            if shape == "cylinder":
                family = family_of(name)
                node_attrs.update(
                    family=family,
                    values=UNSPECIFIED,
                    normalization=_NORMALIZATION.get(family, "none"),
                    shape=[d for d in dims if isinstance(d, int)] or None,
                )
                node = Node(f"d:{name}", NodeKind.DISTRIBUTION, origin, node_attrs)
            elif shape in ("note", "tab"):
                node = Node(
                    f"note:{name}",
                    NodeKind.ANNOTATION,
                    origin,
                    {"name": name, "text": raw_label},
                )
            else:
                role = SHAPE_ROLE.get(shape)
                if role is None:
                    loss.add(
                        LossItem(
                            "LOSS-DOT-SHAPE",
                            LossSeverity.INFO,
                            f"shape {shape} read as hidden state",
                            scope=dot_id,
                        )
                    )
                    role = Role.HIDDEN_STATE
                node_attrs.update(
                    role=role.value,
                    domain={"type": "continuous", "dim": first}
                    if continuous
                    else {"type": "categorical", "size": first},
                )
                node = Node(f"v:{name}", NodeKind.VARIABLE, origin, node_attrs)
            if node.id in graph.nodes:
                result.diagnostics.append(
                    error(
                        "GC-DOT-002",
                        f"duplicate name {name!r} (node {dot_id!r})",
                        repair_hint="give each node a distinct label name",
                    )
                )
                continue
            graph.add_node(node)
            ids[dot_id] = node.id
        for index, (a, b, attrs) in enumerate(dot.edges):
            if a not in ids or b not in ids:
                continue
            kind_name = attrs.get("label", "")
            known = kind_name in {k.value for k in EdgeKind}
            kind = EdgeKind(kind_name) if known else EdgeKind.DEPENDS_ON
            directed = dot.directed and attrs.get("dir") != "none"
            edge_attrs: dict[str, Any] = {"directed": directed}
            if kind_name and not known:
                edge_attrs["label"] = kind_name  # a foreign edge label is kept as text
            if kind is EdgeKind.DEPENDS_ON:
                edge_attrs.update(
                    gnn_op=">" if directed else "-",
                    connection=index,
                    position=0,
                    group_sources=[graph.nodes[ids[a]].get("name")],
                    group_targets=[graph.nodes[ids[b]].get("name")],
                )
            graph.add_edge(Edge(ids[a], ids[b], kind, origin, edge_attrs))
        contained: set[tuple[str, str]] = set()
        for position, (cluster_id, label, members) in enumerate(dot.clusters):
            agent_id = f"agent:{cluster_id}"
            if agent_id not in graph.nodes:  # a repeated cluster name is the same cluster
                graph.add_node(
                    Node(
                        agent_id,
                        NodeKind.AGENT,
                        origin,
                        {"name": label, "variant": "group", "order": position},
                    )
                )
            for member in members:
                if member in ids and (agent_id, ids[member]) not in contained:
                    contained.add((agent_id, ids[member]))
                    graph.add_edge(Edge(agent_id, ids[member], EdgeKind.CONTAINS, origin))
        if dot.html_labels:
            loss.add(
                LossItem(
                    "LOSS-DOT-HTML-LABEL",
                    LossSeverity.INFO,
                    f"{dot.html_labels} HTML-like label(s) read as their text (markup dropped)",
                )
            )
        if dot.ports:
            loss.add(
                LossItem("LOSS-DOT-PORT", LossSeverity.INFO, f"{dot.ports} node port(s) dropped")
            )
        unmodeled = sorted(
            {k for attrs in dot.nodes.values() for k in attrs} - {"label", "shape"}
            | {k for _, _, attrs in dot.edges for k in attrs} - {"label", "dir"}
            | set(dot.graph_attrs)
            | dot.subgraph_attrs
        )
        if unmodeled:
            loss.add(
                LossItem(
                    "LOSS-DOT-ATTRIBUTES",
                    LossSeverity.INFO,
                    f"layout and style attributes not modeled: {', '.join(unmodeled)}",
                )
            )
        graph = self.reattach_sidecar(graph, head, opts, result, loss)
        result.cir, result.loss = graph, loss
        result.diagnostics.extend(validate(graph))
        return result.settle()

    def projection(self, graph: CIRGraph, level: Level) -> dict[str, Any]:
        return variable_graph_projection(graph)
