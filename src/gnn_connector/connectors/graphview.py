"""The connection-graph view shared by graph-file connectors (JSON Canvas, GraphML).

These connectors draw what ``mermaid.flowchart`` and ``dot.graph`` draw: the
declared variables and distributions, their structural edges (GNN
connections are ``depends_on``, directed or not) and ``Agent`` containers.
Labels carry ``name[declaration]`` so sizes survive; tensors, ontology and
metadata travel in the hash-bound sidecar. The round-trip view is
:func:`gnn_connector.cir.projections.variable_graph_projection` (L1).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from gnn_connector.cir.graph import CIRGraph, Edge, EdgeKind, Node, NodeKind, Origin, Role
from gnn_connector.cir.projections import STRUCTURAL_EDGES
from gnn_connector.cir.validate import UNSPECIFIED
from gnn_connector.connectors.mermaid.common import declaration_text, parse_label
from gnn_connector.core.loss import LossItem, LossSeverity
from gnn_connector.gnn_bridge.to_cir import family_of

NORMALIZATION = {"A": "column", "B": "column", "D": "sum", "E": "sum"}
DISTRIBUTION = "distribution"
ROLES = tuple(r.value for r in Role)


def drawn_nodes(cir: CIRGraph) -> list[Node]:
    return sorted(
        (
            n
            for n in cir.nodes.values()
            if n.kind in (NodeKind.VARIABLE, NodeKind.DISTRIBUTION) and not n.get("undeclared")
        ),
        key=lambda n: (n.get("order", 1 << 30), n.id),
    )


def containers(cir: CIRGraph) -> dict[str, str]:
    """Drawn node id -> the id of the Agent that contains it."""
    return {
        e.target: e.source
        for e in cir.edges_of(EdgeKind.CONTAINS)
        if e.source in cir.nodes and cir.nodes[e.source].kind is NodeKind.AGENT
    }


def domain_kind(cir: CIRGraph) -> str:
    continuous = any(
        (n.get("domain") or {}).get("type") == "continuous" for n in cir.nodes_of(NodeKind.VARIABLE)
    )
    return "continuous" if continuous else "categorical"


def label(node: Node) -> str:
    name = str(node.get("name", node.id))
    decl = declaration_text(node)
    return f"{name}[{decl}]" if decl else name


def role_of(node: Node) -> str:
    return DISTRIBUTION if node.kind is NodeKind.DISTRIBUTION else str(node.get("role") or "")


@dataclass(frozen=True)
class DrawnEdge:
    source: str
    target: str
    kind: EdgeKind
    directed: bool


def drawn_edges(cir: CIRGraph, shown: set[str]) -> list[DrawnEdge]:
    """Structural edges between drawn nodes, without containment, deduplicated, sorted."""
    out: list[DrawnEdge] = []
    seen: set[DrawnEdge] = set()
    for edge in sorted(cir.edges, key=Edge.sort_key):
        if edge.kind not in STRUCTURAL_EDGES or edge.kind is EdgeKind.CONTAINS:
            continue
        if edge.source not in shown or edge.target not in shown:
            continue
        directed = bool(edge.get("directed", edge.kind is not EdgeKind.DEPENDS_ON))
        item = DrawnEdge(edge.source, edge.target, edge.kind, directed)
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def export_loss(cir: CIRGraph, shown: set[str], agents: set[str], what: str) -> list[LossItem]:
    """Tensors and ontology go to the sidecar; nodes that are not drawn are reported."""
    out = []
    for node in drawn_nodes(cir):
        if node.kind is NodeKind.DISTRIBUTION and node.get("values") not in (None, UNSPECIFIED):
            out.append(
                LossItem(
                    "LOSS-TENSOR-DROPPED",
                    LossSeverity.INFO,
                    f"{what} carries no tensor values",
                    scope=node.id,
                    recoverable_via="sidecar",
                )
            )
        if node.get("ontology"):
            out.append(
                LossItem(
                    "LOSS-ONTOLOGY-DROPPED",
                    LossSeverity.INFO,
                    "ontology term kept only in the sidecar",
                    scope=node.id,
                    recoverable_via="sidecar",
                )
            )
    others = sorted(set(cir.nodes) - shown - agents)
    if others:
        out.append(
            LossItem(
                "LOSS-NOT-IN-VIEW",
                LossSeverity.INFO,
                f"{len(others)} node(s) outside the connection graph not drawn",
                scope=",".join(others),
                recoverable_via="sidecar",
            )
        )
    return out


def make_node(
    text: str,
    role: str | None,
    *,
    continuous: bool,
    origin: Origin,
    order: int,
    extra: dict[str, Any] | None = None,
) -> tuple[Node, str | None]:
    """A CIR node from a ``name[declaration]`` label and a role (or ``distribution``).

    Returns the node and, when the role was missing or unknown, the problem
    (the node is then a hidden state)."""
    name, dims, dtype, decl = parse_label(text)
    attrs: dict[str, Any] = {"order": order, **(extra or {})}
    if not decl and not re.match(r"^[^\W\d]\w*$", name):
        attrs["description"] = name
        name = re.sub(r"\W+", "_", name).strip("_") or f"n{order}"
        if name[0].isdigit():
            name = f"n_{name}"
    attrs["name"] = name
    if decl:
        attrs.update(declaration=decl, dimensions=dims)
    if dtype:
        attrs["dtype"] = "integer" if dtype == "int" else dtype
    first = dims[0] if dims and isinstance(dims[0], int) else None
    if role == DISTRIBUTION:
        family = family_of(name)
        attrs.update(
            family=family,
            values=UNSPECIFIED,
            normalization=NORMALIZATION.get(family, "none"),
            shape=[d for d in dims if isinstance(d, int)] or None,
        )
        return Node(f"d:{name}", NodeKind.DISTRIBUTION, origin, attrs), None
    problem = None
    if role not in ROLES:
        problem = f"role {role!r} read as hidden_state" if role else "no role: hidden_state"
        role = Role.HIDDEN_STATE.value
    attrs.update(
        role=role,
        domain={"type": "continuous", "dim": first}
        if continuous
        else {"type": "categorical", "size": first},
    )
    return Node(f"v:{name}", NodeKind.VARIABLE, origin, attrs), problem


def connect(
    graph: CIRGraph,
    source: str,
    target: str,
    kind: EdgeKind,
    directed: bool,
    index: int,
    origin: Origin,
) -> None:
    attrs: dict[str, Any] = {"directed": directed}
    if kind is EdgeKind.DEPENDS_ON:
        attrs.update(
            gnn_op=">" if directed else "-",
            connection=index,
            position=0,
            group_sources=[graph.nodes[source].get("name")],
            group_targets=[graph.nodes[target].get("name")],
        )
    graph.add_edge(Edge(source, target, kind, origin, attrs))


def completion(graph: CIRGraph) -> None:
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
