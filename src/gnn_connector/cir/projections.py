"""Fidelity projections: the comparable view of a CIR graph a level preserves (ADR 0003).

A bidirectional connector's ``projection()`` says what its claimed fidelity
level keeps; the round-trip engine (:mod:`gnn_connector.core.roundtrip`)
compares two graphs through it. The projections here are shared: the generic
one (by level) and the variable-graph view drawn by flowchart-like diagrams.
"""

from __future__ import annotations

from typing import Any

from gnn_connector.cir.graph import CIRGraph, EdgeKind, NodeKind
from gnn_connector.core.fidelity import Level, tensors_close
from gnn_connector.core.hashing import canonical_json

STRUCTURAL_EDGES = frozenset(
    {
        EdgeKind.FLOWS_TO,
        EdgeKind.DEPENDS_ON,
        EdgeKind.OBSERVES,
        EdgeKind.CONTROLS,
        EdgeKind.CONTAINS,
        EdgeKind.COMMUNICATES_WITH,
    }
)


def label(graph: CIRGraph, node_id: str) -> str:
    """A node's name, or its id when it has none (or is missing)."""
    node = graph.nodes.get(node_id)
    return str(node.get("name", node_id)) if node else node_id


_label = label  # the name connectors.base used


def _row_order(row: list[Any]) -> tuple[Any, ...]:
    """Sort key mixing None, booleans, numbers and strings without TypeError."""
    return tuple(_order_value(value) for value in row)


def _order_value(value: Any) -> tuple[int, float, str]:
    if value is None:
        return (0, 0.0, "")
    if isinstance(value, bool):
        return (1, float(value), "")
    if isinstance(value, (int, float)):
        return (2, float(value), "")
    return (3, 0.0, str(value))


def generic_projection(graph: CIRGraph, level: Level) -> dict[str, Any]:
    out: dict[str, Any] = {
        "model_name": graph.metadata.get("model_name"),
        "ontology": sorted(
            f"{n.get('name', n.id)}={term}"
            for n in graph.nodes.values()
            for term in n.get("ontology", []) or []
        ),
    }
    if level >= Level.L1:
        out["variables"] = sorted(
            (
                [
                    n.get("name", n.id),
                    n.get("role"),
                    (n.get("domain") or {}).get("type"),
                    (n.get("domain") or {}).get("size", (n.get("domain") or {}).get("dim")),
                ]
                for n in graph.nodes_of(NodeKind.VARIABLE)
            ),
            key=_row_order,
        )
        out["edges"] = sorted(
            {
                (
                    label(graph, e.source),
                    label(graph, e.target),
                    e.kind.value,
                    bool(e.get("directed", True)),
                )
                for e in graph.edges
                if e.kind in STRUCTURAL_EDGES and not e.get("derived")
            }
        )
        out["controls"] = sorted(
            ([n.get("name", n.id), n.get("variant")] for n in graph.nodes_of(NodeKind.CONTROL)),
            key=_row_order,
        )
    if level >= Level.L2:
        out["distributions"] = {
            str(n.get("name", n.id)): {"shape": n.get("shape"), "values": n.get("values")}
            for n in graph.nodes_of(NodeKind.DISTRIBUTION)
        }
    return out


def variable_graph_projection(graph: CIRGraph) -> dict[str, Any]:
    """L1 view of diagram connectors that draw variables and distributions only."""
    drawn = {
        n.id
        for n in graph.nodes.values()
        if n.kind in (NodeKind.VARIABLE, NodeKind.DISTRIBUTION) and not n.get("undeclared")
    }
    view = generic_projection(graph, Level.L1)
    view.pop("ontology", None)  # carried by the sidecar, not the drawing
    view.pop("controls", None)
    drawn_variables = {
        n.get("name", n.id) for n in graph.nodes_of(NodeKind.VARIABLE) if n.id in drawn
    }
    view["variables"] = [v for v in view["variables"] if v[0] in drawn_variables]
    view["edges"] = sorted(
        {
            (
                label(graph, e.source),
                label(graph, e.target),
                e.kind.value,
                bool(e.get("directed", True)),
            )
            for e in graph.edges
            if e.kind in STRUCTURAL_EDGES
            and e.kind is not EdgeKind.CONTAINS
            and not e.get("derived")
            and e.source in drawn
            and e.target in drawn
        }
    )
    view["distributions"] = sorted(
        str(n.get("name", n.id)) for n in graph.nodes_of(NodeKind.DISTRIBUTION) if n.id in drawn
    )
    view["groups"] = sorted(
        [label(graph, e.source), label(graph, e.target)]
        for e in graph.edges_of(EdgeKind.CONTAINS)
        if e.source in graph.nodes
        and graph.nodes[e.source].kind is NodeKind.AGENT
        and e.target in drawn
    )
    return view


def compare_projections(a: dict[str, Any], b: dict[str, Any]) -> list[dict[str, Any]]:
    differences = []
    for key in sorted(set(a) | set(b)):
        va, vb = a.get(key), b.get(key)
        if key == "distributions" and isinstance(va, dict) and isinstance(vb, dict):
            for name in sorted(set(va) | set(vb)):
                da, db = va.get(name), vb.get(name)
                if (
                    da is None
                    or db is None
                    or da["shape"] != db["shape"]
                    or not (
                        (da["values"] == db["values"])
                        or (
                            isinstance(da["values"], list)
                            and isinstance(db["values"], list)
                            and tensors_close(da["values"], db["values"])
                        )
                    )
                ):
                    differences.append({"field": f"distributions.{name}", "a": da, "b": db})
        elif canonical_json(va) != canonical_json(vb):
            differences.append({"field": key, "a": va, "b": vb})
    return differences
