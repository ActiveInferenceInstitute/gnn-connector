"""Framework-level CIR operations: merge, slice, diff (SPEC 5.11, 5.12)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from gnn_connector.cir.graph import CIRGraph, Edge, Node, NodeKind
from gnn_connector.core.diagnostics import Diagnostic, Span, warning
from gnn_connector.core.fidelity import DEFAULT_ATOL, DEFAULT_RTOL, tensors_close
from gnn_connector.core.hashing import canonical_json
from gnn_connector.core.loss import LossItem, LossSeverity

TENSOR_KEYS = frozenset({"values"})


# ---------------------------------------------------------------- merge
@dataclass
class MergeResult:
    graph: CIRGraph
    conflicts: list[Diagnostic] = field(default_factory=list)


def merge(a: CIRGraph, b: CIRGraph) -> MergeResult:
    """Union of two graphs. ``a`` wins on conflicts; every conflict is reported."""
    out = a.copy()
    conflicts: list[Diagnostic] = []
    for node_id, node in b.nodes.items():
        if node_id not in out.nodes:
            out.add_node(Node.from_dict(node.to_dict()))
            continue
        mine = out.nodes[node_id]
        if _node_body(mine) != _node_body(node):
            conflicts.append(
                warning(
                    "GC-CIR-150",
                    f"node {node_id!r} differs between merged graphs; kept the first",
                    span=Span(path=node_id),
                )
            )
    seen = {canonical_json(_edge_body(e)) for e in out.edges}
    for edge in b.edges:
        body = canonical_json(_edge_body(edge))
        if body not in seen:
            out.add_edge(Edge.from_dict(edge.to_dict()))
            seen.add(body)
    loss_seen = {canonical_json(i.to_dict()) for i in out.loss}
    for item in b.loss:
        if canonical_json(item.to_dict()) not in loss_seen:
            out.add_loss(item)
    for key, value in b.metadata.items():
        if key in out.metadata and out.metadata[key] != value:
            conflicts.append(warning("GC-CIR-151", f"metadata key {key!r} differs; kept the first"))
        else:
            out.metadata.setdefault(key, value)
    return MergeResult(out, conflicts)


def _node_body(node: Node) -> bytes:
    return canonical_json({"kind": node.kind.value, **node.attrs})


def _edge_body(edge: Edge) -> dict[str, Any]:
    return {"from": edge.source, "to": edge.target, "kind": edge.kind.value, **edge.attrs}


# ---------------------------------------------------------------- slice
@dataclass(frozen=True)
class Selector:
    node_ids: frozenset[str] = frozenset()
    kinds: frozenset[NodeKind] = frozenset()
    roles: frozenset[str] = frozenset()
    include_neighbors: bool = False

    def matches(self, node: Node) -> bool:
        if node.id in self.node_ids:
            return True
        if not self.kinds and not self.roles:
            return False
        if self.kinds and node.kind not in self.kinds:
            return False
        return not self.roles or node.get("role") in self.roles


def slice_graph(graph: CIRGraph, selector: Selector) -> CIRGraph:
    """Subgraph for partial export; excluded content is recorded as loss."""
    keep = {n.id for n in graph.nodes.values() if selector.matches(n)}
    if selector.include_neighbors:
        for edge in graph.edges:
            if edge.source in keep or edge.target in keep:
                keep.update((edge.source, edge.target))
    out = CIRGraph(metadata=dict(graph.metadata), provenance=dict(graph.provenance))
    for node_id in sorted(keep):
        out.add_node(Node.from_dict(graph.nodes[node_id].to_dict()))
    for edge in graph.edges:
        if edge.source in keep and edge.target in keep:
            out.add_edge(Edge.from_dict(edge.to_dict()))
    for item in graph.loss:
        out.add_loss(item)
    excluded = sorted(set(graph.nodes) - keep)
    if excluded:
        out.add_loss(
            LossItem(
                "LOSS-SLICE-EXCLUDED",
                LossSeverity.INFO,
                detail=f"{len(excluded)} node(s) outside the selector",
                scope=",".join(excluded),
            )
        )
    return out


# ---------------------------------------------------------------- diff
@dataclass
class DiffReport:
    nodes_added: list[str] = field(default_factory=list)
    nodes_removed: list[str] = field(default_factory=list)
    nodes_changed: dict[str, dict[str, dict[str, Any]]] = field(default_factory=dict)
    edges_added: list[dict[str, Any]] = field(default_factory=list)
    edges_removed: list[dict[str, Any]] = field(default_factory=list)
    metadata_changed: dict[str, dict[str, Any]] = field(default_factory=dict)

    @property
    def equal(self) -> bool:
        return not (
            self.nodes_added
            or self.nodes_removed
            or self.nodes_changed
            or self.edges_added
            or self.edges_removed
            or self.metadata_changed
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "equal": self.equal,
            "nodes_added": self.nodes_added,
            "nodes_removed": self.nodes_removed,
            "nodes_changed": self.nodes_changed,
            "edges_added": self.edges_added,
            "edges_removed": self.edges_removed,
            "metadata_changed": self.metadata_changed,
        }


def diff(
    a: CIRGraph,
    b: CIRGraph,
    *,
    rtol: float = DEFAULT_RTOL,
    atol: float = DEFAULT_ATOL,
    ignore_origin: bool = True,
    ignore_attrs: frozenset[str] = frozenset(),
    ignore_metadata: frozenset[str] = frozenset(),
) -> DiffReport:
    """Structural and parametric diff; tensors compare within (rtol, atol)."""
    report = DiffReport()
    report.nodes_added = sorted(set(b.nodes) - set(a.nodes))
    report.nodes_removed = sorted(set(a.nodes) - set(b.nodes))
    for node_id in sorted(set(a.nodes) & set(b.nodes)):
        na, nb = a.nodes[node_id], b.nodes[node_id]
        fields: dict[str, dict[str, Any]] = {}
        if na.kind is not nb.kind:
            fields["kind"] = {"a": na.kind.value, "b": nb.kind.value}
        for key in sorted((set(na.attrs) | set(nb.attrs)) - ignore_attrs):
            va, vb = na.attrs.get(key), nb.attrs.get(key)
            same = (
                tensors_close(va, vb, rtol, atol)
                if key in TENSOR_KEYS and isinstance(va, list) and isinstance(vb, list)
                else canonical_json(va) == canonical_json(vb)
            )
            if not same:
                fields[key] = {"a": va, "b": vb}
        if not ignore_origin and na.origin != nb.origin:
            fields["origin"] = {"a": na.origin.to_dict(), "b": nb.origin.to_dict()}
        if fields:
            report.nodes_changed[node_id] = fields

    def edge_keys(graph: CIRGraph) -> dict[bytes, dict[str, Any]]:
        out: dict[bytes, dict[str, Any]] = {}
        for edge in graph.edges:
            body = {k: v for k, v in _edge_body(edge).items() if k not in ignore_attrs}
            if not ignore_origin:
                body["origin"] = edge.origin.to_dict()
            out[canonical_json(body)] = body
        return out

    ea, eb = edge_keys(a), edge_keys(b)
    report.edges_added = [eb[k] for k in sorted(set(eb) - set(ea))]
    report.edges_removed = [ea[k] for k in sorted(set(ea) - set(eb))]
    for key in sorted((set(a.metadata) | set(b.metadata)) - ignore_metadata):
        va, vb = a.metadata.get(key), b.metadata.get(key)
        if canonical_json(va) != canonical_json(vb):
            report.metadata_changed[key] = {"a": va, "b": vb}
    return report
