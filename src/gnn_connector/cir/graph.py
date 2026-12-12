"""GNN-CIR: the canonical intermediate representation (SPEC section 4).

A typed property graph. Nodes and edges carry free attributes beside their
fixed fields; every node and edge carries an ``origin`` (GC-CIR-011). The
``graph_id`` is the content hash of everything except ``provenance`` (which
holds run identities and timestamps) and ``annotations`` (tool results about
the model, bound to its ``graph_id``: see :mod:`cir.annotations`), so identical
content hashes identically (GC-ARCH-004).
"""

from __future__ import annotations

import copy
from collections.abc import Iterator
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from gnn_connector.core.hashing import canonical_json, content_hash
from gnn_connector.core.loss import LossItem

CIR_VERSION = "0.1"

RESERVED_NODE_KEYS = frozenset({"id", "kind", "origin"})
RESERVED_EDGE_KEYS = frozenset({"from", "to", "kind", "origin"})


class NodeKind(StrEnum):
    VARIABLE = "Variable"
    DISTRIBUTION = "Distribution"
    PROCESS = "Process"
    CONTROL = "Control"
    EVENT = "Event"
    AGENT = "Agent"
    RESOURCE = "Resource"
    CONSTRAINT = "Constraint"
    ARTIFACT = "Artifact"
    ANNOTATION = "Annotation"
    PROVENANCE = "Provenance"


class EdgeKind(StrEnum):
    FLOWS_TO = "flows_to"
    DEPENDS_ON = "depends_on"
    OBSERVES = "observes"
    CONTROLS = "controls"
    CONTAINS = "contains"
    MAPS_TO = "maps_to"
    DERIVED_FROM = "derived_from"
    CONSTRAINED_BY = "constrained_by"
    COMMUNICATES_WITH = "communicates_with"
    ANNOTATED_BY = "annotated_by"
    ATTESTED_BY = "attested_by"
    LOSES = "loses"


class Role(StrEnum):
    """Variable roles. ``auxiliary`` is a CIR 0.1 extension for GNN bookkeeping
    variables (policy, expected free energy, time) that are neither factors
    nor parameters; see docs/spec_status.md."""

    HIDDEN_STATE = "hidden_state"
    OBSERVATION = "observation"
    ACTION = "action"
    PARAMETER = "parameter"
    AUXILIARY = "auxiliary"


@dataclass(frozen=True)
class Origin:
    connector: str
    source_hash: str | None = None
    span: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"connector": self.connector}
        if self.source_hash is not None:
            out["source_hash"] = self.source_hash
        if self.span is not None:
            out["span"] = self.span
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Origin:
        return cls(data["connector"], data.get("source_hash"), data.get("span"))


@dataclass
class Node:
    id: str
    kind: NodeKind
    origin: Origin
    attrs: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        clash = RESERVED_NODE_KEYS.intersection(self.attrs)
        if clash:
            raise ValueError(f"node {self.id}: reserved attribute names {sorted(clash)}")

    def get(self, key: str, default: Any = None) -> Any:
        return self.attrs.get(key, default)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind.value,
            **self.attrs,
            "origin": self.origin.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Node:
        attrs = {k: v for k, v in data.items() if k not in RESERVED_NODE_KEYS}
        return cls(data["id"], NodeKind(data["kind"]), Origin.from_dict(data["origin"]), attrs)


@dataclass
class Edge:
    source: str
    target: str
    kind: EdgeKind
    origin: Origin
    attrs: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        clash = RESERVED_EDGE_KEYS.intersection(self.attrs)
        if clash:
            raise ValueError(f"edge {self.source}->{self.target}: reserved names {sorted(clash)}")

    def get(self, key: str, default: Any = None) -> Any:
        return self.attrs.get(key, default)

    def to_dict(self) -> dict[str, Any]:
        return {
            "from": self.source,
            "to": self.target,
            "kind": self.kind.value,
            **self.attrs,
            "origin": self.origin.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Edge:
        attrs = {k: v for k, v in data.items() if k not in RESERVED_EDGE_KEYS}
        return cls(
            data["from"],
            data["to"],
            EdgeKind(data["kind"]),
            Origin.from_dict(data["origin"]),
            attrs,
        )

    def sort_key(self) -> tuple[str, str, str, bytes]:
        return (self.source, self.target, self.kind.value, canonical_json(self.attrs))


@dataclass
class CIRGraph:
    nodes: dict[str, Node] = field(default_factory=dict)
    edges: list[Edge] = field(default_factory=list)
    loss: list[LossItem] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)
    cir_version: str = CIR_VERSION
    annotations: dict[str, Any] | None = None  # cir.annotations.AnnotationSet, not hashed

    # -- construction -----------------------------------------------------
    def add_node(self, node: Node) -> Node:
        if node.id in self.nodes:
            raise ValueError(f"duplicate node id {node.id!r}")
        self.nodes[node.id] = node
        return node

    def add_edge(self, edge: Edge) -> Edge:
        self.edges.append(edge)
        return edge

    def add_loss(self, item: LossItem) -> None:
        self.loss.append(item)

    # -- queries ----------------------------------------------------------
    def node(self, node_id: str) -> Node:
        return self.nodes[node_id]

    def nodes_of(self, kind: NodeKind) -> Iterator[Node]:
        return (n for n in self.nodes.values() if n.kind is kind)

    def edges_of(self, kind: EdgeKind) -> Iterator[Edge]:
        return (e for e in self.edges if e.kind is kind)

    def out_edges(self, node_id: str, kind: EdgeKind | None = None) -> list[Edge]:
        return [e for e in self.edges if e.source == node_id and (kind is None or e.kind is kind)]

    def in_edges(self, node_id: str, kind: EdgeKind | None = None) -> list[Edge]:
        return [e for e in self.edges if e.target == node_id and (kind is None or e.kind is kind)]

    def variables(self, role: Role | None = None) -> list[Node]:
        out = [n for n in self.nodes_of(NodeKind.VARIABLE)]
        if role is not None:
            out = [n for n in out if n.get("role") == role.value]
        return sorted(out, key=_order_key)

    def distributions(self) -> list[Node]:
        return sorted(self.nodes_of(NodeKind.DISTRIBUTION), key=_order_key)

    # -- serialization ----------------------------------------------------
    def content(self) -> dict[str, Any]:
        """Hashed content: everything except ``graph_id``, ``provenance`` and ``annotations``."""
        return {
            "cir_version": self.cir_version,
            "nodes": [self.nodes[k].to_dict() for k in sorted(self.nodes)],
            "edges": [e.to_dict() for e in sorted(self.edges, key=Edge.sort_key)],
            "loss": sorted(
                (i.to_dict() for i in self.loss), key=lambda d: (d["code"], d.get("scope", ""))
            ),
            "metadata": self.metadata,
        }

    @property
    def graph_id(self) -> str:
        return content_hash(self.content())

    def to_dict(self) -> dict[str, Any]:
        out = self.content()
        out["graph_id"] = self.graph_id
        out["provenance"] = self.provenance
        if self.annotations:
            out["annotations"] = self.annotations
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any], *, verify_id: bool = True) -> CIRGraph:
        graph = cls(
            nodes={},
            edges=[Edge.from_dict(e) for e in data.get("edges", [])],
            loss=[LossItem.from_dict(i) for i in data.get("loss", [])],
            metadata=dict(data.get("metadata", {})),
            provenance=dict(data.get("provenance", {})),
            cir_version=data.get("cir_version", CIR_VERSION),
            annotations=dict(data["annotations"]) if data.get("annotations") else None,
        )
        for raw in data.get("nodes", []):
            graph.add_node(Node.from_dict(raw))
        declared = data.get("graph_id")
        if verify_id and declared is not None and declared != graph.graph_id:
            raise ValueError(f"graph_id mismatch: declared {declared}, computed {graph.graph_id}")
        return graph

    def copy(self) -> CIRGraph:
        return CIRGraph.from_dict(copy.deepcopy(self.to_dict()), verify_id=False)


def _order_key(node: Node) -> tuple[int, str]:
    order = node.get("order")
    return (order if isinstance(order, int) else 1 << 30, node.id)
