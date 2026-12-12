"""GNN-CIR -> GNN Markdown (SPEC 4.6, 5.4 step 6 ``--emit-gnn``).

Writes the GNN sections from CIR. Declarations are restored verbatim when the
CIR carries them (symbolic dimensions such as ``G[π,type=float]`` survive);
connections are regrouped by their original index; verbatim extra sections
are reinserted in their original order. B-family tensors are written in the
canonical ``(next_state, previous_state, action)`` order and the order is
declared explicitly with ``b_tensor_order`` so GNN reads them unambiguously.
The output is validated by GNN itself (``read_gnn``/``typecheck_gnn``), not
here.
"""

from __future__ import annotations

import json
from typing import Any

from gnn_connector import __version__
from gnn_connector.cir.graph import CIRGraph, Edge, EdgeKind, Node, NodeKind
from gnn_connector.cir.validate import UNSPECIFIED

CANONICAL_ORDER = "next_state_previous_state_action"
DEFAULT_ORDER = [
    "GNNSection",
    "GNNVersionAndFlags",
    "ModelName",
    "ModelAnnotation",
    "StateSpaceBlock",
    "Connections",
    "InitialParameterization",
    "Equations",
    "Time",
    "ActInfOntologyAnnotation",
    "ModelParameters",
    "Footer",
    "Signature",
]
_DTYPES = {"integer": "int", "int": "int", "float": "float", "categorical": "int"}


def _number(value: Any) -> str:
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return repr(value)
    raise ValueError(f"tensor entries must be numbers, got {value!r}")


def _tuple(value: Any) -> str:
    if isinstance(value, list):
        return "(" + ", ".join(_tuple(v) for v in value) + ")"
    return _number(value)


def format_tensor(values: Any) -> str:
    """GNN literal: ``{(a, b)}`` for vectors, one row per line for higher ranks.

    A tensor with a single leading row gets a trailing comma (``{\n  (a, b),\n}``):
    GNN 5.4.0's extractor reads ``{(a, b)}`` as a vector, while the
    trailing-comma spelling is read as shape [1, n] by both GNN parsers. GNN
    6.0.0 shapes both spellings by the declaration, so the trailing comma reads
    the same on either release.
    """
    if not isinstance(values, list):
        return "{(" + _number(values) + ")}"
    if not values or not isinstance(values[0], list):
        return "{" + _tuple(values) + "}"
    rows = ",\n".join("  " + _tuple(row) for row in values)
    return "{\n" + rows + (",\n}" if len(values) == 1 else "\n}")


def _declaration(node: Node) -> str | None:
    name = node.get("name", node.id)
    if node.get("declaration"):
        return f"{name}[{node.get('declaration')}]"
    dims = node.get("dimensions") or node.get("shape")
    if not dims:
        domain = node.get("domain") or {}
        size = domain.get("size", domain.get("dim"))
        if size is None:
            return None
        dims = [size, 1] if node.kind is NodeKind.VARIABLE else [size]
    dtype = _DTYPES.get(str(node.get("dtype") or "float"), "float")
    return f"{name}[{','.join(str(d) for d in dims)},type={dtype}]"


def _ordered(graph: CIRGraph) -> list[Node]:
    nodes = [
        n
        for n in graph.nodes.values()
        if n.kind in (NodeKind.VARIABLE, NodeKind.DISTRIBUTION) and not n.get("undeclared")
    ]
    return sorted(nodes, key=lambda n: (n.get("order", 1 << 30), n.id))


def _state_space(graph: CIRGraph) -> str:
    lines = []
    for node in _ordered(graph):
        decl = _declaration(node)
        if decl is None:
            continue
        description = node.get("description")
        lines.append(f"{decl}  # {description}" if description else decl)
    return "\n".join(lines)


def _name(graph: CIRGraph, node_id: str) -> str:
    return str(graph.nodes[node_id].get("name", node_id))


def _group(names: list[str]) -> str:
    return names[0] if len(names) == 1 else "(" + ", ".join(names) + ")"


_GNN_EDGES = frozenset({EdgeKind.DEPENDS_ON, EdgeKind.OBSERVES, EdgeKind.CONTROLS})


def representable(graph: CIRGraph) -> set[str]:
    """Node ids GNN can hold: declared Variables and Distributions."""
    return {n.id for n in _ordered(graph)}


def _connections(graph: CIRGraph) -> str:
    grouped: dict[int, Edge] = {}
    loose: list[str] = []
    keep = representable(graph)
    for edge in graph.edges:
        if edge.kind not in _GNN_EDGES or edge.get("derived"):
            continue
        if edge.source not in keep or edge.target not in keep:
            continue
        index = edge.get("connection")
        if isinstance(index, int):
            grouped.setdefault(index, edge)
        else:
            op = ">" if edge.get("directed", True) else "-"
            loose.append(f"{_name(graph, edge.source)}{op}{_name(graph, edge.target)}")
    lines = []
    for index in sorted(grouped):
        edge = grouped[index]
        sources = edge.get("group_sources") or [_name(graph, edge.source)]
        targets = edge.get("group_targets") or [_name(graph, edge.target)]
        lines.append(f"{_group(sources)}{edge.get('gnn_op', '>')}{_group(targets)}")
    return "\n".join(lines + sorted(set(loose)))


def _initial(graph: CIRGraph) -> str:
    blocks = []
    for node in _ordered(graph):
        if node.kind is not NodeKind.DISTRIBUTION:
            continue
        name = node.get("name", node.id)
        values = node.get("values")
        if values is None or values == UNSPECIFIED:
            blocks.append(f"# {name}: unspecified (completion required before execution)")
            continue
        if node.get("family") == "B":
            axes = node.get("orientation") or []
            order = ", ".join(axes) if len(axes) > 3 else "next_state, previous_state, action"
            blocks.append(f"# {name} is stored as ({order}).")
        blocks.append(f"{name}={format_tensor(values)}")
    return "\n\n".join(blocks)


def _param_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float, str)):
        return str(value)
    return json.dumps(value, ensure_ascii=False)


def _model_parameters(graph: CIRGraph) -> str:
    params = dict(graph.metadata.get("model_parameters") or {})
    b_nodes = [n for n in graph.nodes_of(NodeKind.DISTRIBUTION) if n.get("family") == "B"]
    if b_nodes and not any(k.startswith("b_tensor_order") for k in params):
        params["b_tensor_order"] = CANONICAL_ORDER
    return "\n".join(f"{k}: {_param_value(v)}" for k, v in params.items())


def _ontology(graph: CIRGraph) -> str:
    lines = []
    for node in _ordered(graph):
        for term in node.get("ontology") or []:
            lines.append(f"{node.get('name', node.id)}={term}")
    return "\n".join(lines)


def emit_gnn(graph: CIRGraph) -> str:
    meta = graph.metadata
    continuous = any(
        (n.get("domain") or {}).get("type") == "continuous"
        for n in graph.nodes_of(NodeKind.VARIABLE)
    )
    default_section = "ActInfContinuous" if continuous else "ActInfPOMDP"
    generated: dict[str, str] = {
        "GNNSection": str(meta.get("gnn_section") or default_section),
        "GNNVersionAndFlags": str(meta.get("version_flags") or "GNN v1"),
        "ModelName": str(meta.get("model_name") or "Unnamed CIR model"),
        "ModelAnnotation": str(meta.get("annotation") or f"Emitted from CIR {graph.graph_id}."),
        "StateSpaceBlock": _state_space(graph),
        "Connections": _connections(graph),
        "InitialParameterization": _initial(graph),
        "ActInfOntologyAnnotation": _ontology(graph),
        "ModelParameters": _model_parameters(graph),
    }
    extra: dict[str, str] = dict(meta.get("sections") or {})
    # GNN's normative gate requires Time and Footer with content.
    extra.setdefault("Time", "Dynamic\nDiscrete\nModelTimeHorizon=Unbounded")
    extra.setdefault(
        "Footer",
        f"{meta.get('model_name') or 'GNN model'} - emitted by gnn-connector {__version__}.",
    )
    order = list(meta.get("section_order") or DEFAULT_ORDER)
    for name in DEFAULT_ORDER:
        if name not in order and (name in generated or name in extra):
            order.insert(
                len(order) if name in ("Footer", "Signature") else _before_tail(order), name
            )
    for name in extra:
        if name not in order:
            order.insert(_before_tail(order), name)
    parts = [
        f"# {meta.get('model_name') or 'GNN model'}",
        f"# Emitted by gnn-connector {__version__} from CIR {graph.graph_id}",
    ]
    for name in order:
        body = generated.get(name, extra.get(name))
        if body is None or (body == "" and name not in ("StateSpaceBlock", "Connections")):
            continue
        parts.append(f"## {name}\n\n{body}".rstrip())
    return "\n\n".join(parts) + "\n"


def _before_tail(order: list[str]) -> int:
    for tail in ("Footer", "Signature"):
        if tail in order:
            return order.index(tail)
    return len(order)
