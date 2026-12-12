"""``neo4j.cypher``: CIR as a property-graph load script in openCypher (W8).

Export only; no database is contacted. Every CIR node becomes a ``CIRNode``
node with its kind as a second label (``:CIRNode:Variable``), every edge a
relationship whose type is the edge kind in upper case (``DEPENDS_ON``), and
the graph itself a ``CIRGraph`` node holding ``cir_version``, ``metadata``,
``loss`` and ``provenance``. Every element carries ``graph_id``; nodes keep
``cir_id`` and ``cir_kind``, relationships ``cir_index`` (their position in
the canonical edge order), so several models can share a database and the
CIR can be rebuilt exactly (L2).

Scalars (strings, booleans, integers, finite floats) and non-empty
homogeneous lists of them are native properties; anything else (tensors,
maps, nested or mixed lists, nulls) is a JSON string whose key is listed in
the element's ``cir_json`` property. Statements follow the openCypher
grammar (``CREATE``/``MERGE`` patterns, ``SET n:Label, n += {...}``, ``//``
comments); one statement per line, ending in ``;``, the convention of
``cypher-shell`` (not part of the grammar).
"""

from __future__ import annotations

import json
import math
import re
from typing import Any

from gnn_connector.cir import sidecar
from gnn_connector.cir.graph import CIRGraph, Edge, Node
from gnn_connector.connectors.base import Connector, Options
from gnn_connector.core.hashing import canonical_json
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import Artifact, OperationResult

MEDIA_TYPE = "application/x-cypher-query"
IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
NODE_LABEL = "CIRNode"
GRAPH_LABEL = "CIRGraph"
_ESCAPES = {
    "\\": "\\\\",
    "'": "\\'",
    "\n": "\\n",
    "\r": "\\r",
    "\t": "\\t",
    "\b": "\\b",
    "\f": "\\f",
}


def string(text: str) -> str:
    """A single-quoted openCypher string literal; control characters as ``\\uXXXX``."""
    out = []
    for char in text:
        if char in _ESCAPES:
            out.append(_ESCAPES[char])
        elif ord(char) < 0x20 or 0x7F <= ord(char) < 0xA0 or char in "  ":
            out.append(f"\\u{ord(char):04x}")
        else:
            out.append(char)
    return "'" + "".join(out) + "'"


def name(key: str) -> str:
    """A property key, label or type: plain when it is a simple identifier, else backticks."""
    return key if IDENT.match(key) else "`" + key.replace("`", "``") + "`"


def _scalar(value: Any) -> str | None:
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return repr(value) if math.isfinite(value) else None
    if isinstance(value, str):
        return string(value)
    return None


def literal(value: Any) -> str | None:
    """A native property literal, or None when the value must be a JSON string."""
    if isinstance(value, list):
        if not value or len({type(v) for v in value}) != 1:
            return None
        items = [_scalar(v) for v in value]
        if any(x is None for x in items):
            return None
        return "[" + ", ".join(x for x in items if x is not None) + "]"
    return _scalar(value)


def properties(fixed: dict[str, Any], attrs: dict[str, Any]) -> tuple[str, int]:
    """``{k: v, ...}`` with fixed keys first, then attributes by key; (text, JSON count)."""
    parts = [f"{name(k)}: {literal(v)}" for k, v in fixed.items()]
    encoded = []
    for key in sorted(attrs):
        value = attrs[key]
        text = literal(value)
        if text is None:
            encoded.append(key)
            text = string(json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=True))
        parts.append(f"{name(key)}: {text}")
    if encoded:
        parts.append(f"cir_json: {literal(encoded)}")
    return "{" + ", ".join(parts) + "}", len(encoded)


def _node_attrs(node: Node) -> dict[str, Any]:
    return {**node.attrs, "origin": node.origin.to_dict()}


def _edge_attrs(edge: Edge) -> dict[str, Any]:
    return {**edge.attrs, "origin": edge.origin.to_dict()}


def write_script(cir: CIRGraph, mode: str = "merge") -> tuple[str, int]:
    """(script, number of JSON-encoded properties)."""
    graph_id = cir.graph_id
    gid = string(graph_id)
    head = sidecar.header_fields(cir=graph_id, mode=mode)
    lines = [
        f"// {head}",
        "// openCypher; one statement per line (cypher-shell convention)",
    ]
    json_count = 0
    graph_attrs = {
        "cir_version": cir.cir_version,
        "metadata": cir.metadata,
        "loss": sorted(
            (i.to_dict() for i in cir.loss), key=lambda d: (d["code"], d.get("scope", ""))
        ),
        "provenance": cir.provenance,
    }
    props, count = properties({"graph_id": graph_id}, graph_attrs)
    json_count += count
    if mode == "create":
        lines.append(f"CREATE (:{GRAPH_LABEL} {props});")
    else:
        rest, _ = properties({}, graph_attrs)
        lines.append(f"MERGE (g:{GRAPH_LABEL} {{graph_id: {gid}}}) SET g += {rest};")
    for node_id in sorted(cir.nodes):
        node = cir.nodes[node_id]
        fixed = {"graph_id": graph_id, "cir_id": node.id, "cir_kind": node.kind.value}
        props, count = properties(fixed, _node_attrs(node))
        json_count += count
        label = name(node.kind.value)
        if mode == "create":
            lines.append(f"CREATE (:{NODE_LABEL}:{label} {props});")
        else:
            key = f"{{graph_id: {gid}, cir_id: {string(node.id)}}}"
            rest, _ = properties({"cir_kind": node.kind.value}, _node_attrs(node))
            lines.append(f"MERGE (n:{NODE_LABEL} {key}) SET n:{label}, n += {rest};")
    for index, edge in enumerate(sorted(cir.edges, key=Edge.sort_key)):
        match = (
            f"MATCH (a:{NODE_LABEL} {{graph_id: {gid}, cir_id: {string(edge.source)}}}), "
            f"(b:{NODE_LABEL} {{graph_id: {gid}, cir_id: {string(edge.target)}}})"
        )
        rel = name(edge.kind.value.upper())
        edge_key: dict[str, Any] = {"graph_id": graph_id, "cir_index": index}
        props, count = properties(edge_key, _edge_attrs(edge))
        json_count += count
        if mode == "create":
            lines.append(f"{match} CREATE (a)-[:{rel} {props}]->(b);")
        else:
            rest, _ = properties({}, _edge_attrs(edge))
            key = f"{{graph_id: {gid}, cir_index: {index}}}"
            lines.append(f"{match} MERGE (a)-[r:{rel} {key}]->(b) SET r += {rest};")
    return "\n".join(lines) + "\n", json_count


class CypherConnector(Connector):
    def export(self, cir: CIRGraph, opts: Options | None = None) -> OperationResult:
        params = dict(opts.params) if opts else {}
        mode = str(params.get("mode", "merge"))
        if mode not in ("merge", "create"):
            return OperationResult.failed(
                "export", self.id, f"mode {mode!r} is not merge or create"
            )
        try:
            canonical_json(cir.to_dict())
        except (TypeError, ValueError) as exc:
            return OperationResult.failed("export", self.id, f"CIR is not serializable: {exc}")
        script, encoded = write_script(cir, mode)
        loss = LossReport(self.id, "export", self.claimed_level("export"))
        if encoded:
            loss.add(
                LossItem(
                    "LOSS-CYPHER-JSON-STRING",
                    LossSeverity.INFO,
                    f"{encoded} non-scalar propert(ies) (tensors, maps, mixed lists) stored as "
                    "JSON strings named in cir_json; decode them to recover the values",
                )
            )
        return OperationResult(
            "export",
            self.id,
            Outcome.OK,
            loss=loss,
            artifacts=[Artifact("model.cypher", MEDIA_TYPE, script)],
            data={
                "nodes": len(cir.nodes) + 1,
                "relationships": len(cir.edges),
                "mode": mode,
            },
        ).settle()
