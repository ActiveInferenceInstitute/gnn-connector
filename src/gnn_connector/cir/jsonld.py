"""JSON-LD 1.1 serialization of CIR (SPEC 4.4).

Node identifiers become ``urn:aii:gnn-cir:node:<percent-encoded id>`` IRIs so
graph-local ids such as ``v:s`` are not misread as IRI schemes. Structured
values (tensors, domains, origins, metadata) are ``@json`` literals so JSON-LD
processors never flatten nested arrays. The mapping is a bijection: the import
side reverses it exactly.
"""

from __future__ import annotations

from typing import Any
from urllib.parse import quote, unquote

from gnn_connector.cir.graph import CIRGraph

VOCAB = "urn:aii:gnn-cir:0.1#"
NODE_PREFIX = "urn:aii:gnn-cir:node:"
JSON_LITERAL_KEYS = (
    "values",
    "shape",
    "dimensions",
    "domain",
    "origin",
    "orientation",
    "ontology",
    "ontology_ids",
    "labels",
    "metadata",
    "provenance",
    "loss",
    "params",
    "guard",
)

CONTEXT: dict[str, Any] = {
    "@version": 1.1,
    "@vocab": VOCAB,
    "prov": "http://www.w3.org/ns/prov#",
    "id": "@id",
    "kind": "@type",
    "from": {"@type": "@id"},
    "to": {"@type": "@id"},
    **{key: {"@type": "@json"} for key in JSON_LITERAL_KEYS},
}


def _iri(node_id: str) -> str:
    return NODE_PREFIX + quote(node_id, safe="")


def _local(iri: str) -> str:
    if not iri.startswith(NODE_PREFIX):
        raise ValueError(f"not a CIR node IRI: {iri!r}")
    return unquote(iri[len(NODE_PREFIX) :])


def to_jsonld(graph: CIRGraph) -> dict[str, Any]:
    data = graph.to_dict()
    for node in data["nodes"]:
        node["id"] = _iri(node["id"])
    for edge in data["edges"]:
        edge["from"] = _iri(edge["from"])
        edge["to"] = _iri(edge["to"])
    return {"@context": CONTEXT, **data}


def from_jsonld(document: dict[str, Any]) -> CIRGraph:
    data = {k: v for k, v in document.items() if k != "@context"}
    data["nodes"] = [{**n, "id": _local(n["id"])} for n in data.get("nodes", [])]
    data["edges"] = [
        {**e, "from": _local(e["from"]), "to": _local(e["to"])} for e in data.get("edges", [])
    ]
    return CIRGraph.from_dict(data)
