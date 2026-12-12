"""CIR as the RDF graph of its ``jsonld.cir`` document, and back.

:func:`to_triples` applies the JSON-LD 1.1 to-RDF algorithm to the document
``jsonld.cir`` writes, for that document's one context (``cir.jsonld.CONTEXT``):
the same vocabulary (``urn:aii:gnn-cir:0.1#``), the same node IRIs
(``urn:aii:gnn-cir:node:<percent-encoded id>``), ``kind`` as ``rdf:type``,
``from``/``to`` as IRIs and the structured keys as ``rdf:JSON`` literals whose
lexical form is the canonical JSON both this repository and rdflib write
(sorted keys, no whitespace). The document itself and every edge are blank
nodes. Numbers follow rdflib's JSON-LD reader, the reference this graph is
checked against: integers are ``xsd:integer``, other numbers ``xsd:double`` in
Python's shortest round-trip form.

RDF has no order and no duplicates: an array under a key that is not an
``rdf:JSON`` key is a set. :func:`from_triples` reads such keys back as lists
when they are CIR list attributes (:data:`LIST_KEYS`), as a scalar when one
value is present, and otherwise as a sorted list, reporting the order it
cannot know (``LOSS-RDF-UNORDERED``). Export runs the same reader on its own
triples, so it reports exactly what an import will not get back.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

from gnn_connector.cir.graph import CIRGraph
from gnn_connector.cir.jsonld import CONTEXT, JSON_LITERAL_KEYS, NODE_PREFIX, VOCAB, to_jsonld
from gnn_connector.connectors.rdf.terms import (
    RDF,
    RDF_JSON,
    RDF_LANGSTRING,
    RDF_TYPE,
    XSD,
    XSD_BOOLEAN,
    XSD_DOUBLE,
    XSD_INTEGER,
    XSD_STRING,
    Term,
    Triple,
    TurtleWriter,
    bnode,
    iri,
    literal,
    literal_value,
)
from gnn_connector.core.hashing import canonical_json
from gnn_connector.core.loss import LossItem, LossSeverity

PROV = str(CONTEXT["prov"])
ID_KEYS = frozenset({"from", "to"})
LIST_KEYS = frozenset({"group_sources", "group_targets"})  # CIR edge attributes that are lists
DOCUMENT_KEYS = ("cir_version", "nodes", "graph_id")
PREFIXES = (("cir", VOCAB), ("rdf", RDF), ("xsd", XSD), ("prov", PROV))
MAX_DEPTH = 64


class CirRdfError(ValueError):
    """The triples do not describe one CIR graph."""


def _predicate(key: str) -> Term:
    if key.startswith("prov:"):
        return iri(PROV + key[5:])
    return iri(VOCAB + key)


def _key(predicate: str) -> str | None:
    if predicate.startswith(VOCAB):
        return predicate[len(VOCAB) :]
    if predicate.startswith(PROV):
        return "prov:" + predicate[len(PROV) :]
    return None


@dataclass
class _Emitter:
    triples: list[Triple] = field(default_factory=list)
    blocks: list[tuple[Term, list[tuple[Term, Term]]]] = field(default_factory=list)
    counter: int = 0
    seen: set[Triple] = field(default_factory=set)

    def fresh(self, stem: str) -> Term:
        self.counter += 1
        return bnode(f"{stem}{self.counter}")

    def block(self, subject: Term) -> list[tuple[Term, Term]]:
        pairs: list[tuple[Term, Term]] = []
        self.blocks.append((subject, pairs))
        return pairs

    def add(self, pairs: list[tuple[Term, Term]], s: Term, p: Term, o: Term) -> None:
        if (s, p, o) in self.seen:
            return
        self.seen.add((s, p, o))
        self.triples.append((s, p, o))
        pairs.append((p, o))


def _scalar(value: Any) -> Term | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return literal("true" if value else "false", XSD_BOOLEAN)
    if isinstance(value, int):
        return literal(str(value), XSD_INTEGER)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise CirRdfError(f"non-finite number {value!r}")
        return literal(repr(value), XSD_DOUBLE)
    if isinstance(value, str):
        return literal(value)
    raise CirRdfError(f"cannot write {type(value).__name__} as RDF")


def _object(emitter: _Emitter, subject: Term, obj: dict[str, Any], depth: int) -> None:
    if depth > MAX_DEPTH:
        raise CirRdfError(f"nested deeper than {MAX_DEPTH}")
    pairs = emitter.block(subject)
    for key in sorted(obj, key=lambda k: (k != "kind", k)):  # rdf:type first
        value = obj[key]
        if key in ("@context", "id"):
            continue
        if key == "kind":
            for kind in value if isinstance(value, list) else [value]:
                emitter.add(pairs, subject, iri(RDF_TYPE), iri(VOCAB + str(kind)))
            continue
        predicate = _predicate(key)
        if key in JSON_LITERAL_KEYS:
            text = canonical_json(value).decode("utf-8")
            emitter.add(pairs, subject, predicate, literal(text, RDF_JSON))
            continue
        for item in value if isinstance(value, list) else [value]:
            if key in ID_KEYS and isinstance(item, str):
                emitter.add(pairs, subject, predicate, iri(item))
            elif isinstance(item, dict):
                target = (
                    iri(str(item["id"]))
                    if isinstance(item.get("id"), str)
                    else emitter.fresh(f"{key}_")
                )
                emitter.add(pairs, subject, predicate, target)
                _object(emitter, target, item, depth + 1)
            elif isinstance(item, list):
                emitter.add(pairs, subject, predicate, _json_fallback(item))
            else:
                term = _scalar(item)
                if term is not None:
                    emitter.add(pairs, subject, predicate, term)


def _json_fallback(item: list[Any]) -> Term:
    """A nested array (JSON-LD has no RDF form for it without @list): kept as JSON."""
    return literal(canonical_json(item).decode("utf-8"), RDF_JSON)


@dataclass
class Written:
    triples: list[Triple]
    turtle: str


def to_rdf(graph: CIRGraph) -> Written:
    """The triples and the Turtle text of ``graph``'s ``jsonld.cir`` document."""
    document = to_jsonld(graph)
    emitter = _Emitter()
    root = bnode("graph")
    pairs = emitter.block(root)
    for key in sorted(k for k in document if k not in ("@context", "nodes", "edges")):
        value = document[key]
        if key in JSON_LITERAL_KEYS:
            text = canonical_json(value).decode("utf-8")
            emitter.add(pairs, root, _predicate(key), literal(text, RDF_JSON))
        elif isinstance(value, dict):
            target = emitter.fresh(f"{key}_")
            emitter.add(pairs, root, _predicate(key), target)
            _object(emitter, target, value, 1)
        else:
            for item in value if isinstance(value, list) else [value]:
                term = _scalar(item) if not isinstance(item, (dict, list)) else None
                if term is not None:
                    emitter.add(pairs, root, _predicate(key), term)
    for node in document["nodes"]:
        emitter.add(pairs, root, _predicate("nodes"), iri(node["id"]))
    edge_terms = [bnode(f"e{i}") for i in range(len(document["edges"]))]
    for term in edge_terms:
        emitter.add(pairs, root, _predicate("edges"), term)
    for node in document["nodes"]:
        _object(emitter, iri(node["id"]), node, 1)
    for term, edge in zip(edge_terms, document["edges"], strict=True):
        _object(emitter, term, edge, 1)
    return Written(emitter.triples, TurtleWriter(PREFIXES).write(emitter.blocks))


# ------------------------------------------------------------------ reading
@dataclass
class Read:
    document: dict[str, Any]
    loss: list[LossItem]
    foreign: int  # triples dropped


class _Reader:
    def __init__(self, triples: list[Triple]) -> None:
        self.by_subject: dict[Term, list[tuple[Term, Term]]] = {}
        for s, p, o in triples:
            self.by_subject.setdefault(s, []).append((p, o))
        self.used: set[Triple] = set()
        self.unordered: list[str] = []
        self.languages = 0
        self.datatypes: set[str] = set()

    def value(self, key: str, term: Term, depth: int) -> Any:
        if term.is_literal:
            if term.datatype == RDF_JSON:
                try:
                    return json.loads(term.value)
                except ValueError as exc:
                    raise CirRdfError(f"{key}: malformed rdf:JSON literal: {exc}") from None
            if term.datatype == RDF_LANGSTRING:
                self.languages += 1
                return term.value
            if term.datatype not in (XSD_STRING, XSD_INTEGER, XSD_DOUBLE, XSD_BOOLEAN):
                self.datatypes.add(term.datatype)
            return literal_value(term)
        if term.is_iri and (key in ID_KEYS or term not in self.by_subject):
            return term.value
        return self.object(term, depth + 1)

    def object(self, subject: Term, depth: int) -> dict[str, Any]:
        if depth > MAX_DEPTH:
            raise CirRdfError(f"blank nodes nested deeper than {MAX_DEPTH} (or a cycle)")
        out: dict[str, Any] = {}
        if subject.is_iri:
            out["id"] = subject.value
        values: dict[str, list[Any]] = {}
        for predicate, obj in self.by_subject.get(subject, []):
            if predicate.value == RDF_TYPE and obj.is_iri and obj.value.startswith(VOCAB):
                values.setdefault("kind", []).append(obj.value[len(VOCAB) :])
                self.used.add((subject, predicate, obj))
                continue
            key = _key(predicate.value)
            if key is None or key == "kind":
                continue
            self.used.add((subject, predicate, obj))
            values.setdefault(key, []).append(self.value(key, obj, depth))
        for key, items in values.items():
            out[key] = self.collapse(subject, key, items)
        return out

    def collapse(self, subject: Term, key: str, items: list[Any]) -> Any:
        if key in ("nodes", "edges"):  # distinct resources, never merged
            return sorted(items, key=canonical_json)
        unique = sorted({canonical_json(i): i for i in items}.items())
        ordered = [item for _, item in unique]
        if len(ordered) > 1:
            self.unordered.append(f"{subject.value}/{key}")
        if key in LIST_KEYS:
            return ordered
        return ordered[0] if len(ordered) == 1 else ordered


def documents(triples: list[Triple]) -> list[Term]:
    """Subjects that carry a CIR document key (``cir_version``, ``nodes``, ``graph_id``)."""
    keys = {VOCAB + k for k in DOCUMENT_KEYS}
    return sorted({s for s, p, _ in triples if p.value in keys})


def from_triples(triples: list[Triple]) -> Read:
    """The ``jsonld.cir`` document the triples describe (raises :class:`CirRdfError`)."""
    roots = documents(triples)
    if not roots:
        raise CirRdfError("no CIR graph (no subject with cir:cir_version, cir:nodes or graph_id)")
    if len(roots) > 1:
        raise CirRdfError(f"{len(roots)} CIR graphs in one document; expected one")
    reader = _Reader(triples)
    root = reader.object(roots[0], 0)
    root.pop("id", None)
    nodes = root.pop("nodes", [])
    edges = root.pop("edges", [])
    root["nodes"] = sorted(
        (n for n in (nodes if isinstance(nodes, list) else [nodes]) if isinstance(n, dict)),
        key=lambda n: str(n.get("id")),
    )
    root["edges"] = [e for e in (edges if isinstance(edges, list) else [edges]) if e]
    for edge in root["edges"]:
        edge.pop("id", None)
    for node in root["nodes"]:
        if not str(node.get("id", "")).startswith(NODE_PREFIX):
            raise CirRdfError(f"not a CIR node IRI: {node.get('id')!r}")
    loss: list[LossItem] = []
    if reader.unordered:
        loss.append(
            LossItem(
                "LOSS-RDF-UNORDERED",
                LossSeverity.WARN,
                f"{len(reader.unordered)} multi-valued propert(ies) read in lexical order: "
                "RDF keeps no order or repetition",
                scope=",".join(sorted(reader.unordered)[:20]),
            )
        )
    if reader.languages:
        loss.append(
            LossItem(
                "LOSS-RDF-LANGUAGE",
                LossSeverity.INFO,
                f"{reader.languages} language tag(s) dropped from literals",
            )
        )
    if reader.datatypes:
        loss.append(
            LossItem(
                "LOSS-RDF-DATATYPE",
                LossSeverity.WARN,
                "literals of datatypes outside xsd:string/integer/double/boolean and rdf:JSON "
                "read by value: " + ", ".join(sorted(reader.datatypes)),
            )
        )
    foreign = len(triples) - len(reader.used)
    if foreign:
        loss.append(
            LossItem(
                "LOSS-RDF-FOREIGN",
                LossSeverity.INFO,
                f"{foreign} triple(s) outside the CIR vocabulary or unreachable from the graph",
            )
        )
    return Read(root, loss, foreign)


def differences(a: Any, b: Any, path: str = "$") -> Iterator[str]:
    """JSON paths where two documents differ (for export's self-check)."""
    if isinstance(a, dict) and isinstance(b, dict):
        for key in sorted(set(a) | set(b)):
            if key not in a or key not in b:
                yield f"{path}.{key}"
            else:
                yield from differences(a[key], b[key], f"{path}.{key}")
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for index, (x, y) in enumerate(zip(a, b, strict=True)):
            yield from differences(x, y, f"{path}[{index}]")
    elif canonical_json(a) != canonical_json(b):
        yield path


__all__ = ["LIST_KEYS", "CirRdfError", "Read", "Written", "from_triples", "to_rdf"]
