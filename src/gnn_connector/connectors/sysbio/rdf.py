"""RDF triples for SBOL (and OMEX metadata): RDF/XML and N-Triples in, N-Triples out.

The parent process has no RDF library, so this module reads the two
serializations whose grammar is small enough to implement exactly:

* **N-Triples** (W3C RDF 1.1 N-Triples): one triple per line, IRIs, blank
  nodes, literals with a datatype or a language tag, the string escapes;
* **RDF/XML** (W3C RDF 1.1 XML Syntax), the subset RDF writers emit: node
  elements (``rdf:Description`` or typed), ``rdf:about``/``rdf:ID``/``rdf:nodeID``,
  property attributes, property elements with ``rdf:resource``, ``rdf:nodeID``,
  ``rdf:datatype``, ``xml:lang``, nested node elements and
  ``rdf:parseType="Resource"``. ``parseType`` ``Literal`` and ``Collection``,
  reification (``rdf:ID`` on property elements) and containers are refused.

Turtle and JSON-LD are converted by a pinned tool (pySBOL3/rdflib) into
N-Triples first. :func:`write_ntriples` prints sorted, deduplicated N-Triples.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from urllib.parse import urljoin
from xml.etree.ElementTree import Element

from gnn_connector.connectors.sysbio.xml import XmlError, local, namespace, parse

RDF = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"
XSD = "http://www.w3.org/2001/XMLSchema#"
XML_NS = "http://www.w3.org/XML/1998/namespace"
RDF_TYPE = RDF + "type"
MAX_TRIPLES = 500_000


class RdfError(ValueError):
    """Malformed RDF, or RDF outside the supported subset."""


@dataclass(frozen=True, order=True)
class Term:
    kind: str  # iri | bnode | literal
    value: str
    datatype: str | None = None
    lang: str | None = None

    @classmethod
    def iri(cls, value: str) -> Term:
        return cls("iri", value)

    @classmethod
    def literal(cls, value: str, datatype: str | None = None, lang: str | None = None) -> Term:
        """A literal; ``xsd:string`` is the default datatype and is not stored."""
        return cls("literal", value, None if datatype == XSD + "string" else datatype, lang)

    def n3(self) -> str:
        if self.kind == "iri":
            return f"<{_escape_iri(self.value)}>"
        if self.kind == "bnode":
            return f"_:{self.value}"
        text = f'"{_escape(self.value)}"'
        if self.lang:
            return f"{text}@{self.lang}"
        if self.datatype:
            return f"{text}^^<{_escape_iri(self.datatype)}>"
        return text


Triple = tuple[Term, Term, Term]


# ------------------------------------------------------------- N-Triples
_IRI = r"<([^<>\"{}|^`\\\x00-\x20]*)>"
_BNODE = r"_:([A-Za-z0-9_](?:[A-Za-z0-9_.\-]*[A-Za-z0-9_\-])?)"
_LITERAL = r'"((?:[^"\\\n\r]|\\.)*)"(?:\^\^' + _IRI + r"|@([a-zA-Z]+(?:-[a-zA-Z0-9]+)*))?"
_LINE = re.compile(
    rf"^\s*(?:{_IRI}|{_BNODE})\s*{_IRI}\s*(?:{_IRI}|{_BNODE}|{_LITERAL})\s*\.\s*(?:#.*)?$"
)
_ESCAPES = {"t": "\t", "b": "\b", "n": "\n", "r": "\r", "f": "\f", '"': '"', "'": "'", "\\": "\\"}
_UNESCAPE = re.compile(r"\\(u[0-9A-Fa-f]{4}|U[0-9A-Fa-f]{8}|.)")


def _unescape(text: str) -> str:
    def one(match: re.Match[str]) -> str:
        code = match.group(1)
        if code[0] in "uU" and len(code) > 1:
            return chr(int(code[1:], 16))
        if code in _ESCAPES:
            return _ESCAPES[code]
        raise RdfError(f"bad escape \\{code}")

    return _UNESCAPE.sub(one, text)


def _escape(text: str) -> str:
    out = text.replace("\\", "\\\\").replace('"', '\\"')
    return out.replace("\n", "\\n").replace("\r", "\\r").replace("\t", "\\t")


def _escape_iri(text: str) -> str:
    if re.search(r"[<>\"{}|^`\\\x00-\x20]", text):
        raise RdfError(f"IRI cannot be written in N-Triples: {text!r}")
    return text


def parse_ntriples(text: str) -> list[Triple]:
    triples: list[Triple] = []
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        match = _LINE.match(line)
        if match is None:
            raise RdfError(f"line {number}: not an N-Triples statement")
        s_iri, s_bnode, p_iri, o_iri, o_bnode, o_lit, o_type, o_lang = match.groups()
        subject = Term.iri(_unescape(s_iri)) if s_iri is not None else Term("bnode", s_bnode)
        if o_iri is not None:
            obj = Term.iri(_unescape(o_iri))
        elif o_bnode is not None:
            obj = Term("bnode", o_bnode)
        else:
            obj = Term.literal(_unescape(o_lit), _unescape(o_type) if o_type else None, o_lang)
        triples.append((subject, Term.iri(_unescape(p_iri)), obj))
        if len(triples) > MAX_TRIPLES:
            raise RdfError(f"more than {MAX_TRIPLES} triples (GC-PRF-001)")
    return triples


def write_ntriples(triples: list[Triple]) -> str:
    lines = sorted({f"{s.n3()} {p.n3()} {o.n3()} ." for s, p, o in triples})
    return "\n".join(lines) + ("\n" if lines else "")


# --------------------------------------------------------------- RDF/XML
def _iri(element: Element) -> str:
    return namespace(element.tag) + local(element.tag)


def _attr_iri(key: str) -> str:
    return namespace(key) + local(key)


class _XmlReader:
    def __init__(self, base: str | None) -> None:
        self.base = base
        self.triples: list[Triple] = []
        self.blank = 0

    def fresh(self) -> Term:
        self.blank += 1
        return Term("bnode", f"b{self.blank}")

    def resolve(self, ref: str, base: str | None) -> str:
        if re.match(r"^[A-Za-z][A-Za-z0-9+.\-]*:", ref):
            return ref
        if not base:
            raise RdfError(f"relative IRI {ref!r} without xml:base")
        return urljoin(base, ref)

    def add(self, s: Term, p: str, o: Term) -> None:
        self.triples.append((s, Term.iri(p), o))
        if len(self.triples) > MAX_TRIPLES:
            raise RdfError(f"more than {MAX_TRIPLES} triples (GC-PRF-001)")

    def node(self, element: Element, base: str | None, lang: str | None) -> Term:
        base = element.get(f"{{{XML_NS}}}base", base)
        lang = element.get(f"{{{XML_NS}}}lang", lang)
        about = element.get(f"{{{RDF}}}about")
        ident = element.get(f"{{{RDF}}}ID")
        node_id = element.get(f"{{{RDF}}}nodeID")
        if about is not None:
            subject = Term.iri(self.resolve(about, base))
        elif ident is not None:
            subject = Term.iri(self.resolve("#" + ident, base))
        elif node_id is not None:
            subject = Term("bnode", node_id)
        else:
            subject = self.fresh()
        if _iri(element) != RDF + "Description":
            self.add(subject, RDF_TYPE, Term.iri(_iri(element)))
        for key, value in element.attrib.items():
            if namespace(key) in (RDF, XML_NS) or not namespace(key):
                if key == f"{{{RDF}}}type":
                    self.add(subject, RDF_TYPE, Term.iri(self.resolve(value, base)))
                continue
            self.add(subject, _attr_iri(key), Term.literal(value, None, lang))
        for prop in element:
            self.property(subject, prop, base, lang)
        return subject

    def property(self, subject: Term, element: Element, base: str | None, lang: str | None) -> None:
        predicate = _iri(element)
        if predicate == RDF + "li" or re.fullmatch(re.escape(RDF) + r"_\d+", predicate):
            raise RdfError("RDF containers (rdf:li, rdf:_n) are not supported")
        base = element.get(f"{{{XML_NS}}}base", base)
        lang = element.get(f"{{{XML_NS}}}lang", lang)
        if element.get(f"{{{RDF}}}ID") is not None:
            raise RdfError("reified statements (rdf:ID on a property) are not supported")
        parse_type = element.get(f"{{{RDF}}}parseType")
        resource = element.get(f"{{{RDF}}}resource")
        node_id = element.get(f"{{{RDF}}}nodeID")
        datatype = element.get(f"{{{RDF}}}datatype")
        children = list(element)
        if parse_type is not None:
            if parse_type != "Resource":
                raise RdfError(f'rdf:parseType="{parse_type}" is not supported')
            obj = self.fresh()
            self.add(subject, predicate, obj)
            for prop in children:
                self.property(obj, prop, base, lang)
            return
        if resource is not None or node_id is not None:
            obj = (
                Term.iri(self.resolve(resource, base))
                if resource is not None
                else Term("bnode", str(node_id))
            )
            self.add(subject, predicate, obj)
            for key, value in element.attrib.items():  # property attributes on an empty element
                if namespace(key) not in (RDF, XML_NS) and namespace(key):
                    self.add(obj, _attr_iri(key), Term.literal(value, None, lang))
            return
        if children:
            if len(children) != 1:
                raise RdfError(f"property {predicate} holds more than one node element")
            self.add(subject, predicate, self.node(children[0], base, lang))
            return
        text = element.text or ""
        self.add(
            subject,
            predicate,
            Term.literal(
                text,
                self.resolve(datatype, base) if datatype else None,
                None if datatype else lang,
            ),
        )


def parse_rdfxml(data: bytes, base: str | None = None) -> list[Triple]:
    try:
        root = parse(data)
    except XmlError as exc:
        raise RdfError(str(exc)) from None
    reader = _XmlReader(base)
    if _iri(root) == RDF + "RDF":
        root_base = root.get(f"{{{XML_NS}}}base", base)
        for element in root:
            reader.node(element, root_base, root.get(f"{{{XML_NS}}}lang"))
    else:
        reader.node(root, base, None)
    return reader.triples


def sniff(data: bytes, name: str = "") -> str:
    """``rdfxml``, ``ntriples``, ``turtle`` or ``jsonld`` from the extension, else the content."""
    suffix = name.lower().rsplit(".", 1)[-1] if "." in name else ""
    by_suffix = {
        "xml": "rdfxml",
        "rdf": "rdfxml",
        "owl": "rdfxml",
        "nt": "ntriples",
        "ttl": "turtle",
        "jsonld": "jsonld",
        "json": "jsonld",
    }
    if suffix in by_suffix:
        return by_suffix[suffix]
    head = data.lstrip()[:200]
    if head.startswith(b"<?xml") or head.startswith(b"<rdf:RDF") or head.startswith(b"<RDF"):
        return "rdfxml"
    if head.startswith((b"{", b"[")):
        return "jsonld"
    if head.startswith((b"@prefix", b"@base", b"PREFIX", b"BASE")):
        return "turtle"
    return "ntriples"
