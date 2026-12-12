"""RDF 1.1 terms, a Turtle 1.1 / N-Triples reader and deterministic writers.

The parent process reads Turtle and N-Triples itself (W3C Turtle 1.1, RDF 1.1
N-Triples grammars): the reader below implements the full Turtle grammar
(directives in both spellings, prefixed names with escapes and percent
encodings, blank-node property lists, collections, long strings, numeric and
boolean shorthand, language tags and datatypes). Relative IRIs are resolved
against ``@base`` with RFC 3986 joining; without a base they are refused.
Other syntaxes (RDF/XML, JSON-LD) go through the pinned rdflib in a lease
(:mod:`connectors.rdf.tool`).

Caps (GC-PRF-001): at most ``max_triples`` triples and a nesting depth of
:data:`MAX_DEPTH` for ``[...]`` and ``(...)``. Blank-node labels are
deterministic: document labels keep their name (``b.<label>``), anonymous nodes
are numbered in document order (``g<n>``).
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from urllib.parse import urljoin

RDF = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"
RDFS = "http://www.w3.org/2000/01/rdf-schema#"
XSD = "http://www.w3.org/2001/XMLSchema#"
OWL = "http://www.w3.org/2002/07/owl#"
SKOS = "http://www.w3.org/2004/02/skos/core#"
RDF_TYPE = RDF + "type"
RDF_JSON = RDF + "JSON"
RDF_LANGSTRING = RDF + "langString"
XSD_STRING = XSD + "string"
XSD_INTEGER = XSD + "integer"
XSD_DECIMAL = XSD + "decimal"
XSD_DOUBLE = XSD + "double"
XSD_BOOLEAN = XSD + "boolean"
MAX_TRIPLES = 1_000_000
MAX_DEPTH = 64


class RdfSyntaxError(ValueError):
    """Malformed, oversized or unsupported RDF text."""


@dataclass(frozen=True, order=True)
class Term:
    """An IRI, a blank node or a literal (``datatype`` always set for literals)."""

    kind: str  # iri | bnode | literal
    value: str
    datatype: str = ""
    lang: str = ""

    @property
    def is_iri(self) -> bool:
        return self.kind == "iri"

    @property
    def is_bnode(self) -> bool:
        return self.kind == "bnode"

    @property
    def is_literal(self) -> bool:
        return self.kind == "literal"


Triple = tuple[Term, Term, Term]


def iri(value: str) -> Term:
    return Term("iri", value)


def bnode(label: str) -> Term:
    return Term("bnode", label)


def literal(value: str, datatype: str = XSD_STRING, lang: str = "") -> Term:
    if lang:
        return Term("literal", value, RDF_LANGSTRING, lang)
    return Term("literal", value, datatype)


# --------------------------------------------------------------- grammar
_BASE_CHARS = (
    "A-Za-z\u00c0-\u00d6\u00d8-\u00f6\u00f8-\u02ff\u0370-\u037d\u037f-\u1fff\u200c-\u200d"
    "\u2070-\u218f\u2c00-\u2fef\u3001-\ud7ff\uf900-\ufdcf\ufdf0-\ufffd\U00010000-\U000effff"
)
_U = _BASE_CHARS + "_"
_CHARS = _U + "\\-0-9\u00b7\u0300-\u036f\u203f-\u2040"
_PLX = r"(?:%[0-9A-Fa-f]{2}|\\[_~.\-!$&'()*+,;=/?#@%])"
_PREFIX = rf"[{_BASE_CHARS}](?:[{_CHARS}.]*[{_CHARS}])?"
_LOCAL = rf"(?:[{_U}:0-9]|{_PLX})(?:(?:[{_CHARS}.:]|{_PLX})*(?:[{_CHARS}:]|{_PLX}))?"
_PNAME = re.compile(rf"({_PREFIX})?:({_LOCAL})?")
_PNS = re.compile(rf"(?:{_PREFIX})?:")
_BLANK = re.compile(rf"_:((?:[{_U}0-9])(?:[{_CHARS}.]*[{_CHARS}])?)")
_LANG = re.compile(r"@([a-zA-Z]+(?:-[a-zA-Z0-9]+)*)")
_NUMBER = re.compile(
    r"[+-]?(?:(?P<double>(?:[0-9]+\.[0-9]*|\.[0-9]+|[0-9]+)[eE][+-]?[0-9]+)"
    r"|(?P<decimal>[0-9]*\.[0-9]+)|(?P<integer>[0-9]+))"
)
_IRIREF = re.compile(r'<((?:[^\x00-\x20<>"{}|^`\\]|\\u[0-9A-Fa-f]{4}|\\U[0-9A-Fa-f]{8})*)>')
_UCHAR = re.compile(r"\\u([0-9A-Fa-f]{4})|\\U([0-9A-Fa-f]{8})")
_ECHAR = {"t": "\t", "b": "\b", "n": "\n", "r": "\r", "f": "\f", '"': '"', "'": "'", "\\": "\\"}
_SCHEME = re.compile(r"^[A-Za-z][A-Za-z0-9+.\-]*:")
_WS = re.compile(r"(?:\s|#[^\n\r]*)*")
_KEYWORD = re.compile(r"(@prefix|@base|(?i:prefix|base))(?=[\s<])")


def _uchar(match: re.Match[str]) -> str:
    code = int(match.group(1) or match.group(2), 16)
    if code > 0x10FFFF or 0xD800 <= code <= 0xDFFF:
        raise RdfSyntaxError(f"invalid code point U+{code:X}")
    return chr(code)


class TurtleReader:
    """Recursive-descent reader for one Turtle (or N-Triples) document."""

    def __init__(
        self, text: str, *, base: str | None = None, max_triples: int = MAX_TRIPLES
    ) -> None:
        self.text = text
        self.pos = 0
        self.base = base
        self.prefixes: dict[str, str] = {}
        self.triples: list[Triple] = []
        self.seen: set[Triple] = set()
        self.anon = 0
        self.max_triples = max_triples

    # -- helpers -------------------------------------------------------
    def error(self, message: str) -> RdfSyntaxError:
        line = self.text.count("\n", 0, self.pos) + 1
        return RdfSyntaxError(f"line {line}: {message}")

    def skip(self) -> None:
        self.pos = _WS.match(self.text, self.pos).end()  # type: ignore[union-attr]

    def peek(self, token: str) -> bool:
        self.skip()
        return self.text.startswith(token, self.pos)

    def expect(self, token: str) -> None:
        if not self.peek(token):
            found = self.text[self.pos : self.pos + 12]
            raise self.error(f"expected {token!r}, found {found!r}")
        self.pos += len(token)

    def emit(self, s: Term, p: Term, o: Term) -> None:
        triple = (s, p, o)
        if triple in self.seen:
            return
        if len(self.triples) >= self.max_triples:
            raise self.error(f"more than {self.max_triples} triples (GC-PRF-001)")
        self.seen.add(triple)
        self.triples.append(triple)

    def fresh(self) -> Term:
        self.anon += 1
        return bnode(f"g{self.anon}")

    def keyword(self, word: str) -> bool:
        """``word`` at the cursor as a keyword, not the start of a prefixed name."""
        if not self.text.startswith(word, self.pos):
            return False
        return _PNS.match(self.text, self.pos) is None

    def resolve(self, value: str) -> str:
        if _SCHEME.match(value):
            return value
        if self.base is None:
            raise self.error(f"relative IRI <{value}> without a base")
        return urljoin(self.base, value)

    # -- document ------------------------------------------------------
    def read(self) -> list[Triple]:
        while True:
            self.skip()
            if self.pos >= len(self.text):
                return self.triples
            keyword = _KEYWORD.match(self.text, self.pos)
            if keyword:
                self.directive(keyword)
            else:
                self.statement()

    def directive(self, keyword: re.Match[str]) -> None:
        word = keyword.group(1)
        self.pos = keyword.end()
        self.skip()
        if word.lower().endswith("prefix"):  # @prefix, or SPARQL PREFIX in any case
            match = _PNS.match(self.text, self.pos)
            if not match:
                raise self.error("expected a prefix name")
            self.pos = match.end()
            self.skip()
            self.prefixes[match.group(0)[:-1]] = self.iriref()
        else:
            self.base = self.iriref()
        if word.startswith("@"):
            self.expect(".")

    def statement(self) -> None:
        if self.peek("["):
            subject = self.blank_property_list(0)
            self.skip()
            if not self.peek("."):
                self.predicate_object_list(subject, 0)
        else:
            subject = self.subject()
            self.predicate_object_list(subject, 0)
        self.expect(".")

    def subject(self) -> Term:
        self.skip()
        if self.peek("("):
            return self.collection(0)
        if self.text.startswith("_:", self.pos):
            return self.blank_label()
        return iri(self.iri_value())

    def predicate_object_list(self, subject: Term, depth: int) -> None:
        while True:
            self.skip()
            if self.keyword("a"):
                self.pos += 1
                predicate = iri(RDF_TYPE)
            else:
                predicate = iri(self.iri_value())
            while True:
                self.emit(subject, predicate, self.object(depth))
                if not self.peek(","):
                    break
                self.pos += 1
            if not self.peek(";"):
                return
            while self.peek(";"):
                self.pos += 1
            self.skip()
            if self.pos >= len(self.text) or self.text[self.pos] in ".]":
                return

    def object(self, depth: int) -> Term:
        self.skip()
        if depth > MAX_DEPTH:
            raise self.error(f"nested deeper than {MAX_DEPTH} (GC-PRF-001)")
        if self.pos >= len(self.text):
            raise self.error("expected an object, found the end of the document")
        char = self.text[self.pos]
        if char == "[":
            return self.blank_property_list(depth + 1)
        if char == "(":
            return self.collection(depth + 1)
        if char in "\"'":
            return self.rdf_literal()
        if self.text.startswith("_:", self.pos):
            return self.blank_label()
        number = _NUMBER.match(self.text, self.pos)
        if number and char in "+-.0123456789":
            self.pos = number.end()
            kind = (
                XSD_DOUBLE
                if number.group("double")
                else XSD_DECIMAL
                if number.group("decimal")
                else XSD_INTEGER
            )
            return literal(number.group(0), kind)
        for word in ("true", "false"):
            if self.keyword(word):
                self.pos += len(word)
                return literal(word, XSD_BOOLEAN)
        return iri(self.iri_value())

    def blank_property_list(self, depth: int) -> Term:
        if depth > MAX_DEPTH:
            raise self.error(f"nested deeper than {MAX_DEPTH} (GC-PRF-001)")
        self.expect("[")
        node = self.fresh()
        if not self.peek("]"):
            self.predicate_object_list(node, depth)
        self.expect("]")
        return node

    def collection(self, depth: int) -> Term:
        if depth > MAX_DEPTH:
            raise self.error(f"nested deeper than {MAX_DEPTH} (GC-PRF-001)")
        self.expect("(")
        items: list[Term] = []
        while not self.peek(")"):
            if self.pos >= len(self.text):
                raise self.error("unterminated collection")
            items.append(self.object(depth))
        self.pos += 1
        if not items:
            return iri(RDF + "nil")
        head = self.fresh()
        node = head
        for index, item in enumerate(items):
            self.emit(node, iri(RDF + "first"), item)
            nxt = self.fresh() if index + 1 < len(items) else iri(RDF + "nil")
            self.emit(node, iri(RDF + "rest"), nxt)
            node = nxt
        return head

    def blank_label(self) -> Term:
        match = _BLANK.match(self.text, self.pos)
        if not match:
            raise self.error("malformed blank node label")
        self.pos = match.end()
        return bnode(f"b.{match.group(1)}")

    def iriref(self) -> str:
        self.skip()
        match = _IRIREF.match(self.text, self.pos)
        if not match:
            raise self.error("expected an IRI in <...>")
        self.pos = match.end()
        return self.resolve(_UCHAR.sub(_uchar, match.group(1)))

    def iri_value(self) -> str:
        self.skip()
        if self.text.startswith("<", self.pos):
            return self.iriref()
        match = _PNAME.match(self.text, self.pos)
        if not match or match.end() == self.pos:
            found = self.text[self.pos : self.pos + 12]
            raise self.error(f"expected an IRI or prefixed name, found {found!r}")
        prefix = match.group(1) or ""
        if prefix not in self.prefixes:
            raise self.error(f"undeclared prefix {prefix!r}")
        self.pos = match.end()
        local = re.sub(r"\\(.)", r"\1", match.group(2) or "")
        return self.prefixes[prefix] + local

    def rdf_literal(self) -> Term:
        value = self.string()
        lang = _LANG.match(self.text, self.pos)
        if lang:
            self.pos = lang.end()
            return literal(value, lang=lang.group(1))
        if self.text.startswith("^^", self.pos):
            self.pos += 2
            return literal(value, self.iri_value())
        return literal(value)

    def string(self) -> str:
        quote = self.text[self.pos]
        long = self.text.startswith(quote * 3, self.pos)
        delimiter = quote * 3 if long else quote
        self.pos += len(delimiter)
        out: list[str] = []
        while True:
            if self.pos >= len(self.text):
                raise self.error("unterminated string")
            char = self.text[self.pos]
            if self.text.startswith(delimiter, self.pos):
                if long and self.text.startswith(quote * 4, self.pos):
                    out.append(quote)  # a quote right before the closing delimiter
                    self.pos += 1
                    continue
                self.pos += len(delimiter)
                return "".join(out)
            if char == "\\":
                nxt = self.text[self.pos + 1 : self.pos + 2]
                if nxt in _ECHAR:
                    out.append(_ECHAR[nxt])
                    self.pos += 2
                    continue
                match = _UCHAR.match(self.text, self.pos)
                if not match:
                    raise self.error("invalid escape in string")
                out.append(_uchar(match))
                self.pos = match.end()
                continue
            if not long and char in "\n\r":
                raise self.error("line break in a short string")
            out.append(char)
            self.pos += 1


def parse_turtle(
    text: str, *, base: str | None = None, max_triples: int = MAX_TRIPLES
) -> list[Triple]:
    """Triples of a Turtle or N-Triples document, in document order, deduplicated."""
    try:
        return TurtleReader(text, base=base, max_triples=max_triples).read()
    except RecursionError:
        raise RdfSyntaxError(f"nested deeper than {MAX_DEPTH} (GC-PRF-001)") from None


# ---------------------------------------------------------------- writers
def _escape_string(value: str) -> str:
    out = []
    for char in value:
        if char == "\\":
            out.append("\\\\")
        elif char == '"':
            out.append('\\"')
        elif char == "\n":
            out.append("\\n")
        elif char == "\r":
            out.append("\\r")
        elif ord(char) < 0x20 or ord(char) == 0x7F:
            out.append(f"\\u{ord(char):04X}")
        else:
            out.append(char)
    return "".join(out)


def _escape_iri(value: str) -> str:
    return "".join(f"\\u{ord(c):04X}" if ord(c) <= 0x20 or c in '<>"{}|^`\\' else c for c in value)


def nt_term(term: Term) -> str:
    """A term in N-Triples syntax (RDF 1.1 canonical escaping of strings)."""
    if term.is_iri:
        return f"<{_escape_iri(term.value)}>"
    if term.is_bnode:
        return "_:" + re.sub(r"[^A-Za-z0-9_\-]", "_", term.value)
    text = f'"{_escape_string(term.value)}"'
    if term.lang:
        return f"{text}@{term.lang}"
    if term.datatype and term.datatype != XSD_STRING:
        return f"{text}^^<{_escape_iri(term.datatype)}>"
    return text


def to_ntriples(triples: Iterable[Triple]) -> str:
    """Sorted N-Triples lines (deterministic for deterministic blank-node labels)."""
    lines = sorted({f"{nt_term(s)} {nt_term(p)} {nt_term(o)} ." for s, p, o in triples})
    return "".join(line + "\n" for line in lines)


_SIMPLE_LOCAL = re.compile(r"^[A-Za-z_][A-Za-z0-9_\-]*$")


class TurtleWriter:
    """Deterministic Turtle: prefixes, then one block per subject in the given order."""

    def __init__(self, prefixes: Sequence[tuple[str, str]]) -> None:
        self.prefixes = list(prefixes)

    def term(self, term: Term) -> str:
        if term.is_iri:
            if term.value == RDF_TYPE:
                return "a"
            for prefix, namespace in self.prefixes:
                local = term.value[len(namespace) :]
                if term.value.startswith(namespace) and _SIMPLE_LOCAL.match(local):
                    return f"{prefix}:{local}"
            return f"<{_escape_iri(term.value)}>"
        if term.is_bnode:
            return nt_term(term)
        text = f'"{_escape_string(term.value)}"'
        if term.lang:
            return f"{text}@{term.lang}"
        if term.datatype in (XSD_INTEGER, XSD_BOOLEAN) and re.fullmatch(
            r"[+-]?[0-9]+|true|false", term.value
        ):
            return term.value
        if term.datatype and term.datatype != XSD_STRING:
            return f"{text}^^{self.term(iri(term.datatype))}"
        return text

    def write(self, blocks: Sequence[tuple[Term, Sequence[tuple[Term, Term]]]]) -> str:
        lines = [f"@prefix {p}: <{_escape_iri(ns)}> ." for p, ns in self.prefixes]
        for subject, pairs in blocks:
            if not pairs:
                continue
            lines.append("")
            grouped: dict[Term, list[Term]] = {}
            for predicate, obj in pairs:
                grouped.setdefault(predicate, []).append(obj)
            parts = []
            for predicate, objects in grouped.items():
                rendered = ", ".join(self.term(o) for o in objects)
                parts.append(f"{self.term(predicate)} {rendered}")
            lines.append(f"{self.term(subject)} " + " ;\n    ".join(parts) + " .")
        return "\n".join(lines) + "\n"


# ------------------------------------------------------------- values
def literal_value(term: Term) -> str | int | float | bool:
    """A literal as a Python value (integers, doubles, decimals, booleans); text otherwise."""
    if term.datatype == XSD_BOOLEAN and term.value in ("true", "false", "1", "0"):
        return term.value in ("true", "1")
    if term.datatype in (XSD + "integer", XSD + "int", XSD + "long", XSD + "short"):
        try:
            return int(term.value)
        except ValueError:
            return term.value
    if term.datatype in (XSD_DOUBLE, XSD_DECIMAL, XSD + "float"):
        try:
            return float(term.value)
        except ValueError:
            return term.value
    return term.value


def curie(value: str, prefixes: Sequence[tuple[str, str]]) -> str:
    """``prefix:local`` for a known namespace, else the IRI itself."""
    for prefix, namespace in prefixes:
        if value.startswith(namespace) and len(value) > len(namespace):
            return f"{prefix}:{value[len(namespace) :]}"
    return value
