"""Discrete Bayesian networks in BIF and XMLBIF 0.3: parse and write (no third-party code).

The verified subset (``docs/audits/bif.bayesnet.md``) is what the pinned
pgmpy 1.1.2 reads and writes::

    network NAME { property "..." ; }
    variable NAME { type discrete [ N ] { s1, s2 }; property "..." ; }
    probability ( CHILD | P1, P2 ) {
      ( p1state, p2state ) 0.1, 0.9;      // one row per parent configuration
      default 0.5, 0.5;                   // rows not listed
      table 0.3, 0.7;                     // a root's distribution
    }

``//`` and ``/* */`` comments are skipped; names may be quoted. A ``table``
under parents is read as pgmpy 1.1.2 reads it (child-major: every parent
configuration for the first child state, then the next) and never written.
XMLBIF 0.3 (``<BIF VERSION="0.3"><NETWORK>`` with ``VARIABLE``/``OUTCOME`` and
``DEFINITION``/``FOR``/``GIVEN``/``TABLE``) is parsed with defusedxml; its
``TABLE`` lists, for each parent configuration (first parent slowest), the
child's distribution.

A :class:`Cpt`'s ``table`` is flat in that same order: parent configurations
row-major (first parent slowest), the child's states fastest.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from itertools import product
from typing import Any
from xml.etree.ElementTree import Element, SubElement, indent, tostring

from defusedxml import DefusedXmlException
from defusedxml import ElementTree as SafeET

MAX_VARIABLES = 4096
MAX_TABLE = 1_000_000  # entries in one CPT
MAX_PARENTS = 16
_WORD = re.compile(r"[^\s{}\[\]();,|\"]+")
_NUMBER = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$")
_PLAIN = re.compile(r"^[A-Za-z0-9_.\-]+$")


class NetworkError(ValueError):
    """Not a network this module can read (with the line when known)."""


@dataclass
class Variable:
    name: str
    states: list[str]
    properties: list[str] = field(default_factory=list)
    kind: str = "nature"  # XMLBIF TYPE


@dataclass
class Cpt:
    child: str
    parents: list[str]
    table: list[float]  # parent configurations row-major, child states fastest


@dataclass
class Network:
    name: str
    variables: list[Variable]
    cpts: dict[str, Cpt]
    properties: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)  # what parsing skipped

    def variable(self, name: str) -> Variable:
        for v in self.variables:
            if v.name == name:
                return v
        raise KeyError(name)

    def cards(self, names: Sequence[str]) -> list[int]:
        return [len(self.variable(n).states) for n in names]

    def rows(self, child: str) -> list[list[float]]:
        """The CPT as one row per parent configuration."""
        cpt = self.cpts[child]
        n = len(self.variable(child).states)
        return [cpt.table[i : i + n] for i in range(0, len(cpt.table), n)]

    def check(self) -> None:
        names = [v.name for v in self.variables]
        if len(set(names)) != len(names):
            raise NetworkError("duplicate variable names")
        if len(names) > MAX_VARIABLES:
            raise NetworkError(f"more than {MAX_VARIABLES} variables")
        known = set(names)
        for v in self.variables:
            if not v.states:
                raise NetworkError(f"variable {v.name} has no states")
            if len(set(v.states)) != len(v.states):
                raise NetworkError(f"variable {v.name} repeats a state")
        for child, cpt in self.cpts.items():
            if child not in known or any(p not in known for p in cpt.parents):
                raise NetworkError(f"probability ( {child} ) names an undeclared variable")
            if len(set(cpt.parents)) != len(cpt.parents) or child in cpt.parents:
                raise NetworkError(f"probability ( {child} ) repeats a variable")
            expected = math.prod(self.cards([*cpt.parents, child]))
            if len(cpt.table) != expected:
                raise NetworkError(
                    f"probability ( {child} ) has {len(cpt.table)} values, expected {expected}"
                )
        missing = sorted(known - set(self.cpts))
        if missing:
            raise NetworkError(f"no probability block for {', '.join(missing)}")
        self._acyclic()

    def _acyclic(self) -> None:
        parents = {c: set(cpt.parents) for c, cpt in self.cpts.items()}
        done: set[str] = set()
        while len(done) < len(parents):
            ready = {c for c, ps in parents.items() if c not in done and ps <= done}
            if not ready:
                raise NetworkError("the network has a directed cycle")
            done |= ready

    def comparable(self) -> dict[str, Any]:
        """Variables (name, states) and every CPT (parents, rows): what L2 preserves."""
        return {
            "variables": [[v.name, list(v.states)] for v in self.variables],
            "parents": {c: list(cpt.parents) for c, cpt in sorted(self.cpts.items())},
            "distributions": {
                c: {
                    "shape": [*self.cards(cpt.parents), len(self.variable(c).states)],
                    "values": self.rows(c),
                }
                for c, cpt in sorted(self.cpts.items())
            },
        }


# ------------------------------------------------------------------ BIF
@dataclass
class _Token:
    text: str
    line: int
    quoted: bool = False


def _strip_comments(text: str) -> str:
    out = []
    i = 0
    quoted = False
    while i < len(text):
        char = text[i]
        if char == '"':
            quoted = not quoted
        if not quoted and text.startswith("//", i):
            end = text.find("\n", i)
            i = len(text) if end < 0 else end
            continue
        if not quoted and text.startswith("/*", i):
            end = text.find("*/", i + 2)
            if end < 0:
                raise NetworkError("unterminated /* comment")
            out.append("\n" * text.count("\n", i, end))
            i = end + 2
            continue
        out.append(char)
        i += 1
    return "".join(out)


def _tokens(text: str) -> Iterator[_Token]:
    line = 1
    i = 0
    while i < len(text):
        char = text[i]
        if char == "\n":
            line += 1
            i += 1
        elif char.isspace():
            i += 1
        elif char == '"':
            end = text.find('"', i + 1)
            if end < 0:
                raise NetworkError(f"line {line}: unterminated string")
            yield _Token(text[i + 1 : end], line, quoted=True)
            line += text.count("\n", i, end)
            i = end + 1
        elif char in "{}[]();,|":
            yield _Token(char, line)
            i += 1
        else:
            match = _WORD.match(text, i)
            if match is None:  # pragma: no cover - every other character starts a word
                raise NetworkError(f"line {line}: unexpected {char!r}")
            yield _Token(match.group(0), line)
            i = match.end()


class _Reader:
    def __init__(self, text: str) -> None:
        self.tokens = list(_tokens(_strip_comments(text)))
        self.pos = 0

    def peek(self) -> _Token | None:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def next(self) -> _Token:
        token = self.peek()
        if token is None:
            raise NetworkError("unexpected end of file")
        self.pos += 1
        return token

    def expect(self, text: str) -> _Token:
        token = self.next()
        if token.text != text or token.quoted:
            raise NetworkError(f"line {token.line}: expected {text!r}, found {token.text!r}")
        return token

    def word(self) -> str:
        token = self.next()
        if not token.quoted and token.text in "{}[]();,|":
            raise NetworkError(f"line {token.line}: expected a name, found {token.text!r}")
        return token.text

    def until(self, stop: str) -> str:
        """Raw tokens up to ``stop`` (a property's text)."""
        parts = []
        while (token := self.next()).text != stop or token.quoted:
            parts.append(token.text)
        return " ".join(parts)

    def numbers(self) -> list[float]:
        values: list[float] = []
        while True:
            token = self.next()
            if token.text == ";" and not token.quoted:
                return values
            if token.text == ",":
                continue
            if not _NUMBER.match(token.text):
                raise NetworkError(f"line {token.line}: {token.text!r} is not a number")
            value = float(token.text)
            if not math.isfinite(value):
                raise NetworkError(f"line {token.line}: {token.text!r} is not finite")
            values.append(value)


def parse_bif(text: str) -> Network:
    reader = _Reader(text)
    name = "unknown"
    properties: list[str] = []
    variables: list[Variable] = []
    raw: list[tuple[str, list[str], list[tuple[str, list[str], list[float]]], int]] = []
    notes: list[str] = []
    while (token := reader.peek()) is not None:
        keyword = reader.next().text
        if keyword == "network":
            name = reader.word()
            reader.expect("{")
            while (inner := reader.next()).text != "}":
                if inner.text == "property":
                    properties.append(reader.until(";"))
                else:
                    raise NetworkError(f"line {inner.line}: unexpected {inner.text!r} in network")
        elif keyword == "variable":
            var = Variable(reader.word(), [])
            reader.expect("{")
            while (inner := reader.next()).text != "}":
                if inner.text == "property":
                    var.properties.append(reader.until(";"))
                elif inner.text == "type":
                    kind = reader.word()
                    if kind != "discrete":
                        raise NetworkError(f"line {inner.line}: variable type {kind!r}")
                    reader.expect("[")
                    count = reader.word()
                    reader.expect("]")
                    reader.expect("{")
                    states = [reader.word()]
                    while (sep := reader.next()).text != "}":
                        states.append(sep.text if sep.text != "," else reader.word())
                    reader.expect(";")
                    if not count.isdigit() or int(count) != len(states):
                        raise NetworkError(
                            f"line {inner.line}: [{count}] but {len(states)} states listed"
                        )
                    var.states = states
                else:
                    raise NetworkError(f"line {inner.line}: unexpected {inner.text!r} in variable")
            variables.append(var)
        elif keyword == "probability":
            line = token.line
            reader.expect("(")
            names: list[str] = []
            parents: list[str] = []
            bar = False
            while (inner := reader.next()).text != ")":
                if inner.text == "|" and not inner.quoted:
                    bar = True
                elif inner.text != "," or inner.quoted:
                    (parents if bar else names).append(inner.text)
            if not names:
                raise NetworkError(f"line {line}: probability ( ) names no variable")
            if not bar:  # the older spelling: probability ( child parent1 parent2 )
                names, parents = names[:1], names[1:]
            if len(names) != 1:
                raise NetworkError(f"line {line}: probability ( {' '.join(names)} | ...)")
            entries: list[tuple[str, list[str], list[float]]] = []
            reader.expect("{")
            while (inner := reader.next()).text != "}":
                if inner.text in ("table", "default") and not inner.quoted:
                    entries.append((inner.text, [], reader.numbers()))
                elif inner.text == "(":
                    states = []
                    while (part := reader.next()).text != ")":
                        if part.text != ",":
                            states.append(part.text)
                    entries.append(("row", states, reader.numbers()))
                elif inner.text == "property":
                    reader.until(";")
                    notes.append(f"line {inner.line}: a property of probability ( {names[0]} )")
                else:
                    raise NetworkError(f"line {inner.line}: unexpected {inner.text!r}")
            raw.append((names[0], parents, entries, line))
        else:
            raise NetworkError(f"line {token.line}: unexpected {keyword!r}")
    network = Network(name, variables, {}, properties, notes)
    known = {v.name: v for v in variables}
    for child, parents, entries, line in raw:
        if child in network.cpts:
            raise NetworkError(f"line {line}: a second probability block for {child}")
        if child not in known or any(p not in known for p in parents):
            raise NetworkError(f"line {line}: probability ( {child} ) names an undeclared variable")
        network.cpts[child] = _table(network, child, parents, entries, line)
    network.check()
    return network


def _table(
    network: Network,
    child: str,
    parents: list[str],
    entries: list[tuple[str, list[str], list[float]]],
    line: int,
) -> Cpt:
    if len(parents) > MAX_PARENTS:
        raise NetworkError(f"line {line}: more than {MAX_PARENTS} parents")
    n = len(network.variable(child).states)
    cards = network.cards(parents)
    configs = math.prod(cards)
    if configs * n > MAX_TABLE:
        raise NetworkError(f"line {line}: a CPT of {configs * n} entries")
    rows: list[list[float] | None] = [None] * configs
    index = {
        tuple(states): i
        for i, states in enumerate(product(*(network.variable(p).states for p in parents)))
    }
    for kind, states, values in entries:
        if kind == "table":
            if len(values) != configs * n:
                raise NetworkError(f"line {line}: table has {len(values)} values for {child}")
            if parents:
                network.notes.append(
                    f"probability ( {child} ): a table under parents is read child-major, "
                    "as pgmpy 1.1.2 reads it"
                )
            for c in range(configs):
                rows[c] = [values[s * configs + c] for s in range(n)] if parents else values
        elif kind == "default":
            if len(values) != n:
                raise NetworkError(f"line {line}: default has {len(values)} values for {child}")
            rows = [r if r is not None else list(values) for r in rows]
        else:
            key = tuple(states)
            if key not in index:
                raise NetworkError(f"line {line}: ({', '.join(states)}) is not a configuration")
            if len(values) != n:
                raise NetworkError(f"line {line}: a row of {len(values)} values for {child}")
            rows[index[key]] = values
    missing = sum(1 for r in rows if r is None)
    if missing:
        raise NetworkError(f"line {line}: {missing} configurations of {child} have no row")
    return Cpt(child, parents, [x for r in rows if r is not None for x in r])


def _quote(name: str) -> str:
    return name if _PLAIN.match(name) else '"' + name.replace('"', "'") + '"'


def _property(text: str) -> str:
    return '"' + text.replace('"', "'") + '"'


def _num(value: float) -> str:
    return repr(float(value))


def write_bif(network: Network) -> str:
    lines = [f"network {_quote(network.name)} {{"]
    lines += [f"  property {_property(p)} ;" for p in network.properties]
    lines.append("}")
    for v in network.variables:
        states = ", ".join(_quote(s) for s in v.states)
        lines.append(f"variable {_quote(v.name)} {{")
        lines.append(f"  type discrete [ {len(v.states)} ] {{ {states} }};")
        lines += [f"  property {_property(p)} ;" for p in v.properties]
        lines.append("}")
    for v in network.variables:
        cpt = network.cpts[v.name]
        head = _quote(v.name)
        if cpt.parents:
            head += " | " + ", ".join(_quote(p) for p in cpt.parents)
        lines.append(f"probability ( {head} ) {{")
        rows = network.rows(v.name)
        if not cpt.parents:
            lines.append("  table " + ", ".join(_num(x) for x in rows[0]) + ";")
        else:
            configs = product(*(network.variable(p).states for p in cpt.parents))
            for config, row in zip(configs, rows, strict=True):
                lines.append(
                    "  ("
                    + ", ".join(_quote(s) for s in config)
                    + ") "
                    + ", ".join(_num(x) for x in row)
                    + ";"
                )
        lines.append("}")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------- XMLBIF
def _text(element: Any, tag: str) -> str:
    found = element.find(tag)
    if found is None or found.text is None:
        raise NetworkError(f"<{element.tag}> has no <{tag}>")
    return str(found.text).strip()


def parse_xmlbif(data: bytes) -> Network:
    try:
        root = SafeET.fromstring(data, forbid_dtd=True, forbid_entities=True, forbid_external=True)
    except DefusedXmlException as exc:
        raise NetworkError(f"DTDs and entities are forbidden (GC-SAF-010): {exc!r}") from None
    except SafeET.ParseError as exc:
        raise NetworkError(f"not well-formed XML: {exc}") from None
    if root.tag != "BIF":
        raise NetworkError(f"root element <{root.tag}>, expected <BIF>")
    notes = []
    if root.get("VERSION") not in ("0.3", None):
        notes.append(f"XMLBIF version {root.get('VERSION')} read as 0.3")
    nets = root.findall("NETWORK")
    if not nets:
        raise NetworkError("no <NETWORK>")
    if len(nets) > 1:
        notes.append(f"{len(nets) - 1} further <NETWORK> elements were not read")
    net = nets[0]
    variables = []
    for element in net.findall("VARIABLE"):
        variables.append(
            Variable(
                _text(element, "NAME"),
                [str(o.text or "").strip() for o in element.findall("OUTCOME")],
                [str(p.text).strip() for p in element.findall("PROPERTY") if p.text],
                element.get("TYPE", "nature"),
            )
        )
    network = Network(
        _text(net, "NAME"),
        variables,
        {},
        [str(p.text).strip() for p in net.findall("PROPERTY") if p.text],
        notes,
    )
    known = {v.name for v in variables}
    for definition in net.findall("DEFINITION"):
        child = _text(definition, "FOR")
        parents = [str(g.text or "").strip() for g in definition.findall("GIVEN")]
        if child not in known or any(p not in known for p in parents):
            raise NetworkError(f"<DEFINITION> for {child} names an undeclared variable")
        if child in network.cpts:
            raise NetworkError(f"a second <DEFINITION> for {child}")
        if len(parents) > MAX_PARENTS:
            raise NetworkError(f"{child}: more than {MAX_PARENTS} parents")
        size = math.prod(network.cards([*parents, child]))
        if size > MAX_TABLE:
            raise NetworkError(f"{child}: a CPT of {size} entries")
        values = []
        for token in _text(definition, "TABLE").split():
            if not _NUMBER.match(token) or not math.isfinite(float(token)):
                raise NetworkError(f"{child}: {token!r} is not a number")
            values.append(float(token))
        network.cpts[child] = Cpt(child, parents, values)
    for element in net:
        if element.tag not in ("NAME", "VARIABLE", "DEFINITION", "PROPERTY"):
            network.notes.append(f"<{element.tag}> was not read")
    network.check()
    return network


def write_xmlbif(network: Network) -> str:
    root = Element("BIF", {"VERSION": "0.3"})
    net = SubElement(root, "NETWORK")
    SubElement(net, "NAME").text = network.name
    for prop in network.properties:
        SubElement(net, "PROPERTY").text = prop
    for v in network.variables:
        element = SubElement(net, "VARIABLE", {"TYPE": v.kind})
        SubElement(element, "NAME").text = v.name
        for state in v.states:
            SubElement(element, "OUTCOME").text = state
        for prop in v.properties:
            SubElement(element, "PROPERTY").text = prop
    for v in network.variables:
        cpt = network.cpts[v.name]
        definition = SubElement(net, "DEFINITION")
        SubElement(definition, "FOR").text = v.name
        for parent in cpt.parents:
            SubElement(definition, "GIVEN").text = parent
        SubElement(definition, "TABLE").text = " ".join(_num(x) for x in cpt.table)
    indent(root, space="  ")
    return "<?xml version='1.0' encoding='utf-8'?>\n" + tostring(root, encoding="unicode") + "\n"
