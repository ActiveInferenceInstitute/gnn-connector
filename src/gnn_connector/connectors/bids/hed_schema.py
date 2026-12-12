"""HED tag strings checked against the pinned HED standard schema 8.5.0 (``hed.tags``).

The schema is the vendored ``data/vendor/hed/HED8.5.0.xml`` (CC-BY-4.0), read
with defusedxml after its sha256 is checked. What is checked (the audited
subset; ``docs/audits/hed.tags.md``):

* syntax: comma-separated tags, parenthesized groups (balanced, not empty),
  no empty tags; curly-brace column references are recognized and reported,
  not expanded;
* every tag resolves in the schema: a short form (``Red``), a partial path
  (``Sensory-presentation/Visual-presentation``) or the long form: the first
  component names a schema term and the following ones descend its children;
* below the resolved term: schema children, then either a value for a ``#``
  child (``takesValue``) or an extension where ``extensionAllowed`` holds on
  the term or an ancestor; an extension may not reuse a schema term;
  ``requireChild`` terms need a child;
* values: ``numericClass`` values are numbers; values of nodes with a unit
  class take a unit of that class (names, plurals of non-symbol units, SI
  modifiers by the ``SIUnit``, ``unitSymbol``, ``SIUnitModifier`` and
  ``SIUnitSymbolModifier`` attributes) or none (default units);
* placeholders: ``#`` stands for a value of a ``takesValue`` node.

Not checked: group placement (``tagGroup``, ``topLevelTagGroup``), ``unique``,
definitions and their expansion, temporal scoping (``Onset``/``Offset``),
characters allowed by non-numeric value classes, library schemas.
"""

from __future__ import annotations

import functools
import hashlib
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from xml.etree.ElementTree import Element

from gnn_connector.connectors import xmlsafe

VERSION = "8.5.0"
SCHEMA_FILE = Path(__file__).resolve().parents[2] / "data" / "vendor" / "hed" / "HED8.5.0.xml"
SCHEMA_SHA256 = "dc555fdd760b4a9704057d957a95a33ff819c5f018f9ca4f677cd6da5b14bd68"
MAX_TAGS = 10_000  # per HED string (GC-PRF-001)
MAX_DEPTH = 32  # parenthesis nesting
_REFERENCE = re.compile(r"^\{[A-Za-z0-9_.-]+\}$")


class HedSchemaError(ValueError):
    """The vendored schema is missing, modified or unreadable."""


@dataclass
class Term:
    name: str
    path: tuple[str, ...]
    attributes: dict[str, list[str]]
    children: dict[str, Term] = field(default_factory=dict)  # lower-case name -> term
    parent: Term | None = None

    @property
    def long(self) -> str:
        return "/".join(self.path)

    def has(self, attribute: str) -> bool:
        return attribute in self.attributes

    @property
    def value_child(self) -> Term | None:
        return self.children.get("#")

    def extension_allowed(self) -> bool:
        """``extensionAllowed`` propagates to descendants (except ``#`` placeholders)."""
        term: Term | None = self
        while term is not None:
            if term.has("extensionAllowed"):
                return True
            term = term.parent
        return False


@dataclass
class Unit:
    name: str
    si: bool
    symbol: bool


@dataclass
class HedSchema:
    version: str
    sha256: str
    terms: dict[str, Term]  # lower-case term name -> term (8.x terms are unique)
    unit_classes: dict[str, list[Unit]]
    name_modifiers: frozenset[str]
    symbol_modifiers: frozenset[str]

    def units_ok(self, unit: str, classes: list[str]) -> bool:
        for cls in classes:
            for item in self.unit_classes.get(cls, []):
                if unit == item.name:
                    return True
                if not item.symbol and unit.lower() in (item.name.lower(), item.name.lower() + "s"):
                    return True
                if item.si:
                    modifiers = self.symbol_modifiers if item.symbol else self.name_modifiers
                    for modifier in modifiers:
                        if not unit.startswith(modifier):
                            continue
                        rest = unit[len(modifier) :]
                        if rest == item.name or (
                            not item.symbol and rest.lower() in (item.name, item.name + "s")
                        ):
                            return True
        return False


def _attributes(element: Element) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for attribute in xmlsafe.children(element, "attribute"):
        name = xmlsafe.child_text(attribute, "name")
        if name:
            out[name] = [(v.text or "").strip() for v in xmlsafe.children(attribute, "value")]
    return out


def _section(root: Element, section: str, item: str) -> list[Element]:
    found = xmlsafe.child(root, section)
    return [] if found is None else xmlsafe.children(found, item)


@functools.cache
def load(path: Path = SCHEMA_FILE, sha256: str = SCHEMA_SHA256) -> HedSchema:
    """The pinned schema; :class:`HedSchemaError` when missing or not the pinned file."""
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise HedSchemaError(f"HED schema {path.name}: {exc}") from exc
    digest = hashlib.sha256(data).hexdigest()
    if digest != sha256:
        raise HedSchemaError(f"HED schema {path.name}: sha256 {digest} is not the pinned {sha256}")
    try:
        root = xmlsafe.parse(data, max_elements=50_000)
    except xmlsafe.XmlError as exc:
        raise HedSchemaError(f"HED schema {path.name}: {exc}") from exc
    terms: dict[str, Term] = {}

    def walk(element: Element, parent: Term | None) -> None:
        for node in xmlsafe.children(element, "node"):
            name = xmlsafe.child_text(node, "name") or ""
            path_ = (*(parent.path if parent else ()), name)
            term = Term(name, path_, _attributes(node), parent=parent)
            if parent is not None:
                parent.children[name.lower()] = term
            if name != "#":
                terms[name.lower()] = term
            walk(node, term)

    section = xmlsafe.child(root, "schema")
    if section is None:
        raise HedSchemaError("HED schema has no <schema> section")
    walk(section, None)
    unit_classes: dict[str, list[Unit]] = {}
    for definition in _section(root, "unitClassDefinitions", "unitClassDefinition"):
        units = []
        for unit in xmlsafe.children(definition, "unit"):
            attrs = _attributes(unit)
            name = xmlsafe.child_text(unit, "name") or ""
            units.append(Unit(name, "SIUnit" in attrs, "unitSymbol" in attrs))
        unit_classes[xmlsafe.child_text(definition, "name") or ""] = units
    names: set[str] = set()
    symbols: set[str] = set()
    for modifier in _section(root, "unitModifierDefinitions", "unitModifierDefinition"):
        attrs = _attributes(modifier)
        name = xmlsafe.child_text(modifier, "name") or ""
        if "SIUnitModifier" in attrs:
            names.add(name)
        if "SIUnitSymbolModifier" in attrs:
            symbols.add(name)
    return HedSchema(
        version=root.get("version") or "",
        sha256=digest,
        terms=terms,
        unit_classes=unit_classes,
        name_modifiers=frozenset(names),
        symbol_modifiers=frozenset(symbols),
    )


@dataclass(frozen=True)
class Tag:
    """A resolved tag: the schema term, its long form and the value or extension below it."""

    text: str
    term: str  # long form of the deepest schema term
    rest: str | None = None  # value or extension below it
    kind: str = "term"  # term | value | placeholder | extension | reference | library

    @property
    def long(self) -> str:
        return self.term if self.rest is None else f"{self.term}/{self.rest}"


@dataclass
class Parsed:
    tags: list[Tag] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    groups: int = 0
    placeholders: int = 0


def split(text: str) -> tuple[list[str], int, list[str]]:
    """Top-level syntax: (tag texts, number of groups, problems)."""
    tags: list[str] = []
    problems: list[str] = []
    groups = depth = 0
    current: list[str] = []
    previous = ","  # a string starts as after a separator

    def close_tag() -> None:
        tag = "".join(current).strip()
        current.clear()
        if tag:
            tags.append(tag)
        elif previous not in "()":
            problems.append("empty tag (a comma with nothing before it)")

    for char in text:
        if char == "(":
            if "".join(current).strip():
                problems.append("a tag runs into '(' without a comma")
            current.clear()
            depth += 1
            groups += 1
            if depth > MAX_DEPTH:
                problems.append(f"groups nested deeper than {MAX_DEPTH}")
                return tags, groups, problems
            previous = "("
            continue
        if char == ")":
            if depth == 0:
                problems.append("unbalanced ')'")
                return tags, groups, problems
            if previous == "(" and not "".join(current).strip():
                problems.append("empty group '()'")
            elif "".join(current).strip():
                close_tag()
            current.clear()
            depth -= 1
            previous = ")"
            continue
        if char == ",":
            if previous == ")" and not "".join(current).strip():
                previous = ","
                continue
            close_tag()
            previous = ","
            continue
        current.append(char)
        if not char.isspace() and previous == ")":
            problems.append("a tag follows ')' without a comma")
            previous = "x"
        elif not char.isspace():
            previous = "x"
    if depth:
        problems.append("unbalanced '('")
    tail = "".join(current).strip()
    if tail:
        tags.append(tail)
    elif previous == "," and tags:
        problems.append("empty tag (a trailing comma)")
    if len(tags) > MAX_TAGS:
        problems.append(f"more than {MAX_TAGS} tags (GC-PRF-001)")
    return tags, groups, problems


def resolve(schema: HedSchema, text: str) -> tuple[Tag | None, str | None]:
    """(tag, None) or (None, problem) for one tag text."""
    if _REFERENCE.match(text):
        return Tag(text, text, kind="reference"), None
    head = text.split("/", 1)[0]
    if ":" in head:
        return Tag(text, text, kind="library"), None
    parts = [p.strip() for p in text.split("/")]
    term = schema.terms.get(parts[0].lower())
    if term is None:  # short, partial and long forms all start with a schema term
        return None, f"{text!r}: {parts[0]!r} is not a term of HED {schema.version}"
    rest = parts[1:]
    while rest:
        child = term.children.get(rest[0].lower())
        if child is None or rest[0] == "#":
            break
        term, rest = child, rest[1:]
    if not rest:
        if term.has("requireChild"):
            return None, f"{text!r}: {term.name} requires a child or a value"
        return Tag(text, term.long), None
    value_node = term.value_child
    remainder = "/".join(rest)
    if value_node is None and any(p.split(" ", 1)[0] == "#" for p in rest):
        return None, f"{text!r}: {term.name} takes no value; '#' has nothing to stand for"
    if value_node is not None:
        problem = _check_value(schema, value_node, remainder, text)
        if problem:
            return None, problem
        kind = "placeholder" if remainder.split(" ", 1)[0] == "#" else "value"
        return Tag(text, term.long, remainder, kind), None
    if not term.extension_allowed():
        return None, f"{text!r}: {term.name} takes no value and cannot be extended"
    for part in rest:
        if part.lower() in schema.terms:
            return None, f"{text!r}: extension {part!r} is already a schema term"
    return Tag(text, term.long, remainder, "extension"), None


def _check_value(schema: HedSchema, node: Term, value: str, text: str) -> str | None:
    classes = node.attributes.get("unitClass", [])
    number, _, unit = value.partition(" ")
    unit = unit.strip()
    if number == "#":
        if unit and not (classes and schema.units_ok(unit, classes)):
            return f"{text!r}: {unit!r} is not a unit of {classes or 'this value'}"
        return None
    if classes:
        if unit and not schema.units_ok(unit, classes):
            return f"{text!r}: {unit!r} is not a unit of {classes}"
        value = number
    if "numericClass" in node.attributes.get("valueClass", []):
        try:
            if not math.isfinite(float(value)):
                raise ValueError
        except ValueError:
            return f"{text!r}: {value!r} is not a number"
    return None


def parse(schema: HedSchema, text: str) -> Parsed:
    """Check a HED string; ``problems`` lists everything wrong with it."""
    out = Parsed()
    texts, out.groups, out.problems = split(text)
    for item in texts:
        tag, problem = resolve(schema, item)
        if problem is not None:
            out.problems.append(problem)
        elif tag is not None:
            out.tags.append(tag)
            out.placeholders += tag.kind == "placeholder"
    return out


def summary(schema: HedSchema) -> dict[str, Any]:
    return {"version": schema.version, "sha256": schema.sha256, "terms": len(schema.terms)}
