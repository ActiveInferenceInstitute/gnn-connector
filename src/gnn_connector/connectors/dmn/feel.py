"""The audited FEEL subset ``dmn.decision`` reads: literals and simple unary tests.

Nothing here evaluates an expression: text is matched against the grammar of
the subset below and anything else is reported (``LOSS-DMN-FEEL``), never run.

* literals: strings ``"..."`` (escapes ``\\"`` and ``\\\\`` only), numbers
  ``-?digits[.digits]`` (compared by value: ``1`` equals ``1.0``), ``true`` and
  ``false``; ``null`` only as an output entry;
* unary tests: ``-`` (any value), a comma-separated list of literals (equality
  with any of them) and ``not(list)`` (equality with none of them).

Comparisons (``< 10``), intervals (``[1..5]``), names, function calls and
every other FEEL construct are outside the subset.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation

NUMBER = re.compile(r"^-?(?:\d+(?:\.\d+)?|\.\d+)$")
NAME = re.compile(r"^[A-Za-z_?][\w?]*(?:[ .][A-Za-z_?][\w?]*)*$")  # FEEL (qualified) names
KINDS = ("string", "number", "boolean")


@dataclass(frozen=True)
class Literal:
    kind: str  # one of KINDS, or "null"
    value: str  # canonical text: string content, normalized number, true/false

    def feel(self) -> str:
        """The literal as FEEL text."""
        if self.kind == "string":
            return '"' + self.value.replace("\\", "\\\\").replace('"', '\\"') + '"'
        return self.value


NULL = Literal("null", "null")


def _number(text: str) -> str:
    try:
        value = Decimal(text)
    except InvalidOperation:  # pragma: no cover - NUMBER already matched
        return text
    if value == 0:
        return "0"
    return format(value.normalize(), "f")


def _string(text: str) -> str | None:
    """Content of a FEEL string literal; None outside the subset."""
    if len(text) < 2 or text[0] != '"' or text[-1] != '"':
        return None
    out: list[str] = []
    body, i = text[1:-1], 0
    while i < len(body):
        char = body[i]
        if char == '"':
            return None  # an unescaped quote: two strings, not one
        if char == "\\":
            if i + 1 >= len(body) or body[i + 1] not in '"\\':
                return None
            out.append(body[i + 1])
            i += 2
            continue
        out.append(char)
        i += 1
    return "".join(out)


def parse_literal(text: str, *, allow_null: bool = False) -> Literal | None:
    stripped = text.strip()
    if stripped in ("true", "false"):
        return Literal("boolean", stripped)
    if allow_null and stripped == "null":
        return NULL
    if NUMBER.match(stripped):
        return Literal("number", _number(stripped))
    content = _string(stripped)
    return None if content is None else Literal("string", content)


def split_list(text: str) -> list[str] | None:
    """Split on commas outside string literals; None when a string is unterminated."""
    parts: list[str] = []
    current: list[str] = []
    quoted = escaped = False
    for char in text:
        if quoted:
            current.append(char)
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                quoted = False
            continue
        if char == '"':
            quoted = True
        elif char == ",":
            parts.append("".join(current).strip())
            current = []
            continue
        current.append(char)
    if quoted:
        return None
    parts.append("".join(current).strip())
    return parts


def literal_list(text: str) -> list[Literal] | None:
    """``"a", "b"`` -> literals; None when any item is outside the subset."""
    items = split_list(text)
    if items is None or not all(items):
        return None
    out = [parse_literal(item) for item in items]
    return None if any(x is None for x in out) else [x for x in out if x is not None]


@dataclass(frozen=True)
class UnaryTest:
    """``values is None``: any value (``-``); else equality with one of ``values``."""

    values: tuple[Literal, ...] | None
    negated: bool = False

    def matches(self, value: Literal) -> bool:
        if self.values is None:
            return True
        return (value in self.values) != self.negated

    def literals(self) -> tuple[Literal, ...]:
        return self.values or ()


ANY = UnaryTest(None)


def parse_unary_tests(text: str | None) -> UnaryTest | None:
    """An input entry in the subset, or None (outside it: reported, never evaluated)."""
    stripped = (text or "").strip()
    if stripped in ("", "-"):
        return ANY
    negated = False
    match = re.match(r"^not\s*\((?P<body>.*)\)$", stripped, re.S)
    if match:
        negated, stripped = True, match.group("body").strip()
    values = literal_list(stripped)
    if values is None:
        return None
    return UnaryTest(tuple(values), negated)


def is_name(text: str | None) -> bool:
    return bool(text) and bool(NAME.match((text or "").strip()))
