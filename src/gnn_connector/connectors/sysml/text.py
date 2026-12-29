"""A reader for a subset of the SysML v2 textual notation (grammar ``SysML-textual-bnf.kebnf``).

The SysML v2 Release 2026-09.1 grammar (KEBNF) is the reference. This is not a
full parser: it tokenizes the notation exactly (names, unrestricted names,
strings, numbers, notes and comments) and reads the token stream as
statements ending in ``;`` or a ``{ ... }`` body, then interprets the
statements it knows, by their keywords:

* ``package`` / ``library package`` (nested, qualified names);
* ``part def`` / ``part``, ``port def`` / ``port``, ``attribute def`` /
  ``attribute`` (type after ``:``, ``= value [unit]``), ``enum def`` with
  ``enum`` values, ``in`` / ``out`` / ``inout`` directions, ``doc``;
* ``state def`` / ``state`` (``parallel``), ``entry; then S;``, ``do`` /
  ``entry`` / ``exit`` actions, ``transition [name] first S [accept P [via X]]
  [if G] [do E] then T``, the target transitions that follow a state
  (``accept ... then T``, ``if ... then T``, ``then T``), ``done``;
* ``exhibit state``, ``connect a to b``, ``connection``/``interface ...
  connect a to b``, ``import``, ``@Belief { probabilities = (...); }``.

Every other statement is skipped as a whole and counted by its keyword
(calculations, constraints, requirements, actions, ...), so nothing is
silently dropped. No expression is evaluated: values are read only when they
are a literal number (optionally with a ``[unit]``), ``true``/``false`` or an
enumeration literal.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any

from gnn_connector.cir.validate import PROBABILITY_ATOL
from gnn_connector.connectors.sysml.model import (
    Attribute,
    Connection,
    Part,
    StateMachine,
    StateNode,
    SysmlModel,
    Transition,
)

MAX_BYTES = 4 * 1024 * 1024
MAX_TOKENS = 500_000
MAX_DEPTH = 64
_SYMBOLS = (":>>", "::>", "===", "!==", "::", ":>", ":=", "==", "!=", "<=", ">=", "->", "=>",
            "..", "**", "{", "}", "(", ")", "[", "]", ";", ":", ",", ".", "=", "<", ">", "+",
            "-", "*", "/", "%", "^", "~", "@", "#", "?", "!", "&", "|", "$")  # fmt: skip
_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_NUMBER = re.compile(r"(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
PREFIXES = frozenset(
    {"public", "private", "protected", "abstract", "variation", "individual", "ref", "readonly",
     "derived", "end", "constant", "var", "composite", "portion", "snapshot", "timeslice",
     "standard", "library"}
)  # fmt: skip
DIRECTIONS = frozenset({"in", "out", "inout"})
DROPPED = {
    "calc": "LOSS-SYSML-CALC", "analysis": "LOSS-SYSML-CALC",
    "constraint": "LOSS-SYSML-CONSTRAINT", "requirement": "LOSS-SYSML-CONSTRAINT",
    "assert": "LOSS-SYSML-CONSTRAINT", "assume": "LOSS-SYSML-CONSTRAINT",
    "require": "LOSS-SYSML-CONSTRAINT", "satisfy": "LOSS-SYSML-CONSTRAINT",
    "action": "LOSS-SYSML-ACTION", "perform": "LOSS-SYSML-ACTION",
}  # fmt: skip
TRIGGER_KINDS = frozenset({"at", "after", "when"})


class SysmlError(ValueError):
    def __init__(self, code: str, message: str, line: int | None = None) -> None:
        super().__init__(message if line is None else f"line {line}: {message}")
        self.code, self.line = code, line


def belief_vector(
    values: object, n_states: int, label: str, line: int | None = None
) -> list[float]:
    """Check a distribution without dropping or normalizing any of its entries."""
    if not isinstance(values, list) or len(values) != n_states:
        raise SysmlError("GC-SYSML-004", f"{label}: expected {n_states} probabilities", line)
    if any(
        isinstance(p, bool) or not isinstance(p, (int, float)) or not 0 <= p <= 1 for p in values
    ):
        raise SysmlError("GC-SYSML-004", f"{label}: probabilities must be numbers in [0, 1]", line)
    if abs(math.fsum(values) - 1.0) > PROBABILITY_ATOL:
        raise SysmlError("GC-SYSML-004", f"{label}: probabilities must sum to one", line)
    return [float(p) for p in values]


def _belief_state_count(root: StateNode, line: int) -> int:
    # The statechart registers every region in a single namespace. Two distinct
    # paths with the same emitted name would silently share a state.
    paths: dict[str, tuple[str, ...]] = {}

    def visit(node: StateNode, path: tuple[str, ...]) -> None:
        for child in node.children:
            here = (*path, child.name)
            name = "_".join(here)
            if paths.setdefault(name, here) != here:
                raise SysmlError(
                    "GC-SYSML-004", f"@Belief: ambiguous flattened state name {name!r}", line
                )
            visit(child, here)

    visit(root, ())
    # Each composite state occupies one place in the machine's top-level factor.
    return len({child.name for child in root.children})


@dataclass(frozen=True)
class Token:
    kind: str  # name, quoted, string, number, symbol, comment
    text: str
    line: int

    @property
    def syntax(self) -> str:
        """Quoted names and literals cannot introduce a clause or act as a delimiter."""
        return self.text if self.kind in ("name", "symbol") else ""


def tokenize(text: str) -> list[Token]:
    out: list[Token] = []
    i, n, line = 0, len(text), 1
    while i < n:
        c = text[i]
        if c == "\n":
            line += 1
            i += 1
        elif c.isspace():
            i += 1
        elif text.startswith("//*", i):  # multi-line note
            j = text.find("*/", i + 3)
            if j < 0:
                raise SysmlError("GC-SYSML-001", "unterminated note", line)
            line += text.count("\n", i, j)
            i = j + 2
        elif text.startswith("//", i):  # single-line note
            j = text.find("\n", i)
            i = n if j < 0 else j
        elif text.startswith("/*", i):
            j = text.find("*/", i + 2)
            if j < 0:
                raise SysmlError("GC-SYSML-001", "unterminated comment", line)
            out.append(Token("comment", text[i + 2 : j].strip(" *\n\t"), line))
            line += text.count("\n", i, j)
            i = j + 2
        elif c in "'\"":
            j = i + 1
            while j < n and text[j] != c:
                if text[j] == "\n":
                    raise SysmlError("GC-SYSML-001", "unterminated name or string", line)
                j += 2 if text[j] == "\\" else 1
            if j >= n:
                raise SysmlError("GC-SYSML-001", "unterminated name or string", line)
            body = re.sub(r"\\(.)", r"\1", text[i + 1 : j])
            out.append(Token("quoted" if c == "'" else "string", body, line))
            i = j + 1
        elif (m := _IDENT.match(text, i)) is not None:
            out.append(Token("name", m.group(), line))
            i = m.end()
        elif (m := _NUMBER.match(text, i)) is not None:
            out.append(Token("number", m.group(), line))
            i = m.end()
        else:
            symbol = next((s for s in _SYMBOLS if text.startswith(s, i)), None)
            if symbol is None:
                raise SysmlError("GC-SYSML-001", f"unexpected character {c!r}", line)
            out.append(Token("symbol", symbol, line))
            i += len(symbol)
        if len(out) > MAX_TOKENS:
            raise SysmlError("GC-SYSML-001", f"more than {MAX_TOKENS} tokens (GC-PRF-001)")
    return out


@dataclass
class Statement:
    tokens: list[Token]
    body: list[Statement] | None = None
    doc: str | None = None

    @property
    def line(self) -> int:
        return self.tokens[0].line if self.tokens else 0

    def words(self) -> list[str]:
        return [t.text for t in self.tokens]


def _probability_literals(entry: Statement) -> list[float]:
    """Consume the entire parenthesized list, including unary signs and separators."""
    tokens = iter(entry.tokens[1:])
    invalid = SysmlError(
        "GC-SYSML-004", "@Belief expects probabilities = (number, ...)", entry.line
    )
    for symbol in ("=", "("):
        token = next(tokens, None)
        if token is None or token.kind != "symbol" or token.text != symbol:
            raise invalid
    values = []
    while True:
        token = next(tokens, None)
        sign = 1.0
        if token is not None and token.kind == "symbol" and token.text in ("+", "-"):
            sign = -1.0 if token.text == "-" else 1.0
            token = next(tokens, None)
        if token is None or token.kind != "number":
            raise invalid
        values.append(sign * float(token.text))
        separator = next(tokens, None)
        if separator is None or separator.kind != "symbol":
            raise invalid
        if separator.text == ")" and next(tokens, None) is None and entry.body is None:
            return values
        if separator.text != ",":
            raise invalid


def statements(tokens: list[Token]) -> list[Statement]:
    """Statements ending in ``;`` or a balanced ``{ ... }``.

    ``doc /* ... */`` inside a body documents the body's owner (``Statement.doc``);
    other comments are annotations and are not mapped."""
    pos = 0

    def block(depth: int) -> tuple[list[Statement], str | None]:
        nonlocal pos
        if depth > MAX_DEPTH:
            raise SysmlError("GC-SYSML-001", f"bodies nested deeper than {MAX_DEPTH}")
        out: list[Statement] = []
        current: list[Token] = []
        nesting = 0  # parentheses and brackets
        doc: str | None = None
        while pos < len(tokens):
            tok = tokens[pos]
            pos += 1
            if tok.kind == "comment":
                if current and current[0].text == "doc" and current[0].kind == "name":
                    doc = doc or tok.text
                    current = []
                elif current and current[0].text == "comment" and current[0].kind == "name":
                    current = []
                continue
            if tok.kind == "symbol" and tok.text in "([":
                nesting += 1
            elif tok.kind == "symbol" and tok.text in ")]":
                nesting -= 1
            if tok.kind == "symbol" and tok.text == "}" and nesting <= 0:
                if depth == 0:
                    raise SysmlError("GC-SYSML-001", "an unmatched }", tok.line)
                if current:
                    out.append(Statement(current))
                return out, doc
            if tok.kind == "symbol" and tok.text == "{" and nesting <= 0:
                body, body_doc = block(depth + 1)
                out.append(Statement(current, body, body_doc))
                current, nesting = [], 0
                continue
            if tok.kind == "symbol" and tok.text == ";" and nesting <= 0:
                if current:
                    out.append(Statement(current))
                current, nesting = [], 0
                continue
            current.append(tok)
        if depth > 0:
            raise SysmlError("GC-SYSML-001", "a { body is never closed")
        if current:
            out.append(Statement(current))
        return out, doc

    return block(0)[0]


def _strip(words: list[str]) -> tuple[list[str], str | None]:
    """Leading visibility/modifier keywords and prefix metadata removed; the direction kept."""
    direction = None
    i = 0
    while i < len(words):
        if words[i] in PREFIXES:
            i += 1
        elif words[i] in DIRECTIONS:
            direction = words[i]
            i += 1
        elif words[i] == "#" and i + 1 < len(words):
            i += 2
            while i + 1 < len(words) and words[i] == "::":
                i += 2
        else:
            break
    return words[i:], direction


def _qualified(words: list[str], start: int) -> tuple[str | None, int]:
    """A qualified name ``a::b::c`` (or a feature chain ``a.b``) from ``start``."""
    if start >= len(words):
        return None, start
    parts = [words[start]]
    i = start + 1
    while i + 1 < len(words) and words[i] in ("::", "."):
        parts.extend([words[i], words[i + 1]])
        i += 2
    return "".join(parts), i


def _type(words: list[str]) -> str | None:
    """The type after ``:`` (or ``defined by``); else a subsetted quantity after ``:>``."""
    for i, word in enumerate(words):
        if word == "=":
            break
        if word == ":" and i + 1 < len(words):
            return _qualified(words, i + 1)[0]
        if word == "defined" and i + 2 < len(words) and words[i + 1] == "by":
            return _qualified(words, i + 2)[0]
    for i, word in enumerate(words):
        if word == "=":
            break
        if word in (":>", "subsets") and i + 1 < len(words):
            return _qualified(words, i + 1)[0]
    return None


def _path(text: str) -> tuple[str, ...]:
    return tuple(p for p in text.replace("::", ".").split(".") if p)


@dataclass
class _Context:
    package: list[str] = field(default_factory=list)
    part: Part | None = None


class Reader:
    """Reads statements into a :class:`SysmlModel`."""

    def __init__(self, name: str) -> None:
        self.model = SysmlModel(name)

    def read(self, items: list[Statement], ctx: _Context) -> None:
        for statement in items:
            self.statement(statement, ctx)

    def qualify(self, ctx: _Context, name: str) -> str:
        owner = ctx.part.qualified if ctx.part else "::".join(ctx.package)
        return f"{owner}::{name}" if owner else name

    def statement(self, st: Statement, ctx: _Context) -> None:
        words, direction = _strip(st.words())
        if not words:
            return
        head = words[0]
        if head in ("package", "namespace") and len(words) >= 2:
            name = words[1]
            self.model.packages.append("::".join([*ctx.package, name]))
            self.read(st.body or [], _Context([*ctx.package, name], None))
        elif head == "import":
            self.model.imports.append("".join(words[1:]))
        elif head in ("doc", "comment", "alias", "dependency"):
            return
        elif head == "part" and len(words) >= 2:
            self.part(words, st, ctx)
        elif head == "port" and len(words) >= 2:
            self.port(words, ctx, direction)
        elif head == "attribute" and len(words) >= 2:
            self.attribute(words, st, ctx, direction)
        elif head == "enum" and len(words) >= 3 and words[1] == "def":
            values = []
            for item in st.body or []:
                inner, _ = _strip(item.words())
                inner = inner[1:] if inner[:1] == ["enum"] else inner
                if inner and inner[0] not in ("doc", "comment", "@", "#"):
                    values.append(inner[0])
            self.model.enums[words[2]] = values
        elif head == "state":
            self.state_machine(words, st, ctx)
        elif head == "exhibit":
            if ctx.part is not None:
                name = words[2] if len(words) > 2 and words[1] == "state" else words[1]
                ctx.part.exhibits.append((name, _type(words)))
                if st.body:
                    self.state_machine(["state", *words[2:]], st, ctx)
        elif head in ("connect", "connection", "interface") and (
            head == "connect" or "def" not in words[1:2]
        ):
            self.connection(words, ctx)
        elif head in ("connection", "interface") or words[:2] == ["metadata", "def"]:
            return  # connection, interface and metadata definitions: types, nothing to map
        elif head == "@" or (head == "metadata" and "def" not in words[1:2]):
            self.model.drop("LOSS-SYSML-METADATA", f"line {st.line}")
        elif head in DROPPED:
            self.model.drop(DROPPED[head], self._label(words, st))
            if head == "action":
                self.model.actions.append(self._label(words, st))
        else:
            self.model.drop("LOSS-SYSML-UNMAPPED", f"{' '.join(words[:2])} (line {st.line})")

    def _label(self, words: list[str], st: Statement) -> str:
        name = (
            words[2]
            if len(words) > 2 and words[1] == "def"
            else (words[1] if len(words) > 1 else "")
        )
        return f"{name or words[0]} (line {st.line})"

    # -- structure -----------------------------------------------------------
    def part(self, words: list[str], st: Statement, ctx: _Context) -> None:
        is_def = words[1] == "def"
        name = words[2] if is_def and len(words) > 2 else words[1]
        if not (_IDENT.fullmatch(name) or st.tokens):
            raise SysmlError("GC-SYSML-002", "a part without a name", st.line)
        part = Part(
            name=name,
            qualified=self.qualify(ctx, name),
            kind="def" if is_def else "usage",
            type=None if is_def else _type(words),
            parent=ctx.part.qualified if ctx.part else None,
            doc=st.doc,
        )
        self.model.parts.append(part)
        self.read(st.body or [], _Context(ctx.package, part))

    def port(self, words: list[str], ctx: _Context, direction: str | None) -> None:
        if words[1] == "def":
            return  # port definitions are types
        if ctx.part is not None:
            ctx.part.ports.append(
                {
                    "name": words[1],
                    "type": _type(words),
                    **({"direction": direction} if direction else {}),
                }
            )

    def attribute(
        self, words: list[str], st: Statement, ctx: _Context, direction: str | None
    ) -> None:
        if words[1] == "def":
            if len(words) > 2:
                self.model.signals.append(words[2])
            return
        if ctx.part is None:
            return  # package-level attribute usages: no owner to observe them on
        value: Any = None
        unit = None
        if "=" in words:
            rhs = words[words.index("=") + 1 :]
            sign = -1.0 if rhs[:1] == ["-"] else 1.0
            rhs = rhs[1:] if rhs[:1] in (["-"], ["+"]) else rhs
            if rhs and _NUMBER.fullmatch(rhs[0]):
                value = sign * float(rhs[0])
                if len(rhs) >= 3 and rhs[1] == "[" and rhs[-1] == "]":
                    unit = "".join(rhs[2:-1])
            elif rhs in (["true"], ["false"]):
                value = rhs[0] == "true"
            elif len(rhs) == 3 and rhs[1] == "::":
                value = rhs[2]  # an enumeration literal
        ctx.part.attributes.append(
            Attribute(words[1], _type(words), value, unit, direction, st.doc)
        )

    def connection(self, words: list[str], ctx: _Context) -> None:
        kind = words[0]
        name = None
        if kind != "connect" and len(words) > 1 and _IDENT.fullmatch(words[1]):
            name = words[1]
        if "connect" not in words:
            self.model.drop("LOSS-SYSML-CONNECTION", f"{name or kind} without connect")
            return
        rest = words[words.index("connect") + 1 :]
        if rest[:1] == ["("]:  # n-ary
            self.model.drop("LOSS-SYSML-CONNECTION", f"{name or kind}: n-ary")
            return
        if "to" not in rest:
            raise SysmlError("GC-SYSML-002", "connect without to")
        a = "".join(rest[: rest.index("to")])
        b = "".join(rest[rest.index("to") + 1 :])
        owner = ctx.part.qualified if ctx.part else None
        self.model.connections.append(Connection(owner, name, [a, b], kind))

    # -- states --------------------------------------------------------------
    def state_machine(self, words: list[str], st: Statement, ctx: _Context) -> None:
        tokens = st.tokens[-len(words) :]
        is_def = len(tokens) > 1 and tokens[1].syntax == "def"
        index = 2 if is_def else 1
        if len(tokens) <= index or not words[index] or tokens[index].syntax in ("parallel", ":"):
            raise SysmlError("GC-SYSML-002", "a state without a name", st.line)
        name = words[index]
        root = StateNode(name, parallel=any(t.syntax == "parallel" for t in tokens))
        self.states(st.body or [], root, name)
        machine = StateMachine(name, self.qualify(ctx, name), "def" if is_def else "usage", root)
        machine.beliefs = self._beliefs(st.body or [], root)
        self.model.machines.append(machine)

    def _beliefs(self, body: list[Statement], root: StateNode) -> dict[str, Any] | None:
        out: dict[str, Any] | None = None
        for item in body:
            words, _ = _strip(item.words())
            if words[:2] != ["@", "Belief"]:
                continue
            if out is not None:
                raise SysmlError("GC-SYSML-004", "duplicate @Belief annotation", item.line)
            n_states = _belief_state_count(root, item.line)
            out = {}
            for entry in item.body or []:
                w = entry.words()
                if w[:1] == ["probabilities"]:
                    if "probabilities" in out:
                        raise SysmlError("GC-SYSML-004", "duplicate probabilities", entry.line)
                    out["probabilities"] = belief_vector(
                        _probability_literals(entry), n_states, "@Belief", entry.line
                    )
                elif len(w) >= 3 and w[1] == "=" and entry.tokens[2].kind == "string":
                    out[w[0]] = w[2]
            if "probabilities" not in out:
                raise SysmlError("GC-SYSML-004", "@Belief needs probabilities", item.line)
        return out

    def states(
        self, body: list[Statement], node: StateNode, machine: str, *, nested: bool = False
    ) -> None:
        previous: str | None = None
        after_entry = False
        for item in body:
            words, _ = _strip(item.words())
            if not words:
                continue
            # Keep token kinds aligned with the words left after leading modifiers.
            tokens = item.tokens[-len(words) :]
            head = tokens[0].syntax
            if head == "then" and len(words) > 2 and tokens[1].syntax == "state":
                # a source succession: ``entry ...; then state S;`` or ``then state S;``
                if after_entry:
                    node.entry.append((words[2],))
                elif previous is not None:
                    node.transitions.append(Transition((previous,), (words[2],)))
                tokens, words, head = tokens[1:], words[1:], "state"
            if head == "state":
                if len(words) < 2 or tokens[1].syntax in ("def", "parallel"):
                    raise SysmlError("GC-SYSML-002", "a nested state without a name", item.line)
                parallel = any(t.syntax == "parallel" for t in tokens)
                child = StateNode(words[1], parallel=parallel, doc=item.doc)
                self.states(item.body or [], child, machine, nested=True)
                node.children.append(child)
                previous, after_entry = words[1], False
            elif head == "entry":
                if len(words) > 1:
                    node.behaviours.append("entry")
                after_entry, previous = True, None
            elif head in ("do", "exit"):
                node.behaviours.append(head)
                after_entry = False
            elif head == "then" and after_entry:
                node.entry.append(_path("".join(words[1:])))
            elif head == "transition" and any(t.syntax == "first" for t in tokens):
                node.transitions.append(self.transition(tokens, item.line, None))
                previous, after_entry = None, False
            elif head in ("transition", "accept", "if", "then"):
                if previous is None:
                    raise SysmlError(
                        "GC-SYSML-002", f"a {head} transition without a source state", item.line
                    )
                node.transitions.append(self.transition(tokens, item.line, previous))
            elif head == "@" and words[1:2] == ["Belief"]:
                if nested:
                    raise SysmlError(
                        "GC-SYSML-004", "@Belief must annotate a state machine", item.line
                    )
                continue
            elif head in DROPPED or head in ("ref", "attribute", "action", "perform"):
                self.model.drop(
                    DROPPED.get(head, "LOSS-SYSML-UNMAPPED"),
                    f"{machine}: {head} (line {item.line})",
                )
            else:
                self.model.drop(
                    "LOSS-SYSML-UNMAPPED", f"{machine}: {' '.join(words[:2])} (line {item.line})"
                )

    def transition(self, tokens: list[Token], line: int, source: str | None) -> Transition:
        syntax = [t.syntax for t in tokens]
        if "then" not in syntax:
            raise SysmlError("GC-SYSML-002", "a transition without then", line)
        then = len(syntax) - 1 - syntax[::-1].index("then")
        target = "".join(t.text for t in tokens[then + 1 :])
        if not target:
            raise SysmlError("GC-SYSML-002", "a transition without a target", line)
        start = 0
        name = None
        if syntax[0] == "transition":
            start = 1
            if "first" in syntax[:then]:
                first = syntax.index("first")
                if first == 2:
                    name = tokens[1].text
                source, start = _qualified([t.text for t in tokens[:then]], first + 1)
        if source is None:
            raise SysmlError("GC-SYSML-002", "a transition without a source", line)
        parts: dict[str, list[Token]] = {}
        key = None
        for token in tokens[start:then]:
            word = token.syntax
            if word in ("accept", "if", "do", "via") and (key != "do" or word == "do"):
                key = word
                parts.setdefault(key, [])
            elif key is not None:
                parts[key].append(token)
        trigger = None
        if payload := parts.get("accept"):
            words = [t.text for t in payload]
            if payload[0].syntax in TRIGGER_KINDS:
                self.model.drop("LOSS-SYSML-TRIGGER", f"{' '.join(words)} (line {line})")
                trigger = re.sub(r"\W+", "_", " ".join(words)).strip("_")
            else:
                symbols = [t.syntax for t in payload]
                start = symbols.index(":") + 1 if ":" in symbols else 0
                trigger = _qualified(words, start)[0]
            trigger = trigger.split("::")[-1] if trigger else None
        return Transition(
            source=_path(source),
            target=_path(target),
            trigger=trigger,
            guard=" ".join(t.text for t in parts["if"]) if "if" in parts else None,
            effect=" ".join(t.text for t in parts["do"]) if "do" in parts else None,
            name=name,
        )


def read_text(text: str, name: str) -> SysmlModel:
    if len(text) > MAX_BYTES:
        raise SysmlError("GC-SYSML-001", f"over {MAX_BYTES} bytes (GC-PRF-001)")
    reader = Reader(name)
    reader.read(statements(tokenize(text)), _Context())
    if reader.model.packages:
        reader.model.name = reader.model.packages[0]
    return reader.model
