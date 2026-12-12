"""Cassandra ``.POMDP`` text: a bounded parser and a deterministic writer.

The grammar is pomdp-solve's ``pomdp_spec.y`` as SARSOP ships it
(``src/Parser/Cassandra``) and as ``PomdpFileFormat.html`` documents it (see
docs/audits/pomdp.cassandra.md):

* a preamble, in any order: ``discount: %f``, ``values: reward|cost``,
  ``states:``, ``actions:``, ``observations:`` (a count or a list of names that
  do not begin with a digit). Without ``observations`` the file is an MDP;
* an optional start: ``start: p...``, ``start: uniform``, ``start: <state>``,
  ``start include: <states>``, ``start exclude: <states>``;
* ``T: a : s : s' p``, ``T: a : s`` + a row (or ``uniform``), ``T: a`` + an
  N x N matrix (or ``uniform``, ``identity``); rows are start states, columns
  end states (``T[a][s][s']``);
* ``O: a : s' : o p``, ``O: a : s'`` + a row, ``O: a`` + an N x O matrix
  (or ``uniform``); rows are end states (``O[a][s'][o]``);
* ``R: a : s : s' : o v``, ``R: a : s : s'`` + a row over observations,
  ``R: a : s`` + an N x O matrix (MDP files: ``R: a : s : s' v``, ``R: a : s``
  + a row over end states, ``R: a`` + an N x N matrix).

``*`` is a wildcard in any position; a later specification overrides an
earlier one; anything unspecified is zero; ``#`` starts a comment. Rows of
``T`` and ``O`` must sum to one within pomdp-solve's tolerance (``1e-5``).
Nothing is evaluated: numbers are parsed with :func:`float` after a regular
expression check, and every size is capped before anything is allocated.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from gnn_connector.cir import sidecar

RESERVED = frozenset(
    {
        "discount",
        "values",
        "states",
        "actions",
        "observations",
        "T",
        "O",
        "R",
        "uniform",
        "identity",
        "reward",
        "cost",
        "start",
        "include",
        "exclude",
        "reset",
    }
)
PREAMBLE = ("discount", "values", "states", "actions", "observations")
SPECS = frozenset({"T", "O", "R"})
COMMENT = "#"
NAME = re.compile(r"[A-Za-z][A-Za-z0-9_\-]*")  # what the writer emits
_NAME_IN = re.compile(r"[A-Za-z][A-Za-z0-9_.\-']*")  # what the reader accepts
_NUMBER = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_INT = re.compile(r"\d+")
_TOKEN = re.compile(r":|[^\s:]+")
TOLERANCE = 1e-5  # pomdp-solve's EPSILON for rows that must sum to one
DEFAULT_MAX_STATES = 512
DEFAULT_MAX_OBSERVATIONS = 4096
MAX_ACTIONS = 4096
MAX_CELLS = 2_000_000  # actions x states x (states or observations), dense
MAX_TOKENS = 4_000_000


class CassandraError(ValueError):
    """A file that is not a valid ``.POMDP`` document (``code`` is the diagnostic code)."""

    def __init__(self, code: str, message: str, line: int | None = None) -> None:
        super().__init__(message if line is None else f"line {line}: {message}")
        self.code = code
        self.line = line


class CassandraLimit(CassandraError):
    """A valid header whose sizes exceed the configured caps."""


@dataclass(frozen=True)
class Reward:
    """One reward assignment; ``None`` is the ``*`` wildcard (MDP rewards have no observation)."""

    action: int | None
    start: int | None
    end: int | None
    observation: int | None
    value: float

    def matches(self, a: int, s: int, e: int, o: int | None) -> bool:
        return (
            (self.action is None or self.action == a)
            and (self.start is None or self.start == s)
            and (self.end is None or self.end == e)
            and (self.observation is None or o is None or self.observation == o)
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "start": self.start,
            "end": self.end,
            "observation": self.observation,
            "value": self.value,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Reward:
        def index(key: str) -> int | None:
            value = data.get(key)
            return None if value is None else int(value)

        return cls(
            index("action"),
            index("start"),
            index("end"),
            index("observation"),
            float(data["value"]),
        )


@dataclass
class PomdpDocument:
    """A flat (PO)MDP as the format states it. ``observations is None`` with
    ``n_observations == 0`` is an MDP; names are None for the count form."""

    n_states: int
    n_actions: int
    n_observations: int
    transitions: list[list[list[float]]]  # [a][s][s']
    observation_probs: list[list[list[float]]] | None  # [a][s'][o]; None for an MDP
    discount: float = 0.95
    values: str = "reward"
    states: list[str] | None = None
    actions: list[str] | None = None
    observations: list[str] | None = None
    start: list[float] | None = None
    rewards: list[Reward] = field(default_factory=list)
    header: sidecar.Header = field(default_factory=sidecar.Header)
    comments: list[str] = field(default_factory=list)

    @property
    def is_mdp(self) -> bool:
        return self.observation_probs is None


# -------------------------------------------------------------------- numbers
def number(value: float | int) -> str:
    """A decimal the grammar accepts (digits on both sides of the point, no exponent)
    that parses back to exactly the same float."""
    x = float(value)
    if x != x or x in (float("inf"), float("-inf")):
        raise ValueError(f"{value!r} is not a finite number")
    if x == 0.0:
        return "0.0"
    text = repr(x)
    if "e" in text or "E" in text:
        text = format(Decimal(text), "f")
    if "." not in text:
        text += ".0"
    if text.startswith("."):
        text = "0" + text
    return text


def names_or_none(labels: Sequence[str] | None, prefix: str) -> list[str] | None:
    """Format names for ``labels``; None (the count form) when there are none or they are
    just the indices. Invalid characters become ``_``; names that would begin with
    something other than a letter, or are reserved, get ``prefix``; duplicates get ``_k``."""
    if labels is None or list(labels) == [str(i) for i in range(len(labels))]:
        return None
    out: list[str] = []
    seen: set[str] = set()
    for label in labels:
        text = re.sub(r"[^A-Za-z0-9_\-]", "_", str(label))
        if not text or not text[0].isalpha() or not text.isascii() or text in RESERVED:
            text = f"{prefix}{text}"
        candidate, k = text, 1
        while candidate in seen:
            candidate, k = f"{text}_{k}", k + 1
        seen.add(candidate)
        out.append(candidate)
    return out


# -------------------------------------------------------------------- parser
@dataclass(frozen=True)
class _Token:
    text: str
    line: int


def tokenize(text: str, max_tokens: int = MAX_TOKENS) -> list[_Token]:
    tokens: list[_Token] = []
    for number_, line in enumerate(text.splitlines(), start=1):
        body = line.split(COMMENT, 1)[0]
        for match in _TOKEN.finditer(body):
            tokens.append(_Token(match.group(), number_))
            if len(tokens) > max_tokens:
                raise CassandraLimit(
                    "GC-POMDP-003", f"more than {max_tokens} tokens", number_
                ) from None
    return tokens


def _is_number(text: str) -> bool:
    return _NUMBER.fullmatch(text) is not None


class _Parser:
    def __init__(self, tokens: list[_Token], max_states: int, max_observations: int) -> None:
        self.tokens = tokens
        self.i = 0
        self.max_states = max_states
        self.max_observations = max_observations
        self.names: dict[str, list[str] | None] = {}
        self.sizes: dict[str, int] = {}

    # ------------------------------------------------------------ cursor
    def peek(self, k: int = 0) -> str | None:
        j = self.i + k
        return self.tokens[j].text if j < len(self.tokens) else None

    def line(self) -> int | None:
        if self.i < len(self.tokens):
            return self.tokens[self.i].line
        return self.tokens[-1].line if self.tokens else None

    def fail(self, message: str, code: str = "GC-POMDP-001") -> CassandraError:
        return CassandraError(code, message, self.line())

    def next(self) -> str:
        token = self.peek()
        if token is None:
            raise self.fail("unexpected end of file")
        self.i += 1
        return token

    def expect(self, text: str) -> None:
        token = self.peek()
        if token != text:
            raise self.fail(f"expected {text!r}, found {token!r}")
        self.i += 1

    # ------------------------------------------------------------ values
    def number(self) -> float:
        word = self.next()
        sign = 1.0
        if word in ("-", "+") and self.peek() is not None and _is_number(str(self.peek())):
            sign = -1.0 if word == "-" else 1.0
            word = self.next()
        if not _is_number(word):
            raise self.fail(f"expected a number, found {word!r}")
        value = sign * float(word)
        if value != value or value in (float("inf"), float("-inf")):
            raise self.fail(f"{word!r} is not finite")
        return value

    def probability(self) -> float:
        value = self.number()
        if not 0.0 <= value <= 1.0:
            raise self.fail(f"probability {value} is outside [0, 1]", "GC-POMDP-004")
        return value

    def numbers(self, count: int, probabilities: bool) -> list[float]:
        out = [self.probability() if probabilities else self.number() for _ in range(count)]
        follow = self.peek()
        if follow is not None and (_is_number(follow) or follow in ("-", "+")):
            raise self.fail(f"more than the {count} values expected")
        return out

    def reference(self, kind: str, *, wildcard: bool = True) -> int | None:
        word = self.next()
        if word == "*":
            if not wildcard:
                raise self.fail(f"a wildcard is not allowed for this {kind[:-1]}")
            return None
        size = self.sizes[kind]
        if _INT.fullmatch(word):
            value = int(word)
            if value >= size:
                raise self.fail(
                    f"{kind[:-1]} {value} is out of range (0..{size - 1})", "GC-POMDP-002"
                )
            return value
        names = self.names.get(kind) or []
        if word in names:
            return names.index(word)
        raise self.fail(f"unknown {kind[:-1]} {word!r}", "GC-POMDP-002")

    def state(self) -> int:
        """One state (a name or an index; no wildcard)."""
        index = self.reference("states", wildcard=False)
        if index is None:  # pragma: no cover - reference() refuses the wildcard
            raise self.fail("a state is required")
        return index

    # ------------------------------------------------------------ preamble
    def preamble(self) -> dict[str, Any]:
        seen: dict[str, Any] = {}
        while self.peek() in PREAMBLE:
            key = self.next()
            if key in seen:
                raise self.fail(f"{key} is declared twice")
            self.expect(":")
            if key == "discount":
                seen[key] = self.number()
            elif key == "values":
                value = self.next()
                if value not in ("reward", "cost"):
                    raise self.fail(f"values must be reward or cost, not {value!r}")
                seen[key] = value
            else:
                seen[key] = self.enumeration(key)
        for key in ("discount", "values", "states", "actions"):
            if key not in seen:
                raise self.fail(f"the preamble does not declare {key}", "GC-POMDP-006")
        return seen

    def enumeration(self, kind: str) -> int:
        token = self.peek()
        if token is not None and _INT.fullmatch(token):
            self.i += 1
            count = int(token)
            names = None
        else:
            names = []
            while (token := self.peek()) is not None and token not in RESERVED:
                if not _NAME_IN.fullmatch(token):
                    break
                if token in names:
                    raise self.fail(f"{kind[:-1]} {token!r} is listed twice")
                names.append(self.next())
            count = len(names)
        if count < 1:
            raise self.fail(f"{kind} needs a positive count or at least one name")
        cap = {
            "states": self.max_states,
            "actions": MAX_ACTIONS,
            "observations": self.max_observations,
        }[kind]
        if count > cap:
            raise CassandraLimit("GC-POMDP-003", f"{count} {kind} exceed the cap of {cap}", None)
        self.names[kind] = names
        self.sizes[kind] = count
        return count

    # ------------------------------------------------------------ start
    def start(self, n: int) -> list[float] | None:
        if self.peek() != "start":
            return None
        self.next()
        mode = None
        if self.peek() in ("include", "exclude"):
            mode = self.next()
        self.expect(":")
        if mode is not None:
            chosen: set[int] = set()
            while self.peek() is not None and self.peek() not in SPECS:
                chosen.add(self.state())
            if mode == "exclude":
                chosen = set(range(n)) - chosen
            if not chosen:
                raise self.fail("start selects no state")
            return [1.0 / len(chosen) if i in chosen else 0.0 for i in range(n)]
        if self.peek() == "uniform":
            self.next()
            return [1.0 / n] * n
        tokens: list[str] = []
        j = self.i
        while j < len(self.tokens) and self.tokens[j].text not in SPECS:
            tokens.append(self.tokens[j].text)
            j += 1
        if len(tokens) == 1 and not (n == 1 and _is_number(tokens[0]) and "." in tokens[0]):
            index = self.state()
            return [1.0 if i == index else 0.0 for i in range(n)]
        values = self.numbers(n, probabilities=True)
        if abs(sum(values) - 1.0) > TOLERANCE:
            raise self.fail(f"start probabilities sum to {sum(values)}", "GC-POMDP-004")
        return values

    # ------------------------------------------------------------ matrices
    def matrix(
        self, rows: int, cols: int, *, identity: bool, probabilities: bool
    ) -> list[list[float]]:
        word = self.peek()
        if word == "uniform" and probabilities:
            self.next()
            return [[1.0 / cols] * cols for _ in range(rows)]
        if word == "identity" and identity:
            self.next()
            return [[1.0 if i == j else 0.0 for j in range(cols)] for i in range(rows)]
        if word in ("uniform", "identity", "reset"):
            raise self.fail(f"{word!r} is not allowed here", "GC-POMDP-005")
        flat = self.numbers(rows * cols, probabilities)
        return [flat[r * cols : (r + 1) * cols] for r in range(rows)]


def _expand(index: int | None, size: int) -> range:
    return range(size) if index is None else range(index, index + 1)


def parse(
    text: str,
    *,
    max_states: int = DEFAULT_MAX_STATES,
    max_observations: int = DEFAULT_MAX_OBSERVATIONS,
) -> PomdpDocument:
    """Parse a ``.POMDP`` document; raises :class:`CassandraError` (or ``CassandraLimit``)."""
    lines = text.splitlines()
    header = sidecar.parse_header(lines, COMMENT)
    comments = [ln.strip()[1:].strip() for ln in lines if ln.strip().startswith(COMMENT)]
    p = _Parser(tokenize(text), max_states, max_observations)
    pre = p.preamble()
    n, k = p.sizes["states"], p.sizes["actions"]
    m = p.sizes.get("observations", 0)
    pomdp = "observations" in pre
    if k * n * max(n, m) > MAX_CELLS:
        raise CassandraLimit(
            "GC-POMDP-003", f"{k} x {n} x {max(n, m)} cells exceed the cap of {MAX_CELLS}"
        )
    start = p.start(n)
    t = [[[0.0] * n for _ in range(n)] for _ in range(k)]
    o = [[[0.0] * m for _ in range(n)] for _ in range(k)] if pomdp else None
    rewards: list[Reward] = []
    while p.peek() is not None:
        kind = p.next()
        if kind not in SPECS:
            raise p.fail(f"expected T:, O: or R:, found {kind!r}")
        p.expect(":")
        if kind == "T":
            _transition(p, t, n)
        elif kind == "O":
            if o is None:
                raise p.fail("O: in a file without observations (an MDP)", "GC-POMDP-005")
            _observation(p, o, n, m)
        else:
            rewards.extend(_reward(p, n, m, pomdp))
    for a in range(k):
        for s in range(n):
            total = sum(t[a][s])
            if abs(total - 1.0) > TOLERANCE:
                raise CassandraError(
                    "GC-POMDP-004", f"T row (action {a}, state {s}) sums to {total}, not 1"
                )
            if o is not None:
                total = sum(o[a][s])
                if abs(total - 1.0) > TOLERANCE:
                    raise CassandraError(
                        "GC-POMDP-004", f"O row (action {a}, end state {s}) sums to {total}, not 1"
                    )
    return PomdpDocument(
        n_states=n,
        n_actions=k,
        n_observations=m,
        transitions=t,
        observation_probs=o,
        discount=float(pre["discount"]),
        values=str(pre["values"]),
        states=p.names.get("states"),
        actions=p.names.get("actions"),
        observations=p.names.get("observations") if pomdp else None,
        start=start,
        rewards=rewards,
        header=header,
        comments=comments,
    )


def _transition(p: _Parser, t: list[list[list[float]]], n: int) -> None:
    a = p.reference("actions")
    if p.peek() != ":":
        matrix = p.matrix(n, n, identity=True, probabilities=True)
        for x in _expand(a, len(t)):
            for i in range(n):
                t[x][i] = list(matrix[i])
        return
    p.next()
    s = p.reference("states")
    if p.peek() == ":":
        p.next()
        e = p.reference("states")
        value = p.probability()
        for x in _expand(a, len(t)):
            for y in _expand(s, n):
                for z in _expand(e, n):
                    t[x][y][z] = value
        return
    row = p.matrix(1, n, identity=False, probabilities=True)[0]
    for x in _expand(a, len(t)):
        for y in _expand(s, n):
            t[x][y] = list(row)


def _observation(p: _Parser, o: list[list[list[float]]], n: int, m: int) -> None:
    a = p.reference("actions")
    if p.peek() != ":":
        matrix = p.matrix(n, m, identity=False, probabilities=True)
        for x in _expand(a, len(o)):
            for i in range(n):
                o[x][i] = list(matrix[i])
        return
    p.next()
    e = p.reference("states")
    if p.peek() == ":":
        p.next()
        obs = p.reference("observations")
        value = p.probability()
        for x in _expand(a, len(o)):
            for y in _expand(e, n):
                for z in _expand(obs, m):
                    o[x][y][z] = value
        return
    row = p.matrix(1, m, identity=False, probabilities=True)[0]
    for x in _expand(a, len(o)):
        for y in _expand(e, n):
            o[x][y] = list(row)


def _reward(p: _Parser, n: int, m: int, pomdp: bool) -> list[Reward]:
    a = p.reference("actions")
    if p.peek() != ":":
        if pomdp:
            raise p.fail(
                "R: <action> followed by a matrix is defined for MDP files only", "GC-POMDP-005"
            )
        matrix = p.matrix(n, n, identity=False, probabilities=False)
        return [Reward(a, s, e, None, matrix[s][e]) for s in range(n) for e in range(n)]
    p.next()
    s = p.reference("states")
    if p.peek() != ":":
        cols = m if pomdp else n
        matrix = p.matrix(n if pomdp else 1, cols, identity=False, probabilities=False)
        if pomdp:
            return [Reward(a, s, e, x, matrix[e][x]) for e in range(n) for x in range(m)]
        return [Reward(a, s, e, None, matrix[0][e]) for e in range(n)]
    p.next()
    e = p.reference("states")
    if p.peek() == ":":
        p.next()
        if pomdp:
            obs = p.reference("observations")
        else:  # pomdp-solve ignores observations in MDP rewards
            p.next()
            obs = None
        return [Reward(a, s, e, obs, p.number())]
    if not pomdp:
        return [Reward(a, s, e, None, p.number())]
    row = p.matrix(1, m, identity=False, probabilities=False)[0]
    return [Reward(a, s, e, x, row[x]) for x in range(m)]


# -------------------------------------------------------------------- writer
def _ref(index: int | None, names: Sequence[str] | None) -> str:
    if index is None:
        return "*"
    return names[index] if names else str(index)


def _rows(matrix: Sequence[Sequence[float]]) -> list[str]:
    return [" ".join(number(x) for x in row) for row in matrix]


def write(doc: PomdpDocument) -> str:
    """The document as ``.POMDP`` text: preamble, start, ``T``, ``O``, then ``R``."""
    out = [f"{COMMENT} {c}".rstrip() for c in doc.comments]

    def enumeration(key: str, names: Sequence[str] | None, count: int) -> str:
        return f"{key}: {' '.join(names) if names else count}"

    out += [
        f"discount: {number(doc.discount)}",
        f"values: {doc.values}",
        enumeration("states", doc.states, doc.n_states),
        enumeration("actions", doc.actions, doc.n_actions),
    ]
    if not doc.is_mdp:
        out.append(enumeration("observations", doc.observations, doc.n_observations))
    if doc.start is not None:
        if doc.is_mdp:
            point = [i for i, x in enumerate(doc.start) if x > 0]
            out.append(f"start: {_ref(point[0], doc.states)}")
        else:
            out.append("start: " + " ".join(number(x) for x in doc.start))
    for a in range(doc.n_actions):
        out += ["", f"T: {_ref(a, doc.actions)}", *_rows(doc.transitions[a])]
    if doc.observation_probs is not None:
        tables = doc.observation_probs
        if all(table == tables[0] for table in tables):
            out += ["", "O: *", *_rows(tables[0])]
        else:
            for a in range(doc.n_actions):
                out += ["", f"O: {_ref(a, doc.actions)}", *_rows(tables[a])]
    if doc.rewards:
        out.append("")
    for r in doc.rewards:
        parts = [
            _ref(r.action, doc.actions),
            _ref(r.start, doc.states),
            _ref(r.end, doc.states),
        ]
        if not doc.is_mdp:
            parts.append(_ref(r.observation, doc.observations))
        out.append(f"R: {' : '.join(parts)} {number(r.value)}")
    return "\n".join(out) + "\n"
