"""Reading small finite JANI networks: parse a safe subset and enumerate its states.

Supported (everything else is refused with :class:`NetworkError`, never
evaluated): ``dtmc`` and ``mdp`` models; global and automaton-local variables
of type ``bool`` or bounded ``int`` with literal or constant-expression
bounds; constants with values; automata with locations, initial locations
and edges (``action``, ``guard``, ``destinations`` with ``probability`` and
``assignments``); the ``system`` composition with ``syncs``; expressions over
numbers, booleans, variable and constant references and the operators
``+ - * / % min max = ≠ < ≤ > ≥ ∧ ∨ ¬ ⇒ ite``. Transient variables,
``transient-values``, ``rate``, ``time-progress``, ``input-enable``, functions
and properties are not part of the transition system and are reported.

Composition (JANI 1): an edge without ``action`` moves its automaton alone;
a sync vector moves its participating automata together (product of their
destinations) and is labelled by ``result``. A single-automaton network
without ``syncs`` lets labelled edges move alone (as the Momba toolkit and
the QVBS files assume). Expressions are evaluated exactly (``Fraction``); the
evaluator has a depth cap and no other operators.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

MAX_DEPTH = 64
MAX_STATES = 4096
MAX_VARIABLES = 64
Value = int | bool | Fraction
StateKey = tuple[tuple[int, ...], tuple[int, ...]]  # (locations, variable values)


class NetworkError(ValueError):
    """A JANI construct this reader does not support, or a malformed model."""


@dataclass(frozen=True)
class Variable:
    name: str
    lower: int
    upper: int
    initial: int | None
    boolean: bool = False
    owner: str | None = None  # automaton for a local variable


@dataclass(frozen=True)
class Destination:
    location: int
    probability: Any
    assignments: tuple[tuple[str, Any], ...]


@dataclass(frozen=True)
class Edge:
    location: int
    action: str | None
    guard: Any
    destinations: tuple[Destination, ...]


@dataclass
class Automaton:
    name: str
    locations: list[str]
    initial: list[int]
    edges: list[Edge] = field(default_factory=list)


@dataclass
class Network:
    model_type: str
    variables: list[Variable]
    constants: dict[str, Value]
    automata: list[Automaton]
    syncs: list[tuple[list[str | None], str | None]]
    restrict_initial: Any = None
    ignored: list[str] = field(default_factory=list)

    @property
    def names(self) -> list[str]:
        return [v.name for v in self.variables]


# ------------------------------------------------------------- expressions
_ARITH = {"+", "-", "*", "/", "%", "min", "max"}
_COMPARE = {"=", "≠", "<", "≤", ">", "≥"}
_BOOL = {"∧", "∨", "⇒"}


def evaluate(expr: Any, env: Mapping[str, Value], depth: int = 0) -> Value:
    """The exact value of a JANI expression (NetworkError for anything unsupported)."""
    if depth > MAX_DEPTH:
        raise NetworkError("expression nested too deeply")
    if isinstance(expr, bool):
        return expr
    if isinstance(expr, int):
        return expr
    if isinstance(expr, float):
        return Fraction(repr(expr))
    if isinstance(expr, str):
        if expr not in env:
            raise NetworkError(f"unknown identifier {expr!r}")
        return env[expr]
    if not isinstance(expr, dict) or "op" not in expr:
        raise NetworkError(f"unsupported expression {str(expr)[:60]!r}")
    op = expr["op"]
    if op == "ite":
        cond = evaluate(expr.get("if"), env, depth + 1)
        branch = expr.get("then") if _truth(cond) else expr.get("else")
        return evaluate(branch, env, depth + 1)
    if op == "¬":
        return not _truth(evaluate(expr.get("exp"), env, depth + 1))
    if op not in _ARITH | _COMPARE | _BOOL:
        raise NetworkError(f"unsupported operator {str(op)[:20]!r}")
    left = evaluate(expr.get("left"), env, depth + 1)
    if op == "∧" and not _truth(left):
        return False
    if op == "∨" and _truth(left):
        return True
    if op == "⇒" and not _truth(left):
        return True
    right = evaluate(expr.get("right"), env, depth + 1)
    if op in _BOOL:
        return _truth(right)
    if op in _COMPARE:
        a, b = _number(left), _number(right)
        return {
            "=": a == b,
            "≠": a != b,
            "<": a < b,
            "≤": a <= b,
            ">": a > b,
            "≥": a >= b,
        }[op]
    a, b = _number(left), _number(right)
    if op == "+":
        return _normal(a + b)
    if op == "-":
        return _normal(a - b)
    if op == "*":
        return _normal(a * b)
    if op == "min":
        return _normal(min(a, b))
    if op == "max":
        return _normal(max(a, b))
    if b == 0:
        raise NetworkError("division by zero")
    if op == "/":
        return _normal(Fraction(a) / Fraction(b))
    return _normal(a % b)


def _truth(value: Value) -> bool:
    if not isinstance(value, bool):
        raise NetworkError("a boolean was expected")
    return value


def _number(value: Value) -> Fraction:
    if isinstance(value, bool):
        raise NetworkError("a number was expected")
    return Fraction(value)


def _normal(value: Fraction) -> Value:
    return value.numerator if value.denominator == 1 else value


# ---------------------------------------------------------------- parsing
def _int(value: Value, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise NetworkError(f"{what} is not an integer")
    return value


def _variable(item: Any, env: Mapping[str, Value], owner: str | None) -> Variable:
    if not isinstance(item, dict) or not isinstance(item.get("name"), str):
        raise NetworkError("a variable declaration needs a name")
    name = item["name"]
    if item.get("transient"):
        raise NetworkError(f"transient variable {name}")
    kind = item.get("type")
    initial = item.get("initial-value")
    if kind == "bool":
        value = None if initial is None else evaluate(initial, env)
        if value is not None and not isinstance(value, bool):
            raise NetworkError(f"initial value of {name} is not a boolean")
        return Variable(name, 0, 1, None if value is None else int(value), True, owner)
    if not isinstance(kind, dict) or kind.get("kind") != "bounded" or kind.get("base") != "int":
        raise NetworkError(f"variable {name}: only bool and bounded int variables are supported")
    lower = _int(evaluate(kind.get("lower-bound"), env), f"lower bound of {name}")
    upper = _int(evaluate(kind.get("upper-bound"), env), f"upper bound of {name}")
    if upper < lower or upper - lower >= MAX_STATES:
        raise NetworkError(f"variable {name} has an empty or too large range")
    start = None if initial is None else _int(evaluate(initial, env), f"initial value of {name}")
    return Variable(name, lower, upper, start, False, owner)


def parse_network(data: Any) -> Network:
    """The supported subset of a JANI model (NetworkError otherwise)."""
    if not isinstance(data, dict):
        raise NetworkError("a JANI model is a JSON object")
    if data.get("jani-version") != 1:
        raise NetworkError("only jani-version 1 is supported")
    model_type = data.get("type")
    if model_type not in ("dtmc", "mdp"):
        raise NetworkError(f"model type {model_type!r} is not supported (dtmc, mdp)")
    ignored = [key for key in ("properties",) if data.get(key)]
    constants: dict[str, Value] = {}
    for item in data.get("constants") or []:
        if not isinstance(item, dict) or "value" not in item:
            raise NetworkError("constants without a value are not supported")
        constants[str(item.get("name"))] = evaluate(item["value"], constants)
    variables = [_variable(v, constants, None) for v in data.get("variables") or []]
    automata: list[Automaton] = []
    for raw in data.get("automata") or []:
        if not isinstance(raw, dict):
            raise NetworkError("an automaton is a JSON object")
        name = str(raw.get("name"))
        variables += [_variable(v, constants, name) for v in raw.get("variables") or []]
        locations = [str(loc.get("name")) for loc in raw.get("locations") or []]
        for loc in raw.get("locations") or []:
            if loc.get("transient-values") or loc.get("time-progress"):
                ignored.append(f"{name}: location annotations")
        index = {loc: i for i, loc in enumerate(locations)}
        try:
            initial = [index[str(loc)] for loc in raw.get("initial-locations") or []]
            edges = []
            for edge in raw.get("edges") or []:
                if edge.get("rate") is not None:
                    raise NetworkError(f"{name}: rates are not supported")
                destinations = tuple(
                    Destination(
                        index[str(d.get("location"))],
                        (d.get("probability") or {}).get("exp", 1),
                        tuple(
                            (str(a.get("ref")), a.get("value")) for a in d.get("assignments") or []
                        ),
                    )
                    for d in edge.get("destinations") or []
                )
                if not destinations:
                    raise NetworkError(f"{name}: an edge without destinations")
                action = edge.get("action")
                edges.append(
                    Edge(
                        index[str(edge.get("location"))],
                        str(action) if action is not None else None,
                        (edge.get("guard") or {}).get("exp", True),
                        destinations,
                    )
                )
        except (KeyError, AttributeError, TypeError) as exc:
            raise NetworkError(f"automaton {name}: malformed ({exc})") from exc
        if len(initial) != 1:
            raise NetworkError(f"automaton {name}: exactly one initial location is supported")
        automata.append(Automaton(name, locations, initial, edges))
    if not automata:
        raise NetworkError("the model has no automata")
    if len(variables) > MAX_VARIABLES:
        raise NetworkError(f"more than {MAX_VARIABLES} variables")
    if len({v.name for v in variables}) != len(variables):
        raise NetworkError("variable names must be unique (local shadowing is not supported)")
    system = data.get("system") or {}
    by_name = {a.name: a for a in automata}
    elements = [str(e.get("automaton")) for e in system.get("elements") or []]
    if any(e.get("input-enable") for e in system.get("elements") or []):
        raise NetworkError("input-enable is not supported")
    if sorted(elements) != sorted(by_name) or len(set(elements)) != len(elements):
        raise NetworkError("system elements must name every automaton exactly once")
    ordered = [by_name[name] for name in elements]
    syncs = []
    for sync in system.get("syncs") or []:
        vector = sync.get("synchronise")
        if not isinstance(vector, list) or len(vector) != len(ordered):
            raise NetworkError("a sync vector must have one entry per element")
        result = sync.get("result")
        syncs.append(([None if a is None else str(a) for a in vector], result))
    return Network(
        model_type,
        variables,
        constants,
        ordered,
        syncs,
        (data.get("restrict-initial") or {}).get("exp"),
        ignored,
    )


# -------------------------------------------------------------- semantics
@dataclass
class Explored:
    """Reachable states, the initial ones, and per-state choices by action label."""

    states: list[StateKey]
    initial: list[StateKey]
    choices: dict[StateKey, dict[str | None, list[dict[StateKey, Fraction]]]]

    def values(self, state: StateKey, network: Network) -> dict[str, int]:
        return dict(zip(network.names, state[1], strict=True))


def _env(network: Network, values: tuple[int, ...]) -> dict[str, Value]:
    env: dict[str, Value] = dict(network.constants)
    for var, value in zip(network.variables, values, strict=True):
        env[var.name] = bool(value) if var.boolean else value
    return env


def initial_states(network: Network) -> list[StateKey]:
    locations = tuple(a.initial[0] for a in network.automata)
    choices: list[list[int]] = []
    for var in network.variables:
        if var.initial is not None:
            choices.append([var.initial])
        else:
            choices.append(list(range(var.lower, var.upper + 1)))
    out: list[StateKey] = []
    combos: list[tuple[int, ...]] = [()]
    for values in choices:
        combos = [(*prefix, v) for prefix in combos for v in values]
        if len(combos) > MAX_STATES:
            raise NetworkError(f"more than {MAX_STATES} initial states")
    for combo in combos:
        if network.restrict_initial is None or _truth(
            evaluate(network.restrict_initial, _env(network, combo))
        ):
            out.append((locations, combo))
    return out


def _apply(
    network: Network, state: StateKey, moves: list[tuple[int, Destination]]
) -> tuple[Fraction, StateKey]:
    env = _env(network, state[1])
    locations = list(state[0])
    values = list(state[1])
    position = {v.name: i for i, v in enumerate(network.variables)}
    probability = Fraction(1)
    written: set[str] = set()
    for automaton, dest in moves:
        p = evaluate(dest.probability, env)
        if isinstance(p, bool) or not 0 <= Fraction(p) <= 1:
            raise NetworkError("a destination probability is not in [0, 1]")
        probability *= Fraction(p)
        locations[automaton] = dest.location
        for ref, expr in dest.assignments:
            if ref not in position:
                raise NetworkError(f"assignment to unknown variable {ref!r}")
            if ref in written:
                raise NetworkError(f"variable {ref} assigned twice in one step")
            written.add(ref)
            var = network.variables[position[ref]]
            value = evaluate(expr, env)
            number = int(value) if isinstance(value, bool) else value
            if isinstance(number, Fraction) or not var.lower <= number <= var.upper:
                raise NetworkError(f"{ref} := {value} leaves its range")
            values[position[ref]] = number
    return probability, (tuple(locations), tuple(values))


def _enabled(network: Network, state: StateKey, automaton: int, action: str | None) -> list[Edge]:
    env = _env(network, state[1])
    location = state[0][automaton]
    return [
        e
        for e in network.automata[automaton].edges
        if e.location == location and e.action == action and _truth(evaluate(e.guard, env))
    ]


def _combine(
    network: Network, state: StateKey, parts: list[tuple[int, Edge]]
) -> dict[StateKey, Fraction]:
    out: dict[StateKey, Fraction] = {}
    combos: list[list[tuple[int, Destination]]] = [[]]
    for automaton, edge in parts:
        combos = [[*c, (automaton, d)] for c in combos for d in edge.destinations]
    for combo in combos:
        p, nxt = _apply(network, state, combo)
        if p:
            out[nxt] = out.get(nxt, Fraction(0)) + p
    total = sum(out.values(), Fraction(0))
    if total != 1:
        raise NetworkError(f"probabilities of one choice sum to {total}, not 1")
    return out


def choices(network: Network, state: StateKey) -> dict[str | None, list[dict[StateKey, Fraction]]]:
    out: dict[str | None, list[dict[StateKey, Fraction]]] = {}
    single = len(network.automata) == 1 and not network.syncs
    for i, automaton in enumerate(network.automata):
        actions = {e.action for e in automaton.edges if e.action is None or single}
        for action in sorted(actions, key=lambda a: "" if a is None else a):
            for edge in _enabled(network, state, i, action):
                out.setdefault(action, []).append(_combine(network, state, [(i, edge)]))
    for vector, result in network.syncs:
        options: list[list[tuple[int, Edge]]] = [[]]
        for i, action in enumerate(vector):
            if action is None:
                continue
            enabled = _enabled(network, state, i, action)
            options = [[*o, (i, e)] for o in options for e in enabled]
        for parts in options:
            if parts:
                out.setdefault(result, []).append(_combine(network, state, parts))
    return out


def explore(network: Network, start: list[StateKey] | None = None) -> Explored:
    """Every state reachable from the initial ones (or from ``start``), capped."""
    initial = start if start is not None else initial_states(network)
    seen = set(initial)
    queue = deque(sorted(seen))
    table: dict[StateKey, dict[str | None, list[dict[StateKey, Fraction]]]] = {}
    while queue:
        state = queue.popleft()
        table[state] = choices(network, state)
        for options in table[state].values():
            for dist in options:
                for nxt in dist:
                    if nxt not in seen:
                        seen.add(nxt)
                        if len(seen) > MAX_STATES:
                            raise NetworkError(f"more than {MAX_STATES} reachable states")
                        queue.append(nxt)
    return Explored(sorted(seen), sorted(initial), table)
