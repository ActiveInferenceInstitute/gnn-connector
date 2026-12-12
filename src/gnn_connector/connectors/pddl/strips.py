"""STRIPS domains and problems: read, ground and explore.

The subset read is ``:strips`` with ``:typing``: types, constants and
objects (typed lists), predicates, actions with typed parameters, a
precondition that is a conjunction of atoms, and an effect that is a
conjunction of atoms and negated atoms; a problem's ``:init`` atoms and a
conjunctive ``:goal``. Parameters are grounded over the objects of their type
(and its subtypes), within a cap. Anything else (``or``, ``not`` in
preconditions, quantifiers, conditional or numeric effects, durative actions,
derived predicates) is refused as unsupported, never approximated.
"""

from __future__ import annotations

import itertools
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass, field

from gnn_connector.connectors.pddl.sexpr import SExpr, SExprError, read_all

Atom = tuple[str, ...]
MAX_GROUND = 200_000
MAX_STATES = 4096
SUPPORTED = frozenset({":strips", ":typing"})


class StripsError(SExprError):
    pass


class StripsUnsupported(StripsError):
    """A valid construct outside the STRIPS subset (unsupported, not malformed)."""


@dataclass(frozen=True)
class Operator:
    name: str  # the ground action: name and arguments, space-separated
    pre: frozenset[Atom]
    add: frozenset[Atom]
    delete: frozenset[Atom]

    def applies(self, state: frozenset[Atom]) -> bool:
        return self.pre <= state

    def apply(self, state: frozenset[Atom]) -> frozenset[Atom]:
        return (state - self.delete) | self.add


@dataclass
class Domain:
    name: str
    requirements: list[str]
    types: dict[str, str]  # type -> parent
    constants: dict[str, str]  # object -> type
    predicates: list[Atom]  # declared (name, ?params...) in order
    actions: list[SExpr]


@dataclass
class Problem:
    name: str
    domain: str
    objects: dict[str, str]
    init: frozenset[Atom]
    goal: frozenset[Atom]


@dataclass
class Task:
    domain: Domain
    problem: Problem | None
    operators: list[Operator] = field(default_factory=list)
    lifted: bool = False


def _sections(expr: SExpr, kind: str) -> tuple[str, list[list[SExpr]]]:
    if not isinstance(expr, list) or len(expr) < 2 or expr[0] != "define":
        raise StripsError("GC-PDDL-001", f"expected (define ({kind} ...))")
    head = expr[1]
    if (
        not isinstance(head, list)
        or len(head) != 2
        or head[0] != kind
        or not isinstance(head[1], str)
    ):
        raise StripsError("GC-PDDL-001", f"expected ({kind} <name>) after define")
    body = []
    for item in expr[2:]:
        if not isinstance(item, list) or not item or not isinstance(item[0], str):
            raise StripsError("GC-PDDL-001", f"a {kind} section is not a keyword list")
        body.append(item)
    return head[1], body


def _typed(items: list[SExpr], what: str) -> dict[str, str]:
    """``a b - t c`` -> {a: t, b: t, c: object}."""
    out: dict[str, str] = {}
    pending: list[str] = []
    i = 0
    while i < len(items):
        item = items[i]
        if not isinstance(item, str):
            raise StripsError("GC-PDDL-001", f"{what}: a nested list in a typed list")
        if item == "-":
            if i + 1 >= len(items) or not isinstance(items[i + 1], str):
                raise StripsError("GC-PDDL-001", f"{what}: '-' without a type")
            for name in pending:
                out[name] = str(items[i + 1])
            pending, i = [], i + 2
            continue
        pending.append(item)
        i += 1
    for name in pending:
        out[name] = "object"
    return out


def parse_domain(expr: SExpr) -> Domain:
    name, body = _sections(expr, "domain")
    domain = Domain(name, [], {}, {}, [], [])
    for section in body:
        key = section[0]
        if key == ":requirements":
            domain.requirements = [str(x) for x in section[1:]]
            extra = sorted(set(domain.requirements) - SUPPORTED)
            if extra:
                raise StripsUnsupported("GC-PDDL-005", f"requirements {extra} are not read")
        elif key == ":types":
            domain.types = _typed(section[1:], "types")
        elif key == ":constants":
            domain.constants = _typed(section[1:], "constants")
        elif key == ":predicates":
            for atom in section[1:]:
                if (
                    not isinstance(atom, list)
                    or not atom
                    or not all(isinstance(x, str) for x in atom)
                ):
                    raise StripsError("GC-PDDL-001", "a predicate declaration is not a flat list")
                params = _typed(atom[1:], f"predicate {atom[0]}")
                domain.predicates.append((str(atom[0]), *params))
        elif key == ":action":
            domain.actions.append(section)
        else:
            raise StripsUnsupported("GC-PDDL-005", f"domain section {key} is not read")
    return domain


def parse_problem(expr: SExpr) -> Problem:
    name, body = _sections(expr, "problem")
    problem = Problem(name, "", {}, frozenset(), frozenset())
    for section in body:
        key = section[0]
        if key == ":domain" and len(section) == 2 and isinstance(section[1], str):
            problem.domain = section[1]
        elif key == ":objects":
            problem.objects = _typed(section[1:], "objects")
        elif key == ":init":
            problem.init = frozenset(_atom(x, "init") for x in section[1:])
        elif key == ":goal" and len(section) == 2:
            problem.goal = frozenset(_literals(section[1], "goal", negative=False)[0])
        elif key == ":requirements":
            continue
        else:
            raise StripsUnsupported("GC-PDDL-005", f"problem section {key} is not read")
    return problem


def _atom(expr: SExpr, where: str) -> Atom:
    keywords = ("and", "or", "not", "forall", "exists", "when", "imply", "=", "increase")
    if isinstance(expr, list) and expr and expr[0] in keywords:
        raise StripsUnsupported("GC-PDDL-005", f"{where}: {expr[0]} is not in the STRIPS subset")
    if not isinstance(expr, list) or not expr or not all(isinstance(x, str) for x in expr):
        raise StripsError("GC-PDDL-001", f"{where}: expected an atom, found {expr!r}"[:200])
    return tuple(str(x) for x in expr)


def _literals(expr: SExpr, where: str, *, negative: bool) -> tuple[list[Atom], list[Atom]]:
    """(positive, negative) atoms of a conjunction."""
    if isinstance(expr, list) and expr and expr[0] == "and":
        parts = expr[1:]
    elif isinstance(expr, list) and not expr:
        parts = []
    else:
        parts = [expr]
    pos: list[Atom] = []
    neg: list[Atom] = []
    for part in parts:
        if isinstance(part, list) and part and part[0] == "not" and len(part) == 2:
            if not negative:
                raise StripsUnsupported("GC-PDDL-005", f"{where}: negative literals are not read")
            neg.append(_atom(part[1], where))
        else:
            pos.append(_atom(part, where))
    return pos, neg


def _subtypes(types: dict[str, str], wanted: str) -> set[str]:
    out = {wanted}
    changed = True
    while changed:
        changed = False
        for child, parent in types.items():
            if parent in out and child not in out:
                out.add(child)
                changed = True
    return out


def ground(domain: Domain, problem: Problem | None, *, cap: int = MAX_GROUND) -> Task:
    objects = {**domain.constants, **(problem.objects if problem else {})}
    task = Task(domain, problem)
    for section in domain.actions:
        if len(section) < 2 or not isinstance(section[1], str):
            raise StripsError("GC-PDDL-001", "an action without a name")
        name = section[1]
        keys: dict[str, SExpr] = {}
        rest = section[2:]
        for i in range(0, len(rest) - 1, 2):
            key = rest[i]
            if not isinstance(key, str) or not key.startswith(":"):
                raise StripsError("GC-PDDL-001", f"action {name}: expected a keyword")
            keys[key] = rest[i + 1]
        if len(rest) % 2:
            raise StripsError("GC-PDDL-001", f"action {name}: a keyword without a value")
        unknown = set(keys) - {":parameters", ":precondition", ":effect"}
        if unknown:
            raise StripsUnsupported("GC-PDDL-005", f"action {name}: {sorted(unknown)} not read")
        raw = keys.get(":parameters", [])
        params = _typed(raw if isinstance(raw, list) else [], f"action {name}")
        pre, _ = _literals(keys.get(":precondition", []), f"{name} precondition", negative=False)
        add, delete = _literals(keys.get(":effect", []), f"{name} effect", negative=True)
        domains = []
        for kind in params.values():
            allowed = _subtypes(domain.types, kind)
            domains.append([o for o, t in objects.items() if t in allowed or kind == "object"])
        if params:
            task.lifted = True
        for values in itertools.product(*domains):
            if len(task.operators) >= cap:
                raise StripsUnsupported("GC-PDDL-003", f"more than {cap} ground actions")
            binding = dict(zip(params, values, strict=True))

            def sub(atom: Atom, binding: dict[str, str] = binding) -> Atom:
                return tuple(binding.get(x, x) for x in atom)

            label = " ".join([name, *values])
            task.operators.append(
                Operator(
                    label,
                    frozenset(map(sub, pre)),
                    frozenset(map(sub, add)),
                    frozenset(map(sub, delete)),
                )
            )
    return task


def read_task(text: str, problem_text: str | None = None) -> Task:
    """A domain, and a problem from the same text or from ``problem_text``."""
    exprs = read_all(text) + (read_all(problem_text) if problem_text else [])
    domains = [e for e in exprs if _kind(e) == "domain"]
    problems = [e for e in exprs if _kind(e) == "problem"]
    if len(domains) != 1 or len(problems) > 1 or len(exprs) != len(domains) + len(problems):
        raise StripsError(
            "GC-PDDL-001", "expected one domain definition and at most one problem definition"
        )
    domain = parse_domain(domains[0])
    problem = parse_problem(problems[0]) if problems else None
    if problem is not None and problem.domain and problem.domain != domain.name:
        raise StripsError(
            "GC-PDDL-002", f"the problem is for domain {problem.domain!r}, not {domain.name!r}"
        )
    return ground(domain, problem)


def _kind(expr: SExpr) -> str | None:
    if isinstance(expr, list) and len(expr) > 1 and isinstance(expr[1], list) and expr[1]:
        head = expr[1][0]
        return head if head in ("domain", "problem") else None
    return None


def explore(
    operators: Iterable[Operator], init: frozenset[Atom], *, max_states: int = MAX_STATES
) -> list[frozenset[Atom]]:
    """Reachable states in breadth-first order (operators in the given order)."""
    ops = list(operators)
    seen = {init: 0}
    order = [init]
    queue = deque([init])
    while queue:
        state = queue.popleft()
        for op in ops:
            if op.applies(state):
                nxt = op.apply(state)
                if nxt not in seen:
                    if len(seen) >= max_states:
                        raise StripsUnsupported(
                            "GC-PDDL-003", f"more than {max_states} reachable states"
                        )
                    seen[nxt] = len(order)
                    order.append(nxt)
                    queue.append(nxt)
    return order
