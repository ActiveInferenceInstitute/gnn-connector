"""Ground an RDDL instance and read its exact factored model.

What a grounded instance becomes (``rddl.ippc`` import):

* every grounded state fluent (bool or enum range) is a state variable; fluents
  whose CPFs read each other are merged into one factor (the connected
  components of the CPF dependency graph, ``LOSS-RDDL-MERGED-FACTORS``), so
  ``B_f[s'_f, s_f, a_g]`` is exact: RDDL's CPFs are independent given the
  current state and action;
* the legal joint actions (``max-nondef-actions`` and the action-only
  preconditions) are grouped by the factors that read them; groups that the
  concurrency bound couples are one control group;
* each grounded observation fluent is a modality whose ``A`` reads the next
  state of the factors it names; an MDP (no observation fluent) observes every
  factor through an identity ``A`` (``LOSS-RDDL-FULLY-OBSERVED``);
* the instance's ``init-state`` (over the defaults) is ``D`` as a point mass;
* reward terms that read one factor's current state become ``C`` of its
  identity modality (MDPs only; reward as log-preference); every other term
  is reported.

Evaluation is exact: probabilities are :class:`fractions.Fraction` (decimal
literals are exact), and an expression evaluates to the distribution of its
value (each random subexpression an independent draw, as in RDDL), with the
short-circuit of ``^``, ``|``, ``=>``, ``if`` and ``switch``. Dependencies are
read syntactically with the non-fluents known, so a branch that the instance's
non-fluents switch off adds no dependency. Constructs pyRDDLGym 2.7 rejects
(an enum ``KronDelta``, a ``Discrete`` that does not list every value, a
``switch`` over a non-variable) are errors here too.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

from gnn_connector.cir.factor import ControlGroup, Factor, FactoredModel, Modality, joint, ravel
from gnn_connector.cir.naming import identifier, tensor_name, unique
from gnn_connector.connectors.rddl import syntax as ast
from gnn_connector.connectors.rddl.syntax import RddlError, RddlLimit, RddlUnsupported
from gnn_connector.core.loss import LossItem, LossSeverity

Value = bool | int | Fraction | str
Dist = dict[Any, Fraction]
Key = tuple[str, tuple[str, ...]]
ONE = Fraction(1)
TOLERANCE = Fraction(1, 10**5)  # numpy.allclose(sum, 1): rtol 1e-5 (atol 1e-8 is below it)
DEFAULT_MAX_STATES = 4096
MAX_OBJECTS = 4096
MAX_SUPPORT = 65_536
MAX_JOINT_ACTIONS = 4096


class Unread(Exception):
    """An expression read a fluent the environment does not provide."""

    def __init__(self, key: Key, table: str) -> None:
        super().__init__(f"{table} {key}")
        self.key = key
        self.table = table


# ------------------------------------------------------------------ grounded model
@dataclass(frozen=True)
class Fluent:
    name: str
    args: tuple[str, ...]
    kind: str  # state | action | observ
    values: tuple[Value, ...]
    default: Value

    @property
    def key(self) -> Key:
        return (self.name, self.args)

    @property
    def label(self) -> str:
        return f"{self.name}({','.join(self.args)})" if self.args else self.name

    @property
    def grounded(self) -> str:
        """pyRDDLGym's name for the grounded fluent (``name___a__b``)."""
        return f"{self.name}___{'__'.join(self.args)}" if self.args else self.name

    def value_labels(self) -> tuple[str, ...]:
        return tuple(_text(v) for v in self.values)

    def index(self, value: Value) -> int:
        for i, v in enumerate(self.values):
            if type(v) is type(value) and v == value:
                return i
        raise RddlError(f"{self.label}: {_text(value)!r} is not one of its values")


@dataclass
class Instance:
    """A domain with its non-fluents and instance: objects, fluents, values, CPFs."""

    domain: ast.Domain
    instance: ast.Instance
    non_fluents: ast.NonFluents | None
    objects: dict[str, list[str]]  # object and enum types -> names
    object_type: dict[str, str]
    constants: dict[Key, Value]  # non-fluent values
    states: list[Fluent]
    actions: list[Fluent]
    observations: list[Fluent]
    init: dict[Key, Value]

    def cpf(self, fluent: Fluent) -> tuple[tuple[str, ...], Any]:
        name = fluent.name + ("'" if fluent.kind == "state" else "")
        found = self.domain.cpfs.get(name)
        if found is None:
            raise RddlError(f"no CPF for {name}")
        variables, body, line = found
        if len(variables) != len(fluent.args):
            raise RddlError(f"CPF {name} has {len(variables)} parameters", line)
        return variables, body


def _text(value: Value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def ground(doc: ast.Document, instance_name: str | None = None) -> Instance:
    """Pick the instance, its domain and non-fluents, and ground every fluent."""
    if not doc.instances:
        raise RddlError("the document has no instance block (load domain and instance together)")
    if instance_name:
        chosen = [i for i in doc.instances if i.name == instance_name]
        if not chosen:
            raise RddlError(f"no instance named {instance_name}")
        inst = chosen[0]
    elif len(doc.instances) > 1:
        names = ", ".join(i.name for i in doc.instances)
        raise RddlUnsupported(f"several instances ({names}): name one with the option instance")
    else:
        inst = doc.instances[0]
    domains = [d for d in doc.domains if inst.domain in (None, d.name)]
    if len(domains) != 1:
        raise RddlError(f"instance {inst.name} needs exactly one domain {inst.domain or ''}")
    dom = domains[0]
    nfs = [n for n in doc.non_fluents if n.name == inst.non_fluents]
    if inst.non_fluents and not nfs:
        raise RddlError(f"no non-fluents block named {inst.non_fluents}")
    nf = nfs[0] if nfs else None
    for decl in dom.pvariables.values():
        if decl.kind in ("interm", "derived"):
            raise RddlUnsupported(f"{decl.kind}-fluent {decl.name}", decl.line)
    objects: dict[str, list[str]] = {}
    object_type: dict[str, str] = {}
    declared = {**{t: [] for t in dom.object_types}, **dom.enums}
    sources: list[dict[str, list[str]]] = [dict(dom.enums), nf.objects if nf else {}]
    for source in [*sources, inst.objects]:
        for typ, members in source.items():
            if typ not in declared:
                raise RddlError(f"objects of an undeclared type {typ}")
            for name in members:
                if object_type.get(name, typ) != typ:
                    raise RddlError(f"types {object_type[name]} and {typ} share the object {name}")
                if name not in object_type:
                    object_type[name] = typ
                    objects.setdefault(typ, []).append(name)
    for typ in declared:
        objects.setdefault(typ, [])
    if len(object_type) > MAX_OBJECTS:
        raise RddlLimit(f"more than {MAX_OBJECTS} objects")
    constants: dict[Key, Value] = {}
    fluents: dict[str, list[Fluent]] = {"state": [], "action": [], "observ": []}
    default: Value
    for decl in dom.pvariables.values():
        for typ in decl.params:
            if typ not in objects:
                raise RddlError(f"{decl.name}: unknown parameter type {typ}", decl.line)
        groundings = list(itertools.product(*(objects[t] for t in decl.params)))
        if decl.kind == "non-fluent":
            default = _cast(decl.range, decl.default, objects, f"{decl.name} default", decl.line)
            for args in groundings:
                constants[(decl.name, args)] = default
            continue
        values = _values(decl, objects)
        if decl.kind == "observ":
            default = values[0]
        else:
            if decl.default is None:
                raise RddlError(f"{decl.name} has no default", decl.line)
            default = _cast(decl.range, decl.default, objects, f"{decl.name} default", decl.line)
        for args in groundings:
            fluents[decl.kind].append(Fluent(decl.name, args, decl.kind, values, default))
    for item in nf.values if nf else []:
        decl = _declared(dom, item, "non-fluent")
        key = (item.name, _args(item, decl, objects))
        constants[key] = _cast(decl.range, item.value, objects, item.name, item.line)
    init: dict[Key, Value] = {f.key: f.default for f in fluents["state"]}
    for item in inst.init:
        decl = _declared(dom, item, "state")
        key = (item.name, _args(item, decl, objects))
        init[key] = _cast(decl.range, item.value, objects, item.name, item.line)
    return Instance(
        dom,
        inst,
        nf,
        objects,
        object_type,
        constants,
        fluents["state"],
        fluents["action"],
        fluents["observ"],
        init,
    )


def _declared(dom: ast.Domain, item: ast.Assignment, kind: str) -> ast.PVarDecl:
    decl = dom.pvariables.get(item.name)
    if decl is None or decl.kind != kind:
        raise RddlError(f"{item.name} is not a {kind} variable", item.line)
    return decl


def _args(
    item: ast.Assignment, decl: ast.PVarDecl, objects: dict[str, list[str]]
) -> tuple[str, ...]:
    if len(item.args) != len(decl.params):
        raise RddlError(f"{item.name} takes {len(decl.params)} argument(s)", item.line)
    for arg, typ in zip(item.args, decl.params, strict=True):
        if arg not in objects[typ]:
            raise RddlError(f"{item.name}: {arg} is not an object of type {typ}", item.line)
    return item.args


def _values(decl: ast.PVarDecl, objects: dict[str, list[str]]) -> tuple[Value, ...]:
    if decl.range == "bool":
        return (False, True)
    if decl.range in ("int", "real"):
        raise RddlUnsupported(
            f"{decl.kind} fluent {decl.name} of range {decl.range} (only bool and enum ranges "
            "have a finite tabular form)",
            decl.line,
        )
    if decl.range not in objects:
        raise RddlError(f"{decl.name}: unknown range {decl.range}", decl.line)
    values = tuple(objects[decl.range])
    if not values:
        raise RddlError(f"{decl.name}: type {decl.range} has no values", decl.line)
    return values


def _cast(prange: str, value: Any, objects: Mapping[str, list[str]], what: str, line: int) -> Value:
    if value is None:
        raise RddlError(f"{what}: no value", line)
    if prange == "bool":
        if isinstance(value, bool):
            return value
    elif prange == "int":
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    elif prange == "real":
        if isinstance(value, (int, Fraction)) and not isinstance(value, bool):
            return Fraction(value)
    elif isinstance(value, str) and value in objects.get(prange, []):
        return value
    raise RddlError(f"{what}: {value!r} is not a {prange}", line)


# ------------------------------------------------------------------ evaluation
@dataclass
class Env:
    state: Mapping[Key, Value] | None = None
    action: Mapping[Key, Value] | None = None
    nxt: Mapping[Key, Value] | None = None
    bind: dict[str, str] = field(default_factory=dict)

    def bound(self, extra: Mapping[str, str]) -> Env:
        return Env(self.state, self.action, self.nxt, {**self.bind, **extra})


def _add(out: Dist, value: Any, p: Fraction) -> None:
    if p:
        out[value] = out.get(value, Fraction(0)) + p


def _number(value: Any) -> int | Fraction:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, Fraction)):
        return value
    raise RddlError(f"{value!r} (an object) in arithmetic")


def _truth(value: Any) -> bool:
    if isinstance(value, str):
        raise RddlError(f"{value!r} (an object) in a logical expression")
    return bool(value)


class Evaluator:
    """Exact distributions of RDDL expressions over one grounded instance."""

    def __init__(self, inst: Instance, max_support: int = MAX_SUPPORT) -> None:
        self.inst = inst
        self.max_support = max_support
        self.pvars = inst.domain.pvariables

    # -- public
    def ev(self, e: Any, env: Env) -> Dist:
        out = self._ev(e, env)
        if len(out) > self.max_support:
            raise RddlLimit(f"an expression has more than {self.max_support} outcomes")
        return out

    def static(self, e: Any, env: Env) -> Any | None:
        """The value of ``e`` from constants and non-fluents alone (None if it reads more)."""
        try:
            found = self.ev(e, Env(bind=env.bind))
        except Unread:
            return None
        return next(iter(found)) if len(found) == 1 else None

    def refs(self, e: Any, env: Env) -> set[tuple[str, Key]]:
        """Fluents ``e`` may read: (``state`` | ``next`` | ``action`` | ``observ``, key)."""
        if isinstance(e, ast.PVar):
            out: set[tuple[str, Key]] = set()
            for arg in e.args:
                if isinstance(arg, ast.PVar) and arg.name in self.pvars:
                    out |= self.refs(arg, env)
            decl = self.pvars.get(e.name)
            if decl is None or decl.kind == "non-fluent":
                return out
            key = (e.name, tuple(self.term(a, env) for a in e.args))
            table = {"state": "next" if e.primed else "state"}.get(decl.kind, decl.kind)
            return out | {(table, key)}
        if isinstance(e, ast.Binary) and e.op in ("^", "|", "=>"):
            left = self.static(e.left, env)
            if left is not None:
                held = _truth(left)
                if (e.op in ("^", "=>") and not held) or (e.op == "|" and held):
                    return set()
                return self.refs(e.right, env)
            return self.refs(e.left, env) | self.refs(e.right, env)
        if isinstance(e, ast.If):
            cond = self.static(e.cond, env)
            if cond is not None:
                return self.refs(e.then if _truth(cond) else e.other, env)
            return self.refs(e.cond, env) | self.refs(e.then, env) | self.refs(e.other, env)
        if isinstance(e, ast.Switch):
            subject = self.static(e.subject, env)
            if subject is not None:
                return self.refs(self._case(e, subject, env), env)
            out = self.refs(e.subject, env)
            for _, value in e.cases:
                out |= self.refs(value, env)
            return out | (self.refs(e.default, env) if e.default is not None else set())
        if isinstance(e, ast.Quant):
            out = set()
            for extra in self.bindings(e.variables):
                out |= self.refs(e.body, env.bound(extra))
            return out
        out = set()
        for child in _children(e):
            out |= self.refs(child, env)
        return out

    def bindings(self, variables: Sequence[tuple[str, str]]) -> list[dict[str, str]]:
        pools = []
        for _, typ in variables:
            if typ not in self.inst.objects:
                raise RddlError(f"unknown type {typ} in a quantifier")
            pools.append(self.inst.objects[typ])
        if math.prod(len(p) for p in pools) > MAX_OBJECTS:
            raise RddlLimit(f"a quantifier ranges over more than {MAX_OBJECTS} bindings")
        names = [v for v, _ in variables]
        return [dict(zip(names, combo, strict=True)) for combo in itertools.product(*pools)]

    def term(self, e: Any, env: Env) -> str:
        if isinstance(e, ast.Var):
            if e.name not in env.bind:
                raise RddlError(f"unbound variable {e.name}")
            return env.bind[e.name]
        if isinstance(e, ast.Enum):
            return e.name
        if isinstance(e, ast.PVar) and e.bare and e.name not in self.pvars:
            if e.name not in self.inst.object_type:
                raise RddlError(f"unknown name {e.name}")
            return e.name
        found = self.ev(e, env)
        value = next(iter(found)) if len(found) == 1 else None
        if not isinstance(value, str):
            raise RddlUnsupported("a fluent argument that is not a fixed object")
        return value

    # -- evaluation
    def _ev(self, e: Any, env: Env) -> Dist:
        if isinstance(e, ast.Const):
            return {e.value: ONE}
        if isinstance(e, ast.Enum):
            if e.name not in self.inst.object_type:
                raise RddlError(f"unknown value @{e.name}")
            return {e.name: ONE}
        if isinstance(e, ast.Var):
            return {self.term(e, env): ONE}
        if isinstance(e, ast.PVar):
            return self._pvar(e, env)
        if isinstance(e, ast.Unary):
            arg = self.ev(e.arg, env)
            if e.op == "~":
                return _lift1(arg, lambda v: not _truth(v))
            return _lift1(arg, lambda v: -_number(v))
        if isinstance(e, ast.Binary):
            if e.op in ("^", "|", "=>", "<=>"):
                return self._logical(e, env)
            return self._lift2(self.ev(e.left, env), self.ev(e.right, env), _OPERATORS[e.op])
        if isinstance(e, ast.Quant):
            return self._quant(e, env)
        if isinstance(e, ast.If):
            cond = self.ev(e.cond, env)
            branches: dict[bool, Dist] = {}
            out: Dist = {}
            for value, p in cond.items():
                held = _truth(value)
                if held not in branches:
                    branches[held] = self.ev(e.then if held else e.other, env)
                for x, q in branches[held].items():
                    _add(out, x, p * q)
            return out
        if isinstance(e, ast.Switch):
            if not isinstance(e.subject, ast.PVar) or e.subject.name not in self.pvars:
                raise RddlError("a switch predicate must be a variable (pyRDDLGym 2.7)")
            subject = self.ev(e.subject, env)
            out = {}
            for value, p in subject.items():
                for x, q in self.ev(self._case(e, value, env), env).items():
                    _add(out, x, p * q)
            return out
        if isinstance(e, ast.Random):
            return self._random(e, env)
        if isinstance(e, ast.Func):
            return self._func(e, env)
        if isinstance(e, ast.Unsupported):
            raise RddlUnsupported(e.construct, e.line)
        raise RddlError(f"cannot evaluate {type(e).__name__}")  # pragma: no cover

    def _case(self, e: ast.Switch, value: Any, env: Env) -> Any:
        for term, expr in e.cases:
            if self.term(term, env) == value:
                return expr
        if e.default is None:
            raise RddlError(f"switch has no case for {_text(value)} and no default")
        return e.default

    def _pvar(self, e: ast.PVar, env: Env) -> Dist:
        decl = self.pvars.get(e.name)
        if decl is None:
            if e.bare and not e.primed and e.name in self.inst.object_type:
                return {e.name: ONE}
            raise RddlError(f"unknown variable {e.name}")
        if len(e.args) != len(decl.params):
            raise RddlError(f"{e.name} takes {len(decl.params)} argument(s)")
        args = tuple(self.term(a, env) for a in e.args)
        for arg, typ in zip(args, decl.params, strict=True):
            if arg not in self.inst.objects.get(typ, ()):
                raise RddlError(f"{e.name}: {arg} is not an object of type {typ}")
        key = (e.name, args)
        if decl.kind == "non-fluent":
            if e.primed:
                raise RddlError(f"{e.name} is a non-fluent and has no next value")
            return {self.inst.constants[key]: ONE}
        if decl.kind == "observ":
            raise RddlUnsupported(f"observation fluent {e.name} read inside an expression")
        if decl.kind == "action" and e.primed:
            raise RddlError(f"action fluent {e.name} has no next value")
        if decl.kind == "action":
            table, where = env.action, "action"
        elif e.primed:
            table, where = env.nxt, "next"
        else:
            table, where = env.state, "state"
        if table is None or key not in table:
            raise Unread(key, where)
        return {table[key]: ONE}

    def _logical(self, e: ast.Binary, env: Env) -> Dist:
        left = self.ev(e.left, env)
        right: Dist | None = None
        out: Dist = {}
        for value, p in left.items():
            held = _truth(value)
            if (e.op in ("^", "=>") and not held) or (e.op == "|" and held):
                _add(out, e.op != "^", p)
                continue
            if right is None:
                right = self.ev(e.right, env)
            for other, q in right.items():
                second = _truth(other)
                _add(out, (held == second) if e.op == "<=>" else second, p * q)
        return out

    def _lift2(self, left: Dist, right: Dist, op: Any) -> Dist:
        if len(left) * len(right) > self.max_support:
            raise RddlLimit(f"an expression has more than {self.max_support} outcomes")
        out: Dist = {}
        for x, p in left.items():
            for y, q in right.items():
                _add(out, op(x, y), p * q)
        return out

    def _quant(self, e: ast.Quant, env: Env) -> Dist:
        bindings = self.bindings(e.variables)
        if e.op in ("forall", "exists"):
            acc: Dist = {e.op == "forall": ONE}
            for extra in bindings:
                stop = e.op == "exists"
                if set(acc) == {stop}:
                    break
                body = self.ev(e.body, env.bound(extra))
                acc = self._lift2(
                    acc,
                    body,
                    (lambda a, b: a and _truth(b))
                    if e.op == "forall"
                    else (lambda a, b: a or _truth(b)),
                )
            return acc
        if not bindings:
            if e.op in ("minimum", "maximum"):
                raise RddlError(f"{e.op} over an empty set")
            return {0 if e.op != "prod" else 1: ONE}
        op = {
            "sum": lambda a, b: _number(a) + _number(b),
            "avg": lambda a, b: _number(a) + _number(b),
            "prod": lambda a, b: _number(a) * _number(b),
            "minimum": lambda a, b: min(_number(a), _number(b)),
            "maximum": lambda a, b: max(_number(a), _number(b)),
        }[e.op]
        values = _lift1(self.ev(e.body, env.bound(bindings[0])), _number)
        for extra in bindings[1:]:
            values = self._lift2(values, self.ev(e.body, env.bound(extra)), op)
        if e.op == "avg":
            values = _lift1(values, lambda v: Fraction(v) / len(bindings))
        return values

    def _random(self, e: ast.Random, env: Env) -> Dist:
        if e.kind == "KronDelta":
            arg = self.ev(e.args[0], env)
            if any(isinstance(v, (str, Fraction)) for v in arg):
                raise RddlError("KronDelta needs a bool or int value (pyRDDLGym 2.7)")
            return arg
        if e.kind == "Bernoulli":
            out: Dist = {}
            for value, w in self.ev(e.args[0], env).items():
                p = Fraction(_number(value))
                if not 0 <= p <= 1:
                    raise RddlError(f"Bernoulli probability {p} outside [0, 1]")
                _add(out, True, w * p)
                _add(out, False, w * (1 - p))
            return out
        typ = e.type or ""
        if typ not in self.inst.domain.enums:
            raise RddlError(f"{e.kind}: {typ} is not an enumerated type")
        values = self.inst.objects[typ]
        listed = [name for name, _ in e.cases]
        if len(set(listed)) != len(listed) or sorted(listed) != sorted(values):
            raise RddlError(f"{e.kind}({typ}, ...) must list each value of {typ} once")
        cases = [(name, self.ev(expr, env)) for name, expr in e.cases]
        if math.prod(len(d) for _, d in cases) > self.max_support:
            raise RddlLimit(f"{e.kind} parameters have more than {self.max_support} outcomes")
        out = {}
        for combo in itertools.product(*(list(d.items()) for _, d in cases)):
            weight = math.prod((w for _, w in combo), start=ONE)
            probs = [Fraction(_number(v)) for v, _ in combo]
            if any(p < 0 for p in probs):
                raise RddlError(f"{e.kind}: a negative probability")
            total = sum(probs, Fraction(0))
            if e.kind == "UnnormDiscrete":
                if total <= 0:
                    raise RddlError("UnnormDiscrete weights sum to zero")
                probs = [p / total for p in probs]
            elif abs(total - 1) > TOLERANCE:
                raise RddlError(f"Discrete probabilities sum to {float(total)}, not 1")
            for (name, _), p in zip(cases, probs, strict=True):
                _add(out, name, weight * p)
        return out

    def _func(self, e: ast.Func, env: Env) -> Dist:
        unary = {
            "abs": lambda x: abs(_number(x)),
            "sgn": lambda x: (_number(x) > 0) - (_number(x) < 0),
            "floor": lambda x: math.floor(_number(x)),
            "ceil": lambda x: math.ceil(_number(x)),
            "round": lambda x: round(_number(x)),
        }
        binary = {
            "min": lambda x, y: min(_number(x), _number(y)),
            "max": lambda x, y: max(_number(x), _number(y)),
            "div": lambda x, y: _number(x) // _divisor(y),
            "mod": lambda x, y: _number(x) % _divisor(y),
            "pow": _power,
        }
        if e.name in unary and len(e.args) == 1:
            return _lift1(self.ev(e.args[0], env), unary[e.name])
        if e.name in binary and len(e.args) == 2:
            return self._lift2(self.ev(e.args[0], env), self.ev(e.args[1], env), binary[e.name])
        raise RddlUnsupported(f"function {e.name}[...] (no exact tabular value)")


def _divisor(value: Any) -> int | Fraction:
    number = _number(value)
    if number == 0:
        raise RddlError("division by zero")
    return number


def _power(x: Any, y: Any) -> int | Fraction:
    base, exponent = _number(x), _number(y)
    if Fraction(exponent).denominator != 1:
        raise RddlUnsupported("pow with a non-integer exponent (not exact)")
    if base == 0 and exponent < 0:
        raise RddlError("division by zero")
    return Fraction(base) ** int(exponent)


def _divide(x: Any, y: Any) -> Fraction:
    return Fraction(_number(x)) / _divisor(y)


def _equal(x: Any, y: Any) -> bool:
    if isinstance(x, str) or isinstance(y, str):
        return isinstance(x, str) and isinstance(y, str) and x == y
    return _number(x) == _number(y)


_OPERATORS: dict[str, Any] = {
    "+": lambda x, y: _number(x) + _number(y),
    "-": lambda x, y: _number(x) - _number(y),
    "*": lambda x, y: _number(x) * _number(y),
    "/": _divide,
    "==": _equal,
    "~=": lambda x, y: not _equal(x, y),
    "<": lambda x, y: _number(x) < _number(y),
    "<=": lambda x, y: _number(x) <= _number(y),
    ">": lambda x, y: _number(x) > _number(y),
    ">=": lambda x, y: _number(x) >= _number(y),
}


def _lift1(dist: Dist, op: Any) -> Dist:
    out: Dist = {}
    for x, p in dist.items():
        _add(out, op(x), p)
    return out


def _children(e: Any) -> Iterable[Any]:
    if isinstance(e, ast.Unary):
        return [e.arg]
    if isinstance(e, ast.Binary):
        return [e.left, e.right]
    if isinstance(e, ast.Random):
        return [*e.args, *(v for _, v in e.cases)]
    if isinstance(e, ast.Func):
        return list(e.args)
    return []


# ------------------------------------------------------------------ factored model
@dataclass
class Group:
    """A control group: the action fluents it assigns and its legal assignments."""

    fluents: list[Fluent]
    assignments: list[dict[Key, Value]]
    name: str = ""
    labels: tuple[str, ...] = ()

    def index(self, action: Mapping[Key, Value]) -> int:
        picked = {f.key: action[f.key] for f in self.fluents}
        return self.assignments.index(picked)


@dataclass
class Observation:
    fluent: Fluent
    depends: list[int]  # component positions
    a: list[Any]  # [values][digits of each dependency]


@dataclass
class Grounded:
    """The exact factored reading of a grounded instance."""

    inst: Instance
    components: list[list[Fluent]]
    control: list[int | None]  # component -> group position
    groups: list[Group]
    joint_actions: list[dict[Key, Value]]
    b: list[Any]  # per component [next][previous][group action] Fraction
    observations: list[Observation]
    preferences: dict[int, list[Fraction]]  # component -> C over its values (MDPs)
    model: FactoredModel
    loss: list[LossItem]
    record: dict[str, Any]

    def radices(self) -> list[int]:
        return [math.prod(len(f.values) for f in comp) for comp in self.components]

    def digits(self, assignment: Mapping[Key, Value]) -> tuple[int, ...]:
        """Component digits of a full state assignment."""
        out = []
        for comp in self.components:
            sizes = [len(f.values) for f in comp]
            out.append(ravel([f.index(assignment[f.key]) for f in comp], sizes))
        return tuple(out)

    def assignment(self, digits: Sequence[int]) -> dict[Key, Value]:
        out: dict[Key, Value] = {}
        for comp, digit in zip(self.components, digits, strict=True):
            sizes = [len(f.values) for f in comp]
            for f, d in zip(comp, _unravel(digit, sizes), strict=True):
                out[f.key] = f.values[d]
        return out


def _unravel(index: int, radices: Sequence[int]) -> tuple[int, ...]:
    out = []
    for radix in reversed(radices):
        out.append(index % radix)
        index //= radix
    return tuple(reversed(out))


class _Union:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, i: int) -> int:
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def join(self, i: int, j: int) -> None:
        a, b = self.find(i), self.find(j)
        if a != b:
            self.parent[max(a, b)] = min(a, b)

    def classes(self) -> list[list[int]]:
        out: dict[int, list[int]] = {}
        for i in range(len(self.parent)):
            out.setdefault(self.find(i), []).append(i)
        return sorted(out.values(), key=lambda c: c[0])


def factored(inst: Instance, *, max_states: int = DEFAULT_MAX_STATES) -> Grounded:
    """The exact factored model of a grounded instance (raises RddlError and subclasses)."""
    ev = Evaluator(inst)
    loss: list[LossItem] = []
    if not inst.states:
        raise RddlUnsupported("the domain has no state fluent")
    position = {f.key: i for i, f in enumerate(inst.states)}
    action_position = {f.key: i for i, f in enumerate(inst.actions)}
    cpfs = [inst.cpf(f) for f in inst.states]
    union = _Union(len(inst.states))
    reads: list[set[tuple[str, Key]]] = []
    for i, (f, (variables, body)) in enumerate(zip(inst.states, cpfs, strict=True)):
        env = Env(bind=dict(zip(variables, f.args, strict=True)))
        found = ev.refs(body, env)
        if any(t == "next" for t, _ in found):
            raise RddlUnsupported(f"CPF {f.label}' reads next-state fluents (synchronic arcs)")
        reads.append(found)
        for table, key in found:
            if table == "state":
                union.join(i, position[key])
    components = [[inst.states[i] for i in c] for c in union.classes()]
    sizes = [math.prod(len(f.values) for f in comp) for comp in components]
    if any(s > max_states for s in sizes) or math.prod(sizes) > max_states:
        raise RddlLimit(
            f"{' x '.join(map(str, sizes))} joint states exceed max_states={max_states}"
        )
    merged = [comp for comp in components if len(comp) > 1]
    if merged:
        loss.append(
            LossItem(
                "LOSS-RDDL-MERGED-FACTORS",
                LossSeverity.INFO,
                "fluents whose CPFs read each other are one factor (exact): "
                + "; ".join(" + ".join(f.label for f in comp) for comp in merged),
            )
        )
    component_of = {f.key: c for c, comp in enumerate(components) for f in comp}
    # actions: legal joint assignments, then groups by the factors that read them
    joint_actions = _joint_actions(inst, ev, loss)
    used: list[set[int]] = [set() for _ in components]
    for i, found in enumerate(reads):
        for table, key in found:
            if table == "action":
                used[component_of[inst.states[i].key]].add(action_position[key])
    groups, control = _groups(inst, components, used, joint_actions, loss)
    # transitions
    b_tensors = []
    for c, comp in enumerate(components):
        driver = control[c]
        b_tensors.append(
            _transition(inst, ev, comp, groups[driver] if driver is not None else None)
        )
    # observations
    observations = []
    for o in inst.observations:
        variables, body = inst.cpf(o)
        env = Env(bind=dict(zip(variables, o.args, strict=True)))
        found = ev.refs(body, env)
        bad = sorted({t for t, _ in found} - {"next"})
        if bad:
            raise RddlUnsupported(
                f"observation {o.label} reads {', '.join(bad)} fluents (A depends on the next "
                "state only)"
            )
        depends = sorted({component_of[key] for _, key in found})
        observations.append(Observation(o, depends, _observation(inst, ev, o, components, depends)))
    preferences: dict[int, list[Fraction]] = {}
    if not inst.observations:
        loss.append(
            LossItem(
                "LOSS-RDDL-FULLY-OBSERVED",
                LossSeverity.INFO,
                "an MDP (no observation fluent): every factor is observed through an identity A",
            )
        )
        preferences = _preferences(inst, ev, components, loss)
    elif inst.domain.reward is not None:
        loss.append(
            LossItem(
                "LOSS-RDDL-REWARD",
                LossSeverity.WARN,
                "a POMDP's reward is over states and actions; GNN preferences C are over "
                "observations: the reward is dropped",
                recoverable_via="the source document",
            )
        )
    _dropped_sections(inst, loss)
    model = _cir_model(inst, components, groups, control, b_tensors, observations, preferences)
    record = _record(inst, components, groups, observations)
    return Grounded(
        inst,
        components,
        control,
        groups,
        joint_actions,
        b_tensors,
        observations,
        preferences,
        model,
        loss,
        record,
    )


def _joint_actions(inst: Instance, ev: Evaluator, loss: list[LossItem]) -> list[dict[Key, Value]]:
    """Legal full action assignments: at most max-nondef-actions off their default."""
    limit = inst.instance.max_nondef
    actions = inst.actions
    bound = len(actions) if limit is None else min(limit, len(actions))
    out: list[dict[Key, Value]] = []
    for r in range(bound + 1):
        for chosen in itertools.combinations(range(len(actions)), r):
            others = [[v for v in actions[i].values if v != actions[i].default] for i in chosen]
            for values in itertools.product(*others):
                assignment = {f.key: f.default for f in actions}
                for i, v in zip(chosen, values, strict=True):
                    assignment[actions[i].key] = v
                out.append(assignment)
                if len(out) > MAX_JOINT_ACTIONS:
                    raise RddlLimit(f"more than {MAX_JOINT_ACTIONS} legal joint actions")
    kept = []
    state_dependent = 0
    constraints = []
    for expr in inst.domain.preconditions:
        found = ev.refs(expr, Env())
        if any(t != "action" for t, _ in found):
            state_dependent += 1
        else:
            constraints.append(expr)
    for assignment in out:
        env = Env(action=assignment)
        if all(_truth(_point(ev.ev(c, env), "a precondition")) for c in constraints):
            kept.append(assignment)
    if state_dependent:
        loss.append(
            LossItem(
                "LOSS-RDDL-PRECONDITION",
                LossSeverity.WARN,
                f"{state_dependent} action precondition(s) depend on the state; GNN has no "
                "state-dependent action sets, so every legal joint action is allowed everywhere",
            )
        )
    if not kept:
        raise RddlError("no joint action satisfies the preconditions")
    return kept


def _point(dist: Dist, what: str) -> Any:
    if len(dist) != 1:
        raise RddlUnsupported(f"{what} is random")
    return next(iter(dist))


def _groups(
    inst: Instance,
    components: list[list[Fluent]],
    used: list[set[int]],
    joint_actions: list[dict[Key, Value]],
    loss: list[LossItem],
) -> tuple[list[Group], list[int | None]]:
    actions = inst.actions
    union = _Union(len(actions))
    for found in used:
        ordered = sorted(found)
        for i in ordered[1:]:
            union.join(ordered[0], i)
    referenced = sorted(set().union(*used)) if used else []
    classes = [c for c in union.classes() if c[0] in referenced or any(i in referenced for i in c)]
    unused = [actions[i].label for i in range(len(actions)) if i not in referenced]
    if unused:
        loss.append(
            LossItem(
                "LOSS-RDDL-UNUSED-ACTION",
                LossSeverity.WARN,
                f"action fluent(s) {', '.join(unused)} change no state fluent and are dropped",
            )
        )

    def project(indices: Sequence[int]) -> list[dict[Key, Value]]:
        seen: list[dict[Key, Value]] = []
        for a in joint_actions:
            part = {actions[i].key: a[actions[i].key] for i in indices}
            if part not in seen:
                seen.append(part)
        if len(indices) == 1:  # one fluent: its values in declaration order
            only = actions[indices[0]]
            seen.sort(key=lambda part: only.index(part[only.key]))
        return seen

    projections = [project(c) for c in classes]
    restricted = project(referenced)
    if len(classes) > 1 and len(restricted) != math.prod(len(p) for p in projections):
        classes, projections = [referenced], [restricted]
        loss.append(
            LossItem(
                "LOSS-RDDL-COUPLED-ACTIONS",
                LossSeverity.INFO,
                "max-nondef-actions or the preconditions couple the action fluents: one control "
                "group over the legal joint actions",
            )
        )
    groups = [Group([actions[i] for i in c], p) for c, p in zip(classes, projections, strict=True)]
    control: list[int | None] = []
    for found in used:
        if not found:
            control.append(None)
            continue
        control.append(next(g for g, c in enumerate(classes) if set(found) <= set(c)))
    for group in groups:
        group.labels = tuple(_action_label(group.fluents, a) for a in group.assignments)
    return groups, control


def _action_label(fluents: Sequence[Fluent], assignment: Mapping[Key, Value]) -> str:
    if len(fluents) == 1:
        return _text(assignment[fluents[0].key])
    parts = []
    for f in fluents:
        value = assignment[f.key]
        if value != f.default:
            parts.append(f.label if value is True else f"{f.label}={_text(value)}")
    return "&".join(parts) or "noop"


def _transition(inst: Instance, ev: Evaluator, comp: list[Fluent], group: Group | None) -> Any:
    sizes = [len(f.values) for f in comp]
    n = math.prod(sizes)
    assignments = group.assignments if group is not None else [{}]
    defaults = {f.key: f.default for f in inst.actions}
    b = [[[Fraction(0)] * len(assignments) for _ in range(n)] for _ in range(n)]
    bodies = [inst.cpf(f) for f in comp]
    for prev, digits in enumerate(joint(sizes)):
        state = {f.key: f.values[d] for f, d in zip(comp, digits, strict=True)}
        for a, assignment in enumerate(assignments):
            env_base = Env(state=state, action={**defaults, **assignment})
            per_fluent = []
            for f, (variables, body) in zip(comp, bodies, strict=True):
                env = env_base.bound(dict(zip(variables, f.args, strict=True)))
                try:
                    dist = ev.ev(body, env)
                except Unread as exc:  # pragma: no cover - refs() bounds every read
                    raise RddlError(f"CPF {f.label}' read {exc}") from exc
                per_fluent.append([(f.index(_typed(f, v)), p) for v, p in dist.items()])
            for combo in itertools.product(*per_fluent):
                nxt = ravel([i for i, _ in combo], sizes)
                b[nxt][prev][a] += math.prod((p for _, p in combo), start=ONE)
    return b


def _typed(f: Fluent, value: Any) -> Value:
    if f.values == (False, True):
        if not isinstance(value, bool):
            raise RddlError(f"{f.label}: CPF value {value!r} is not a bool")
        return value
    if not isinstance(value, str):
        raise RddlError(f"{f.label}: CPF value {value!r} is not one of {list(f.values)}")
    return value


def _observation(
    inst: Instance, ev: Evaluator, o: Fluent, components: list[list[Fluent]], depends: list[int]
) -> Any:
    variables, body = inst.cpf(o)
    bind = dict(zip(variables, o.args, strict=True))
    radices = [math.prod(len(f.values) for f in components[c]) for c in depends]
    table: dict[tuple[int, ...], list[Fraction]] = {}
    for digits in joint(radices):
        nxt: dict[Key, Value] = {}
        for c, digit in zip(depends, digits, strict=True):
            comp = components[c]
            for f, d in zip(comp, _unravel(digit, [len(x.values) for x in comp]), strict=True):
                nxt[f.key] = f.values[d]
        column = [Fraction(0)] * len(o.values)
        for v, p in ev.ev(body, Env(nxt=nxt, bind=bind)).items():
            column[o.index(_typed(o, v))] += p
        table[digits] = column

    def nest(level: int, prefix: tuple[int, ...], value: int) -> Any:
        if level == len(radices):
            return table[prefix][value]
        return [nest(level + 1, (*prefix, d), value) for d in range(radices[level])]

    return [nest(0, (), k) for k in range(len(o.values))]


def _preferences(
    inst: Instance, ev: Evaluator, components: list[list[Fluent]], loss: list[LossItem]
) -> dict[int, list[Fraction]]:
    """Reward terms over one factor's current state, as C over its values (MDPs)."""
    reward = inst.domain.reward
    if reward is None:
        return {}
    component_of = {f.key: c for c, comp in enumerate(components) for f in comp}
    out: dict[int, list[Fraction]] = {}
    action_terms = joint_terms = other_terms = 0
    for term, scale, env in _terms(ev, reward, ONE, Env()):
        found = ev.refs(term, env)
        tables = {t for t, _ in found}
        if not found:
            continue  # a constant: log-preferences are shift-invariant
        if "action" in tables:
            action_terms += 1
            continue
        if tables != {"state"}:
            other_terms += 1
            continue
        owners = {component_of[key] for _, key in found}
        if len(owners) > 1:
            joint_terms += 1
            continue
        c = owners.pop()
        comp = components[c]
        sizes = [len(f.values) for f in comp]
        values = out.setdefault(c, [Fraction(0)] * math.prod(sizes))
        for index, digits in enumerate(joint(sizes)):
            state = {f.key: f.values[d] for f, d in zip(comp, digits, strict=True)}
            dist = ev.ev(term, Env(state=state, bind=env.bind))
            values[index] += scale * sum(
                (Fraction(_number(v)) * p for v, p in dist.items()), Fraction(0)
            )
    if out:
        loss.append(
            LossItem(
                "LOSS-RDDL-REWARD-PREFERENCE",
                LossSeverity.INFO,
                "reward terms over one factor's state are C of its identity modality (reward "
                "read as log-preference; planners maximize reward, not expected free energy)",
            )
        )
    for count, code, what in (
        (action_terms, "LOSS-RDDL-REWARD-ACTION", "depend on actions (GNN has no action costs)"),
        (joint_terms, "LOSS-RDDL-REWARD-JOINT", "read several factors"),
        (other_terms, "LOSS-RDDL-REWARD", "read next-state or observation fluents"),
    ):
        if count:
            loss.append(
                LossItem(code, LossSeverity.WARN, f"{count} reward term(s) {what}: dropped")
            )
    return out


def _terms(ev: Evaluator, e: Any, scale: Fraction, env: Env) -> list[tuple[Any, Fraction, Env]]:
    """Additive terms of a reward expression (sums, differences, constant factors)."""
    if isinstance(e, ast.Binary) and e.op in ("+", "-"):
        sign = ONE if e.op == "+" else -ONE
        return _terms(ev, e.left, scale, env) + _terms(ev, e.right, sign * scale, env)
    if isinstance(e, ast.Unary) and e.op == "-":
        return _terms(ev, e.arg, -scale, env)
    if isinstance(e, ast.Binary) and e.op in ("*", "/"):
        right = ev.static(e.right, env)
        if right is not None and not isinstance(right, str):
            factor = Fraction(_number(right))
            if e.op == "/" and factor == 0:
                raise RddlError("division by zero")
            return _terms(ev, e.left, scale * (factor if e.op == "*" else 1 / factor), env)
        left = ev.static(e.left, env) if e.op == "*" else None
        if left is not None and not isinstance(left, str):
            return _terms(ev, e.right, scale * Fraction(_number(left)), env)
    if isinstance(e, ast.Quant) and e.op == "sum":
        out = []
        for extra in ev.bindings(e.variables):
            out += _terms(ev, e.body, scale, env.bound(extra))
        return out
    return [(e, scale, env)]


def _dropped_sections(inst: Instance, loss: list[LossItem]) -> None:
    dom = inst.domain
    if dom.invariants:
        loss.append(
            LossItem(
                "LOSS-RDDL-INVARIANT",
                LossSeverity.INFO,
                f"{len(dom.invariants)} state invariant(s) are checks, not dynamics: dropped",
            )
        )
    if dom.terminations:
        loss.append(
            LossItem(
                "LOSS-RDDL-TERMINATION",
                LossSeverity.WARN,
                f"{len(dom.terminations)} termination condition(s): GNN models run to the horizon",
            )
        )
    loss.append(
        LossItem(
            "LOSS-RDDL-LIFTED",
            LossSeverity.INFO,
            f"the lifted domain {dom.name} is grounded for instance {inst.instance.name}: "
            "parameterized fluents become one variable per object tuple",
            recoverable_via="the source document",
        )
    )
    if inst.instance.discount is not None:
        loss.append(
            LossItem(
                "LOSS-RDDL-DISCOUNT",
                LossSeverity.INFO,
                f"discount {float(inst.instance.discount)}: GNN models have no discount factor",
                recoverable_via="metadata.rddl.discount",
            )
        )


# ------------------------------------------------------------------ CIR names
def _labels(comp: list[Fluent]) -> tuple[str, ...] | None:
    if len(comp) == 1:
        labels = comp[0].value_labels()
    else:
        labels = tuple(
            "|".join(f"{f.label}={_text(f.values[d])}" for f, d in zip(comp, digits, strict=True))
            for digits in joint([len(f.values) for f in comp])
        )
    return _unlabeled(labels)


def _unlabeled(labels: tuple[str, ...]) -> tuple[str, ...] | None:
    return None if list(labels) == [str(i) for i in range(len(labels))] else labels


def _cir_model(
    inst: Instance,
    components: list[list[Fluent]],
    groups: list[Group],
    control: list[int | None],
    b_tensors: list[Any],
    observations: list[Observation],
    preferences: dict[int, list[Fraction]],
) -> FactoredModel:
    factor_names = unique(
        [identifier("_".join(_plain(f) for f in comp), "s", "s") for comp in components]
    )
    group_names = unique(
        [identifier(_plain(g.fluents[0]), "u", "u") if len(g.fluents) == 1 else "u" for g in groups]
    )
    for group, name in zip(groups, group_names, strict=True):
        group.name = name
    factors = []
    for c, comp in enumerate(components):
        name = factor_names[c]
        sizes = [len(f.values) for f in comp]
        init = [Fraction(0)] * math.prod(sizes)
        init[ravel([f.index(inst.init[f.key]) for f in comp], sizes)] = ONE
        driver = control[c]
        factors.append(
            Factor(
                name,
                len(init),
                b_tensors[c],
                tensor_name("B", name),
                init,
                tensor_name("D", name),
                group_names[driver] if driver is not None else None,
                _labels(comp),
            )
        )
    controls = [ControlGroup(g.name, len(g.assignments), _unlabeled(g.labels)) for g in groups]
    modalities = []
    if observations:
        modality_names = unique([identifier(_plain(o.fluent), "o", "o") for o in observations])
        for o, name in zip(observations, modality_names, strict=True):
            labels = o.fluent.value_labels()
            modalities.append(
                Modality(
                    name,
                    len(o.fluent.values),
                    o.a,
                    tuple(factor_names[c] for c in o.depends),
                    tensor_name("A", name),
                    None,
                    None,
                    _unlabeled(labels),
                )
            )
    else:
        for c, f in enumerate(factors):
            name = "o" + f.name[1:] if f.name.startswith("s") else f"o_{f.name}"
            identity = [
                [ONE if i == j else Fraction(0) for j in range(f.size)] for i in range(f.size)
            ]
            c_values = preferences.get(c)
            modalities.append(
                Modality(
                    name,
                    f.size,
                    identity,
                    (f.name,),
                    tensor_name("A", name),
                    c_values,
                    tensor_name("C", name) if c_values is not None else None,
                    f.labels,
                )
            )
    return FactoredModel(tuple(factors), tuple(controls), tuple(modalities))


def _plain(f: Fluent) -> str:
    return "_".join([f.name, *f.args])


def _record(
    inst: Instance,
    components: list[list[Fluent]],
    groups: list[Group],
    observations: list[Observation],
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "domain": inst.domain.name,
        "instance": inst.instance.name,
        "non_fluents": inst.non_fluents.name if inst.non_fluents else None,
        "requirements": list(inst.domain.requirements),
        "horizon": inst.instance.horizon,
        "discount": float(inst.instance.discount) if inst.instance.discount is not None else None,
        "max_nondef_actions": inst.instance.max_nondef,
        "factors": [[f.label for f in comp] for comp in components],
        "control_groups": [
            {"name": g.name, "fluents": [f.label for f in g.fluents]} for g in groups
        ],
        "observations": [o.fluent.label for o in observations],
    }
    return out
