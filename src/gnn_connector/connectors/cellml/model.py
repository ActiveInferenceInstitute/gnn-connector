"""CellML 2.0 XML -> :class:`..sysbio.ode.OdeModel` (no third-party code).

Read (CellML 2.0, namespace ``http://www.cellml.org/cellml/2.0#``): ``units``
definitions, ``component``s with their ``variable``s (``units``,
``initial_value``, ``interface``) and ``math``, ``connection``s with
``map_variables`` (the variable equivalence network, joined with union-find),
``encapsulation`` (kept as structure). ``import`` elements make the model
``unsupported`` (the imported files are not read); ``reset``s are loss.

Semantics (CellML 2.0 Section C): every ``math`` child is an equation
``eq(lhs, rhs)``. ``eq(diff(bvar t, x), rhs)`` defines a state ``x`` and the
variable of integration ``t``; ``eq(y, rhs)`` (or ``eq(rhs, y)``) defines ``y``
explicitly. Other equations are implicit and ``unsupported``. Variables are
equivalence classes; constants are classes with a numeric ``initial_value``,
and a variable-reference ``initial_value`` takes that variable's value. Units
do not change the mathematics (C.8.3); they are mapped to UCUM for the record.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any
from xml.etree.ElementTree import Element

from gnn_connector.connectors.sysbio import expr as ex
from gnn_connector.connectors.sysbio import mathml
from gnn_connector.connectors.sysbio.ode import OdeModel, Quantity
from gnn_connector.connectors.sysbio.xml import XmlError, children, local, namespace, parse
from gnn_connector.core import units
from gnn_connector.core.loss import LossItem, LossSeverity

CELLML2 = "http://www.cellml.org/cellml/2.0#"
CELLML1 = ("http://www.cellml.org/cellml/1.0#", "http://www.cellml.org/cellml/1.1#")
PREFIXES = {
    "yotta": 24, "zetta": 21, "exa": 18, "peta": 15, "tera": 12, "giga": 9, "mega": 6,
    "kilo": 3, "hecto": 2, "deca": 1, "deci": -1, "centi": -2, "milli": -3, "micro": -6,
    "nano": -9, "pico": -12, "femto": -15, "atto": -18, "zepto": -21, "yocto": -24,
}  # fmt: skip
BUILT_IN = {
    "ampere": "A", "becquerel": "Bq", "candela": "cd", "coulomb": "C", "dimensionless": "1",
    "farad": "F", "gram": "g", "gray": "Gy", "henry": "H", "hertz": "Hz", "joule": "J",
    "katal": "kat", "kelvin": "K", "kilogram": "kg", "litre": "L", "lumen": "lm", "lux": "lx",
    "metre": "m", "mole": "mol", "newton": "N", "ohm": "Ohm", "pascal": "Pa", "radian": "rad",
    "second": "s", "siemens": "S", "sievert": "Sv", "steradian": "sr", "tesla": "T",
    "volt": "V", "watt": "W", "weber": "Wb",
}  # fmt: skip


class CellmlError(ValueError):
    """Malformed CellML (``unsupported``: valid but outside the subset)."""

    def __init__(self, message: str, *, unsupported: bool = False) -> None:
        super().__init__(message)
        self.unsupported = unsupported


Key = tuple[str, str]  # (component, variable)


@dataclass
class Variable:
    component: str
    name: str
    units: str
    initial: str | None
    interface: str | None


@dataclass
class CellmlModel:
    name: str
    units: dict[str, list[dict[str, str]]] = field(default_factory=dict)
    variables: dict[Key, Variable] = field(default_factory=dict)
    equations: list[tuple[str, ex.Expr]] = field(default_factory=list)  # (component, eq)
    maps: list[tuple[Key, Key]] = field(default_factory=list)
    encapsulation: list[tuple[str, str]] = field(default_factory=list)  # (parent, child)
    resets: list[str] = field(default_factory=list)
    unknown: list[str] = field(default_factory=list)


def parse_cellml(data: bytes) -> CellmlModel:
    try:
        root = parse(data)
    except XmlError as exc:
        raise CellmlError(str(exc)) from None
    ns = namespace(root.tag)
    if local(root.tag) != "model":
        raise CellmlError("root element is not a CellML <model>")
    if ns in CELLML1:
        raise CellmlError(f"CellML 1.x ({ns}); this reader takes CellML 2.0", unsupported=True)
    if ns != CELLML2:
        raise CellmlError(f"not the CellML 2.0 namespace: {ns!r}")
    model = CellmlModel(str(root.get("name") or "CellML model"))
    for element in root:
        kind = local(element.tag)
        if kind == "import":
            raise CellmlError(
                "imports need the imported files, which are not read", unsupported=True
            )
        if kind == "units":
            name = _name(element, "units")
            model.units[name] = [dict(u.attrib) for u in children(element, "unit")]
        elif kind == "component":
            _component(model, element)
        elif kind == "connection":
            first, second = element.get("component_1"), element.get("component_2")
            if not first or not second:
                raise CellmlError("connection without component_1 and component_2")
            for pair in children(element, "map_variables"):
                a, b = pair.get("variable_1"), pair.get("variable_2")
                if not a or not b:
                    raise CellmlError("map_variables without variable_1 and variable_2")
                model.maps.append(((first, a), (second, b)))
        elif kind == "encapsulation":
            _encapsulation(model, element, None)
        else:
            model.unknown.append(kind)
    for mapped in model.maps:
        for key in mapped:
            if key not in model.variables:
                raise CellmlError(f"map_variables names unknown variable {key[0]}.{key[1]}")
    return model


def _name(element: Element, what: str) -> str:
    name = element.get("name")
    if not name:
        raise CellmlError(f"<{what}> without a name")
    return name


def _component(model: CellmlModel, element: Element) -> None:
    component = _name(element, "component")
    for item in element:
        kind = local(item.tag)
        if kind == "variable":
            name = _name(item, "variable")
            key = (component, name)
            if key in model.variables:
                raise CellmlError(f"duplicate variable {component}.{name}")
            model.variables[key] = Variable(
                component,
                name,
                str(item.get("units") or ""),
                item.get("initial_value"),
                item.get("interface"),
            )
        elif kind == "math":
            for equation in item:
                if local(equation.tag) == "annotation":
                    continue
                try:
                    model.equations.append((component, ex.check_bounds(mathml.read(equation))))
                except ex.ExprError as exc:
                    raise CellmlError(
                        f"math in {component}: {exc}", unsupported=isinstance(exc, ex.Unsupported)
                    ) from None
        elif kind == "reset":
            model.resets.append(f"{component}:{item.get('variable')}")
        else:
            model.unknown.append(f"{kind} in {component}")


def _encapsulation(model: CellmlModel, element: Element, parent: str | None) -> None:
    for ref in children(element, "component_ref"):
        name = ref.get("component")
        if not name:
            raise CellmlError("component_ref without component")
        if parent is not None:
            model.encapsulation.append((parent, name))
        _encapsulation(model, ref, name)


# ------------------------------------------------------------------- units
def ucum(model: CellmlModel, name: str, _depth: int = 0) -> str | None:
    """A CellML units reference as a UCUM code (None when it has no exact spelling)."""
    if name in BUILT_IN:
        return BUILT_IN[name]
    if _depth > 16 or name not in model.units:
        return None
    parts = model.units[name]
    if not parts:
        return f"{{{name}}}"  # a base unit of the model: its own dimension
    terms = []
    for part in parts:
        inner = ucum(model, str(part.get("units")), _depth + 1)
        if inner is None:
            return None
        prefix_text = str(part.get("prefix", "0"))
        prefix = PREFIXES.get(prefix_text)
        if prefix is None:
            try:
                prefix = int(prefix_text)
            except ValueError:
                return None
        try:
            exponent = float(part.get("exponent", "1"))
            multiplier = Fraction(part.get("multiplier", "1")).limit_denominator(10**9)
        except ValueError:
            return None
        if exponent != int(exponent) or multiplier.denominator != 1 or multiplier <= 0:
            return None
        factors = [f"10^{prefix}"] if prefix else []
        factors += [str(multiplier.numerator)] if multiplier != 1 else []
        simple = re.fullmatch(r"[A-Za-z\[\]{}_]+", inner) is not None
        power = int(exponent)
        if power == 1:  # a product needs no grouping
            terms.append(".".join([*factors, inner]))
        elif simple and not factors:
            terms.append(f"{inner}{power}")
        else:
            terms.append(f"({'.'.join([*factors, inner])}){power}")
    code = ".".join(terms)
    try:
        units.resolve(code)
    except units.UnitError:
        return None
    return code


# --------------------------------------------------------------- semantics
class _Classes:
    def __init__(self, keys: Sequence[Key]) -> None:
        self.parent = {k: k for k in keys}

    def find(self, key: Key) -> Key:
        while self.parent[key] != key:
            self.parent[key] = self.parent[self.parent[key]]
            key = self.parent[key]
        return key

    def join(self, a: Key, b: Key) -> None:
        self.parent[self.find(a)] = self.find(b)


@dataclass
class Built:
    ode: OdeModel
    loss: list[LossItem]
    record: dict[str, Any]
    members: list[list[Key]]  # per state, the variables of its class


def build_ode(model: CellmlModel) -> Built:
    loss: list[LossItem] = []
    if model.resets:
        loss.append(
            LossItem(
                "LOSS-CELLML-RESET",
                LossSeverity.WARN,
                "resets are discontinuities a linearization cannot carry",
                scope=",".join(model.resets),
            )
        )
    if model.unknown:
        loss.append(
            LossItem(
                "LOSS-CELLML-UNMAPPED-ELEMENT",
                LossSeverity.INFO,
                "not read: " + ", ".join(sorted(set(model.unknown))),
            )
        )
    classes = _Classes(list(model.variables))
    for a, b in model.maps:
        classes.join(a, b)
    members: dict[Key, list[Key]] = {}
    for key in model.variables:
        members.setdefault(classes.find(key), []).append(key)

    def symbol_class(component: str, name: str) -> Key:
        key = (component, name)
        if key not in model.variables:
            raise CellmlError(f"math in {component} uses undeclared variable {name!r}")
        return classes.find(key)

    def label(root: Key) -> str:
        return f"{root[0]}.{root[1]}"

    raw_states: dict[Key, tuple[str, ex.Expr]] = {}
    raw_defined: dict[Key, tuple[str, ex.Expr]] = {}
    owner: dict[Key, Key] = {}  # class -> the variable whose equation defines it
    voi: Key | None = None
    for component, equation in model.equations:
        if not (isinstance(equation, ex.Op) and equation.op == "eq" and len(equation.args) == 2):
            raise CellmlError(
                f"{component}: only equations eq(left, right) are read", unsupported=True
            )
        left, right = equation.args
        if isinstance(left, ex.Op) and left.op == mathml.DIFF:
            t, x = left.args
            if not (isinstance(t, ex.Sym) and isinstance(x, ex.Sym)):
                raise CellmlError(f"{component}: malformed derivative")
            bound = symbol_class(component, t.name)
            if voi is not None and voi != bound:
                raise CellmlError("more than one variable of integration", unsupported=True)
            voi = bound
            target = symbol_class(component, x.name)
            if target in raw_states or target in raw_defined:
                raise CellmlError(f"{label(target)} is defined twice")
            raw_states[target] = (component, right)
            owner[target] = (component, x.name)
            continue
        if isinstance(right, ex.Sym) and not isinstance(left, ex.Sym):
            left, right = right, left
        if not isinstance(left, ex.Sym):
            raise CellmlError(
                f"{component}: implicit equation (neither side is a variable)", unsupported=True
            )
        target = symbol_class(component, left.name)
        if target in raw_states or target in raw_defined:
            raise CellmlError(f"{label(target)} is defined twice")
        if mathml.DIFF in ex.operators(right):
            raise CellmlError(f"{component}: derivatives inside expressions", unsupported=True)
        raw_defined[target] = (component, right)
        owner[target] = (component, left.name)
    for key, variable in model.variables.items():  # else the variable with an initial value
        if variable.initial is not None:
            owner.setdefault(classes.find(key), key)

    def canonical(root: Key) -> str:  # the defining variable, else the first in the document
        return label(owner.get(root) or members[root][0])

    def renamed(component: str, expression: ex.Expr) -> ex.Expr:
        return ex.substitute(
            expression,
            {s: ex.Sym(canonical(symbol_class(component, s))) for s in ex.symbols(expression)},
        )

    states = {r: renamed(c, e) for r, (c, e) in raw_states.items()}
    defined = {r: renamed(c, e) for r, (c, e) in raw_defined.items()}
    if not states:
        raise CellmlError("no differential equations: nothing to linearize", unsupported=True)
    if voi is None:
        raise CellmlError("no variable of integration")
    time_symbol = canonical(voi)

    # initial values per class
    initial: dict[Key, float | Key] = {}
    for key, variable in model.variables.items():
        if variable.initial is None:
            continue
        root = classes.find(key)
        try:
            value: float | Key = float(variable.initial)
        except ValueError:
            value = symbol_class(key[0], variable.initial)
        if root in initial and initial[root] != value:
            raise CellmlError(f"{label(root)} has two initial values")
        initial[root] = value
    constants: dict[str, float] = {}
    pending = {r: v for r, v in initial.items() if r not in states and r not in defined}
    for root, value in list(pending.items()):
        if isinstance(value, float):
            constants[canonical(root)] = value
    order = _order(
        defined, set(constants) | {canonical(r) for r in states} | {time_symbol}, canonical
    )
    compiled = [(name, ex.compile_expr(defined[root])) for root, name in order]
    state_roots = list(states)
    rates = [ex.compile_expr(states[r]) for r in state_roots]
    if any(time_symbol in ex.symbols(e) for e in [*states.values(), *defined.values()]):
        loss.append(
            LossItem(
                "LOSS-CELLML-TIME-DEPENDENT",
                LossSeverity.WARN,
                f"math depends on {time_symbol}; the linearization freezes it at 0",
            )
        )

    def environment(x: Sequence[float]) -> dict[str, float]:
        env = dict(constants)
        env[time_symbol] = 0.0
        for root, value in zip(state_roots, x, strict=True):
            env[canonical(root)] = value
        for name, fn in compiled:
            env[name] = fn(env)
        return env

    def rhs(x: Sequence[float], u: Sequence[float]) -> list[float]:
        env = environment(x)
        return [fn(env) for fn in rates]

    start: list[float] = []
    for root in state_roots:
        given = initial.get(root)
        if given is None:
            raise CellmlError(f"state {canonical(root)} has no initial_value", unsupported=True)
        if not isinstance(given, float):
            if canonical(given) not in constants:
                raise CellmlError(f"initial value of {canonical(root)} refers to a non-constant")
            given = constants[canonical(given)]
        start.append(given)
    unit_codes: dict[str, str | None] = {}

    def unit_of(key: Key) -> str | None:
        name = model.variables[key].units
        if name not in unit_codes:
            unit_codes[name] = ucum(model, name)
            if unit_codes[name] is None:
                loss.append(
                    LossItem(
                        "LOSS-CELLML-UNIT-UNMAPPED",
                        LossSeverity.INFO,
                        f"units {name!r} have no exact UCUM code",
                        scope=name,
                    )
                )
        return unit_codes[name]

    quantities = [
        Quantity(canonical(r), v, unit_of(owner[r]), None, "state variable")
        for r, v in zip(state_roots, start, strict=True)
    ]
    time_units = unit_of(voi)
    if time_units is not None:
        try:
            if units.resolve(time_units).dimension != "time":
                raise CellmlError(f"variable of integration {time_symbol} is not a time")
        except units.UnitError:
            time_units = None
    for name in sorted(model.units):  # every definition, used or not, is kept
        if name not in unit_codes:
            unit_codes[name] = ucum(model, name)
            if unit_codes[name] is None:
                loss.append(
                    LossItem(
                        "LOSS-CELLML-UNIT-UNMAPPED",
                        LossSeverity.INFO,
                        f"units {name!r} have no exact UCUM code",
                        scope=name,
                    )
                )
    ode = OdeModel(model.name, quantities, rhs, [], [], time_units, loss)
    record = {
        "model": model.name,
        "variable_of_integration": time_symbol,
        "components": sorted({k[0] for k in model.variables}),
        "equations": {
            **{f"d{canonical(r)}/d{time_symbol}": ex.to_infix(e) for r, e in states.items()},
            **{canonical(r): ex.to_infix(e) for r, e in defined.items()},
        },
        "constants": dict(sorted(constants.items())),
        "encapsulation": sorted(model.encapsulation),
        "units": dict(sorted(unit_codes.items())),
    }
    return Built(ode, loss, record, [sorted(members[r]) for r in state_roots])


def _order(defined: dict[Key, ex.Expr], known: set[str], label: Any) -> list[tuple[Key, str]]:
    waiting = {label(k): k for k in defined}
    ready = set(known)
    out: list[tuple[Key, str]] = []
    while waiting:
        step = [n for n, k in waiting.items() if ex.symbols(defined[k]) <= ready]
        if not step:
            missing = sorted(
                {s for k in waiting.values() for s in ex.symbols(defined[k])} - ready - set(waiting)
            )
            if missing:
                raise CellmlError("no value for " + ", ".join(missing), unsupported=True)
            raise CellmlError("algebraic loop: " + ", ".join(sorted(waiting)), unsupported=True)
        for name in sorted(step):
            out.append((waiting.pop(name), name))
            ready.add(name)
    return out


__all__ = ["Built", "CellmlError", "CellmlModel", "build_ode", "parse_cellml", "ucum"]
