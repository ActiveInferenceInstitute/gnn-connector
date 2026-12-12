"""A closed expression tree for model math (SBML, CellML, PEtab formulas).

Readers (:mod:`.mathml`, :mod:`.formula`) build :class:`Num`, :class:`Sym` and
:class:`Op` nodes; :func:`compile_expr` turns a tree into nested closures over
a value map. Only the operators in :data:`ARITY` exist: there is no attribute
access, no call of arbitrary names and no ``eval``. Booleans are ``1.0`` and
``0.0``. Trees are bounded by :data:`MAX_NODES` and :data:`MAX_DEPTH`.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass

MAX_NODES = 20_000
MAX_DEPTH = 200
AVOGADRO = 6.02214179e23  # the value SBML Level 3 (V1 and V2 Release 2) specifies
TIME = "#time"


class ExprError(ValueError):
    """An expression that cannot be built (unknown operator, too large, bad arity)."""


class Unsupported(ExprError):
    """Valid math this reader does not implement (``rateOf``, unknown ``csymbol``s)."""


class EvalError(ArithmeticError):
    """An expression that cannot be evaluated at a point (unknown symbol, domain error)."""


@dataclass(frozen=True)
class Num:
    value: float


@dataclass(frozen=True)
class Sym:
    name: str


@dataclass(frozen=True)
class Op:
    op: str
    args: tuple[Expr, ...]


Expr = Num | Sym | Op

# operator -> (min args, max args or None)
ARITY: dict[str, tuple[int, int | None]] = {
    "+": (0, None),
    "*": (0, None),
    "-": (1, 2),
    "/": (2, 2),
    "^": (2, 2),
    "root": (1, 2),  # (x) or (degree, x)
    "log": (1, 2),  # (x) base 10, or (base, x)
    "ln": (1, 1),
    "exp": (1, 1),
    "abs": (1, 1),
    "floor": (1, 1),
    "ceiling": (1, 1),
    "factorial": (1, 1),
    "sin": (1, 1),
    "cos": (1, 1),
    "tan": (1, 1),
    "arcsin": (1, 1),
    "arccos": (1, 1),
    "arctan": (1, 1),
    "sinh": (1, 1),
    "cosh": (1, 1),
    "tanh": (1, 1),
    "sec": (1, 1),
    "csc": (1, 1),
    "cot": (1, 1),
    "sech": (1, 1),
    "csch": (1, 1),
    "coth": (1, 1),
    "arcsec": (1, 1),
    "arccsc": (1, 1),
    "arccot": (1, 1),
    "arcsinh": (1, 1),
    "arccosh": (1, 1),
    "arctanh": (1, 1),
    "arcsech": (1, 1),
    "arccsch": (1, 1),
    "arccoth": (1, 1),
    "min": (1, None),
    "max": (1, None),
    "rem": (2, 2),
    "quotient": (2, 2),
    "eq": (2, None),
    "neq": (2, 2),
    "gt": (2, None),
    "lt": (2, None),
    "geq": (2, None),
    "leq": (2, None),
    "and": (0, None),
    "or": (0, None),
    "xor": (0, None),
    "not": (1, 1),
    "implies": (2, 2),
    "piecewise": (1, None),  # value, condition, value, condition, ..., [otherwise]
    "delay": (2, 2),  # SBML csymbol delay(x, tau)
}

_UNARY: dict[str, Callable[[float], float]] = {
    "ln": math.log,
    "exp": math.exp,
    "abs": abs,
    "floor": lambda x: float(math.floor(x)),
    "ceiling": lambda x: float(math.ceil(x)),
    "factorial": lambda x: float(math.factorial(int(x))) if x == int(x) and x >= 0 else math.nan,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "arcsin": math.asin,
    "arccos": math.acos,
    "arctan": math.atan,
    "sinh": math.sinh,
    "cosh": math.cosh,
    "tanh": math.tanh,
    "sec": lambda x: 1.0 / math.cos(x),
    "csc": lambda x: 1.0 / math.sin(x),
    "cot": lambda x: 1.0 / math.tan(x),
    "sech": lambda x: 1.0 / math.cosh(x),
    "csch": lambda x: 1.0 / math.sinh(x),
    "coth": lambda x: 1.0 / math.tanh(x),
    "arcsec": lambda x: math.acos(1.0 / x),
    "arccsc": lambda x: math.asin(1.0 / x),
    "arccot": lambda x: math.atan(1.0 / x),
    "arcsinh": math.asinh,
    "arccosh": math.acosh,
    "arctanh": math.atanh,
    "arcsech": lambda x: math.acosh(1.0 / x),
    "arccsch": lambda x: math.asinh(1.0 / x),
    "arccoth": lambda x: math.atanh(1.0 / x),
}
_COMPARE: dict[str, Callable[[float, float], bool]] = {
    "eq": lambda a, b: a == b,
    "gt": lambda a, b: a > b,
    "lt": lambda a, b: a < b,
    "geq": lambda a, b: a >= b,
    "leq": lambda a, b: a <= b,
}

Env = Mapping[str, float]
Compiled = Callable[[Env], float]


def op(name: str, *args: Expr) -> Op:
    """A checked operator node."""
    if name not in ARITY:
        raise ExprError(f"unsupported operator {name!r}")
    low, high = ARITY[name]
    if len(args) < low or (high is not None and len(args) > high):
        raise ExprError(f"{name} takes {low}..{high or 'n'} arguments, got {len(args)}")
    return Op(name, tuple(args))


def walk(expr: Expr) -> Iterator[Expr]:
    stack = [expr]
    while stack:
        node = stack.pop()
        yield node
        if isinstance(node, Op):
            stack.extend(node.args)


def size(expr: Expr) -> int:
    return sum(1 for _ in walk(expr))


def depth(expr: Expr) -> int:
    best, stack = 0, [(expr, 1)]
    while stack:
        node, level = stack.pop()
        best = max(best, level)
        if isinstance(node, Op):
            stack.extend((a, level + 1) for a in node.args)
    return best


def check_bounds(expr: Expr) -> Expr:
    if size(expr) > MAX_NODES:
        raise ExprError(f"expression has more than {MAX_NODES} nodes (GC-PRF-001)")
    if depth(expr) > MAX_DEPTH:
        raise ExprError(f"expression nests deeper than {MAX_DEPTH} (GC-PRF-001)")
    return expr


def symbols(expr: Expr) -> set[str]:
    return {n.name for n in walk(expr) if isinstance(n, Sym)}


def operators(expr: Expr) -> set[str]:
    return {n.op for n in walk(expr) if isinstance(n, Op)}


def substitute(expr: Expr, mapping: Mapping[str, Expr]) -> Expr:
    """Replace symbols by expressions (function inlining, renaming)."""
    if isinstance(expr, Sym):
        return mapping.get(expr.name, expr)
    if isinstance(expr, Op):
        return Op(expr.op, tuple(substitute(a, mapping) for a in expr.args))
    return expr


# ------------------------------------------------------------------ compile
def _number(value: float) -> float:
    if math.isnan(value) or math.isinf(value):
        raise EvalError("non-finite result")
    return value


def compile_expr(expr: Expr) -> Compiled:
    """Nested closures evaluating ``expr`` over a symbol -> value map."""
    if isinstance(expr, Num):
        value = expr.value
        return lambda env: value
    if isinstance(expr, Sym):
        name = expr.name

        def lookup(env: Env) -> float:
            try:
                return env[name]
            except KeyError:
                raise EvalError(f"no value for symbol {name!r}") from None

        return lookup
    args = [compile_expr(a) for a in expr.args]
    name = expr.op
    if name == "+":
        return lambda env: math.fsum(f(env) for f in args)
    if name == "*":

        def product(env: Env) -> float:
            out = 1.0
            for f in args:
                out *= f(env)
            return out

        return product
    if name == "-":
        if len(args) == 1:
            only = args[0]
            return lambda env: -only(env)
        a, b = args
        return lambda env: a(env) - b(env)
    if name == "/":
        a, b = args

        def divide(env: Env) -> float:
            denominator = b(env)
            if denominator == 0.0:
                raise EvalError("division by zero")
            return a(env) / denominator

        return divide
    if name == "^":
        a, b = args
        return lambda env: _power(a(env), b(env))
    if name == "root":
        if len(args) == 1:
            only = args[0]
            return lambda env: _power(only(env), 0.5)
        degree, x = args
        return lambda env: _power(x(env), 1.0 / _nonzero(degree(env)))
    if name == "log":
        if len(args) == 1:
            only = args[0]
            return lambda env: _log(only(env), 10.0)
        base, x = args
        return lambda env: _log(x(env), base(env))
    if name in _UNARY:
        fn, only = _UNARY[name], args[0]
        return lambda env: _guard(fn, only(env))
    if name == "min":
        return lambda env: min(f(env) for f in args)
    if name == "max":
        return lambda env: max(f(env) for f in args)
    if name == "rem":
        a, b = args
        return lambda env: math.fmod(a(env), _nonzero(b(env)))
    if name == "quotient":
        a, b = args
        return lambda env: float(math.trunc(a(env) / _nonzero(b(env))))
    if name in _COMPARE:
        test = _COMPARE[name]

        def chained(env: Env) -> float:
            values = [f(env) for f in args]
            return float(all(test(x, y) for x, y in itertools.pairwise(values)))

        return chained
    if name == "neq":
        a, b = args
        return lambda env: float(a(env) != b(env))
    if name == "and":
        return lambda env: float(all(f(env) != 0.0 for f in args))
    if name == "or":
        return lambda env: float(any(f(env) != 0.0 for f in args))
    if name == "xor":
        return lambda env: float(sum(f(env) != 0.0 for f in args) % 2 == 1)
    if name == "not":
        only = args[0]
        return lambda env: float(only(env) == 0.0)
    if name == "implies":
        a, b = args
        return lambda env: float(a(env) == 0.0 or b(env) != 0.0)
    if name == "piecewise":
        pairs = list(zip(args[0::2], args[1::2], strict=False))
        otherwise = args[-1] if len(args) % 2 == 1 else None

        def pick(env: Env) -> float:
            for value, condition in pairs:
                if condition(env) != 0.0:
                    return value(env)
            if otherwise is None:
                raise EvalError("piecewise has no true piece and no otherwise")
            return otherwise(env)

        return pick
    raise EvalError(f"operator {name!r} cannot be evaluated")  # delay: callers rewrite it


def _nonzero(value: float) -> float:
    if value == 0.0:
        raise EvalError("division by zero")
    return value


def _power(base: float, exponent: float) -> float:
    try:
        out = math.pow(base, exponent)
    except (OverflowError, ValueError) as exc:
        raise EvalError(f"{base} ^ {exponent}: {exc}") from None
    return out


def _log(x: float, base: float) -> float:
    try:
        return math.log(x, base)
    except (ValueError, ZeroDivisionError) as exc:
        raise EvalError(f"log({x}, base {base}): {exc}") from None


def _guard(fn: Callable[[float], float], x: float) -> float:
    try:
        return _number(fn(x))
    except (OverflowError, ValueError, ZeroDivisionError) as exc:
        raise EvalError(f"{exc}") from None


def evaluate(expr: Expr, env: Env) -> float:
    return _number(compile_expr(expr)(env))


# ------------------------------------------------------------------- affine
Affine = tuple[float, dict[str, float]]


def affine(expr: Expr, variables: set[str], env: Env) -> Affine | None:
    """``expr`` as ``c + sum(a_i v_i)`` over ``variables`` (others from ``env``); None if not
    affine (a product or quotient of variables, a function of a variable, a piecewise...)."""
    try:
        return _affine(expr, variables, env)
    except EvalError:
        return None


def _affine(expr: Expr, variables: set[str], env: Env) -> Affine | None:
    if isinstance(expr, Num):
        return expr.value, {}
    if isinstance(expr, Sym):
        if expr.name in variables:
            return 0.0, {expr.name: 1.0}
        return evaluate(expr, env), {}
    if not (symbols(expr) & variables):
        return evaluate(expr, env), {}
    parts = [_affine(a, variables, env) for a in expr.args]
    if any(p is None for p in parts):
        return None
    terms = [p for p in parts if p is not None]
    if expr.op == "+":
        return _sum(terms, [1.0] * len(terms))
    if expr.op == "-":
        if len(terms) == 1:
            return _sum(terms, [-1.0])
        return _sum(terms, [1.0, -1.0])
    if expr.op == "*":
        constant = 1.0
        linear: Affine | None = None
        for term in terms:
            if term[1]:
                if linear is not None:
                    return None
                linear = term
            else:
                constant *= term[0]
        if linear is None:  # unreachable: some argument mentions a variable
            return None
        return _sum([linear], [constant])
    if expr.op == "/":
        numerator, denominator = terms
        if denominator[1] or denominator[0] == 0.0:
            return None
        return _sum([numerator], [1.0 / denominator[0]])
    return None


def _sum(terms: list[Affine], weights: list[float]) -> Affine:
    constant = math.fsum(w * t[0] for t, w in zip(terms, weights, strict=True))
    coefficients: dict[str, float] = {}
    for (_, coefs), weight in zip(terms, weights, strict=True):
        for name, value in coefs.items():
            coefficients[name] = coefficients.get(name, 0.0) + weight * value
    return constant, {k: v for k, v in coefficients.items() if v != 0.0}


# ------------------------------------------------------------------ printing
_INFIX = {"+": " + ", "*": " * ", "/": " / ", "^": "^"}
_PRECEDENCE = {"+": 1, "-": 1, "*": 2, "/": 2, "^": 3}


def to_infix(expr: Expr) -> str:
    """A readable, deterministic rendering (metadata and documentation, not re-parsed)."""
    return _infix(expr, 0)


def _infix(expr: Expr, outer: int) -> str:
    if isinstance(expr, Num):
        value = expr.value
        return str(int(value)) if value == int(value) and abs(value) < 1e15 else repr(value)
    if isinstance(expr, Sym):
        return "time" if expr.name == TIME else expr.name
    level = _PRECEDENCE.get(expr.op, 4)
    if expr.op in _INFIX and expr.args:
        text = _INFIX[expr.op].join(_infix(a, level + (i > 0)) for i, a in enumerate(expr.args))
    elif expr.op == "-" and len(expr.args) == 2:
        text = f"{_infix(expr.args[0], level)} - {_infix(expr.args[1], level + 1)}"
    elif expr.op == "-":
        text, level = f"-{_infix(expr.args[0], 3)}", 3
    else:
        inner = ", ".join(_infix(a, 0) for a in expr.args)
        return f"{expr.op}({inner})"
    return f"({text})" if level < outer else text
