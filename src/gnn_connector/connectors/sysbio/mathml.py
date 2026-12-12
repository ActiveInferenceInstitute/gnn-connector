"""MathML content markup -> :mod:`.expr` (the subset SBML Level 3 and CellML 2.0 use).

Supported: ``cn`` (``integer``, ``real``, ``double``, ``e-notation``,
``rational``), ``ci``, the SBML ``csymbol``s ``time``, ``avogadro`` and
``delay``, ``apply`` over the operators in :data:`.expr.ARITY` (with ``degree``
and ``logbase`` qualifiers), ``piecewise``, the constants ``true``, ``false``,
``pi``, ``exponentiale``, ``infinity`` and ``notanumber``, ``lambda`` (function
definitions), ``semantics`` (its annotations are ignored) and calls of
user-defined functions (``apply`` headed by ``ci``), which :func:`inline`
expands. CellML's ``diff`` is read as a marker for derivatives. Anything else
(``rateOf``, vectors, sets, ...) is :class:`.expr.Unsupported`.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from xml.etree.ElementTree import Element

from gnn_connector.connectors.sysbio import expr as ex
from gnn_connector.connectors.sysbio.xml import local

MATHML_NS = "http://www.w3.org/1998/Math/MathML"
SBML_SYMBOLS = "http://www.sbml.org/sbml/symbols/"
CALL = "call:"
DIFF = "diff"

_OPERATORS = {
    "plus": "+",
    "times": "*",
    "minus": "-",
    "divide": "/",
    "power": "^",
    **{
        name: name
        for name in (
            "root",
            "log",
            "ln",
            "exp",
            "abs",
            "floor",
            "ceiling",
            "factorial",
            "sin",
            "cos",
            "tan",
            "arcsin",
            "arccos",
            "arctan",
            "sinh",
            "cosh",
            "tanh",
            "sec",
            "csc",
            "cot",
            "sech",
            "csch",
            "coth",
            "arcsec",
            "arccsc",
            "arccot",
            "arcsinh",
            "arccosh",
            "arctanh",
            "arcsech",
            "arccsch",
            "arccoth",
            "min",
            "max",
            "rem",
            "quotient",
            "eq",
            "neq",
            "gt",
            "lt",
            "geq",
            "leq",
            "and",
            "or",
            "xor",
            "not",
            "implies",
        )
    },
}
_CONSTANTS = {
    "true": 1.0,
    "false": 0.0,
    "pi": math.pi,
    "exponentiale": math.e,
    "infinity": math.inf,
    "notanumber": math.nan,
}


@dataclass(frozen=True)
class Lambda:
    params: tuple[str, ...]
    body: ex.Expr


def _text(element: Element) -> str:
    return "".join(element.itertext()).strip()


def _cn(element: Element) -> ex.Num:
    kind = element.get("type", "real")
    parts = [(element.text or "").strip()] + [(c.tail or "").strip() for c in element]
    try:
        if kind == "integer":
            return ex.Num(float(int(_text(element), int(element.get("base", "10")))))
        if kind in ("real", "double"):
            return ex.Num(float(_text(element)))
        if kind == "e-notation":
            return ex.Num(float(parts[0]) * 10.0 ** float(parts[1]))
        if kind == "rational":
            return ex.Num(float(parts[0]) / float(parts[1]))
    except (ValueError, IndexError, ZeroDivisionError, OverflowError) as exc:
        raise ex.ExprError(f"bad <cn type={kind!r}>: {exc}") from None
    raise ex.ExprError(f"unsupported <cn type={kind!r}>")


def _csymbol(element: Element) -> str:
    url = element.get("definitionURL", "")
    if url.startswith(SBML_SYMBOLS):
        return url[len(SBML_SYMBOLS) :]
    raise ex.Unsupported(f"unsupported csymbol {url or _text(element)!r}")


def read(element: Element, level: int = 0) -> ex.Expr:
    """One MathML content element (not ``<math>``) as an expression."""
    if level > ex.MAX_DEPTH:
        raise ex.ExprError(f"expression nests deeper than {ex.MAX_DEPTH} (GC-PRF-001)")
    tag = local(element.tag)
    if tag == "cn":
        return _cn(element)
    if tag == "ci":
        name = _text(element)
        if not name:
            raise ex.ExprError("empty <ci>")
        return ex.Sym(name)
    if tag == "csymbol":
        kind = _csymbol(element)
        if kind == "time":
            return ex.Sym(ex.TIME)
        if kind == "avogadro":
            return ex.Num(ex.AVOGADRO)
        raise ex.Unsupported(f"csymbol {kind!r} is not supported")
    if tag in _CONSTANTS:
        return ex.Num(_CONSTANTS[tag])
    if tag == "semantics":
        first = next(iter(element), None)
        if first is None:
            raise ex.ExprError("empty <semantics>")
        return read(first, level + 1)
    if tag == "piecewise":
        args: list[ex.Expr] = []
        otherwise = None
        for piece in element:
            kind = local(piece.tag)
            parts = list(piece)
            if kind == "piece" and len(parts) == 2:
                args += [read(parts[0], level + 1), read(parts[1], level + 1)]
            elif kind == "otherwise" and len(parts) == 1:
                otherwise = read(parts[0], level + 1)
            else:
                raise ex.ExprError(f"malformed <piecewise> child <{kind}>")
        if otherwise is not None:
            args.append(otherwise)
        return ex.op("piecewise", *args)
    if tag == "apply":
        return _apply(element, level)
    raise ex.Unsupported(f"unsupported MathML element <{tag}>")


def _apply(element: Element, level: int) -> ex.Expr:
    parts = list(element)
    if not parts:
        raise ex.ExprError("empty <apply>")
    head, rest = parts[0], parts[1:]
    kind = local(head.tag)
    qualifiers = {local(p.tag): p for p in rest if local(p.tag) in ("degree", "logbase", "bvar")}
    operands = [
        read(p, level + 1) for p in rest if local(p.tag) not in ("degree", "logbase", "bvar")
    ]
    if kind == "ci":
        return ex.Op(CALL + _text(head), tuple(operands))
    if kind == "csymbol":
        symbol = _csymbol(head)
        if symbol == "delay":
            return ex.op("delay", *operands)
        raise ex.Unsupported(f"csymbol {symbol!r} is not supported")
    if kind == "diff":
        bvar = qualifiers.get("bvar")
        if bvar is None or len(operands) != 1 or not isinstance(operands[0], ex.Sym):
            raise ex.ExprError("<diff> needs a <bvar> and one variable")
        variable = read(next(iter(bvar)))
        return ex.Op(DIFF, (variable, operands[0]))
    if kind not in _OPERATORS:
        raise ex.Unsupported(f"unsupported MathML operator <{kind}>")
    name = _OPERATORS[kind]
    if name in ("root", "log"):
        qualifier = qualifiers.get("degree" if name == "root" else "logbase")
        if qualifier is not None:
            inner = list(qualifier)
            if len(inner) != 1:
                raise ex.ExprError(f"malformed <{local(qualifier.tag)}>")
            return ex.op(name, read(inner[0], level + 1), *operands)
        if name == "root":
            return ex.op("root", ex.Num(2.0), *operands)
    return ex.op(name, *operands)


def read_math(math_element: Element) -> ex.Expr:
    """``<math>`` with exactly one content child."""
    parts = [c for c in math_element if local(c.tag) != "annotation"]
    if local(math_element.tag) != "math" or len(parts) != 1:
        raise ex.ExprError("<math> must hold exactly one expression")
    return ex.check_bounds(read(parts[0]))


def read_lambda(math_element: Element) -> Lambda:
    """A function definition's ``<math><lambda><bvar/>... body</lambda></math>``."""
    parts = list(math_element)
    if len(parts) == 1 and local(parts[0].tag) == "semantics":
        parts = [next(iter(parts[0]))]
    if len(parts) != 1 or local(parts[0].tag) != "lambda":
        raise ex.ExprError("a function definition holds one <lambda>")
    params: list[str] = []
    body: ex.Expr | None = None
    for item in parts[0]:
        if local(item.tag) == "bvar":
            params.append(_text(item))
        elif body is None:
            body = read(item)
        else:
            raise ex.ExprError("<lambda> has more than one body")
    if body is None:
        raise ex.ExprError("<lambda> has no body")
    return Lambda(tuple(params), ex.check_bounds(body))


def inline(expression: ex.Expr, functions: Mapping[str, Lambda], _depth: int = 0) -> ex.Expr:
    """Expand calls of user-defined functions (recursion is refused by depth)."""
    if _depth > 32:
        raise ex.ExprError("function definitions nest deeper than 32 (recursive?)")
    if not isinstance(expression, ex.Op):
        return expression
    args = tuple(inline(a, functions, _depth) for a in expression.args)
    if expression.op.startswith(CALL):
        name = expression.op[len(CALL) :]
        if name not in functions:
            raise ex.ExprError(f"call of undefined function {name!r}")
        fn = functions[name]
        if len(args) != len(fn.params):
            raise ex.ExprError(f"{name} takes {len(fn.params)} arguments, got {len(args)}")
        body = ex.check_bounds(ex.substitute(fn.body, dict(zip(fn.params, args, strict=True))))
        return ex.check_bounds(inline(body, functions, _depth + 1))
    return ex.Op(expression.op, args)
