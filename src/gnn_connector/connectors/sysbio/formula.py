"""PEtab math expressions (infix text) -> :mod:`.expr`.

The grammar is the one PEtab specifies ("Math expressions syntax", PEtab v2
specification; PEtab v1 says only "plain text formula expression"):

* numbers ``\\d*(\\.\\d+)?([eE][-+]?\\d+)?``, ``inf``, ``true``, ``false``;
  identifiers ``[A-Za-z_][A-Za-z0-9_]*``; ``time`` is the model time;
* operators by precedence: calls and parentheses; ``^`` (right to left);
  unary ``+``, ``-``, ``!``; ``*``, ``/``; ``+``, ``-``; ``<``, ``<=``, ``>``,
  ``>=``, ``==``, ``!=``; ``&&``, ``||``;
* functions ``pow``, ``exp``, ``sqrt``, ``log(a[, b])`` (base ``b``, natural
  without it), ``ln``, ``log2``, ``log10``, the trigonometric and hyperbolic
  functions and their inverses, ``piecewise``, ``abs``, ``sign``, ``min``,
  ``max``.

Anything else (``**``, implicit multiplication, unknown functions, ``e``/``pi``
as constants) is a :class:`FormulaError`.
"""

from __future__ import annotations

import math
import re

from gnn_connector.connectors.sysbio import expr as ex

MAX_LENGTH = 10_000
MAX_NESTING = 100  # parentheses, unary operators, powers and calls (recursion stays bounded)
_TOKEN = re.compile(
    r"\s*(?:(?P<num>(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][-+]?\d+)?)"
    r"|(?P<id>[A-Za-z_][A-Za-z0-9_]*)"
    r"|(?P<op>&&|\|\||<=|>=|==|!=|[-+*/^()!<>,]))"
)
_UNARY_FUNCTIONS = {
    "exp": "exp",
    "ln": "ln",
    "abs": "abs",
    **{
        name: name
        for name in (
            "sin",
            "cos",
            "tan",
            "cot",
            "sec",
            "csc",
            "arcsin",
            "arccos",
            "arctan",
            "arccot",
            "arcsec",
            "arccsc",
            "sinh",
            "cosh",
            "tanh",
            "coth",
            "sech",
            "csch",
            "arcsinh",
            "arccosh",
            "arctanh",
            "arccoth",
            "arcsech",
            "arccsch",
        )
    },
}
_COMPARE = {"<": "lt", "<=": "leq", ">": "gt", ">=": "geq", "==": "eq", "!=": "neq"}


class FormulaError(ValueError):
    """Text that is not a PEtab math expression."""


def _tokens(text: str) -> list[str]:
    out: list[str] = []
    position = 0
    text = text.rstrip()
    while position < len(text):
        match = _TOKEN.match(text, position)
        if match is None or match.end() == position:
            raise FormulaError(f"unexpected {text[position : position + 10]!r} at {position}")
        out.append(match.group(match.lastgroup or "op"))
        position = match.end()
    return out


class _Parser:
    def __init__(self, text: str) -> None:
        if len(text) > MAX_LENGTH:
            raise FormulaError(f"formula longer than {MAX_LENGTH} characters (GC-PRF-001)")
        self.tokens = _tokens(text)
        self.at = 0
        self.level = 0

    def peek(self) -> str | None:
        return self.tokens[self.at] if self.at < len(self.tokens) else None

    def take(self, expected: str | None = None) -> str:
        token = self.peek()
        if token is None or (expected is not None and token != expected):
            raise FormulaError(f"expected {expected or 'more input'}, found {token or 'the end'}")
        self.at += 1
        return token

    def parse(self) -> ex.Expr:
        if not self.tokens:
            raise FormulaError("empty formula")
        out = self.logical()
        if self.peek() is not None:
            raise FormulaError(f"unexpected {self.peek()!r}")
        return ex.check_bounds(out)

    def nest(self) -> None:
        self.level += 1
        if self.level > MAX_NESTING:
            raise FormulaError(f"formula nests deeper than {MAX_NESTING} (GC-PRF-001)")

    def logical(self) -> ex.Expr:
        left = self.comparison()
        while self.peek() in ("&&", "||"):
            name = "and" if self.take() == "&&" else "or"
            left = ex.op(name, left, self.comparison())
        return left

    def comparison(self) -> ex.Expr:
        left = self.additive()
        while self.peek() in _COMPARE:
            left = ex.op(_COMPARE[self.take()], left, self.additive())
        return left

    def additive(self) -> ex.Expr:
        left = self.multiplicative()
        while self.peek() in ("+", "-"):
            sign = self.take()
            right = self.multiplicative()
            left = ex.op("+", left, right) if sign == "+" else ex.op("-", left, right)
        return left

    def multiplicative(self) -> ex.Expr:
        left = self.unary()
        while self.peek() in ("*", "/"):
            name = self.take()
            if self.peek() == "*":
                raise FormulaError("'**' is not PEtab syntax; use '^'")
            left = ex.op(name, left, self.unary())
        return left

    def unary(self) -> ex.Expr:
        item = self.peek()
        if item in ("+", "-", "!"):
            self.take()
            self.nest()
            operand = self.unary()
            self.level -= 1
            if item == "+":
                return operand
            return ex.op("-", operand) if item == "-" else ex.op("not", operand)
        return self.power()

    def power(self) -> ex.Expr:
        base = self.atom()
        if self.peek() == "^":
            self.take()
            self.nest()
            exponent = self.unary()  # right to left: a^b^c = a^(b^c)
            self.level -= 1
            return ex.op("^", base, exponent)
        return base

    def atom(self) -> ex.Expr:
        item = self.take()
        if item == "(":
            self.nest()
            inner = self.logical()
            self.level -= 1
            self.take(")")
            return inner
        if re.fullmatch(r"(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][-+]?\d+)?", item):
            return ex.Num(float(item))
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", item):
            raise FormulaError(f"unexpected {item!r}")
        if self.peek() == "(":
            return self.call(item)
        constants = {"inf": math.inf, "true": 1.0, "false": 0.0}
        if item in constants:
            return ex.Num(constants[item])
        return ex.Sym(ex.TIME if item == "time" else item)

    def call(self, name: str) -> ex.Expr:
        self.take("(")
        self.nest()
        args = [self.logical()]
        while self.peek() == ",":
            self.take()
            args.append(self.logical())
        self.take(")")
        self.level -= 1
        return function(name, args)


def function(name: str, args: list[ex.Expr]) -> ex.Expr:
    """A PEtab function call as an expression."""
    count = len(args)
    try:
        if name in _UNARY_FUNCTIONS and count == 1:
            return ex.op(_UNARY_FUNCTIONS[name], args[0])
        if name == "pow" and count == 2:
            return ex.op("^", *args)
        if name == "sqrt" and count == 1:
            return ex.op("root", ex.Num(2.0), args[0])
        if name == "log" and count == 1:
            return ex.op("ln", args[0])
        if name == "log" and count == 2:  # log(a, b): the logarithm of a with base b
            return ex.op("log", args[1], args[0])
        if name in ("log2", "log10") and count == 1:
            return ex.op("log", ex.Num(2.0 if name == "log2" else 10.0), args[0])
        if name in ("min", "max") and count == 2:
            return ex.op(name, *args)
        if name == "sign" and count == 1:
            x = args[0]
            return ex.op(
                "piecewise",
                ex.Num(1.0),
                ex.op("gt", x, ex.Num(0.0)),
                ex.Num(-1.0),
                ex.op("lt", x, ex.Num(0.0)),
                ex.Num(0.0),
            )
        if name == "piecewise" and count % 2 == 1:
            return ex.op("piecewise", *args)
    except ex.ExprError as exc:
        raise FormulaError(str(exc)) from None
    raise FormulaError(f"{name}() with {count} argument(s) is not a PEtab function")


def parse_formula(text: str) -> ex.Expr:
    return _Parser(text).parse()
