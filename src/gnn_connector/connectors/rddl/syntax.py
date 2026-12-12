"""RDDL text: tokens, blocks and expressions (the subset ``rddl.ippc`` reads).

The lexical rules and the grammar are pyRDDLGym 2.7's (``core/parser/parser.py``,
a ply grammar based on Thiago Bueno's pyrddl; see ``docs/audits/rddl.ippc.md``):

* identifiers ``[A-Za-z]([A-Za-z0-9_-]*[A-Za-z0-9])?`` with an optional prime
  (``moisture'``), variables ``?x``, enum literals ``@dry``, doubles
  ``[0-9]*\\.[0-9]+`` (no exponent), integers; ``//`` comments only;
* blocks ``domain``, ``non-fluents`` and ``instance`` (``policy`` blocks are
  unsupported); domain sections ``requirements``, ``types``, ``pvariables``,
  ``cpfs``/``cdfs``, ``reward``, ``termination``, ``action-preconditions``,
  ``state-action-constraints``, ``state-invariants``;
* expressions with yacc's precedence (lowest first): ``<=>``, ``=>``, ``|``,
  ``^``/``&``, relations, ``+``/``-``, ``*``/``/``, unary ``~``/``-``/``+``;
  ``if``, ``switch``, quantifiers and aggregations take everything to their
  right (their ``%prec`` is below every binary operator).

Constructs outside the subset parse to an :class:`Unsupported` node (or raise
:class:`RddlUnsupported` where no node can stand in), so a document that uses
them is ``unsupported``, never misread. Inputs are bounded: bytes, tokens and
expression nesting (:class:`RddlLimit`).
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

MAX_BYTES = 4 * 1024 * 1024
MAX_TOKENS = 400_000
MAX_DEPTH = 120

# pyRDDLGym 2.7 reserved words (RDDLlex.reserved), token type by lexeme.
RESERVED = frozenset(
    {
        "domain", "instance", "horizon", "discount", "objects", "init-state",
        "requirements", "state-action-constraints", "action-preconditions", "termination",
        "state-invariants", "types", "object", "bool", "int", "real", "neg-inf", "pos-inf",
        "pvariables", "non-fluent", "non-fluents", "state-fluent", "interm-fluent",
        "derived-fluent", "observ-fluent", "action-fluent", "param-fluent", "level",
        "default", "max-nondef-actions", "terminate-when", "terminal", "cpfs", "cdfs",
        "policy", "reward", "forall", "exists", "argmax", "argmin", "true", "false", "if",
        "then", "else", "switch", "case", "otherwise", "KronDelta", "DiracDelta", "Uniform",
        "Bernoulli", "Discrete", "UnnormDiscrete", "Normal", "Poisson", "Exponential",
        "Weibull", "Gamma", "Binomial", "NegativeBinomial", "Beta", "Geometric", "Pareto",
        "Student", "Gumbel", "Laplace", "Cauchy", "Gompertz", "ChiSquare", "Kumaraswamy",
        "MultivariateNormal", "MultivariateStudent", "Dirichlet", "Multinomial", "det",
        "inverse", "pinverse", "cholesky", "row", "col",
    }
)  # fmt: skip
RANDOM = frozenset(
    {
        "KronDelta", "DiracDelta", "Uniform", "Bernoulli", "Discrete", "UnnormDiscrete",
        "Normal", "Poisson", "Exponential", "Weibull", "Gamma", "Binomial",
        "NegativeBinomial", "Beta", "Geometric", "Pareto", "Student", "Gumbel", "Laplace",
        "Cauchy", "Gompertz", "ChiSquare", "Kumaraswamy", "MultivariateNormal",
        "MultivariateStudent", "Dirichlet", "Multinomial",
    }
)  # fmt: skip
AGGREGATIONS = frozenset({"sum", "prod", "avg", "minimum", "maximum"})
FLUENT_KINDS = {
    "non-fluent": "non-fluent",
    "state-fluent": "state",
    "action-fluent": "action",
    "observ-fluent": "observ",
    "interm-fluent": "interm",
    "derived-fluent": "derived",
}

_NAME = r"[A-Za-z0-9_\-]*[A-Za-z0-9]"
_TOKEN = re.compile(
    r"(?P<ws>[ \t\r\n]+)"
    r"|(?P<comment>//[^\r\n]*)"
    rf"|(?P<ident>[A-Za-z](?:{_NAME})?'?)"
    rf"|(?P<var>\?{_NAME})"
    rf"|(?P<enum>@{_NAME})"
    r"|(?P<double>[0-9]*\.[0-9]+)"
    r"|(?P<integer>[0-9]+)"
    r"|(?P<op><=>|=>|==|~=|<=|>=|[<>=^&|~+\-*/(){}\[\],:;_$?.])"
)
BINARY = {  # operator -> precedence (higher binds tighter); all left-associative
    "<=>": 1,
    "=>": 2,
    "|": 3,
    "^": 4,
    "&": 4,
    "==": 6,
    "~=": 6,
    "<": 6,
    "<=": 6,
    ">": 6,
    ">=": 6,
    "+": 7,
    "-": 7,
    "*": 8,
    "/": 8,
}


class RddlError(ValueError):
    """Not RDDL this reader can read (``failed``)."""

    def __init__(self, message: str, line: int | None = None) -> None:
        super().__init__(f"line {line}: {message}" if line else message)
        self.line = line


class RddlUnsupported(RddlError):
    """RDDL outside the subset (``unsupported``)."""


class RddlLimit(RddlError):
    """Input above a size cap (``refused``)."""


@dataclass(frozen=True)
class Token:
    kind: str  # ident | keyword | var | enum | double | integer | op | eof
    text: str
    line: int


# ------------------------------------------------------------------ expressions
@dataclass(frozen=True)
class Const:
    value: bool | int | Fraction


@dataclass(frozen=True)
class Enum:
    name: str  # without the @


@dataclass(frozen=True)
class Var:
    name: str  # with the ?


@dataclass(frozen=True)
class PVar:
    name: str  # without the prime
    args: tuple[Any, ...]
    primed: bool = False
    bare: bool = False  # written without parentheses (a 0-ary fluent or an object)


@dataclass(frozen=True)
class Unary:
    op: str
    arg: Any


@dataclass(frozen=True)
class Binary:
    op: str
    left: Any
    right: Any


@dataclass(frozen=True)
class Quant:
    op: str  # forall | exists | sum | prod | avg | minimum | maximum
    variables: tuple[tuple[str, str], ...]  # (?x, type)
    body: Any


@dataclass(frozen=True)
class If:
    cond: Any
    then: Any
    other: Any


@dataclass(frozen=True)
class Switch:
    subject: Any
    cases: tuple[tuple[Any, Any], ...]  # (term, expression)
    default: Any | None


@dataclass(frozen=True)
class Random:
    kind: str  # Bernoulli | KronDelta | Discrete | UnnormDiscrete
    args: tuple[Any, ...]
    type: str | None = None  # Discrete's enum type
    cases: tuple[tuple[str, Any], ...] = ()  # Discrete: (literal without @, probability)


@dataclass(frozen=True)
class Func:
    name: str
    args: tuple[Any, ...]


@dataclass(frozen=True)
class Unsupported:
    construct: str
    line: int


# ------------------------------------------------------------------ blocks
@dataclass
class PVarDecl:
    name: str
    params: tuple[str, ...]
    kind: str  # non-fluent | state | action | observ | interm | derived
    range: str  # bool | int | real | <type>
    default: Any = None
    line: int = 0


@dataclass
class Domain:
    name: str
    requirements: list[str] = field(default_factory=list)
    object_types: list[str] = field(default_factory=list)
    enums: dict[str, list[str]] = field(default_factory=dict)
    pvariables: dict[str, PVarDecl] = field(default_factory=dict)
    cpfs: dict[str, tuple[tuple[str, ...], Any, int]] = field(default_factory=dict)
    reward: Any = None
    preconditions: list[Any] = field(default_factory=list)
    invariants: list[Any] = field(default_factory=list)
    terminations: list[Any] = field(default_factory=list)


@dataclass
class Assignment:
    name: str
    args: tuple[str, ...]
    value: Any  # bool | int | Fraction | str (enum or object, without @)
    line: int


@dataclass
class NonFluents:
    name: str
    domain: str | None = None
    objects: dict[str, list[str]] = field(default_factory=dict)
    values: list[Assignment] = field(default_factory=list)


@dataclass
class Instance:
    name: str
    domain: str | None = None
    non_fluents: str | None = None
    objects: dict[str, list[str]] = field(default_factory=dict)
    init: list[Assignment] = field(default_factory=list)
    max_nondef: int | None = None  # None: pos-inf
    horizon: int | None = None
    discount: Fraction | None = None


@dataclass
class Document:
    domains: list[Domain] = field(default_factory=list)
    non_fluents: list[NonFluents] = field(default_factory=list)
    instances: list[Instance] = field(default_factory=list)


# ------------------------------------------------------------------ lexer
def tokenize(text: str, max_tokens: int = MAX_TOKENS) -> list[Token]:
    out: list[Token] = []
    line, pos = 1, 0
    while pos < len(text):
        match = _TOKEN.match(text, pos)
        if match is None:
            raise RddlError(f"unexpected character {text[pos]!r}", line)
        kind = match.lastgroup or ""
        lexeme = match.group()
        if kind == "ident" and lexeme in RESERVED:
            kind = "keyword"
        if kind not in ("ws", "comment"):
            out.append(Token(kind, lexeme, line))
            if len(out) > max_tokens:
                raise RddlLimit(f"more than {max_tokens} tokens")
        line += lexeme.count("\n")
        pos = match.end()
    out.append(Token("eof", "", line))
    return out


# ------------------------------------------------------------------ parser
class Parser:
    def __init__(self, tokens: list[Token], max_depth: int = MAX_DEPTH) -> None:
        self.tokens = tokens
        self.pos = 0
        self.depth = 0
        self.max_depth = max_depth

    # -- token helpers
    @property
    def tok(self) -> Token:
        return self.tokens[self.pos]

    def peek(self, offset: int = 1) -> Token:
        return self.tokens[min(self.pos + offset, len(self.tokens) - 1)]

    def at(self, text: str) -> bool:
        return self.tok.text == text and self.tok.kind in ("op", "keyword")

    def advance(self) -> Token:
        tok = self.tok
        self.pos = min(self.pos + 1, len(self.tokens) - 1)
        return tok

    def expect(self, text: str) -> Token:
        if not self.at(text):
            raise RddlError(
                f"expected {text!r}, found {self.tok.text or 'end of input'!r}", self.tok.line
            )
        return self.advance()

    def accept(self, text: str) -> bool:
        if self.at(text):
            self.advance()
            return True
        return False

    def ident(self) -> str:
        tok = self.tok
        if tok.kind != "ident":
            raise RddlError(f"expected a name, found {tok.text or 'end of input'!r}", tok.line)
        self.advance()
        return tok.text

    # -- document
    def document(self) -> Document:
        doc = Document()
        while self.tok.kind != "eof":
            if self.accept("domain"):
                doc.domains.append(self.domain())
            elif self.accept("non-fluents"):
                doc.non_fluents.append(self.non_fluents())
            elif self.accept("instance"):
                doc.instances.append(self.instance())
            elif self.at("policy"):
                raise RddlUnsupported("policy blocks are not read", self.tok.line)
            else:
                raise RddlError(f"expected a block, found {self.tok.text!r}", self.tok.line)
        return doc

    def domain(self) -> Domain:
        dom = Domain(self.ident())
        self.expect("{")
        if self.accept("requirements"):
            self.accept("=")
            self.expect("{")
            while not self.at("}"):
                dom.requirements.append(self.advance().text)
                self.accept(",")
            self.expect("}")
            self.expect(";")
        while not self.accept("}"):
            line = self.tok.line
            if self.accept("types"):
                self.types(dom)
            elif self.accept("pvariables"):
                self.pvariables(dom)
            elif self.accept("cpfs") or self.accept("cdfs"):
                self.cpfs(dom)
            elif self.accept("reward"):
                self.expect("=")
                dom.reward = self.expr()
                self.expect(";")
            elif self.at("termination"):
                self.advance()
                dom.terminations.extend(self.expression_list())
            elif self.accept("action-preconditions") or self.accept("state-action-constraints"):
                dom.preconditions.extend(self.expression_list())
            elif self.accept("state-invariants"):
                dom.invariants.extend(self.expression_list())
            else:
                raise RddlError(f"unexpected {self.tok.text!r} in the domain", line)
        return dom

    def types(self, dom: Domain) -> None:
        self.expect("{")
        while not self.accept("}"):
            line = self.tok.line
            name = self.ident()
            self.expect(":")
            if self.accept("object"):
                dom.object_types.append(name)
            else:
                self.expect("{")
                values = []
                while not self.at("}"):
                    tok = self.advance()
                    if tok.kind != "enum":
                        raise RddlError(f"type {name}: expected an @value", tok.line)
                    values.append(tok.text[1:])
                    if not self.accept(","):
                        break
                self.expect("}")
                if name in dom.enums:
                    raise RddlError(f"type {name} declared twice", line)
                dom.enums[name] = values
            self.expect(";")
        self.expect(";")

    def pvariables(self, dom: Domain) -> None:
        self.expect("{")
        while not self.accept("}"):
            line = self.tok.line
            name = self.ident()
            params: list[str] = []
            if self.accept("("):
                while True:
                    params.append(self.type_spec())
                    if not self.accept(","):
                        break
                self.expect(")")
            self.expect(":")
            self.expect("{")
            kind_tok = self.advance()
            kind = FLUENT_KINDS.get(kind_tok.text)
            if kind is None:
                if kind_tok.text == "param-fluent":
                    raise RddlUnsupported("param-fluent (policy) variables", kind_tok.line)
                raise RddlError(f"{name}: unknown variable kind {kind_tok.text!r}", kind_tok.line)
            self.expect(",")
            prange = self.type_spec()
            default = None
            if self.accept(","):
                if self.accept("default") or self.accept("level"):
                    self.expect("=")
                    default = self.range_const()
                else:
                    raise RddlError(f"{name}: expected default or level", self.tok.line)
            self.expect("}")
            self.expect(";")
            if name in dom.pvariables:
                raise RddlError(f"variable {name} declared twice", line)
            dom.pvariables[name] = PVarDecl(name, tuple(params), kind, prange, default, line)
        self.expect(";")

    def type_spec(self) -> str:
        tok = self.advance()
        if tok.kind == "ident" or tok.text in ("int", "real", "bool"):
            return tok.text
        raise RddlError(f"expected a type, found {tok.text!r}", tok.line)

    def range_const(self) -> Any:
        tok = self.advance()
        if tok.text in ("true", "false"):
            return tok.text == "true"
        if tok.text == "-":
            number = self.advance()
            if number.kind == "integer":
                return -int(number.text)
            if number.kind == "double":
                return -Fraction(number.text)
            raise RddlError("expected a number after '-'", tok.line)
        if tok.kind == "integer":
            return int(tok.text)
        if tok.kind == "double":
            return Fraction(tok.text)
        if tok.kind == "enum":
            return tok.text[1:]
        if tok.kind == "ident":
            return tok.text
        if tok.text in ("pos-inf", "neg-inf"):
            raise RddlUnsupported("infinite constants", tok.line)
        raise RddlError(f"expected a constant, found {tok.text!r}", tok.line)

    def cpfs(self, dom: Domain) -> None:
        self.expect("{")
        while not self.accept("}"):
            line = self.tok.line
            name = self.ident()
            variables: list[str] = []
            if self.accept("("):
                while not self.at(")"):
                    tok = self.advance()
                    if tok.kind != "var":
                        raise RddlError(f"CPF {name}: expected a ?variable", tok.line)
                    variables.append(tok.text)
                    if not self.accept(","):
                        break
                self.expect(")")
            self.expect("=")
            body = self.expr()
            self.expect(";")
            if name in dom.cpfs:
                raise RddlError(f"CPF {name} defined twice", line)
            dom.cpfs[name] = (tuple(variables), body, line)
        self.expect(";")

    def expression_list(self) -> list[Any]:
        self.expect("{")
        out = []
        while not self.accept("}"):
            out.append(self.expr())
            self.expect(";")
        self.expect(";")
        return out

    def non_fluents(self) -> NonFluents:
        block = NonFluents(self.ident())
        self.expect("{")
        while not self.accept("}"):
            if self.accept("domain"):
                self.expect("=")
                block.domain = self.ident()
                self.expect(";")
            elif self.accept("objects"):
                self.objects(block.objects)
            elif self.accept("non-fluents"):
                block.values.extend(self.assignments())
            else:
                raise RddlError(f"unexpected {self.tok.text!r} in non-fluents", self.tok.line)
        self.accept(";")
        return block

    def instance(self) -> Instance:
        block = Instance(self.ident())
        self.expect("{")
        while not self.accept("}"):
            line = self.tok.line
            if self.accept("domain"):
                self.expect("=")
                block.domain = self.ident()
            elif self.accept("non-fluents"):
                self.expect("=")
                block.non_fluents = self.ident()
            elif self.accept("objects"):
                self.objects(block.objects)
                continue
            elif self.accept("init-state"):
                block.init.extend(self.assignments())
                continue
            elif self.accept("max-nondef-actions"):
                self.expect("=")
                block.max_nondef = self.positive_or_inf()
            elif self.accept("horizon"):
                self.expect("=")
                if self.at("terminate-when"):
                    raise RddlUnsupported("horizon = terminate-when(...)", line)
                block.horizon = self.positive_or_inf()
            elif self.accept("discount"):
                self.expect("=")
                tok = self.advance()
                if tok.kind != "double":
                    raise RddlError("discount must be a decimal number", tok.line)
                block.discount = Fraction(tok.text)
            else:
                raise RddlError(f"unexpected {self.tok.text!r} in the instance", line)
            self.expect(";")
        self.accept(";")
        return block

    def positive_or_inf(self) -> int | None:
        tok = self.advance()
        if tok.text == "pos-inf":
            return None
        if tok.kind != "integer":
            raise RddlError("expected an integer or pos-inf", tok.line)
        return int(tok.text)

    def objects(self, out: dict[str, list[str]]) -> None:
        self.expect("{")
        while not self.accept("}"):
            name = self.ident()
            self.expect(":")
            self.expect("{")
            values = out.setdefault(name, [])
            while not self.at("}"):
                tok = self.advance()
                if tok.kind not in ("ident", "enum"):
                    raise RddlError(f"objects of {name}: expected a name", tok.line)
                values.append(tok.text.lstrip("@"))
                if not self.accept(","):
                    break
            self.expect("}")
            self.expect(";")
        self.expect(";")

    def assignments(self) -> list[Assignment]:
        self.expect("{")
        out = []
        while not self.accept("}"):
            line = self.tok.line
            negated = self.accept("~")
            name = self.ident()
            args: list[str] = []
            if self.accept("("):
                while not self.at(")"):
                    tok = self.advance()
                    if tok.kind not in ("ident", "enum"):
                        raise RddlError(f"{name}: expected an object", tok.line)
                    args.append(tok.text.lstrip("@"))
                    if not self.accept(","):
                        break
                self.expect(")")
            value: Any = not negated
            if self.accept("="):
                if negated:
                    raise RddlError(f"{name}: '~' with a value", line)
                value = self.range_const()
            self.expect(";")
            out.append(Assignment(name, tuple(args), value, line))
        self.expect(";")
        return out

    # -- expressions
    def expr(self, min_prec: int = 0) -> Any:
        self.depth += 1
        if self.depth > self.max_depth:
            raise RddlLimit(f"expressions nested deeper than {self.max_depth}")
        try:
            left = self.unary()
            while self.tok.kind == "op" and self.tok.text in BINARY:
                prec = BINARY[self.tok.text]
                if prec < min_prec:
                    break
                op = self.advance().text
                right = self.expr(prec + 1)
                left = Binary("^" if op == "&" else op, left, right)
            return left
        finally:
            self.depth -= 1

    def unary(self) -> Any:
        if self.tok.kind == "op" and self.tok.text in ("~", "-", "+"):
            op = self.advance().text
            self.depth += 1
            if self.depth > self.max_depth:
                raise RddlLimit(f"expressions nested deeper than {self.max_depth}")
            try:
                arg = self.unary()
            finally:
                self.depth -= 1
            return arg if op == "+" else Unary(op, arg)
        return self.primary()

    def primary(self) -> Any:
        tok = self.tok
        if self.at("(") or self.at("["):
            self.advance()
            inner = self.expr()
            self.expect(")" if tok.text == "(" else "]")
            return inner
        if tok.kind == "integer":
            self.advance()
            return Const(int(tok.text))
        if tok.kind == "double":
            self.advance()
            return Const(Fraction(tok.text))
        if tok.kind == "enum":
            self.advance()
            return Enum(tok.text[1:])
        if tok.kind == "var":
            self.advance()
            return Var(tok.text)
        if tok.kind == "keyword":
            return self.keyword_expr()
        if tok.kind == "ident":
            return self.ident_expr()
        if tok.text == "$":
            raise RddlUnsupported("external Python functions ($name[...])", tok.line)
        raise RddlError(f"unexpected {tok.text or 'end of input'!r} in an expression", tok.line)

    def keyword_expr(self) -> Any:
        tok = self.advance()
        word = tok.text
        if word in ("true", "false"):
            return Const(word == "true")
        if word in ("forall", "exists"):
            self.expect("_")
            return Quant(word, self.typed_vars(), self.expr())
        if word == "if":
            self.expect("(")
            cond = self.expr()
            self.expect(")")
            self.expect("then")
            then = self.expr()
            self.expect("else")
            return If(cond, then, self.expr())
        if word == "switch":
            return self.switch()
        if word in RANDOM:
            return self.random(word, tok.line)
        if word in ("argmax", "argmin", "det", "inverse", "pinverse", "cholesky"):
            raise RddlUnsupported(f"{word} expressions", tok.line)
        raise RddlError(f"unexpected keyword {word!r} in an expression", tok.line)

    def typed_vars(self) -> tuple[tuple[str, str], ...]:
        self.expect("{")
        out = []
        while True:
            tok = self.advance()
            if tok.kind != "var":
                raise RddlError("expected ?variable : type", tok.line)
            self.expect(":")
            out.append((tok.text, self.ident()))
            if not self.accept(","):
                break
        self.expect("}")
        return tuple(out)

    def switch(self) -> Switch:
        self.expect("(")
        subject = self.expr()
        self.expect(")")
        self.expect("{")
        cases: list[tuple[Any, Any]] = []
        default = None
        while True:
            if self.accept("default"):
                self.expect(":")
                default = self.expr()
            else:
                self.expect("case")
                term = self.term()
                self.expect(":")
                cases.append((term, self.expr()))
            if not self.accept(","):
                break
        self.expect("}")
        return Switch(subject, tuple(cases), default)

    def term(self) -> Any:
        tok = self.tok
        if tok.kind == "enum":
            self.advance()
            return Enum(tok.text[1:])
        if tok.kind == "var":
            self.advance()
            return Var(tok.text)
        if tok.kind == "ident":
            return self.ident_expr()
        raise RddlError(f"expected a term, found {tok.text!r}", tok.line)

    def random(self, kind: str, line: int) -> Any:
        if kind in ("Discrete", "UnnormDiscrete") and self.at("_"):
            raise RddlUnsupported(f"{kind}_{{...}} over a fluent", line)
        if kind in ("MultivariateNormal", "MultivariateStudent", "Multinomial") or (
            kind == "Dirichlet"
        ):
            raise RddlUnsupported(f"{kind} random vectors", line)
        self.expect("(")
        if kind in ("Discrete", "UnnormDiscrete"):
            tok = self.advance()
            if tok.kind != "ident":
                raise RddlError(f"{kind}: expected an enum type", tok.line)
            cases: list[tuple[str, Any]] = []
            while self.accept(","):
                lit = self.advance()
                if lit.kind not in ("enum", "ident"):
                    raise RddlError(f"{kind}: expected an @value", lit.line)
                self.expect(":")
                if self.at("otherwise"):
                    raise RddlUnsupported(f"{kind}: 'otherwise' cases", lit.line)
                cases.append((lit.text.lstrip("@"), self.expr()))
            self.expect(")")
            return Random(kind, (), tok.text, tuple(cases))
        args = [self.expr()]
        while self.accept(","):
            args.append(self.expr())
        self.expect(")")
        if kind not in ("Bernoulli", "KronDelta"):
            return Unsupported(f"{kind} (a distribution without a finite tabular form)", line)
        if len(args) != 1:
            raise RddlError(f"{kind} takes one argument", line)
        return Random(kind, tuple(args))

    def ident_expr(self) -> Any:
        tok = self.advance()
        name = tok.text
        if self.at("_") and self.peek().text == "{":
            self.advance()
            variables = self.typed_vars()
            body = self.expr()
            if name not in AGGREGATIONS:
                return Unsupported(f"aggregation {name}_{{...}}", tok.line)
            return Quant(name, variables, body)
        if self.at("["):
            self.advance()
            args = [self.expr()]
            while self.accept(","):
                args.append(self.expr())
            self.expect("]")
            return Func(name, tuple(args))
        primed = name.endswith("'")
        base = name[:-1] if primed else name
        if self.accept("("):
            terms: list[Any] = []
            while not self.at(")"):
                terms.append(self.term())
                if not self.accept(","):
                    break
            self.expect(")")
            return PVar(base, tuple(terms), primed)
        return PVar(base, (), primed, bare=True)


def parse(data: bytes | str, max_bytes: int = MAX_BYTES) -> Document:
    """The document's blocks (RddlError, RddlUnsupported or RddlLimit when it cannot be read)."""
    raw = data.encode("utf-8") if isinstance(data, str) else data
    if len(raw) > max_bytes:
        raise RddlLimit(f"document larger than {max_bytes} bytes")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise RddlError("not UTF-8 text") from exc
    return Parser(tokenize(text)).document()


def walk(expr: Any) -> Iterator[Any]:
    """Every node of an expression (pre-order)."""
    stack = [expr]
    while stack:
        node = stack.pop()
        yield node
        if isinstance(node, (Unary,)):
            stack.append(node.arg)
        elif isinstance(node, Binary):
            stack.extend((node.right, node.left))
        elif isinstance(node, Quant):
            stack.append(node.body)
        elif isinstance(node, If):
            stack.extend((node.other, node.then, node.cond))
        elif isinstance(node, Switch):
            if node.default is not None:
                stack.append(node.default)
            for term, value in reversed(node.cases):
                stack.extend((value, term))
            stack.append(node.subject)
        elif isinstance(node, Random):
            stack.extend(reversed(node.args))
            stack.extend(value for _, value in reversed(node.cases))
        elif isinstance(node, (Func, PVar)):
            stack.extend(reversed(node.args))
