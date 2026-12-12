"""``agentspeak.bdi``: AgentSpeak(L) agents in Jason syntax as factored discrete CIR (W7, import).

A Jason ``.asl`` agent is initial beliefs, initial goals and plans
``@label trigger : context <- body.``. Import reads the audited subset of
Jason 3.3's grammar (``AS2JavaParser.jj``) and maps it:

* **beliefs over finite domains -> factors.** A predicate of arity one whose
  arguments are constants in beliefs, plan contexts and belief updates
  (``phase(idle)``, ``-+phase(incubating)``) is a hidden-state factor over
  those constants; a predicate of arity zero (``door_open``) a factor over
  ``false``, ``true`` (``~p`` is ``false``). Initial beliefs give ``D``
  (closed world: an absent proposition is false);
* **actions -> action values.** Environment actions in plan bodies (literals
  that are neither internal actions ``.name`` nor goals or belief updates)
  are the values of the action factor ``u``;
* **plans -> policy prior entries.** Every plan is a value of the policy
  factor ``π`` and a ``Process`` node keeping its trigger, its context as
  conditions on factor values (when the context is a conjunction of such
  tests), its body steps and the actions it takes; ``E`` is uniform over the
  plans (Jason's default selection takes the first applicable plan in
  source order, which is recorded as each plan's ``order``).

Nothing is executed or evaluated: rules, variables in contexts, relational
and arithmetic expressions, multi-argument predicates, internal actions,
``if``/``while``/``for`` statements, sub-plans and directives are kept as
text where they appear and reported as loss.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from gnn_connector.cir.graph import CIRGraph, Edge, EdgeKind, Node, NodeKind, Origin, Role
from gnn_connector.cir.naming import owner_names, unique
from gnn_connector.cir.validate import UNSPECIFIED, validate
from gnn_connector.connectors.base import Connector, InputError, Options, Source
from gnn_connector.core.diagnostics import Span, error
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import OperationResult

MAX_TOKENS = 1_000_000  # GC-PRF-001
MAX_DEPTH = 200
MAX_VALUES = 256

_TOKEN = re.compile(
    r"""
    (?P<ws>\s+)
  | (?P<comment>//[^\n]*|/\*.*?\*/)
  | (?P<string>"(?:[^"\\\n]|\\.)*")
  | (?P<number>[0-9]*\.[0-9]+(?:[eE][+-]?[0-9]+)?|[0-9]+(?:[eE][+-]?[0-9]+)?)
  | (?P<var>[A-Z][A-Za-z0-9_]*|_[A-Za-z0-9_]*)
  | (?P<atom>(?:[a-z]|\.[A-Za-z0-9_])(?:[A-Za-z0-9_]|\.[A-Za-z0-9_])*|'[^']*')
  | (?P<punct>\|&\||\|\|\||<-|:-|<:|::|!!|\\==|==|<=|>=|=\.\.|\*\*|[-+!?^~@()\[\]{},;:|&<>=*/.])
    """,
    re.VERBOSE | re.DOTALL,
)


class AslError(ValueError):
    pass


@dataclass(frozen=True)
class Tok:
    kind: str
    text: str
    line: int


def tokenize(text: str) -> list[Tok]:
    out: list[Tok] = []
    position, line = 0, 1
    while position < len(text):
        match = _TOKEN.match(text, position)
        if match is None:
            raise AslError(f"line {line}: unexpected character {text[position]!r}")
        kind = match.lastgroup or ""
        chunk = match.group(0)
        if kind not in ("ws", "comment"):
            out.append(Tok(kind, chunk, line))
            if len(out) > MAX_TOKENS:
                raise AslError(f"more than {MAX_TOKENS} tokens (GC-PRF-001)")
        line += chunk.count("\n")
        position = match.end()
    return out


def join(tokens: list[Tok]) -> str:
    """Source text of tokens with conventional spacing (no space inside brackets)."""
    out = ""
    for index, tok in enumerate(tokens):
        tight = tok.text in ("(", ")", "[", "]", ",") or (index and tokens[index - 1].text in "([")
        if out and not tight:
            out += " "
        out += tok.text
        if tok.text == ",":
            out += " "
    return out.replace("( ", "(").replace(" ]", "]")


# ---------------------------------------------------------------- terms
@dataclass(frozen=True)
class Term:
    kind: str  # atom, var, number, string, struct, list
    name: str
    args: tuple[Term, ...] = ()
    negated: bool = False  # strong negation ~
    annotated: bool = False

    @property
    def ground(self) -> bool:
        return self.kind != "var" and all(a.ground for a in self.args)

    def text(self) -> str:
        head = ("~" if self.negated else "") + self.name
        if self.kind == "list":
            return "[" + ", ".join(a.text() for a in self.args) + "]"
        return head + (f"({', '.join(a.text() for a in self.args)})" if self.args else "")


@dataclass
class Plan:
    order: int
    label: str | None
    operator: str  # + - ^
    kind: str  # belief, achieve, test
    literal: Term
    context: str | None
    conditions: list[tuple[Term, bool]] | None  # (literal, holds) when a conjunction of tests
    body: list[tuple[str, Term | None, str]]  # (step kind, literal, text)
    line: int


@dataclass
class Agent:
    beliefs: list[Term] = field(default_factory=list)
    rules: list[str] = field(default_factory=list)
    goals: list[Term] = field(default_factory=list)
    plans: list[Plan] = field(default_factory=list)
    directives: int = 0
    sub_plans: int = 0


class _Parser:
    def __init__(self, tokens: list[Tok]) -> None:
        self.toks = tokens
        self.i = 0

    # -- helpers
    def peek(self, offset: int = 0) -> Tok | None:
        j = self.i + offset
        return self.toks[j] if j < len(self.toks) else None

    def at(self, *texts: str) -> bool:
        tok = self.peek()
        return tok is not None and tok.kind == "punct" and tok.text in texts

    def take(self, text: str | None = None) -> Tok:
        tok = self.peek()
        if tok is None:
            raise AslError("unexpected end of the agent")
        if text is not None and not (tok.kind == "punct" and tok.text == text):
            raise AslError(f"line {tok.line}: expected {text!r}, found {tok.text!r}")
        self.i += 1
        return tok

    def line(self) -> int:
        tok = self.peek() or (self.toks[-1] if self.toks else None)
        return tok.line if tok else 0

    def until(self, stops: tuple[str, ...]) -> list[Tok]:
        """Tokens up to (not including) a stop at bracket depth 0."""
        out: list[Tok] = []
        depth = 0
        while True:
            tok = self.peek()
            if tok is None:
                raise AslError("unexpected end of the agent (missing '.')")
            if tok.kind == "punct":
                if depth == 0 and tok.text in stops:
                    return out
                if tok.text in ("(", "[", "{"):
                    depth += 1
                    if depth > MAX_DEPTH:
                        raise AslError(f"line {tok.line}: nested deeper than {MAX_DEPTH}")
                elif tok.text in (")", "]", "}"):
                    depth -= 1
                    if depth < 0:
                        raise AslError(f"line {tok.line}: unbalanced {tok.text!r}")
            out.append(tok)
            self.i += 1

    # -- terms
    def term(self, depth: int = 0) -> Term:
        if depth > MAX_DEPTH:
            raise AslError(f"line {self.line()}: nested deeper than {MAX_DEPTH}")
        negated = False
        if self.at("~"):
            self.take("~")
            negated = True
        tok = self.take()
        if tok.kind == "punct" and tok.text == "[":
            items: list[Term] = []
            while not self.at("]"):
                items.append(self.term(depth + 1))
                if self.at(","):
                    self.take(",")
                elif self.at("|"):
                    self.take("|")
                    items.append(self.term(depth + 1))
                else:
                    break
            self.take("]")
            return Term("list", "[]", tuple(items))
        if tok.kind in ("number", "string", "var"):
            return Term(tok.kind, tok.text)
        if tok.kind != "atom":
            raise AslError(f"line {tok.line}: expected a term, found {tok.text!r}")
        args: list[Term] = []
        if self.at("("):
            self.take("(")
            args.append(self.term(depth + 1))
            while self.at(","):
                self.take(",")
                args.append(self.term(depth + 1))
            self.take(")")
        annotated = False
        if self.at("["):  # annotations, e.g. [source(self)]
            self.take("[")
            self.until(("]",))
            self.take("]")
            annotated = True
        name = tok.text[1:-1] if tok.text.startswith("'") else tok.text
        return Term("atom" if not args else "struct", name, tuple(args), negated, annotated)

    def literal_tokens(self, tokens: list[Tok]) -> Term:
        sub = _Parser(tokens)
        term = sub.term()
        if sub.i != len(tokens):
            raise AslError(f"line {tokens[0].line}: unexpected {tokens[sub.i].text!r}")
        return term

    # -- agent
    def agent(self) -> Agent:
        agent = Agent()
        while (tok := self.peek()) is not None:
            if tok.kind == "punct" and tok.text == "{":
                self.take("{")
                self.until(("}",))
                self.take("}")
                agent.directives += 1
                continue
            if tok.kind == "punct" and tok.text == "!":
                self.take("!")
                tokens = self.until((".",))
                self.take(".")
                agent.goals.append(self.literal_tokens(tokens))
                continue
            if tok.kind == "punct" and tok.text in ("@", "+", "-", "^"):
                agent.plans.append(self.plan(len(agent.plans)))
                after = self.peek(1)
                plan_start = after is not None and after.text in ("@", "+", "-", "^", "}")
                if self.at("{") and plan_start:  # sub-plans (a directive follows otherwise)
                    self.take("{")
                    self.until(("}",))
                    self.take("}")
                    agent.sub_plans += 1
                continue
            tokens = self.until((".", ":-"))
            if self.at(":-"):
                self.take(":-")
                body = self.until((".",))
                self.take(".")
                agent.rules.append(f"{join(tokens)} :- {join(body)}")
                continue
            self.take(".")
            belief = self.literal_tokens(tokens)
            if belief.kind == "var":
                raise AslError(f"line {tok.line}: variables cannot be beliefs")
            agent.beliefs.append(belief)
        return agent

    def plan(self, order: int) -> Plan:
        line = self.line()
        label = None
        if self.at("@"):
            self.take("@")
            tok = self.take()
            label = tok.text if tok.kind == "atom" else None
            if self.at("["):
                self.take("[")
                self.until(("]",))
                self.take("]")
        operator = self.take().text
        if operator not in ("+", "-", "^"):
            raise AslError(f"line {line}: a plan's trigger starts with +, - or ^")
        kind = "belief"
        if self.at("!"):
            self.take("!")
            kind = "achieve"
        elif self.at("?"):
            self.take("?")
            kind = "test"
        trigger = self.literal_tokens(self.until((":", "<:", "<-", ".")))
        if trigger.kind not in ("atom", "struct"):
            raise AslError(f"line {line}: a trigger's event is a literal, not {trigger.text()!r}")
        context = conditions = None
        if self.at(":"):
            self.take(":")
            tokens = self.until(("<:", "<-", "."))
            context = join(tokens)
            conditions = _conjunction(tokens)
        if self.at("<:"):
            self.take("<:")
            self.until(("<-", "."))
        body: list[tuple[str, Term | None, str]] = []
        if self.at("<-"):
            self.take("<-")
            body = self._body(self.until((".",)))
        self.take(".")
        return Plan(order, label, operator, kind, trigger, context, conditions, body, line)

    def _body(self, tokens: list[Tok]) -> list[tuple[str, Term | None, str]]:
        steps: list[list[Tok]] = [[]]
        depth = 0
        for tok in tokens:
            if tok.kind == "punct" and tok.text in ("(", "[", "{"):
                depth += 1
            elif tok.kind == "punct" and tok.text in (")", "]", "}"):
                depth -= 1
            if depth == 0 and tok.kind == "punct" and tok.text == ";":
                steps.append([])
                continue
            steps[-1].append(tok)
        out: list[tuple[str, Term | None, str]] = []
        for step in (s for s in steps if s):
            text = join(step)
            first = step[0]
            if first.kind == "atom" and first.text in ("if", "while", "for") and len(step) > 1:
                out.append(("statement", None, text))
                continue
            prefix = {"!!": "achieve", "!": "achieve", "?": "test", "+": "add", "-": "delete"}
            kind, rest = "action", step
            if first.kind == "punct" and first.text in prefix:
                kind, rest = prefix[first.text], step[1:]
                if first.text == "-" and rest and rest[0].text == "+":
                    kind, rest = "replace", rest[1:]
                elif first.text == "+" and rest and rest[0].text in ("+", "<", ">"):
                    rest = rest[1:]
            try:
                literal = self.literal_tokens(rest) if rest else None
            except AslError:
                literal = None
            if literal is None:
                out.append(("expression", None, text))
            elif kind == "action" and literal.name.startswith("."):
                out.append(("internal", literal, text))
            else:
                out.append((kind, literal, text))
        return out


def _conjunction(tokens: list[Tok]) -> list[tuple[Term, bool]] | None:
    """Literal tests joined by ``&`` (each optionally ``not``), else None."""
    parts: list[list[Tok]] = [[]]
    depth = 0
    for tok in tokens:
        if tok.kind == "punct" and tok.text in ("(", "["):
            depth += 1
        elif tok.kind == "punct" and tok.text in (")", "]"):
            depth -= 1
        if depth == 0 and tok.kind == "punct" and tok.text == "&":
            parts.append([])
            continue
        if depth == 0 and tok.kind == "punct" and tok.text in ("|", "==", "\\==", "<", ">", "<=",
                                                                ">=", "=", "=.."):  # fmt: skip
            return None
        parts[-1].append(tok)
    out = []
    for part in parts:
        holds = True
        if part and part[0].kind == "atom" and part[0].text == "not":
            holds, part = False, part[1:]
        if not part:
            return None
        try:
            sub = _Parser(part)
            term = sub.term()
        except AslError:
            return None
        if sub.i != len(part) or term.kind not in ("atom", "struct") or term.name.startswith("."):
            return None
        out.append((term, holds))
    return out


def parse_agent(text: str) -> Agent:
    return _Parser(tokenize(text)).agent()


# ---------------------------------------------------------------- mapping
@dataclass
class _Factor:
    functor: str
    boolean: bool
    values: list[str] = field(default_factory=list)
    initial: list[str] = field(default_factory=list)
    name: str = ""


class _Mapper:
    def __init__(self, agent: Agent) -> None:
        self.agent = agent
        self.factors: dict[str, _Factor] = {}
        self.relations: set[str] = set()
        self.unbound: set[str] = set()

    def value(self, term: Term) -> tuple[str, str] | None:
        """(functor, value) when ``term`` is a finite-factor literal, else None."""
        if term.kind == "atom":
            return term.name, "false" if term.negated else "true"
        if term.kind == "struct" and len(term.args) == 1:
            arg = term.args[0]
            if arg.kind in ("atom", "number", "string") and not arg.args and not term.negated:
                text = arg.name[1:-1] if arg.kind == "string" else arg.name
                return f"{term.name}/1", text
            self.unbound.add(f"{term.name}/1")
            return None
        if term.kind == "struct":
            self.relations.add(f"{term.name}/{len(term.args)}")
        return None

    def note(self, term: Term, initial: bool = False) -> tuple[str, str] | None:
        found = self.value(term)
        if found is None:
            return None
        functor, value = found
        boolean = "/" not in functor
        factor = self.factors.setdefault(functor, _Factor(functor, boolean))
        if boolean:
            factor.values = ["false", "true"]
        elif value not in factor.values:
            factor.values.append(value)
        if initial:
            factor.initial.append(value)
        return found

    def run(self) -> None:
        for belief in self.agent.beliefs:
            self.note(belief, initial=True)
        for plan in self.agent.plans:
            if plan.kind == "belief":
                self.note(plan.literal)
            for literal, _ in plan.conditions or []:
                self.note(literal)
            for kind, step, _ in plan.body:
                if kind in ("add", "delete", "replace") and step is not None:
                    self.note(step)
        functors = [f for f in self.factors if len(self.factors[f].values) <= MAX_VALUES]
        names = owner_names([f.split("/", 1)[0] for f in functors], "s")
        for functor, name in zip(functors, names, strict=True):
            self.factors[functor].name = name
        self.factors = {f: self.factors[f] for f in functors}


def _action_label(term: Term) -> str:
    return term.text() if term.ground else term.name


class AgentspeakBdiConnector(Connector):
    """Implements the directions declared in ``agentspeak.bdi.yaml``."""

    def import_(self, src: Source, opts: Options | None = None) -> OperationResult:
        try:
            agent = parse_agent(src.text())
        except InputError as exc:
            return OperationResult.failed("import", self.id, str(exc))
        except (AslError, RecursionError) as exc:
            reason = str(exc) if isinstance(exc, AslError) else "nested too deeply"
            return OperationResult.failed(
                "import", self.id, reason, [error("GC-ASL-001", reason, span=Span(file=src.name))]
            )
        if not agent.plans and not agent.beliefs:
            return OperationResult.failed("import", self.id, "the agent has no beliefs or plans")
        mapper = _Mapper(agent)
        mapper.run()
        origin = Origin(self.id, src.hash)
        graph = self._graph(agent, mapper, src, origin)
        loss = self._loss(
            agent, mapper, LossReport(self.id, "import", self.claimed_level("import"))
        )
        result = OperationResult(
            "import",
            self.id,
            Outcome.OK,
            diagnostics=validate(graph),
            cir=graph,
            loss=loss,
            inputs=[src.ref()],
            data={
                "plans": len(agent.plans),
                "factors": {f.name: f.values for f in mapper.factors.values()},
                "actions": len(self._actions(agent)),
                "executed": False,
            },
        )
        return result.settle()

    @staticmethod
    def _actions(agent: Agent) -> list[str]:
        out: list[str] = []
        for plan in agent.plans:
            for kind, literal, _ in plan.body:
                if kind == "action" and literal is not None:
                    label = _action_label(literal)
                    if label not in out:
                        out.append(label)
        return out

    def _graph(self, agent: Agent, mapper: _Mapper, src: Source, origin: Origin) -> CIRGraph:
        graph = CIRGraph(
            metadata={
                "model_name": src.name.rsplit(".", 1)[0],
                "model_kind": "discrete",
                "agentspeak": {
                    "initial_goals": [g.text() for g in agent.goals],
                    "plan_selection": "first applicable plan in source order (Jason default)",
                },
            }
        )
        order = 0

        def add(node: Node) -> str:
            nonlocal order
            node.attrs["order"] = order
            order += 1
            graph.add_node(node)
            return node.id

        completion = []
        for factor in mapper.factors.values():
            size = len(factor.values)
            var = add(
                Node(
                    f"v:{factor.name}",
                    NodeKind.VARIABLE,
                    origin,
                    {
                        "name": factor.name,
                        "role": Role.HIDDEN_STATE.value,
                        "dimensions": [size, 1],
                        "dtype": "float",
                        "domain": {"type": "categorical", "size": size, "labels": factor.values},
                        "source_name": factor.functor,
                    },
                )
            )
            initial = factor.initial or (["false"] if factor.boolean else [])
            d_name = "D" + factor.name[1:] if factor.name.startswith("s") else f"D_{factor.name}"
            values: Any = UNSPECIFIED
            if initial:
                values = [
                    initial.count(v) / len(initial) if v in initial else 0.0 for v in factor.values
                ]
            else:
                completion.append(f"{d_name}: no initial belief for {factor.functor}")
            dist = add(
                Node(
                    f"d:{d_name}",
                    NodeKind.DISTRIBUTION,
                    origin,
                    {
                        "name": d_name,
                        "family": "D",
                        "normalization": "sum",
                        "shape": [size],
                        "values": values,
                    },
                )
            )
            graph.add_edge(Edge(dist, var, EdgeKind.DEPENDS_ON, origin, {"gnn_op": ">"}))
        actions = self._actions(agent)
        if actions:
            add(
                Node(
                    "v:u",
                    NodeKind.VARIABLE,
                    origin,
                    {
                        "name": "u",
                        "role": Role.ACTION.value,
                        "dimensions": [1],
                        "dtype": "integer",
                        "domain": {"type": "categorical", "size": len(actions), "labels": actions},
                    },
                )
            )
            completion.append("B: the effect of each action on the belief factors")
        labels = unique([p.label or f"plan_{p.order}" for p in agent.plans])
        if agent.plans:
            policy = add(
                Node(
                    "v:π",
                    NodeKind.VARIABLE,
                    origin,
                    {
                        "name": "π",
                        "role": Role.AUXILIARY.value,
                        "dimensions": [len(labels)],
                        "dtype": "float",
                        "domain": {"type": "categorical", "size": len(labels), "labels": labels},
                    },
                )
            )
            prior = add(
                Node(
                    "d:E",
                    NodeKind.DISTRIBUTION,
                    origin,
                    {
                        "name": "E",
                        "family": "E",
                        "normalization": "sum",
                        "shape": [len(labels)],
                        "values": [1.0 / len(labels)] * len(labels),
                        "description": "uniform over plans; Jason selects the first applicable",
                    },
                )
            )
            graph.add_edge(Edge(prior, policy, EdgeKind.DEPENDS_ON, origin, {"gnn_op": ">"}))
        for plan, label in zip(agent.plans, labels, strict=True):
            self._plan_node(graph, plan, label, mapper, origin, add)
        completion.append("A and C: the agent declares no observation model or preferences")
        graph.metadata["completion_required"] = completion
        return graph

    @staticmethod
    def _plan_node(
        graph: CIRGraph, plan: Plan, label: str, mapper: _Mapper, origin: Origin, add: Any
    ) -> None:
        conditions: list[dict[str, Any]] | None = None if plan.conditions is None else []
        tested: list[str] = []
        for literal, holds in plan.conditions or []:
            found = mapper.value(literal)
            factor = mapper.factors.get(found[0]) if found else None
            if factor is None or found is None:
                conditions = None
                break
            conditions = [
                *(conditions or []),
                {"factor": factor.name, "value": found[1], "holds": holds},
            ]
            tested.append(factor.name)
        steps = []
        for kind, term, text in plan.body:
            step: dict[str, Any] = {"kind": kind}
            if kind == "action" and term is not None:
                step["action"] = _action_label(term)
            elif kind in ("add", "delete", "replace") and term is not None:
                found = mapper.value(term)
                factor = mapper.factors.get(found[0]) if found else None
                if factor is not None and found is not None:
                    step.update(factor=factor.name, value=found[1])
                else:
                    step["text"] = text
            elif term is not None:
                step["literal"] = term.text()
            else:
                step["text"] = text
            steps.append(step)
        node_id = add(
            Node(
                f"plan:{label}",
                NodeKind.PROCESS,
                Origin(origin.connector, origin.source_hash, f"line {plan.line}"),
                {
                    "name": label,
                    "trigger": {
                        "operator": plan.operator,
                        "type": plan.kind,
                        "literal": plan.literal.text(),
                    },
                    **({"context": plan.context} if plan.context else {}),
                    **(
                        {"conditions": conditions}
                        if conditions is not None and plan.context
                        else {}
                    ),
                    "body": steps,
                    "plan_order": plan.order,
                },
            )
        )
        graph.add_edge(Edge(node_id, "v:π", EdgeKind.MAPS_TO, origin, {"value": plan.order}))
        for name in dict.fromkeys(tested):
            graph.add_edge(Edge(node_id, f"v:{name}", EdgeKind.DEPENDS_ON, origin))
        if any(s.get("action") for s in steps):
            graph.add_edge(Edge(node_id, "v:u", EdgeKind.CONTROLS, origin))

    @staticmethod
    def _loss(agent: Agent, mapper: _Mapper, loss: LossReport) -> LossReport:
        def add(code: str, severity: LossSeverity, detail: str) -> None:
            loss.add(LossItem(f"LOSS-ASL-{code}", severity, detail))

        add(
            "SELECTION",
            LossSeverity.INFO,
            "E is uniform over plans; Jason's default selection (first applicable plan in source "
            "order) is kept as plan order, not as probabilities",
        )
        if agent.rules:
            add("RULES", LossSeverity.WARN, f"{len(agent.rules)} Prolog-like rule(s) kept as text")
        free = [p for p in agent.plans if p.context and p.conditions is None]
        if free:
            add(
                "CONTEXT",
                LossSeverity.WARN,
                f"{len(free)} plan context(s) are not conjunctions of finite belief tests "
                "(kept as text)",
            )
        unbound = sorted(mapper.unbound - {f for f in mapper.factors})
        if unbound:
            add(
                "VARIABLES",
                LossSeverity.INFO,
                "literals with variables (no fixed value): " + ", ".join(unbound[:10]),
            )
        if mapper.relations:
            add(
                "RELATIONS",
                LossSeverity.WARN,
                "predicates of arity > 1 are not factors: "
                + ", ".join(sorted(mapper.relations)[:10]),
            )
        multi = [f.functor for f in mapper.factors.values() if len(set(f.initial)) > 1]
        if multi:
            add(
                "MULTIVALUED",
                LossSeverity.WARN,
                "initial beliefs give several values of: " + ", ".join(multi),
            )
        internal = sum(1 for p in agent.plans for k, _, _ in p.body if k == "internal")
        statements = sum(
            1 for p in agent.plans for k, _, _ in p.body if k in ("statement", "expression")
        )
        if internal:
            add("INTERNAL-ACTIONS", LossSeverity.INFO, f"{internal} internal action(s) (.name)")
        if statements:
            add(
                "STATEMENTS",
                LossSeverity.WARN,
                f"{statements} if/while/for or expression step(s) kept as text",
            )
        labels = [p.label for p in agent.plans if p.label]
        if len(set(labels)) != len(labels):
            add("DUPLICATE-LABELS", LossSeverity.WARN, "repeated plan labels were made unique")
        if agent.directives:
            add("DIRECTIVES", LossSeverity.WARN, f"{agent.directives} directive(s) not applied")
        if agent.sub_plans:
            add("SUB-PLANS", LossSeverity.WARN, f"{agent.sub_plans} sub-plan block(s) not read")
        if any(p.operator == "^" for p in agent.plans):
            add("GOAL-STATES", LossSeverity.INFO, "goal-state (^) triggers kept as data")
        return loss
