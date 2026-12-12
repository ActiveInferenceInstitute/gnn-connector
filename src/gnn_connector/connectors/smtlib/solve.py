"""Running z3 and cvc5 on a problem, reading their verdicts and models.

Both solvers run in leases (``runtime.tools``): ``z3 -smt2 -model problem.smt2``
and ``cvc5 --lang=smt2 --produce-models --dump-models --strict-parsing
problem.smt2``. They print ``sat``/``unsat``/``unknown`` and, after ``sat``,
the model as ``( (define-fun x () Sort value) ... )``; z3 writes reals as
``(/ 1.0 20.0)``, cvc5 as ``(/ 1 20)``. Errors are ``(error "...")`` lines.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

from gnn_connector.cir.factor import unravel
from gnn_connector.core.outcomes import Outcome
from gnn_connector.runtime import tools

PROBLEM = "problem.smt2"
SOLVERS = {
    "z3": ["-smt2", "-model", PROBLEM],
    "cvc5": ["--lang=smt2", "--produce-models", "--dump-models", "--strict-parsing", PROBLEM],
}
_TOKEN = re.compile(r"\(|\)|\|[^|]*\||\"(?:[^\"]|\"\")*\"|[^\s()]+")
MAX_TOKENS = 2_000_000
Value = Fraction | bool


class ModelError(ValueError):
    """Solver output that does not have the documented shape."""


@dataclass
class Answer:
    solver: str
    verdict: str | None  # sat | unsat | unknown | None (no verdict)
    model: dict[str, Value] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    run: tools.ToolRun | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"solver": self.solver, "verdict": self.verdict}
        if self.errors:
            out["errors"] = self.errors
        return out


# ------------------------------------------------------------------ parsing
def tokens(text: str) -> list[str]:
    found = _TOKEN.findall(text)
    if len(found) > MAX_TOKENS:
        raise ModelError("solver output too large")
    return found


def sexprs(text: str) -> list[Any]:
    """Top-level S-expressions (lists of strings), iteratively (no recursion limit)."""
    stack: list[list[Any]] = [[]]
    open_, close = "(", ")"
    for item in tokens(text):
        if item == open_:
            stack.append([])
        elif item == close:
            if len(stack) == 1:
                raise ModelError("unbalanced ')' in solver output")
            done = stack.pop()
            stack[-1].append(done)
        else:
            stack[-1].append(item)
    if len(stack) != 1:
        raise ModelError("unbalanced '(' in solver output")
    return stack[0]


def term_value(term: Any) -> Value:
    if isinstance(term, str):
        if term in ("true", "false"):
            return term == "true"
        try:
            return Fraction(term)
        except ValueError as exc:
            raise ModelError(f"unexpected model value {term!r}") from exc
    if isinstance(term, list) and len(term) == 2 and term[0] == "-":
        inner = term_value(term[1])
        if isinstance(inner, bool):
            raise ModelError("negated boolean")
        return -inner
    if isinstance(term, list) and len(term) == 3 and term[0] == "/":
        a, b = term_value(term[1]), term_value(term[2])
        if isinstance(a, bool) or isinstance(b, bool) or b == 0:
            raise ModelError("bad rational in model")
        return a / b
    raise ModelError(f"unexpected model term {str(term)[:60]!r}")


def parse_answer(solver: str, stdout: str) -> Answer:
    answer = Answer(solver, None)
    for item in sexprs(stdout):
        if isinstance(item, str):
            if item in ("sat", "unsat", "unknown") and answer.verdict is None:
                answer.verdict = item
            continue
        if item and item[0] == "error":
            answer.errors.append(" ".join(str(x) for x in item[1:]).strip('"'))
            continue
        if item and item[0] == "model":
            item = item[1:]
        for definition in item:
            if (
                isinstance(definition, list)
                and len(definition) == 5
                and definition[0] == "define-fun"
                and definition[2] == []
            ):
                answer.model[str(definition[1]).strip("|")] = term_value(definition[4])
    return answer


# ------------------------------------------------------------------ running
def solve(solver: str, text: bytes) -> Answer:
    run = tools.run(solver, SOLVERS[solver], inputs={PROBLEM: text})
    if run.outcome is not Outcome.OK:
        return Answer(solver, None, errors=[run.problem() or "did not run"], run=run)
    try:
        answer = parse_answer(solver, run.stdout)
    except ModelError as exc:
        return Answer(solver, None, errors=[str(exc)], run=run)
    answer.run = run
    if answer.verdict is None and not answer.errors:
        answer.errors.append(f"no verdict (exit {run.exit_code}): {run.stderr.strip()[:200]}")
    return answer


# ------------------------------------------------------------ interpretation
def witness_columns(mapping: dict[str, Any], model: dict[str, Value]) -> list[dict[str, Any]]:
    """The columns a ``stochastic`` model flags, with their entries' values."""
    out = []
    for flag, info in sorted((mapping.get("flags") or {}).items()):
        if model.get(flag) is not True:
            continue
        entries = []
        total = Fraction(0)
        for symbol in info.get("entries") or []:
            value = model.get(symbol)
            where = (mapping.get("entries") or {}).get(symbol) or {}
            entries.append({"symbol": symbol, "index": where.get("index"), "value": str(value)})
            if isinstance(value, Fraction):
                total += value
        out.append(
            {
                "tensor": info.get("tensor"),
                "node": info.get("node"),
                "column": info.get("column"),
                "sum": str(total),
                "entries": entries,
            }
        )
    return out


def run_path(mapping: dict[str, Any], model: dict[str, Value]) -> list[tuple[int, int | None]]:
    """The shortest prefix of the model's run that reaches the problem's target."""
    horizon = int(mapping.get("horizon") or 0)
    states = mapping.get("states") or []
    if mapping.get("kind") == "mask":
        forbidden = {tuple(p) for p in mapping.get("forbidden") or []}
        actions = int(mapping.get("actions") or 1)
        target = {s for s in range(len(states)) if all((s, a) in forbidden for a in range(actions))}
    else:
        target = {int(s) for s in mapping.get("goal") or []}
    path: list[tuple[int, int | None]] = []
    for t in range(horizon + 1):
        value = model.get(f"s_{t}")
        if not isinstance(value, Fraction) or value.denominator != 1:
            raise ModelError(f"the model has no integer s_{t}")
        state = int(value)
        if not 0 <= state < len(states):
            raise ModelError(f"s_{t} = {state} is not a state of the model")
        if state in target:
            path.append((state, None))
            return path
        action = model.get(f"a_{t}")
        if (
            t == horizon
            or model.get(f"step_{t}") is not True
            or not isinstance(action, Fraction)
            or action.denominator != 1
        ):
            break
        path.append((state, int(action)))
    raise ModelError("the model's run does not reach the target")


def trace_annotation(
    mapping: dict[str, Any],
    path: list[tuple[int, int | None]],
    *,
    annotation_id: str,
    source: dict[str, Any],
) -> dict[str, Any]:
    """A ``trace`` annotation (as :func:`cir.annotations.trace_from_lts` builds it)."""
    factors = mapping.get("factors") or []
    controls = mapping.get("controls") or []
    radices = [int(c["size"]) for c in controls]
    states = mapping.get("states") or []
    steps = []
    for index, (state, action) in enumerate(path):
        step: dict[str, Any] = {
            "index": index,
            "state": [
                {"node": f["node"], "value": int(v)}
                for f, v in zip(factors, states[state], strict=True)
            ],
        }
        if action is not None and controls:
            digits = unravel(action, radices)
            step["action"] = [
                {"node": c["node"], "value": d} for c, d in zip(controls, digits, strict=True)
            ]
        steps.append(step)
    return {
        "id": annotation_id,
        "kind": "trace",
        "source": source,
        "steps": steps,
        "verdict": str(mapping.get("verdict") or "run"),
        "property": str(mapping.get("property") or ""),
    }
