"""``ppddl.export``: probabilistic PDDL with exact probabilities from ``B`` (issue #51).

The task is :mod:`.model`'s (propositions ``at-<factor>-<value>``, the joint
states of :mod:`cir.lts`, the goal from preferred observations), but each
operator is one (joint action, source state) pair whose effect is
``(probabilistic p1 e1 p2 e2 ...)`` over every target with positive
probability, and the initial state is ``(probabilistic ...)`` over ``D``.
Probabilities are exact rationals (:mod:`core.rational`), printed ``p/q`` as
mdpsim's tokenizer reads them (``[0-9]*[./]?[0-9]+``), so every outcome list
sums to exactly 1. Observations have no PPDDL form (fully observable).
``validate_target`` re-reads the document and checks the sums exactly.
"""

from __future__ import annotations

from fractions import Fraction
from typing import Any

from gnn_connector.cir import sidecar
from gnn_connector.cir.graph import CIRGraph
from gnn_connector.connectors.base import Connector, Options
from gnn_connector.connectors.pddl.connector import (
    COMMENT,
    goal_is_conjunctive,
    header_lines,
    planning_goal_operators,
)
from gnn_connector.connectors.pddl.model import (
    DEFAULT_MAX_STATES,
    GOAL_PREDICATE,
    ModelError,
    Planning,
    planning_from_cir,
)
from gnn_connector.connectors.pddl.sexpr import SExpr, SExprError, read_all
from gnn_connector.connectors.pomdp.model import specified
from gnn_connector.core.diagnostics import error
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.rational import RationalTensor, rationalize_graph
from gnn_connector.core.results import Artifact, OperationResult

MEDIA_TYPE = "text/plain"


def fraction(value: Fraction) -> str:
    return (
        str(value.numerator) if value.denominator == 1 else f"{value.numerator}/{value.denominator}"
    )


def _cube(tensor: RationalTensor) -> Any:
    values = tensor.values
    if len(tensor.shape) == 2:
        return [[[x] for x in row] for row in values]
    return values


def _effect(pre: list[str], post: list[str]) -> str:
    add = [f"({x})" for x in post if x not in pre]
    delete = [f"(not ({x}))" for x in pre if x not in post]
    return "(and " + " ".join(add + delete) + ")" if add or delete else "(and)"


def probabilistic_task(
    planning: Planning, exact: dict[str, RationalTensor]
) -> tuple[str, str, int]:
    """(domain, problem, number of operators) with exact outcome probabilities."""
    model = planning.model
    cubes = [_cube(exact[f.b_name]) for f in model.factors]
    outcomes: dict[tuple[int, int], list[tuple[int, Fraction]]] = {}
    for s, a, t in planning.lts.transitions:
        source, target = planning.lts.states[s], planning.lts.states[t]
        radices = planning.lts.action_radices
        digits = _unravel(a, radices) if radices else ()
        p = Fraction(1)
        for i, f in enumerate(model.factors):
            p *= cubes[i][target[i]][source[i]][model.action_digit(f, digits)]
        outcomes.setdefault((s, a), []).append((t, p))
    preds = planning.predicates()
    goal_ops = planning_goal_operators(planning)
    if goal_ops:
        preds.append(GOAL_PREDICATE)
    lines = [
        f"(define (domain {planning.name})",
        "  (:requirements :probabilistic-effects)",
        "  (:predicates " + " ".join(f"({p})" for p in preds) + ")",
    ]
    for n, ((s, a), targets) in enumerate(sorted(outcomes.items())):
        pre = planning.atoms(s)
        if len(targets) == 1 and targets[0][1] == 1:
            effect = _effect(pre, planning.atoms(targets[0][0]))
        else:
            parts = [f"{fraction(p)} {_effect(pre, planning.atoms(t))}" for t, p in targets]
            effect = "(probabilistic " + " ".join(parts) + ")"
        lines += [
            f"  (:action op{n}-{planning.action_tokens[a]}",
            "    :parameters ()",
            "    :precondition (and " + " ".join(f"({x})" for x in pre) + ")",
            f"    :effect {effect})",
        ]
    for name, pre, add, _ in goal_ops:
        lines += [
            f"  (:action {name}",
            "    :parameters ()",
            "    :precondition (and " + " ".join(f"({x})" for x in pre) + ")",
            "    :effect (and " + " ".join(f"({x})" for x in add) + "))",
        ]
    lines.append(")")
    priors = [exact.get(f.d_name) if f.d_name else None for f in model.factors]
    init = f"({' '.join(f'({x})' for x in planning.atoms(planning.initial))})"
    if all(p is not None for p in priors):
        weights = []
        for s, digits in enumerate(planning.lts.states):
            w = Fraction(1)
            for prior, d in zip(priors, digits, strict=True):
                w *= prior.flat()[d] if prior is not None else 1
            if w > 0:
                weights.append((s, w))
        if len(weights) > 1:
            parts = [
                f"{fraction(w)} (and {' '.join(f'({x})' for x in planning.atoms(s))})"
                for s, w in weights
            ]
            init = "(probabilistic " + " ".join(parts) + ")"
        else:
            init = " ".join(f"({x})" for x in planning.atoms(weights[0][0]))
    atoms = goal_is_conjunctive(planning)
    goal = " ".join(f"({a})" for a in atoms) if atoms is not None else f"({GOAL_PREDICATE})"
    problem = (
        f"(define (problem {planning.name}-problem)\n"
        f"  (:domain {planning.name})\n"
        f"  (:init {init})\n"
        f"  (:goal (and {goal})))\n"
    )
    return "\n".join(lines) + "\n", problem, len(outcomes)


def _unravel(index: int, radices: tuple[int, ...]) -> tuple[int, ...]:
    out = []
    for size in reversed(radices):
        index, digit = divmod(index, size)
        out.append(digit)
    return tuple(reversed(out))


def check_sums(text: str) -> list[str]:
    """Problems with the document's probabilistic effects (empty when every list sums to 1)."""
    problems: list[str] = []

    def visit(expr: SExpr, where: str) -> None:
        if not isinstance(expr, list):
            return
        if expr and expr[0] == "probabilistic":
            items = expr[1:]
            if len(items) % 2:
                problems.append(f"{where}: an outcome without a probability")
                return
            total = Fraction(0)
            for i in range(0, len(items), 2):
                token = items[i]
                try:
                    p = Fraction(str(token))
                except (ValueError, ZeroDivisionError):
                    problems.append(f"{where}: {token!r} is not a probability")
                    return
                if not 0 <= p <= 1:
                    problems.append(f"{where}: {token} is outside [0, 1]")
                total += p
                visit(items[i + 1], where)
            if total != 1:
                problems.append(f"{where}: outcome probabilities sum to {total}, not exactly 1")
            return
        for item in expr:
            visit(item, where)

    for expr in read_all(text):
        if not isinstance(expr, list):
            continue
        for section in expr[2:]:
            if isinstance(section, list) and section and section[0] in (":action", ":init"):
                where = f"{section[0]} {section[1] if len(section) > 1 else ''}".strip()
                visit(section, where)
    return problems


class PpddlExportConnector(Connector):
    """Implements export (``ppddl.export.yaml``)."""

    def export(self, cir: CIRGraph, opts: Options | None = None) -> OperationResult:
        params = dict(opts.params) if opts else {}
        try:
            planning = planning_from_cir(
                cir,
                goal=params.get("goal"),
                max_states=int(params.get("max_states", DEFAULT_MAX_STATES)),
            )
        except ModelError as exc:
            return OperationResult.unsupported("export", self.id, f"{self.id}: {exc}")
        loss = LossReport(self.id, "export", self.claimed_level("export"))
        # The initial state is D itself here (probabilistic): only a missing D is a loss.
        loss.extend(
            [
                i
                for i in planning.loss
                if i.code == "LOSS-PDDL-NO-GOAL"
                or (i.code == "LOSS-PDDL-INITIAL" and "first state" in i.detail)
            ]
        )
        exact = rationalize_graph(specified(cir), policy=str(params.get("renormalize", "exact")))
        loss.extend(exact.loss)
        if not exact.ok:
            return OperationResult(
                "export", self.id, Outcome.OK, loss=loss, reasons=["a tensor is not stochastic"]
            ).settle()
        if planning.model.modalities:
            loss.add(
                LossItem(
                    "LOSS-PPDDL-OBSERVABILITY",
                    LossSeverity.WARN,
                    "PPDDL is fully observable: A and C only select the goal states",
                    scope=",".join(m.a_name for m in planning.model.modalities),
                )
            )
        domain, problem, operators = probabilistic_task(planning, exact.tensors)
        side = sidecar.build(cir)
        loss.sidecars.append(sidecar.ref(side))
        head = "\n".join(header_lines(cir, side)) + "\n"
        return OperationResult(
            "export",
            self.id,
            Outcome.OK,
            loss=loss,
            artifacts=[
                Artifact("task.ppddl", MEDIA_TYPE, head + domain + "\n" + problem),
                Artifact("domain.ppddl", MEDIA_TYPE, head + domain),
                Artifact("problem.ppddl", MEDIA_TYPE, problem),
                side,
            ],
            data={
                "ppddl": {
                    "states": planning.lts.n_states,
                    "operators": operators,
                    "goal": [planning.lts.state_labels[s] for s in planning.goal or []],
                    "rational_policy": exact.policy.value,
                }
            },
        ).settle()

    def validate_target(self, artifact: Artifact) -> OperationResult:
        """Structural validation: the document reads and every outcome list sums to exactly 1."""
        result = OperationResult("validate_target", self.id, Outcome.OK, inputs=[artifact.ref()])
        try:
            problems = check_sums(artifact.data.decode("utf-8"))
        except (SExprError, UnicodeDecodeError) as exc:
            problems = [str(exc)]
        for problem in problems:
            result.diagnostics.append(error("GC-PPDDL-001", problem))
        if problems:
            result.outcome = Outcome.FAILED
            result.reasons.append(f"{len(problems)} problem(s) in the probabilistic effects")
        result.data["checked"] = "exact outcome sums (no PPDDL planner is pinned)"
        return result


__all__ = ["COMMENT", "PpddlExportConnector", "check_sums", "fraction"]
