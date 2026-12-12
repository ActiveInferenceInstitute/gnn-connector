"""GNN-CIR <-> a determinized STRIPS planning task.

Export (:func:`planning_from_cir`) is the all-outcomes determinization of the
support of ``B`` (:mod:`cir.lts`, every joint state): each factor value is a
proposition ``(at-<factor>-<value>)``, each support edge ``(s, a, s')`` of the
joint transition system one ground operator ``op<n>-<action>`` whose
precondition is ``s`` and whose effect moves to ``s'`` (a self-loop re-adds a
precondition atom, so that every planner reads it). The initial state is the
most probable joint state of ``D``; the goal is the set of states in which,
for every modality with a positive preference, the most preferred
observation is the most likely one under ``A`` (or the ``goal`` option).

Import (:func:`cir_from_task`) grounds a STRIPS domain (and problem) and
builds a single-factor model: for this connector's own encoding the states
are the product of the factors' propositions in declaration order (so state
indices match the exporter's joint indices); otherwise the states reachable
from the problem's ``:init``. ``B`` is uniform over each action's
alternative effects; an action with no applicable operator stays.
"""

from __future__ import annotations

import itertools
import re
from dataclasses import dataclass, field
from typing import Any

from gnn_connector.cir.builders import DiscreteModelSpec, build_discrete_model
from gnn_connector.cir.factor import FactoredModel, factored_model, joint, ravel
from gnn_connector.cir.graph import CIRGraph, Origin
from gnn_connector.cir.lts import LTS, LTSError, SupportModel
from gnn_connector.connectors.pddl.strips import Atom, Task, explore
from gnn_connector.connectors.pomdp.model import specified
from gnn_connector.core.loss import LossItem, LossSeverity

METADATA_KEY = "pddl"
DEFAULT_MAX_STATES = 4096
GOAL_PREDICATE = "goal-reached"
_OP = re.compile(r"^op\d+-(?P<label>.+)$")
_AT = re.compile(r"^at-(?P<factor>[a-z0-9_]+)-(?P<value>.+)$")


class ModelError(ValueError):
    """No planning reading of the CIR, or no model reading of the task (unsupported)."""


def factor_token(text: str) -> str:
    out = re.sub(r"[^a-z0-9_]", "_", str(text).lower())
    return out if out and out[0].isalpha() and out.isascii() else f"f{out}"


def value_token(text: str) -> str:
    return re.sub(r"[^a-z0-9_\-]", "_", str(text).lower()) or "_"


def _unique(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out = []
    for item in items:
        candidate, k = item, 1
        while candidate in seen:
            candidate, k = f"{item}_{k}", k + 1
        seen.add(candidate)
        out.append(candidate)
    return out


@dataclass
class Planning:
    """The determinized task over every joint state, before printing."""

    name: str
    factors: list[str]  # factor tokens
    values: list[list[str]]  # value tokens per factor
    lts: LTS
    action_tokens: list[str]
    initial: int
    goal: list[int] | None
    model: FactoredModel
    loss: list[LossItem] = field(default_factory=list)

    def atoms(self, state: int) -> list[str]:
        digits = self.lts.states[state]
        return [
            f"at-{f}-{self.values[i][d]}"
            for i, (f, d) in enumerate(zip(self.factors, digits, strict=True))
        ]

    def predicates(self) -> list[str]:
        return [
            f"at-{f}-{v}"
            for f, values in zip(self.factors, self.values, strict=True)
            for v in values
        ]

    def comparable(self) -> dict[str, Any]:
        """What L1 preserves: the joint support, initial state and goal, by index."""
        return {
            "states": self.lts.n_states,
            "actions": len(self.action_tokens),
            "transitions": [list(t) for t in self.lts.transitions],
            "initial": self.initial,
            "goal": self.goal,
        }


def _labels(labels: tuple[str, ...] | None, size: int) -> list[str]:
    return list(labels) if labels else [str(i) for i in range(size)]


def _goal_option(spec: str, model: FactoredModel, lts: LTS) -> list[int]:
    wanted: dict[int, int] = {}
    names = [f.name for f in model.factors]
    for part in (p.strip() for p in spec.split(",") if p.strip()):
        if "=" not in part:
            raise ModelError(f"goal {spec!r}: expected factor=value pairs")
        key, value = (x.strip() for x in part.split("=", 1))
        if key not in names:
            raise ModelError(f"goal {spec!r}: no factor {key!r}")
        i = names.index(key)
        labels = _labels(model.factors[i].labels, model.factors[i].size)
        if value not in labels:
            raise ModelError(f"goal {spec!r}: {key} has no value {value!r}")
        wanted[i] = labels.index(value)
    return [
        s for s, digits in enumerate(lts.states) if all(digits[i] == v for i, v in wanted.items())
    ]


def preferred_goal(model: FactoredModel, lts: LTS) -> list[int] | None:
    """States where every modality's most preferred observation (C > 0) is the most likely."""
    targets = []
    for m in model.modalities:
        if m.c is None or max(float(x) for x in m.c) <= 0:
            continue
        top = max(float(x) for x in m.c)
        targets.append((m, [k for k in range(m.size) if float(m.c[k]) == top]))
    if not targets:
        return None
    position = {f.name: i for i, f in enumerate(model.factors)}
    out = []
    for s, digits in enumerate(lts.states):
        ok = True
        for m, preferred in targets:
            cells = []
            for k in range(m.size):
                cell = m.a[k]
                for dep in m.depends_on:
                    cell = cell[digits[position[dep]]]
                cells.append(float(cell))
            best = max(cells)
            if not any(cells[k] == best for k in preferred):
                ok = False
                break
        if ok:
            out.append(s)
    return out


def planning_from_cir(
    graph: CIRGraph, *, goal: str | None = None, max_states: int = DEFAULT_MAX_STATES
) -> Planning:
    try:
        model = factored_model(specified(graph))
        lts = SupportModel(model, graph.metadata.get("terminal_states") or ()).explore(
            max_states=max_states
        )
    except (LTSError, ValueError) as exc:
        raise ModelError(str(exc)) from exc
    loss: list[LossItem] = []
    factors = _unique([factor_token(f.name) for f in model.factors])
    values = [_unique([value_token(x) for x in _labels(f.labels, f.size)]) for f in model.factors]
    actions = _unique([value_token(x) for x in lts.action_labels])
    priors = [f.d for f in model.factors]
    if all(p is not None for p in priors):
        weights = []
        for digits in lts.states:
            w = 1.0
            for p, d in zip(priors, digits, strict=True):
                w *= float(p[d]) if p is not None else 1.0
            weights.append(w)
        initial = weights.index(max(weights))
        support = sum(1 for w in weights if w > 0)
        if support > 1:
            loss.append(
                LossItem(
                    "LOSS-PDDL-INITIAL",
                    LossSeverity.WARN,
                    f"D supports {support} joint states; the problem starts in the most probable "
                    f"one ({lts.state_labels[initial]})",
                    scope="D",
                )
            )
    else:
        initial = 0
        loss.append(
            LossItem(
                "LOSS-PDDL-INITIAL",
                LossSeverity.WARN,
                "the model has no D for every factor; the problem starts in the first state",
                scope="D",
            )
        )
    recorded = graph.metadata.get(METADATA_KEY)
    kept = recorded.get("goal_states") if isinstance(recorded, dict) else None
    if goal:
        goal_states: list[int] | None = _goal_option(goal, model, lts)
    elif (
        isinstance(kept, list)
        and kept
        and all(isinstance(x, int) and 0 <= x < lts.n_states for x in kept)
    ):
        goal_states = sorted(kept)
    else:
        goal_states = preferred_goal(model, lts)
    if goal_states is None:
        loss.append(
            LossItem(
                "LOSS-PDDL-NO-GOAL",
                LossSeverity.INFO,
                "no preferred observation (C > 0) and no goal option: the goal is empty",
            )
        )
    elif not goal_states:
        raise ModelError("no state satisfies the goal")
    if model.modalities:
        loss.append(
            LossItem(
                "LOSS-PDDL-OBSERVATIONS",
                LossSeverity.WARN,
                "A and C have no PDDL form; they only select the goal states",
                scope=",".join(m.a_name for m in model.modalities),
            )
        )
    loss.append(
        LossItem(
            "LOSS-PDDL-DETERMINIZED",
            LossSeverity.WARN,
            f"all-outcomes determinization: {len(lts.transitions)} support edges of B became "
            "deterministic operators; probabilities are dropped",
            scope=",".join(f.b_name for f in model.factors),
        )
    )
    name = factor_token(graph.metadata.get("model_name") or "model")
    return Planning(name, factors, values, lts, actions, initial, goal_states, model, loss)


# --------------------------------------------------------------------- import
@dataclass
class Imported:
    graph: CIRGraph
    loss: list[LossItem]
    states: list[frozenset[Atom]]
    action_labels: list[str]


def action_label(ground: str) -> str:
    """The model action of a ground operator: ``op<n>-<label>`` (this encoding) or the
    operator with its arguments (``move s1 b1 b2`` -> ``move_s1_b1_b2``)."""
    match = _OP.match(ground)
    return match.group("label") if match and " " not in ground else ground.replace(" ", "_")


def _joint_encoding(task: Task) -> tuple[list[str], list[list[str]]] | None:
    """Factors and values when every predicate is ``at-<factor>-<value>`` (0-ary)."""
    factors: list[str] = []
    values: list[list[str]] = []
    for predicate in task.domain.predicates:
        if predicate[0] == GOAL_PREDICATE and len(predicate) == 1:
            continue
        match = _AT.match(predicate[0])
        if match is None or len(predicate) != 1:
            return None
        f, v = match.group("factor"), match.group("value")
        if f not in factors:
            factors.append(f)
            values.append([])
        values[factors.index(f)].append(v)
    return (factors, values) if factors else None


def cir_from_task(task: Task, origin: Origin, *, model_name: str, max_states: int) -> Imported:
    loss: list[LossItem] = []
    goal_ops = [op for op in task.operators if op.add == frozenset({(GOAL_PREDICATE,)})]
    operators = [op for op in task.operators if op not in goal_ops]
    encoding = _joint_encoding(task)
    if encoding is not None:
        factors, values = encoding
        radices = [len(v) for v in values]
        if any(r == 0 for r in radices) or len(list(joint(radices))) > max_states:
            raise ModelError(f"more than {max_states} joint states")
        states: list[frozenset[Atom]] = [
            frozenset(
                (f"at-{f}-{values[i][d]}",)
                for i, (f, d) in enumerate(zip(factors, digits, strict=True))
            )
            for digits in joint(radices)
        ]
        labels = ["|".join(values[i][d] for i, d in enumerate(digits)) for digits in joint(radices)]
    else:
        if task.problem is None:
            raise ModelError("a domain outside this connector's encoding needs its problem (:init)")
        states = explore(operators, task.problem.init, max_states=max_states)
        labels = [",".join(" ".join(a) for a in sorted(s)) or "empty" for s in states]
    index = {s: i for i, s in enumerate(states)}
    actions: list[str] = []
    for op in operators:
        label = action_label(op.name)
        if label not in actions:
            actions.append(label)
    if not actions:
        raise ModelError("the domain has no action")
    n, k = len(states), len(actions)
    targets: dict[tuple[int, int], list[int]] = {}
    for op in operators:
        a = actions.index(action_label(op.name))
        for s, state in enumerate(states):
            if op.applies(state):
                t = index.get(op.apply(state))
                if t is None:
                    raise ModelError(f"{op.name} leaves the state space (not this encoding)")
                targets.setdefault((s, a), [])
                if t not in targets[(s, a)]:
                    targets[(s, a)].append(t)
    b = [[[0.0] * k for _ in range(n)] for _ in range(n)]
    stays = 0
    for s, a in itertools.product(range(n), range(k)):
        dest = targets.get((s, a)) or [s]
        if (s, a) not in targets:
            stays += 1
        for t in dest:
            b[t][s][a] += 1.0 / len(dest)
    loss.append(
        LossItem(
            "LOSS-PDDL-UNIFORM",
            LossSeverity.WARN,
            "PDDL has no probabilities: B is uniform over each action's alternative effects",
            scope="B",
        )
    )
    if stays:
        loss.append(
            LossItem(
                "LOSS-PDDL-INAPPLICABLE",
                LossSeverity.INFO,
                f"{stays} (state, action) pair(s) without an applicable operator stay in place",
                scope="B",
            )
        )
    if task.lifted:
        loss.append(
            LossItem(
                "LOSS-PDDL-LIFTED",
                LossSeverity.INFO,
                f"parameterized actions grounded into {len(task.operators)} operators",
            )
        )
    d = None
    record: dict[str, Any] = {}
    if task.problem is not None:
        init = index.get(task.problem.init)
        if init is None:
            raise ModelError("the problem's :init is not a state of this encoding")
        d = [1.0 if i == init else 0.0 for i in range(n)]
        if goal_ops:
            goal = sorted({i for i, s in enumerate(states) for op in goal_ops if op.applies(s)})
        elif task.problem.goal:
            goal = [i for i, s in enumerate(states) if task.problem.goal <= s]
        else:
            goal = []
        if goal:
            record["goal_states"] = goal
    spec = DiscreteModelSpec(
        states=labels,
        b=b,
        actions=actions,
        d=d,
        controllable=not (k == 1 and actions[0] == "noop"),
    )
    metadata: dict[str, Any] = {"model_name": model_name}
    if record:
        metadata[METADATA_KEY] = record
    graph = build_discrete_model(spec, origin, metadata=metadata)
    if "goal_states" in record:
        loss.append(
            LossItem(
                "LOSS-PDDL-GOAL",
                LossSeverity.INFO,
                f"the goal ({len(record['goal_states'])} state(s)) has no GNN form; kept as "
                "metadata.pddl.goal_states",
                recoverable_via="metadata.pddl.goal_states",
            )
        )
    return Imported(graph, loss, states, actions)


def joint_index(digits: tuple[int, ...], radices: tuple[int, ...]) -> int:
    return ravel(digits, radices)
