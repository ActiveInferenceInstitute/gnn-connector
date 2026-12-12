"""``hddl.export``: hierarchical task networks for hierarchical models (issue #52).

The primitive layer is ``pddl.export``'s determinization (propositions
``at-<factor>-<value>``, one operator per support edge of the joint transition
system). For a statechart model (:mod:`cir.statechart`) the joint system
includes the gated child factors: a child moves under its ``B[c', c, a, p]``
for its parent's previous value ``p``, so lower-level paths run inside
composite states. The upper level is one factor (the statechart's top factor,
or the ``level`` option):

* one compound task ``achieve-<level>-<value>`` per value of that factor;
* per task, one method per joint state from which the value is reachable,
  whose ordered subtasks are the operators of a shortest support path to it
  (breadth first, ties by action then target), and one method without
  subtasks for states that already have the value;
* the problem's task network is ``(achieve-<level>-<target>)``: the ``task``
  option, else the factor's terminal value, else the value of the first
  preferred-observation goal state.
"""

from __future__ import annotations

import itertools
from collections import deque
from typing import Any

from gnn_connector.cir import sidecar
from gnn_connector.cir.factor import joint, ravel
from gnn_connector.cir.graph import CIRGraph
from gnn_connector.cir.lts import LTS
from gnn_connector.connectors.base import Connector, Options
from gnn_connector.connectors.pddl import tool
from gnn_connector.connectors.pddl.connector import header_lines, operators
from gnn_connector.connectors.pddl.model import (
    DEFAULT_MAX_STATES,
    ModelError,
    Planning,
    factor_token,
    planning_from_cir,
    value_token,
)
from gnn_connector.connectors.pddl.sexpr import SExprError, read_all, show
from gnn_connector.core.diagnostics import error
from gnn_connector.core.fidelity import nested_shape
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import Artifact, OperationResult

MEDIA_TYPE = "text/plain"


def _gated(graph: CIRGraph, planning: Planning, max_states: int) -> Planning:
    """``planning`` extended with the statechart's gated child factors (joint support)."""
    record = (graph.metadata.get("statechart") or {}).get("factors") or []
    children = [f for f in record if f.get("parent")]
    if not children:
        return planning
    by_name = {str(n.get("name")): n for n in graph.distributions()}
    top = {f.name: i for i, f in enumerate(planning.model.factors)}
    names = [f.name for f in planning.model.factors]
    sizes = list(planning.lts.radices)
    tensors: list[Any] = [None] * len(names)
    parents: list[int | None] = [None] * len(names)
    values = [list(v) for v in planning.values]
    priors: list[Any] = [f.d for f in planning.model.factors]
    for child in children:
        b = by_name.get(str(child.get("b")))
        owner = str(child.get("parent"))
        if b is None or (owner not in top and owner not in names):
            raise ModelError(f"statechart factor {child.get('factor')}: no B or no parent")
        values_b = b.get("values")
        if len(nested_shape(values_b)) != 4:
            raise ModelError(f"{child.get('b')} is not a gated (4-axis) transition tensor")
        names.append(str(child["factor"]))
        sizes.append(len(child["states"]))
        tensors.append(values_b)
        parents.append(names.index(owner))
        values.append([value_token(x) for x in child["states"]])
        prior = by_name.get(str(child.get("d")))
        priors.append(prior.get("values") if prior is not None else None)
    if len(list(itertools.islice(joint(sizes), max_states + 1))) > max_states:
        raise ModelError(f"more than {max_states} joint states")
    model = planning.model
    k = max(1, len(planning.lts.action_labels))
    states = list(joint(sizes))
    transitions = []
    for s, digits in enumerate(states):
        for a in range(k):
            options = []
            for i in range(len(names)):
                if tensors[i] is None:
                    f = model.factors[i]
                    own = a if f.control is not None else 0
                    options.append(
                        [x for x in range(sizes[i]) if float(f.b[x][digits[i]][own]) > 0]
                    )
                else:
                    gate_owner = parents[i]
                    p = digits[gate_owner] if gate_owner is not None else 0
                    gate = tensors[i]
                    options.append(
                        [x for x in range(sizes[i]) if float(gate[x][digits[i]][a][p]) > 0]
                    )
            for target in itertools.product(*options):
                transitions.append((s, a, ravel(target, sizes)))
    weights = []
    for digits in states:
        w = 1.0
        for prior, d in zip(priors, digits, strict=True):
            w *= float(prior[d]) if prior is not None else 1.0
        weights.append(w)
    lts = LTS(
        factors=tuple(names),
        radices=tuple(sizes),
        states=tuple(states),
        state_labels=tuple(
            "|".join(values[i][d] for i, d in enumerate(digits)) for digits in states
        ),
        initial=(weights.index(max(weights)),),
        controls=planning.lts.controls,
        action_radices=planning.lts.action_radices,
        action_labels=planning.lts.action_labels,
        transitions=tuple(sorted(transitions)),
        propositions=(),
        labelling=tuple(() for _ in states),
    )
    return Planning(
        planning.name,
        [factor_token(n) for n in names],
        values,
        lts,
        planning.action_tokens,
        weights.index(max(weights)),
        None,
        model,
        planning.loss,
    )


def shortest_paths(planning: Planning, level: int, target: int) -> dict[int, list[int]]:
    """Joint state -> transition indices of a shortest support path to ``level == target``."""
    lts = planning.lts
    incoming: dict[int, list[tuple[int, int]]] = {}
    for n, (s, _, t) in enumerate(lts.transitions):
        incoming.setdefault(t, []).append((s, n))
    goal = [s for s, digits in enumerate(lts.states) if digits[level] == target]
    paths: dict[int, list[int]] = {s: [] for s in goal}
    queue = deque(goal)
    while queue:  # backwards breadth-first search; the first edge found is the smallest
        t = queue.popleft()
        for s, n in sorted(incoming.get(t, []), key=lambda e: (lts.transitions[e[1]][1], t)):
            if s not in paths:
                paths[s] = [n, *paths[t]]
                queue.append(s)
    return paths


def hddl_task(planning: Planning, level: int, target: int) -> tuple[str, str, dict[str, int]]:
    ops = operators(planning)
    factor, values = planning.factors[level], planning.values[level]
    lines = [
        f"(define (domain {planning.name})",
        "  (:requirements :hierarchy :method-preconditions)",
        "  (:predicates " + " ".join(f"({p})" for p in _predicates(planning)) + ")",
    ]
    lines += [f"  (:task achieve-{factor}-{v} :parameters ())" for v in values]
    methods = 0
    for value_index, value in enumerate(values):
        task = f"achieve-{factor}-{value}"
        paths = shortest_paths(planning, level, value_index)
        lines += [
            f"  (:method m{methods}-{task}",
            "    :parameters ()",
            f"    :task ({task})",
            f"    :precondition (and (at-{factor}-{value}))",
            "    :ordered-subtasks (and))",
        ]
        methods += 1
        for s in sorted(paths):
            if not paths[s]:
                continue
            steps = " ".join(f"(task{i} ({ops[n][0]}))" for i, n in enumerate(paths[s]))
            lines += [
                f"  (:method m{methods}-{task}",
                "    :parameters ()",
                f"    :task ({task})",
                "    :precondition (and " + " ".join(f"({x})" for x in planning.atoms(s)) + ")",
                f"    :ordered-subtasks (and {steps}))",
            ]
            methods += 1
    for name, pre, add, delete in ops:
        effect = [f"({x})" for x in add] + [f"(not ({x}))" for x in delete]
        lines += [
            f"  (:action {name}",
            "    :parameters ()",
            "    :precondition (and " + " ".join(f"({x})" for x in pre) + ")",
            "    :effect (and " + " ".join(effect) + "))",
        ]
    lines.append(")")
    problem = (
        f"(define (problem {planning.name}-problem)\n"
        f"  (:domain {planning.name})\n"
        "  (:htn :parameters () :ordered-subtasks "
        f"(and (task0 (achieve-{factor}-{values[target]}))))\n"
        "  (:init " + " ".join(f"({x})" for x in planning.atoms(planning.initial)) + "))\n"
    )
    counts = {"tasks": len(values), "methods": methods, "actions": len(ops)}
    return "\n".join(lines) + "\n", problem, counts


def _predicates(planning: Planning) -> list[str]:
    return [
        f"at-{f}-{v}" for f, vs in zip(planning.factors, planning.values, strict=True) for v in vs
    ]


def _level_and_target(
    graph: CIRGraph, planning: Planning, params: dict[str, Any]
) -> tuple[int, int]:
    record = (graph.metadata.get("statechart") or {}).get("factors") or []
    names = list(planning.lts.factors)
    wanted = params.get("level") or next(
        (str(f["factor"]) for f in record if not f.get("parent")), names[0]
    )
    if wanted not in names:
        raise ModelError(f"level {wanted!r} is not a factor")
    level = names.index(wanted)
    labels = [str(x) for x in _labels(graph, wanted, planning.lts.radices[level])]
    if params.get("task") is not None:
        if str(params["task"]) not in labels:
            raise ModelError(f"task {params['task']!r} is not a value of {wanted}")
        return level, labels.index(str(params["task"]))
    terminal = next((f.get("terminal") for f in record if f.get("factor") == wanted), None)
    if terminal is None and len(names) == 1:
        terminal = graph.metadata.get("terminal_states")
    if terminal:
        return level, int(terminal[0])
    base = planning_from_cir(graph)
    if base.goal:
        return level, base.lts.states[base.goal[0]][min(level, len(base.lts.states[0]) - 1)]
    raise ModelError("no target value: pass the task option (no terminal or preferred state)")


def _labels(graph: CIRGraph, factor: str, size: int) -> list[Any]:
    node = graph.nodes.get(f"v:{factor}")
    labels = ((node.get("domain") or {}).get("labels") if node else None) or []
    return list(labels) if len(labels) == size else [str(i) for i in range(size)]


class HddlExportConnector(Connector):
    """Implements export (``hddl.export.yaml``)."""

    def admit(self, request: Any) -> Any:
        from gnn_connector.core.admission import evaluate

        return evaluate(self.manifest, request, missing_tools=[])

    def export(self, cir: CIRGraph, opts: Options | None = None) -> OperationResult:
        params = dict(opts.params) if opts else {}
        max_states = int(params.get("max_states", DEFAULT_MAX_STATES))
        try:
            planning = _gated(cir, planning_from_cir(cir, max_states=max_states), max_states)
            level, target = _level_and_target(cir, planning, params)
        except ModelError as exc:
            return OperationResult.unsupported("export", self.id, f"{self.id}: {exc}")
        domain, problem, counts = hddl_task(planning, level, target)
        loss = LossReport(self.id, "export", self.claimed_level("export"))
        loss.add(
            LossItem(
                "LOSS-HDDL-DETERMINIZED",
                LossSeverity.WARN,
                f"all-outcomes determinization: {len(planning.lts.transitions)} support edges "
                "became deterministic primitive actions; probabilities are dropped",
            )
        )
        loss.add(
            LossItem(
                "LOSS-HDDL-PATHS",
                LossSeverity.INFO,
                f"{counts['methods']} methods: one shortest support path per state and task; "
                "other decompositions are not listed",
            )
        )
        if any(n.get("family") == "A" for n in cir.distributions()):
            loss.add(
                LossItem(
                    "LOSS-HDDL-OBSERVATIONS",
                    LossSeverity.WARN,
                    "A and C have no HDDL form (fully observable)",
                )
            )
        side = sidecar.build(cir)
        loss.sidecars.append(sidecar.ref(side))
        head = "\n".join(header_lines(cir, side)) + "\n"
        return OperationResult(
            "export",
            self.id,
            Outcome.OK,
            loss=loss,
            artifacts=[
                Artifact("task.hddl", MEDIA_TYPE, head + domain + "\n" + problem),
                Artifact("domain.hddl", MEDIA_TYPE, head + domain),
                Artifact("problem.hddl", MEDIA_TYPE, problem),
                side,
            ],
            data={
                "hddl": {
                    **counts,
                    "states": planning.lts.n_states,
                    "level": planning.lts.factors[level],
                    "task": planning.values[level][target],
                }
            },
        ).settle()

    def validate_target(self, artifact: Artifact) -> OperationResult:
        """Parse the domain and problem with unified-planning's HDDL reader in a lease."""
        try:
            exprs = read_all(artifact.data.decode("utf-8"))
        except (SExprError, UnicodeDecodeError) as exc:
            return OperationResult.failed("validate_target", self.id, str(exc))
        kinds = [
            e[1][0] if isinstance(e, list) and len(e) > 1 and isinstance(e[1], list) else ""
            for e in exprs
        ]
        if sorted(kinds) != ["domain", "problem"]:
            return OperationResult.unsupported(
                "validate_target", self.id, f"{self.id}: needs a domain and a problem in one file"
            )
        files = {
            "domain.hddl": show(exprs[kinds.index("domain")]) + "\n",
            "problem.hddl": show(exprs[kinds.index("problem")]) + "\n",
        }
        run = tool.run("check", files)
        result = OperationResult("validate_target", self.id, Outcome.OK, inputs=[artifact.ref()])
        if run.record:
            result.tools.append(run.record)
        if run.outcome is Outcome.UNAVAILABLE:
            return OperationResult.unavailable("validate_target", self.id, str(run.problem))
        if run.outcome is not Outcome.OK:
            result.outcome = Outcome.FAILED
            result.reasons.append(str(run.problem))
            return result
        result.data["reader"] = run.data
        if not run.data.get("ok") or "tasks" not in run.data:
            message = f"unified-planning did not read a hierarchical task: {run.data.get('error')}"
            result.outcome = Outcome.FAILED
            result.reasons.append(message)
            result.diagnostics.append(error("GC-HDDL-020", message))
        return result
