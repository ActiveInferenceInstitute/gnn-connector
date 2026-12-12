"""``pddl.export``: classical planning baselines on a model's support (issue #50).

Export writes the all-outcomes determinization of ``B`` (:mod:`.model`) as a
STRIPS domain and problem: ``domain.pddl``, ``problem.pddl`` and, first, the
two definitions in one ``task.pddl`` (the artifact import and
``validate_target`` read). Import grounds STRIPS(-with-typing) domains, with
the problem in the same text or in the ``problem`` option. The claimed level
(L1) is the joint support, the initial state and the goal states, by index.
``validate_target`` parses the task with unified-planning, plans with the
pyperplan engine, validates the plan and returns it as a ``plan`` annotation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from gnn_connector.cir import sidecar
from gnn_connector.cir.annotations import AnnotationSet, attach
from gnn_connector.cir.graph import CIRGraph, Origin
from gnn_connector.cir.validate import validate
from gnn_connector.connectors.base import Connector, Options, Source
from gnn_connector.connectors.pddl import tool
from gnn_connector.connectors.pddl.model import (
    DEFAULT_MAX_STATES,
    GOAL_PREDICATE,
    ModelError,
    Planning,
    action_label,
    cir_from_task,
    planning_from_cir,
)
from gnn_connector.connectors.pddl.sexpr import SExprError, read_all, show
from gnn_connector.connectors.pddl.strips import StripsUnsupported, read_task
from gnn_connector.core.admission import AdmissionRequest, AdmissionResult, evaluate
from gnn_connector.core.diagnostics import Span, error, has_errors, warning
from gnn_connector.core.fidelity import Level
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import Artifact, OperationResult

MEDIA_TYPE = "text/plain"
COMMENT = ";"


def header_lines(cir: CIRGraph, side: Artifact) -> list[str]:
    lines = [f"{COMMENT} " + sidecar.header_fields(cir=cir.graph_id, sidecar=side.hash)]
    if cir.metadata.get("model_name"):
        lines.append(f"{COMMENT} model: {cir.metadata['model_name']}")
    return lines


def domain_text(
    planning: Planning, operators: list[tuple[str, list[str], list[str], list[str]]]
) -> str:
    preds = planning.predicates()
    goal_ops = planning_goal_operators(planning)
    if goal_ops:
        preds.append(GOAL_PREDICATE)
    lines = [
        f"(define (domain {planning.name})",
        "  (:requirements :strips)",
        "  (:predicates " + " ".join(f"({p})" for p in preds) + ")",
    ]
    for name, pre, add, delete in [*operators, *goal_ops]:
        effect = [f"({a})" for a in add] + [f"(not ({d}))" for d in delete]
        lines += [
            f"  (:action {name}",
            "    :parameters ()",
            "    :precondition (and " + " ".join(f"({p})" for p in pre) + ")",
            "    :effect (and " + " ".join(effect) + "))",
        ]
    lines.append(")")
    return "\n".join(lines) + "\n"


def operators(planning: Planning) -> list[tuple[str, list[str], list[str], list[str]]]:
    out = []
    for n, (s, a, t) in enumerate(planning.lts.transitions):
        pre, post = planning.atoms(s), planning.atoms(t)
        add = [x for x in post if x not in pre] or [pre[0]]  # a self-loop re-adds an atom
        delete = [x for x in pre if x not in post]
        out.append((f"op{n}-{planning.action_tokens[a]}", pre, add, delete))
    return out


def goal_is_conjunctive(planning: Planning) -> list[str] | None:
    """The goal as atoms when it is a product of single values and unconstrained factors."""
    if planning.goal is None:
        return []
    states = [planning.lts.states[s] for s in planning.goal]
    atoms = []
    for i, values in enumerate(planning.values):
        seen = {digits[i] for digits in states}
        if len(seen) == 1:
            atoms.append(f"at-{planning.factors[i]}-{values[next(iter(seen))]}")
        elif len(seen) != len(values):
            return None
    expected = 1
    for i, values in enumerate(planning.values):
        if not any(a.startswith(f"at-{planning.factors[i]}-") for a in atoms):
            expected *= len(values)
    return atoms if expected == len(states) else None


def planning_goal_operators(
    planning: Planning,
) -> list[tuple[str, list[str], list[str], list[str]]]:
    if planning.goal is None or goal_is_conjunctive(planning) is not None:
        return []
    return [
        (f"reach-goal-{k}", planning.atoms(s), [GOAL_PREDICATE], [])
        for k, s in enumerate(planning.goal)
    ]


def problem_text(planning: Planning) -> str:
    atoms = goal_is_conjunctive(planning)
    goal = " ".join(f"({a})" for a in atoms) if atoms is not None else f"({GOAL_PREDICATE})"
    return (
        f"(define (problem {planning.name}-problem)\n"
        f"  (:domain {planning.name})\n"
        "  (:init " + " ".join(f"({a})" for a in planning.atoms(planning.initial)) + ")\n"
        f"  (:goal (and {goal})))\n"
    )


class PddlExportConnector(Connector):
    """Implements export and import (``pddl.export.yaml``)."""

    def admit(self, request: AdmissionRequest) -> AdmissionResult:
        # Writing and reading PDDL needs no planner; the planner is for validate_target.
        return evaluate(self.manifest, request, missing_tools=[])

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
        loss = LossReport(self.id, "export", self.claimed_level("export"), list(planning.loss))
        side = sidecar.build(cir)
        loss.sidecars.append(sidecar.ref(side))
        head = "\n".join(header_lines(cir, side)) + "\n"
        domain, problem = domain_text(planning, operators(planning)), problem_text(planning)
        return OperationResult(
            "export",
            self.id,
            Outcome.OK,
            loss=loss,
            artifacts=[
                Artifact("task.pddl", MEDIA_TYPE, head + domain + "\n" + problem),
                Artifact("domain.pddl", MEDIA_TYPE, head + domain),
                Artifact("problem.pddl", MEDIA_TYPE, problem),
                side,
            ],
            data={
                "pddl": {
                    "states": planning.lts.n_states,
                    "operators": len(planning.lts.transitions),
                    "initial": planning.lts.state_labels[planning.initial],
                    "goal": [planning.lts.state_labels[s] for s in planning.goal or []],
                }
            },
        ).settle()

    def import_(self, src: Source, opts: Options | None = None) -> OperationResult:
        params = dict(opts.params) if opts else {}
        extra = params.get("problem")
        try:
            text = src.text()
            problem = extra.decode("utf-8") if isinstance(extra, bytes) else extra
            task = read_task(text, problem)
            imported = cir_from_task(
                task,
                Origin(self.id, src.hash),
                model_name=_model_name(text, src.name),
                max_states=int(params.get("max_states", DEFAULT_MAX_STATES)),
            )
        except (StripsUnsupported, ModelError) as exc:
            return OperationResult.unsupported("import", self.id, f"{self.id}: {exc}")
        except (SExprError, ValueError) as exc:
            code = getattr(exc, "code", "GC-PDDL-001")
            return OperationResult.failed(
                "import", self.id, str(exc), [error(code, str(exc), span=Span(src.name))]
            )
        header = sidecar.parse_header(text.splitlines(), COMMENT)
        result = OperationResult("import", self.id, Outcome.OK, inputs=[src.ref()])
        loss = LossReport(self.id, "import", self.claimed_level("import"), imported.loss)
        graph = self.reattach_sidecar(imported.graph, header, opts, result, loss)
        result.data["pddl"] = {
            "states": len(imported.states),
            "actions": imported.action_labels,
            "operators": len(task.operators),
            "problem": task.problem is not None,
        }
        result.cir, result.loss = graph, loss
        result.diagnostics.extend(validate(graph))
        return result.settle()

    def projection(self, graph: CIRGraph, level: Level) -> dict[str, Any]:
        try:
            return planning_from_cir(graph).comparable()
        except ModelError as exc:
            return {"error": str(exc)}

    def validate_target(self, artifact: Artifact) -> OperationResult:
        """Parse with unified-planning, plan with pyperplan, validate; the plan as an annotation."""
        src = Source(artifact.name, artifact.data, artifact.media_type)
        imported = self.import_(src)
        if not imported.outcome.succeeded or imported.cir is None:
            return OperationResult.failed(
                "validate_target",
                self.id,
                "the artifact is not a task this connector reads",
                imported.diagnostics,
            )
        try:
            exprs = read_all(src.text())
        except SExprError as exc:  # pragma: no cover - the import read it
            return OperationResult.failed("validate_target", self.id, str(exc))
        kinds = [e[1][0] if isinstance(e, list) and isinstance(e[1], list) else "" for e in exprs]
        if sorted(kinds) != ["domain", "problem"]:
            return OperationResult.unsupported(
                "validate_target", self.id, f"{self.id}: needs a domain and a problem in one file"
            )
        files = {
            "domain.pddl": show(exprs[kinds.index("domain")]) + "\n",
            "problem.pddl": show(exprs[kinds.index("problem")]) + "\n",
        }
        run = tool.run("plan", files)
        result = OperationResult("validate_target", self.id, Outcome.OK, inputs=[artifact.ref()])
        if run.record:
            result.tools.append(run.record)
        if run.outcome is Outcome.UNAVAILABLE:
            return OperationResult.unavailable("validate_target", self.id, str(run.problem))
        if run.outcome is not Outcome.OK:
            result.outcome = Outcome.FAILED
            result.reasons.append(str(run.problem))
            return result
        result.data["planner"] = run.data
        if not run.data.get("ok"):
            result.outcome = Outcome.FAILED
            message = f"unified-planning rejected the task: {run.data.get('error')}"
            result.reasons.append(message)
            result.diagnostics.append(error("GC-PDDL-020", message))
            return result
        graph = imported.cir
        steps = [s for s in run.data.get("plan") or [] if not s.startswith("reach-goal-")]
        if not steps:
            if run.data.get("status") not in ("SOLVED_SATISFICING", "SOLVED_OPTIMALLY"):
                result.diagnostics.append(
                    warning("GC-PDDL-021", f"no plan: {run.data.get('status')}")
                )
            result.cir = graph
            return result.settle()
        annotation = _plan_annotation(graph, steps, imported.data["pddl"]["actions"], run, artifact)
        found = AnnotationSet.for_graph(graph)
        found.add(annotation)
        graph = graph.copy()
        problems = attach(graph, found)
        result.diagnostics.extend(problems)
        if has_errors(problems):
            result.outcome = Outcome.FAILED
            result.reasons.append("the plan does not fit the imported model")
            return result
        result.cir = graph
        result.data["plan"] = steps
        if not run.data.get("valid"):
            result.diagnostics.append(warning("GC-PDDL-022", "the validator rejected the plan"))
        return result.settle()


def _model_name(text: str, name: str) -> str:
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith(f"{COMMENT} model:"):
            return stripped[len(f"{COMMENT} model:") :].strip()
    return f"{Path(name).stem} (PDDL)"


def _plan_annotation(
    graph: CIRGraph, steps: list[str], actions: list[str], run: tool.DriverRun, artifact: Artifact
) -> dict[str, Any]:
    node = "v:u" if "v:u" in graph.nodes else "d:B"
    out_steps = []
    for index, step in enumerate(steps):
        label = action_label(step)
        out_steps.append(
            {"index": index, "action": [{"node": node, "value": actions.index(label)}]}
        )
    d = graph.nodes["d:D"].get("values")
    initial = d.index(max(d)) if isinstance(d, list) else 0
    goal = (graph.metadata.get("pddl") or {}).get("goal_states")
    return {
        "id": "pddl-plan",
        "kind": "plan",
        "source": {
            "tool": "unified-planning/pyperplan",
            "version": (run.record or {}).get("version"),
            "connector": "pddl.export",
            "artifact_hash": artifact.hash,
        },
        "property": "a shortest-found plan in the all-outcomes determinization",
        "initial": [{"node": "v:s", "value": initial}],
        "goal": f"states {goal}" if goal else "the problem's goal",
        "preconditions_met": bool(run.data.get("valid")),
        "steps": out_steps,
    }


__all__ = ["LossItem", "LossSeverity", "PddlExportConnector"]
