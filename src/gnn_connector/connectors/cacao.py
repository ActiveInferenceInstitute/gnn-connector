"""``cacao.playbook``: OASIS CACAO 2.0 security playbooks as process CIR & manual recommendations.

A defensive-response playbook is a workflow of steps (``start``, ``end``,
``action``, ``playbook-action``, ``if-condition``, ``while-condition``,
``switch-condition``, ``parallel``). Import lifts the steps into process CIR
and derives a reactive single-factor model through the shared labeled
Petri-net service (:mod:`gnn_connector.cir.petri`), as ``bpmn.reactive``:

* a place "ready" per step; ``start`` and conditions are silent; ``action``
  and ``playbook-action`` steps are observed under their name;
* ``on_success`` / ``on_failure`` are an uncontrolled two-way outcome;
* ``if``, ``switch`` and ``while`` choose a branch (uniformly: conditions are
  data, never evaluated); a ``parallel`` step starts all its branches and a
  silent join waits for every branch's ``end`` step;
* each branch ends at its own ``end`` step, which returns control to the
  step that opened the branch (its ``on_completion``; a ``while`` re-tests
  its condition); a top-level ``end`` finishes the playbook.

Export renders defensive action recommendations from CIR into a deterministic
CACAO 2.0 playbook containing **manual non-executable descriptors only**
(never shell/script ``command`` or ``command_b64`` payloads).

**Commands are never executed or decoded.** Their type and description are
kept as metadata on the action's CIR node; ``command`` and ``command_b64``
texts are not copied (their presence is counted) and authentication
information is never imported.
"""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass, field
from typing import Any

from gnn_connector.cir.builders import build_discrete_model
from gnn_connector.cir.graph import CIRGraph, Edge, EdgeKind, Node, NodeKind, Origin
from gnn_connector.cir.petri import (
    MAX_STATES,
    MAX_TOKENS,
    PetriError,
    PetriNet,
    Step,
    Terms,
    model_spec,
    reachability,
)
from gnn_connector.cir.validate import validate
from gnn_connector.connectors.base import Connector, InputError, Options, Source
from gnn_connector.core.diagnostics import Diagnostic, error
from gnn_connector.core.hashing import pretty_json
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import Artifact, OperationResult

SPEC_VERSION = "cacao-2.0"
DEFAULT_TIMESTAMP = "2026-01-01T00:00:00Z"
UUID_NAMESPACE = uuid.UUID("caca0200-0000-5000-8000-000000000001")
STEP_TYPES = (
    "start",
    "end",
    "action",
    "playbook-action",
    "parallel",
    "if-condition",
    "while-condition",
    "switch-condition",
)
IDENTIFIER = re.compile(
    r"^[a-z][a-z0-9-]+[a-z0-9]--[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[1-5][0-9a-fA-F]{3}"
    r"-[89abAB][0-9a-fA-F]{3}-[0-9a-fA-F]{12}$"
)
CACAO_TERMS = Terms(place="step", system="playbook", loss_prefix="LOSS-CACAO")
OBSERVATION_NOISE = 0.02
MAX_STEPS = 2000
KIND = {
    "start": NodeKind.EVENT,
    "end": NodeKind.EVENT,
    "action": NodeKind.PROCESS,
    "playbook-action": NodeKind.PROCESS,
}
DESCRIPTIONS = {
    "marking": "steps ready to run after the last observed action",
    "activity": "name of the last completed action step",
    "B": "uniform over enabled steps, branches and outcomes; conditions are never evaluated",
}


class CacaoError(ValueError):
    pass


@dataclass
class Playbook:
    id: str
    name: str
    start: str
    exception: str | None
    steps: dict[str, dict[str, Any]]
    extras: dict[str, Any] = field(default_factory=dict)


def _cacao_id(prefix: str, key: str) -> str:
    return f"{prefix}--{uuid.uuid5(UUID_NAMESPACE, f'{prefix}:{key}')}"


def read_playbook(src: Source) -> Playbook:
    try:
        data = json.loads(src.text())
    except (ValueError, RecursionError, InputError) as exc:
        raise CacaoError(f"not a JSON document: {type(exc).__name__}") from exc
    if not isinstance(data, dict) or data.get("type") != "playbook":
        raise CacaoError('not a CACAO playbook (type must be "playbook")')
    if data.get("spec_version") != SPEC_VERSION:
        raise CacaoError(f"spec_version {data.get('spec_version')!r} is not {SPEC_VERSION!r}")
    workflow = data.get("workflow")
    if not isinstance(workflow, dict) or not workflow:
        raise CacaoError("the playbook has no workflow")
    if len(workflow) > MAX_STEPS:
        raise CacaoError(f"more than {MAX_STEPS} workflow steps (GC-PRF-001)")
    start = data.get("workflow_start")
    if not isinstance(start, str) or start not in workflow:
        raise CacaoError("workflow_start does not name a workflow step")
    exception = data.get("workflow_exception")
    known = {"type", "spec_version", "id", "name", "workflow", "workflow_start"}
    return Playbook(
        str(data.get("id") or ""),
        str(data.get("name") or data.get("id") or "playbook"),
        start,
        exception if isinstance(exception, str) else None,
        workflow,
        {k: v for k, v in data.items() if k not in known},
    )


def _check(book: Playbook) -> list[Diagnostic]:
    out: list[Diagnostic] = []
    ids = set(book.steps)

    def ref(step: str, key: str, value: Any) -> None:
        if value is not None and (not isinstance(value, str) or value not in ids):
            out.append(error("GC-CACAO-002", f"{step}: {key} {value!r} is not a workflow step"))

    for ident, step in book.steps.items():
        if not isinstance(step, dict) or step.get("type") not in STEP_TYPES:
            out.append(error("GC-CACAO-002", f"{ident}: unknown step type"))
            continue
        if not IDENTIFIER.match(ident) or not ident.startswith(step["type"] + "--"):
            out.append(error("GC-CACAO-002", f"{ident}: not a {step['type']}--UUID identifier"))
        if "on_completion" in step and ("on_success" in step or "on_failure" in step):
            out.append(error("GC-CACAO-002", f"{ident}: on_completion with on_success/on_failure"))
        for key in ("on_completion", "on_success", "on_failure", "on_true", "on_false"):
            ref(ident, key, step.get(key))
        if step["type"] == "parallel":
            branches = step.get("next_steps")
            if not isinstance(branches, list) or len(branches) < 2:
                out.append(error("GC-CACAO-002", f"{ident}: next_steps needs two or more steps"))
            for target in branches or []:
                ref(ident, "next_steps", target)
        if step["type"] == "switch-condition":
            cases = step.get("cases")
            if not isinstance(cases, dict) or not cases:
                out.append(error("GC-CACAO-002", f"{ident}: switch-condition without cases"))
            for target in (cases or {}).values():
                ref(ident, "cases", target)
        if step["type"] in ("if-condition", "while-condition") and "on_true" not in step:
            out.append(error("GC-CACAO-002", f"{ident}: {step['type']} without on_true"))
    if book.steps[book.start].get("type") != "start":
        out.append(error("GC-CACAO-002", "workflow_start is not a start step"))
    return out


def _branches(step: dict[str, Any]) -> list[tuple[str, str]]:
    """(label, entry step) of the branches a step opens."""
    kind = step["type"]
    if kind == "parallel":
        return [(f"branch {k}", s) for k, s in enumerate(step["next_steps"])]
    if kind == "switch-condition":
        return [(f"case {key}", s) for key, s in step["cases"].items()]
    if kind in ("if-condition", "while-condition"):
        out = [("true", step["on_true"])]
        if step.get("on_false"):
            out.append(("false", step["on_false"]))
        return out
    return []


def _next(step: dict[str, Any]) -> list[tuple[str, str]]:
    """(label, step) continuations within the step's own branch."""
    return [
        (key, step[key]) for key in ("on_completion", "on_success", "on_failure") if step.get(key)
    ]


class _NetBuilder:
    def __init__(self, book: Playbook) -> None:
        self.book = book
        self.places: list[str] = []
        self.index: dict[str, int] = {}
        self.steps: list[Step] = []
        self.owner: dict[str, tuple[str, int] | None] = {}  # end step -> (opener, branch)
        self.diagnostics: list[Diagnostic] = []
        self.implicit_failures: list[str] = []
        names = {
            i: str(st.get("name") or f"{st.get('type')}--{i.rsplit('-', 1)[-1]}")
            for i, st in book.steps.items()
        }
        clashes = {n for n in names.values() if list(names.values()).count(n) > 1}
        self.short = {i: (i if n in clashes else n) for i, n in names.items()}

    def place(self, name: str) -> int:
        kind, _, ident = name.partition(" ")
        if ident in self.short:  # "ready <step id>": readable state labels
            name = f"{kind} {self.short[ident]}"
        elif kind == "joined":
            opener, _, branch = ident.partition(" ")
            name = f"joined {self.short.get(opener, opener)} {branch}"
        if name not in self.index:
            self.index[name] = len(self.places)
            self.places.append(name)
        return self.index[name]

    def assign(self, entry: str, context: tuple[str, int] | None) -> None:
        """Walk a branch from ``entry``; its end steps belong to ``context``."""
        stack, seen = [entry], set()
        while stack:
            ident = stack.pop()
            if ident in seen:
                continue
            seen.add(ident)
            step = self.book.steps[ident]
            if step["type"] == "end":
                if ident in self.owner and self.owner[ident] != context:
                    self.diagnostics.append(
                        error("GC-CACAO-003", f"{ident}: end step shared by several branches")
                    )
                self.owner[ident] = context
                continue
            for k, (_, target) in enumerate(_branches(step)):
                self.assign(target, (ident, k))
            stack.extend(target for _, target in _next(step))

    def continuation(self, opener: str) -> tuple[int, ...]:
        """Where control goes after a construct's branches: its on_completion/on_success."""
        step = self.book.steps[opener]
        target = step.get("on_completion") or step.get("on_success")
        return (self.place(f"ready {target}"),) if target else ()

    def build(self) -> PetriNet:
        book = self.book
        self.assign(book.start, None)
        if book.exception and book.exception in book.steps:
            self.assign(book.exception, None)
        for ident, step in book.steps.items():
            kind = step["type"]
            ready = (self.place(f"ready {ident}"),)
            if kind == "end":
                if ident not in self.owner:
                    continue  # unreachable end step
                owner = self.owner[ident]
                if owner is None:
                    produce: tuple[int, ...] = ()
                elif book.steps[owner[0]]["type"] == "parallel":
                    produce = (self.place(f"joined {owner[0]} {owner[1]}"),)
                elif book.steps[owner[0]]["type"] == "while-condition":
                    produce = (self.place(f"ready {owner[0]}"),)
                else:
                    produce = self.continuation(owner[0])
                self.steps.append(Step(ident, ready, (produce,), None, False))
                continue
            if kind in ("action", "playbook-action", "start"):
                label = None if kind == "start" else str(step.get("name") or ident)
                outcomes: tuple[tuple[int, ...], ...]
                if step.get("on_completion"):
                    outcomes = ((self.place(f"ready {step['on_completion']}"),),)
                else:
                    targets = [step.get("on_success"), step.get("on_failure")]
                    if step.get("on_success") and not step.get("on_failure"):
                        self.implicit_failures.append(ident)
                    outcomes = tuple((self.place(f"ready {t}"),) for t in targets if t) or ((),)
                self.steps.append(Step(ident, ready, outcomes, label, False))
            elif kind == "parallel":
                entries = tuple(self.place(f"ready {s}") for _, s in _branches(step))
                self.steps.append(Step(ident, ready, (entries,), None, False))
                joins = tuple(
                    self.place(f"joined {ident} {k}") for k in range(len(_branches(step)))
                )
                self.steps.append(
                    Step(f"{ident} join", joins, (self.continuation(ident),), None, False)
                )
            else:  # if, switch, while: a choice among branches (and the exits)
                options: list[tuple[int, ...]] = [
                    (self.place(f"ready {s}"),) for _, s in _branches(step)
                ]
                if kind == "while-condition" or (
                    kind == "if-condition" and not step.get("on_false")
                ):
                    options.append(self.continuation(ident))
                self.steps.append(Step(ident, ready, tuple(options), None, len(options) > 1))
        start = self.place(f"ready {book.start}")
        initial = tuple(1 if p == start else 0 for p in range(len(self.places)))
        return PetriNet(list(self.places), initial, self.steps, terms=CACAO_TERMS)


def _commands(step: dict[str, Any]) -> tuple[list[dict[str, Any]], int]:
    """Command metadata without command text; (metadata, number of command bodies)."""
    out, bodies = [], 0
    for command in step.get("commands") or []:
        if not isinstance(command, dict):
            continue
        bodies += sum(1 for k in ("command", "command_b64") if command.get(k))
        out.append(
            {
                k: str(command[k])
                for k in ("type", "description", "version", "playbook_activity")
                if command.get(k) is not None
            }
        )
    return out, bodies


def to_cir(book: Playbook, graph: CIRGraph, origin: Origin) -> int:
    """Steps as process CIR; returns the number of command bodies not copied."""
    bodies = 0
    for order, (ident, step) in enumerate(book.steps.items()):
        kind = str(step.get("type"))
        attrs: dict[str, Any] = {"cacao_id": ident, "variant": kind, "order": order}
        if step.get("name"):
            attrs["name"] = str(step["name"])
        if step.get("description"):
            attrs["description"] = str(step["description"])
        if kind in ("if-condition", "while-condition"):
            attrs["condition"] = str(step.get("condition", ""))  # data, never evaluated
        if kind == "switch-condition":
            attrs["switch"] = str(step.get("switch", ""))
        if kind == "action":
            commands, count = _commands(step)
            bodies += count
            attrs["commands"] = commands
            for key in ("agent", "targets"):
                if step.get(key):
                    attrs[key] = step[key]
        if kind == "playbook-action":
            attrs["playbook_id"] = str(step.get("playbook_id", ""))
        node_kind = KIND.get(kind, NodeKind.CONTROL)
        graph.add_node(Node(f"cacao:{ident}", node_kind, origin, attrs))
    position = 0
    for ident, step in book.steps.items():
        links = [*_next(step), *_branches(step)]
        for label, target in links:
            if f"cacao:{target}" in graph.nodes:
                graph.add_edge(
                    Edge(
                        f"cacao:{ident}",
                        f"cacao:{target}",
                        EdgeKind.FLOWS_TO,
                        origin,
                        {"branch": label, "order": position},
                    )
                )
                position += 1
    return bodies


def _extract_recommendations(cir: CIRGraph, params: dict[str, Any]) -> list[dict[str, str]]:
    """Derive deterministic manual recommendation steps from params or CIR."""
    explicit = params.get("recommendations")
    if isinstance(explicit, list) and explicit:
        out: list[dict[str, str]] = []
        for idx, item in enumerate(explicit):
            if isinstance(item, str):
                out.append({"name": item, "description": f"Manual review and action: {item}"})
            elif isinstance(item, dict):
                name = str(item.get("name") or f"Recommendation {idx + 1}")
                desc = str(item.get("description") or f"Manual review and action: {name}")
                out.append({"name": name, "description": desc})
        if out:
            return out

    plan = params.get("plan")
    action_labels = [str(x) for x in (params.get("action_labels") or [])]
    if not action_labels:
        for node in sorted(cir.nodes.values(), key=lambda n: n.id):
            if node.kind is NodeKind.VARIABLE and node.get("role") == "action":
                dom = node.get("domain") or {}
                if isinstance(dom, dict):
                    labels = dom.get("labels")
                    if isinstance(labels, list) and labels:
                        action_labels = [str(x) for x in labels]
                        break
                    size = dom.get("size")
                    if isinstance(size, int) and size > 0:
                        action_labels = [f"action_{i}" for i in range(size)]
                        break

    if isinstance(plan, list) and plan:
        return [
            {
                "name": (
                    action_labels[int(idx)]
                    if 0 <= int(idx) < len(action_labels)
                    else f"action_{int(idx)}"
                ),
                "description": (
                    "Recommended defensive course of action "
                    f"(step {step_no + 1}, action index {int(idx)}; manual approval required)"
                ),
            }
            for step_no, idx in enumerate(plan)
        ]

    process_nodes = sorted(
        (n for n in cir.nodes.values() if n.kind is NodeKind.PROCESS),
        key=lambda n: (int(n.get("order") or 0), n.id),
    )
    if process_nodes:
        return [
            {
                "name": str(n.get("name") or n.id),
                "description": str(
                    n.get("description")
                    or f"Manual defensive step derived from CIR process node {n.id}"
                ),
            }
            for n in process_nodes
        ]

    if action_labels:
        return [
            {
                "name": label,
                "description": f"Candidate manual course of action for defender policy: {label}",
            }
            for label in action_labels
        ]

    return []


def _build_recommendation_playbook(
    model_name: str,
    recommendations: list[dict[str, str]],
    *,
    timestamp: str,
) -> dict[str, Any]:
    playbook_id = _cacao_id("playbook", model_name)
    created_by = _cacao_id("identity", "gnn-connector-cacao-recommendations")
    analyst_agent = _cacao_id("individual", f"{model_name}:analyst")
    start_id = _cacao_id("start", f"{model_name}:start")
    end_id = _cacao_id("end", f"{model_name}:end")

    action_ids = [
        _cacao_id("action", f"{model_name}:{i}:{r['name']}") for i, r in enumerate(recommendations)
    ]
    workflow: dict[str, Any] = {
        start_id: {
            "type": "start",
            "name": "Begin defensive recommendations",
            "on_completion": action_ids[0],
        }
    }
    for i, (aid, rec) in enumerate(zip(action_ids, recommendations, strict=True)):
        nxt = action_ids[i + 1] if i + 1 < len(action_ids) else end_id
        workflow[aid] = {
            "type": "action",
            "name": rec["name"],
            "description": rec["description"],
            "agent": analyst_agent,
            "commands": [
                {
                    "type": "manual",
                    "description": rec["description"],
                }
            ],
            "on_completion": nxt,
        }
    workflow[end_id] = {"type": "end", "name": "End defensive recommendations"}

    return {
        "type": "playbook",
        "spec_version": SPEC_VERSION,
        "id": playbook_id,
        "name": f"{model_name} (manual recommendations)",
        "description": (
            "Non-executable manual defensive recommendations exported from GNN-Connector (S0)."
        ),
        "playbook_types": ["investigation", "mitigation"],
        "created_by": created_by,
        "created": timestamp,
        "modified": timestamp,
        "workflow_start": start_id,
        "workflow": workflow,
        "agent_definitions": {
            analyst_agent: {
                "type": "individual",
                "name": "Human Security Analyst",
                "description": "Manual reviewer required; no automated command execution.",
            }
        },
    }


class CacaoPlaybookConnector(Connector):
    def import_(self, src: Source, opts: Options | None = None) -> OperationResult:
        params = dict(opts.params) if opts else {}
        try:
            book = read_playbook(src)
        except CacaoError as exc:
            return OperationResult.failed(
                "import", self.id, str(exc), [error("GC-CACAO-001", str(exc))]
            )
        diagnostics = _check(book)
        if diagnostics:
            return OperationResult.failed("import", self.id, "invalid CACAO workflow", diagnostics)
        builder = _NetBuilder(book)
        net = builder.build()
        if builder.diagnostics:
            return OperationResult.failed(
                "import", self.id, "invalid CACAO workflow", builder.diagnostics
            )
        origin = Origin(self.id, src.hash)
        graph = CIRGraph(
            metadata={
                "model_name": book.name,
                "model_kind": "discrete",
                "cacao": {
                    "playbook_id": book.id,
                    **(
                        {"markings": book.extras["markings"]}
                        if isinstance(book.extras.get("markings"), list)
                        else {}
                    ),
                },
            }
        )
        bodies = to_cir(book, graph, origin)
        try:
            reach = reachability(
                net,
                controllable=False,
                max_states=int(params.get("max_states", MAX_STATES)),
                max_tokens=int(params.get("max_tokens", MAX_TOKENS)),
            )
        except PetriError as exc:
            return OperationResult.unsupported("import", self.id, f"{self.id}: {exc}")
        noise = float(params.get("observation_noise", OBSERVATION_NOISE))
        spec = model_spec(
            net, reach, controllable=False, observation_noise=noise, descriptions=DESCRIPTIONS
        )
        build_discrete_model(
            spec,
            Origin(self.id, src.hash, "semantics"),
            graph=graph,
            metadata={
                "assumptions": {
                    "scheduler": "uniform over enabled steps",
                    "time_step": "one action step; start, conditions, parallel and end silent",
                    "choice": "branches, cases and success/failure outcomes uniform",
                    "execution": "commands are never executed",
                    "observation_noise": noise,
                }
            },
        )
        loss = LossReport(self.id, "import", self.claimed_level("import"), list(reach.loss))
        self._report(book, builder, bodies, loss)
        result = OperationResult(
            "import", self.id, Outcome.OK, inputs=[src.ref()], cir=graph, loss=loss
        )
        result.data["playbook"] = {
            "steps": len(book.steps),
            "actions": sum(1 for s in book.steps.values() if s.get("type") == "action"),
            "reachable_states": len(reach.states),
        }
        result.diagnostics.extend(validate(graph))
        return result.settle()

    def export(self, cir: CIRGraph, opts: Options | None = None) -> OperationResult:
        params = dict(opts.params) if opts else {}
        recs = _extract_recommendations(cir, params)
        if not recs:
            return OperationResult.unsupported(
                "export",
                self.id,
                "no recommendations, process steps, or action labels available in CIR",
            )
        model_name = str(cir.metadata.get("model_name") or "GNN defender")
        timestamp = str(params.get("timestamp") or DEFAULT_TIMESTAMP)
        doc = _build_recommendation_playbook(model_name, recs, timestamp=timestamp)
        name = str(params.get("name") or "recommendations")
        artifact = Artifact(f"{name}.cacao.json", "application/json", pretty_json(doc) + "\n")
        loss = LossReport(self.id, "export", self.claimed_level("export"))
        loss.add(
            LossItem(
                "LOSS-CACAO-RECOMMENDATION-ONLY",
                LossSeverity.INFO,
                "probabilistic beliefs and tensors stay GNN-side; exported CACAO 2.0 playbook "
                "contains manual non-executable recommendations only",
                recoverable_via="GNN source",
            )
        )
        return OperationResult(
            "export",
            self.id,
            Outcome.OK,
            artifacts=[artifact],
            loss=loss,
            data={
                "playbook_id": doc["id"],
                "recommendations": len(recs),
                "executable_commands": 0,
            },
        ).settle()

    def validate_target(self, artifact: Artifact) -> OperationResult:
        try:
            book = read_playbook(Source(artifact.name, artifact.data))
        except CacaoError as exc:
            return OperationResult.failed(
                "validate_target", self.id, str(exc), [error("GC-CACAO-001", str(exc))]
            )
        diagnostics = _check(book)
        if diagnostics:
            return OperationResult.failed(
                "validate_target", self.id, "invalid CACAO workflow", diagnostics
            )
        refusals: list[Diagnostic] = []
        for ident, step in book.steps.items():
            for cmd in step.get("commands") or []:
                if not isinstance(cmd, dict):
                    continue
                ctype = str(cmd.get("type") or "")
                if ctype != "manual" or cmd.get("command") or cmd.get("command_b64"):
                    refusals.append(
                        error(
                            "GC-CACAO-004",
                            f"{ident}: recommendation playbooks permit manual descriptions only, "
                            f"not executable command type {ctype!r} or command payload",
                        )
                    )
        if refusals:
            return OperationResult(
                "validate_target",
                self.id,
                Outcome.REFUSED,
                inputs=[artifact.ref()],
                diagnostics=refusals,
                reasons=[d.message for d in refusals],
                data={"valid": False},
            )
        return OperationResult(
            "validate_target",
            self.id,
            Outcome.OK,
            inputs=[artifact.ref()],
            data={
                "valid": True,
                "steps": len(book.steps),
                "manual_only": True,
            },
        ).settle()

    @staticmethod
    def _report(book: Playbook, builder: _NetBuilder, bodies: int, loss: LossReport) -> None:
        def add(
            code: str, severity: LossSeverity, detail: str, scope: list[str] | None = None
        ) -> None:
            loss.add(
                LossItem(code, severity, detail, scope=",".join(sorted(scope)) if scope else None)
            )

        steps = book.steps
        if bodies:
            add(
                "LOSS-CACAO-COMMAND-TEXT",
                LossSeverity.INFO,
                f"{bodies} command bod(ies) not copied and never executed; type and "
                "description kept",
            )
        conditions = [i for i, s in steps.items() if s["type"].endswith("-condition")]
        if conditions:
            add(
                "LOSS-CACAO-CONDITION",
                LossSeverity.INFO,
                "conditions and switch values kept as text, not evaluated: branches are uniform",
                conditions,
            )
        nested = [i for i, s in steps.items() if s["type"] == "playbook-action"]
        if nested:
            add(
                "LOSS-CACAO-SUB-PLAYBOOK",
                LossSeverity.WARN,
                "invoked playbooks are one observed step (not expanded)",
                nested,
            )
        if builder.implicit_failures:
            add(
                "LOSS-CACAO-FAILURE-PATH",
                LossSeverity.INFO,
                "failures without on_failure (playbook exception handling) are not modeled",
                builder.implicit_failures,
            )
        timed = [i for i, s in steps.items() if s.get("delay") or s.get("timeout")]
        if timed:
            add("LOSS-CACAO-TIMING", LossSeverity.INFO, "delays and timeouts not modeled", timed)
        variables = [
            i
            for i, s in steps.items()
            if s.get("step_variables") or s.get("in_args") or s.get("out_args")
        ]
        if variables or book.extras.get("playbook_variables"):
            add("LOSS-CACAO-VARIABLES", LossSeverity.INFO, "variables and arguments not modeled")
        orphans = [i for i, s in steps.items() if s["type"] == "end" and i not in builder.owner]
        if orphans:
            add("LOSS-CACAO-UNREACHABLE", LossSeverity.INFO, "end steps no branch reaches", orphans)
        if book.extras.get("authentication_info_definitions"):
            add(
                "LOSS-CACAO-AUTH-DROPPED",
                LossSeverity.INFO,
                "authentication information is never imported",
            )
        dropped = sorted(
            key
            for key in (
                "agent_definitions",
                "target_definitions",
                "extension_definitions",
                "data_marking_definitions",
                "signatures",
                "playbook_extensions",
            )
            if book.extras.get(key)
        )
        if dropped:
            add("LOSS-CACAO-UNMAPPED", LossSeverity.INFO, f"not mapped: {', '.join(dropped)}")
