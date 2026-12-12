"""``cmmn.case``: OMG CMMN 1.1 case models as factored discrete models (W8, import only).

A case is a plan of tasks, milestones, stages and event listeners whose
progress is governed by sentries. The model:

* every **milestone** is a binary hidden-state factor ``m_<id>``
  (``pending``, ``achieved``), observed without noise through ``o_<id>``,
  with a preference ``C`` for achievement (``milestone_preference``,
  default 1.0) and ``D`` = pending;
* every **task** (human, process, case, decision or plain task, including
  discretionary items in planning tables) and every **user event listener**
  is one value of a shared action factor ``u`` (plus ``wait``): the case
  worker chooses what to do next;
* a milestone's ``B`` makes it achieved under the actions whose completion
  (or occurrence) an entry criterion's sentry listens to; achieved is
  absorbing; a milestone without entry criteria is achieved at the first
  step.

Sentries with several on-parts (all must have occurred), on-parts naming
milestones, stages or case file items, and ``ifPart`` conditions cannot be
expressed by one factor's ``B``: each is approximated (any listed action
achieves the milestone) and reported per sentry (``LOSS-CMMN-SENTRY``,
``LOSS-CMMN-SENTRY-EXPRESSION``); expressions are text, never evaluated.
Entry and exit criteria of tasks and stages, stage lifecycles, rules, timers
and the case file are not modeled and are reported. Stages become ``Agent``
groups of their items.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any
from xml.etree.ElementTree import Element

from gnn_connector.cir.graph import CIRGraph, Edge, EdgeKind, Node, NodeKind, Origin, Role
from gnn_connector.cir.validate import validate
from gnn_connector.connectors import xmlsafe
from gnn_connector.connectors.base import Connector, Options, Source
from gnn_connector.connectors.xmlsafe import child, child_text, children, local, namespace
from gnn_connector.core.diagnostics import Diagnostic, Span, error
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import OperationResult

CMMN_NS = "http://www.omg.org/spec/CMMN/20151109/MODEL"
TASKS = {"task", "humanTask", "processTask", "caseTask", "decisionTask"}
DEFINITIONS = TASKS | {"milestone", "stage", "planFragment", "eventListener"}
DEFINITIONS |= {"userEventListener", "timerEventListener"}
MAX_ACTIONS = 256
MAX_MILESTONES = 64
WAIT = "wait"


class CmmnError(ValueError):
    pass


@dataclass
class OnPart:
    source: str | None  # planItem id (or None for a case file item on-part)
    event: str | None


@dataclass
class Sentry:
    id: str
    on_parts: list[OnPart] = field(default_factory=list)
    condition: str | None = None
    case_file: int = 0


@dataclass
class Item:
    """A plan item or discretionary item and its definition."""

    id: str
    definition: str
    kind: str
    name: str
    stage: str
    discretionary: bool = False
    entry: list[str] = field(default_factory=list)
    exit: list[str] = field(default_factory=list)
    rules: int = 0


@dataclass
class Case:
    id: str
    name: str
    items: dict[str, Item] = field(default_factory=dict)
    sentries: dict[str, Sentry] = field(default_factory=dict)
    stages: dict[str, str] = field(default_factory=dict)  # stage definition id -> name
    unmapped: dict[str, int] = field(default_factory=dict)


def _count(case: Case, what: str, n: int = 1) -> None:
    case.unmapped[what] = case.unmapped.get(what, 0) + n


def _cmmn(element: Element, name: str) -> list[Element]:
    return [c for c in children(element, name) if namespace(c.tag) == CMMN_NS]


def parse_cmmn(data: bytes) -> Case:
    try:
        root = xmlsafe.parse(data)
    except xmlsafe.XmlError as exc:
        raise CmmnError(str(exc)) from exc
    if local(root.tag) != "definitions" or namespace(root.tag) != CMMN_NS:
        raise CmmnError(f"root element is not {{{CMMN_NS}}}definitions")
    cases = _cmmn(root, "case")
    if not cases:
        raise CmmnError("no case")
    element = cases[0]
    case = Case(
        str(element.get("id") or "case"), str(element.get("name") or element.get("id") or "case")
    )
    if len(cases) > 1:
        _count(case, "further case", len(cases) - 1)
    for tag in ("process", "decision", "caseFileItemDefinition", "artifact", "relationship"):
        if _cmmn(root, tag):
            _count(case, tag, len(_cmmn(root, tag)))
    if any(local(c.tag) == "CMMNDI" for c in root):
        _count(case, "layout")
    if child(element, "caseFileModel") is not None:
        _count(case, "case file model")
    plan = child(element, "casePlanModel")
    if plan is None:
        raise CmmnError("case without casePlanModel")
    definitions: dict[str, Element] = {}
    for node in plan.iter():
        if namespace(node.tag) == CMMN_NS and local(node.tag) in DEFINITIONS and node.get("id"):
            definitions[str(node.get("id"))] = node
    _stage(case, plan, definitions, depth=0)
    return case


def _criteria(element: Element, tag: str) -> list[str]:
    return [str(c.get("sentryRef")) for c in _cmmn(element, tag) if c.get("sentryRef")]


def _stage(case: Case, stage: Element, definitions: dict[str, Element], depth: int) -> None:
    if depth > 32:
        raise CmmnError("stages nested deeper than 32")
    stage_id = str(stage.get("id") or f"stage{len(case.stages)}")
    case.stages[stage_id] = str(stage.get("name") or stage_id)
    for sentry in _cmmn(stage, "sentry"):
        found = Sentry(str(sentry.get("id") or f"sentry{len(case.sentries)}"))
        for part in sentry:
            tag = local(part.tag)
            if tag == "planItemOnPart":
                found.on_parts.append(
                    OnPart(part.get("sourceRef"), child_text(part, "standardEvent"))
                )
            elif tag == "caseFileItemOnPart":
                found.case_file += 1
            elif tag == "ifPart":
                condition = child(part, "condition")
                found.condition = (
                    "".join(condition.itertext()).strip() if condition is not None else ""
                )
        case.sentries[found.id] = found
    tables = _cmmn(stage, "planningTable")
    entries = [(p, False) for p in _cmmn(stage, "planItem")]
    for table in tables:
        entries += [(d, True) for d in table.iter(f"{{{CMMN_NS}}}discretionaryItem")]
    for entry, discretionary in entries:
        ident = str(entry.get("id") or "")
        ref = str(entry.get("definitionRef") or "")
        if not ident or ident in case.items:
            raise CmmnError(f"plan item id {ident!r} missing or repeated")
        definition = definitions.get(ref)
        if definition is None:
            raise CmmnError(f"plan item {ident}: unknown definitionRef {ref!r}")
        control = child(entry, "itemControl")
        if control is None:
            control = child(definition, "defaultControl")
        rules = len(list(control)) if control is not None else 0
        kind = local(definition.tag)
        case.items[ident] = Item(
            ident,
            ref,
            kind,
            str(entry.get("name") or definition.get("name") or ref),
            stage_id,
            discretionary,
            _criteria(entry, "entryCriterion"),
            _criteria(entry, "exitCriterion"),
            rules,
        )
        if kind == "humanTask":
            for table in _cmmn(definition, "planningTable"):
                for item in table.iter(f"{{{CMMN_NS}}}discretionaryItem"):
                    ident2, ref2 = str(item.get("id") or ""), str(item.get("definitionRef") or "")
                    if ident2 in case.items or ref2 not in definitions:
                        raise CmmnError(f"discretionary item {ident2!r} invalid")
                    target = definitions[ref2]
                    case.items[ident2] = Item(
                        ident2, ref2, local(target.tag), str(target.get("name") or ref2),
                        stage_id, True,
                    )  # fmt: skip
        if kind in ("stage", "planFragment"):
            _stage(case, definition, definitions, depth + 1)
    if _criteria(stage, "exitCriterion"):
        _count(case, "case plan or stage exit criterion")


def _safe(text: str, used: set[str]) -> str:
    base = re.sub(r"\W+", "_", text).strip("_") or "x"
    candidate, k = base, 1
    while candidate in used:
        k += 1
        candidate = f"{base}_{k}"
    used.add(candidate)
    return candidate


class CmmnCaseConnector(Connector):
    def import_(self, src: Source, opts: Options | None = None) -> OperationResult:
        params = dict(opts.params) if opts else {}
        try:
            case = parse_cmmn(src.data)
        except CmmnError as exc:
            return OperationResult.failed(
                "import", self.id, str(exc), [error("GC-CMMN-001", str(exc), span=Span(src.name))]
            )
        diagnostics = self._check(case)
        if diagnostics:
            return OperationResult.failed("import", self.id, "invalid CMMN case", diagnostics)
        milestones = [i for i in case.items.values() if i.kind == "milestone"]
        actors = [
            i for i in case.items.values() if i.kind in TASKS or i.kind == "userEventListener"
        ]
        if not milestones:
            return OperationResult.unsupported(
                "import", self.id, "the case has no milestones: no state to model"
            )
        if len(milestones) > MAX_MILESTONES or len(actors) > MAX_ACTIONS:
            return OperationResult.unsupported(
                "import", self.id, f"more than {MAX_MILESTONES} milestones or {MAX_ACTIONS} actions"
            )
        preference = float(params.get("milestone_preference", 1.0))
        loss = LossReport(self.id, "import", self.claimed_level("import"))
        graph = self._build(case, milestones, actors, preference, Origin(self.id, src.hash), loss)
        result = OperationResult(
            "import", self.id, Outcome.OK, inputs=[src.ref()], cir=graph, loss=loss
        )
        result.data["case"] = {
            "milestones": len(milestones),
            "actions": len(actors) + 1,
            "sentries": len(case.sentries),
            "stages": len(case.stages),
        }
        result.diagnostics.extend(validate(graph))
        return result.settle()

    @staticmethod
    def _check(case: Case) -> list[Diagnostic]:
        out = []
        for item in case.items.values():
            for ref in item.entry + item.exit:
                if ref not in case.sentries:
                    out.append(error("GC-CMMN-002", f"{item.id}: unknown sentry {ref!r}"))
        for sentry in case.sentries.values():
            for part in sentry.on_parts:
                if part.source not in case.items:
                    out.append(
                        error(
                            "GC-CMMN-002", f"sentry {sentry.id}: unknown sourceRef {part.source!r}"
                        )
                    )
        return out

    def _build(
        self,
        case: Case,
        milestones: list[Item],
        actors: list[Item],
        preference: float,
        origin: Origin,
        loss: LossReport,
    ) -> CIRGraph:
        graph = CIRGraph()
        used: set[str] = set()
        order = [0]

        def add(node_id: str, kind: NodeKind, attrs: dict[str, Any]) -> None:
            graph.add_node(Node(node_id, kind, origin, {**attrs, "order": order[0]}))
            order[0] += 1

        def connect(a: str, b: str, op: str) -> None:
            graph.add_edge(
                Edge(
                    a,
                    b,
                    EdgeKind.DEPENDS_ON,
                    origin,
                    {
                        "gnn_op": op,
                        "directed": op == ">",
                        "connection": len(
                            [e for e in graph.edges if e.get("connection") is not None]
                        ),
                        "group_sources": [graph.nodes[a].get("name")],
                        "group_targets": [graph.nodes[b].get("name")],
                        "position": 0,
                    },
                )
            )

        actions = [WAIT] + [a.name for a in actors]
        if len(set(actions)) != len(actions):  # names repeat: disambiguate with ids
            actions = [WAIT] + [f"{a.name} ({a.id})" for a in actors]
        action_of = {a.id: k + 1 for k, a in enumerate(actors)}
        k = len(actions)
        add(
            "v:u",
            NodeKind.VARIABLE,
            {
                "name": "u",
                "role": Role.ACTION.value,
                "dtype": "integer",
                "domain": {"type": "categorical", "size": k, "labels": actions},
                "description": "next plan item the case worker performs (or wait)",
                "cmmn_items": [a.id for a in actors],
                "discretionary": [a.id for a in actors if a.discretionary],
            },
        )
        used.add("u")
        approximated, expressions, untimed = [], [], []
        for milestone in milestones:
            suffix = _safe(milestone.id, used)
            triggers: set[int] = set()
            for ref in milestone.entry:
                sentry = case.sentries[ref]
                sources = [case.items[p.source] for p in sentry.on_parts if p.source in case.items]
                acting = [s for s in sources if s.id in action_of]
                if len(sentry.on_parts) > 1 or len(acting) != len(sources) or sentry.case_file:
                    approximated.append(sentry.id)
                if sentry.condition is not None:
                    expressions.append(sentry.id)
                triggers |= {action_of[s.id] for s in acting}
                if not sentry.on_parts and not sentry.case_file:
                    triggers |= set(range(k))  # an if-part only: read as satisfied
            if not milestone.entry:
                untimed.append(milestone.id)
                triggers = set(range(k))
            b = [
                [[1.0 if a not in triggers else 0.0 for a in range(k)], [0.0] * k],
                [[1.0 if a in triggers else 0.0 for a in range(k)], [1.0] * k],
            ]
            names = {x: f"{x}_{suffix}" for x in ("A", "B", "C", "D")}
            factor, obs = f"m_{suffix}", f"o_{suffix}"
            labels = ["pending", "achieved"]
            add(f"d:{names['A']}", NodeKind.DISTRIBUTION, {
                "name": names["A"], "family": "A", "normalization": "column", "shape": [2, 2],
                "values": [[1.0, 0.0], [0.0, 1.0]],
            })  # fmt: skip
            add(f"d:{names['B']}", NodeKind.DISTRIBUTION, {
                "name": names["B"], "family": "B", "normalization": "column", "shape": [2, 2, k],
                "values": b, "orientation": ["next_state", "previous_state", "action"],
            })  # fmt: skip
            add(f"d:{names['C']}", NodeKind.DISTRIBUTION, {
                "name": names["C"], "family": "C", "normalization": "none", "shape": [2],
                "values": [0.0, preference],
            })  # fmt: skip
            add(f"d:{names['D']}", NodeKind.DISTRIBUTION, {
                "name": names["D"], "family": "D", "normalization": "sum", "shape": [2],
                "values": [1.0, 0.0],
            })  # fmt: skip
            add(f"v:{factor}", NodeKind.VARIABLE, {
                "name": factor, "role": Role.HIDDEN_STATE.value, "dimensions": [2, 1],
                "dtype": "float", "domain": {"type": "categorical", "size": 2, "labels": labels},
                "description": f"milestone {milestone.name}", "cmmn_item": milestone.id,
            })  # fmt: skip
            add(f"v:{obs}", NodeKind.VARIABLE, {
                "name": obs, "role": Role.OBSERVATION.value, "dimensions": [2, 1],
                "dtype": "integer", "domain": {"type": "categorical", "size": 2, "labels": labels},
                "description": f"milestone {milestone.name} seen achieved",
            })  # fmt: skip
            connect(f"d:{names['D']}", f"v:{factor}", ">")
            connect(f"v:{factor}", f"d:{names['A']}", "-")
            connect(f"d:{names['A']}", f"v:{obs}", "-")
            connect(f"d:{names['C']}", f"v:{obs}", ">")
            connect(f"v:{factor}", f"d:{names['B']}", "-")
            connect("v:u", f"d:{names['B']}", ">")
        self._groups(case, graph, origin, milestones, used)
        graph.metadata = {
            "model_name": case.name,
            "model_kind": "discrete",
            "gnn_section": "ActInfPOMDP",
            "model_parameters": {
                "num_hidden_states": [2] * len(milestones),
                "num_obs": [2] * len(milestones),
                "num_actions": k,
            },
            "assumptions": {
                "milestone": "achieved when an action an entry sentry listens to is performed; "
                "absorbing",
                "actions": "every task and user event listener is always available",
                "preference": preference,
            },
            "cmmn": {"case_id": case.id, "stages": case.stages},
        }
        self._report(case, approximated, expressions, untimed, loss)
        return graph

    @staticmethod
    def _groups(
        case: Case, graph: CIRGraph, origin: Origin, milestones: list[Item], used: set[str]
    ) -> None:
        for position, (stage_id, name) in enumerate(case.stages.items()):
            graph.add_node(
                Node(
                    f"agent:{stage_id}",
                    NodeKind.AGENT,
                    origin,
                    {"name": name, "variant": "stage", "cmmn_id": stage_id, "order": position},
                )
            )
        for milestone in milestones:
            factor = next(n.id for n in graph.nodes.values() if n.get("cmmn_item") == milestone.id)
            graph.add_edge(Edge(f"agent:{milestone.stage}", factor, EdgeKind.CONTAINS, origin))

    @staticmethod
    def _report(
        case: Case,
        approximated: list[str],
        expressions: list[str],
        untimed: list[str],
        loss: LossReport,
    ) -> None:
        def add(code: str, severity: LossSeverity, detail: str, scope: list[str]) -> None:
            if scope:
                loss.add(LossItem(code, severity, detail, scope=",".join(sorted(set(scope)))))

        items = list(case.items.values())
        add(
            "LOSS-CMMN-SENTRY",
            LossSeverity.WARN,
            "sentries with several on-parts, or on-parts on milestones, stages or case file "
            "items: any listed action achieves the milestone; other on-parts are dropped",
            approximated,
        )
        for sentry in sorted(set(expressions)):
            loss.add(
                LossItem(
                    "LOSS-CMMN-SENTRY-EXPRESSION",
                    LossSeverity.WARN,
                    f"ifPart condition not evaluated: {case.sentries[sentry].condition!r}",
                    scope=sentry,
                )
            )
        add(
            "LOSS-CMMN-MILESTONE-NO-CRITERION",
            LossSeverity.INFO,
            "milestones without entry criteria read as achieved at the first step",
            untimed,
        )
        add(
            "LOSS-CMMN-TASK-CRITERIA",
            LossSeverity.WARN,
            "entry/exit criteria of tasks, stages and listeners not modeled (always available)",
            [i.id for i in items if i.kind != "milestone" and (i.entry or i.exit)],
        )
        add(
            "LOSS-CMMN-EXIT",
            LossSeverity.WARN,
            "milestone exit criteria not modeled",
            [i.id for i in items if i.kind == "milestone" and i.exit],
        )
        add(
            "LOSS-CMMN-STAGE",
            LossSeverity.INFO,
            "stage and plan fragment lifecycles not modeled (stages are groups)",
            [i.id for i in items if i.kind in ("stage", "planFragment")],
        )
        add(
            "LOSS-CMMN-RULE",
            LossSeverity.INFO,
            "repetition, required and manual activation rules not modeled",
            [i.id for i in items if i.rules],
        )
        add(
            "LOSS-CMMN-TIMER",
            LossSeverity.INFO,
            "timer event listeners not modeled",
            [i.id for i in items if i.kind == "timerEventListener"],
        )
        for what, count in sorted(case.unmapped.items()):
            code = "LOSS-LAYOUT" if what == "layout" else "LOSS-CMMN-UNMAPPED"
            loss.add(LossItem(code, LossSeverity.INFO, f"{count} {what} not mapped"))
