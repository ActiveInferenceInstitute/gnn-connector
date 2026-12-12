"""``yawl.spec``: YAWL 4.0 specifications through the Petri-net service (W8, import only).

YAWL (``http://www.yawlfoundation.org/yawlschema``) nets are conditions and
tasks; a task has a join and a split code (``and``, ``xor``, ``or``). The root
net (``isRootNet="true"``) becomes a labeled Petri net for
:mod:`gnn_connector.cir.petri`, which derives the same reactive single-factor
model as ``pnml.petri``:

* every condition is a place; a flow from task to task gets an implicit
  place; the input condition holds the initial token and a run ends when the
  only token is in the output condition;
* a task is one step: an AND-join consumes from every input place, an
  XOR-join from any one (one step per input); an AND-split produces on every
  output, an XOR-split on exactly one (a choice among branches) and an
  OR-split on any non-empty subset;
* a task with a decomposition is observable, labeled by its name; a task
  without one is an empty routing task and silent.

OR-joins are non-local and are ``unsupported``. Cancellation regions
(``removesTokens``) are ignored and reported (the model can reach markings
YAWL would cancel); composite and multiple-instance tasks are atomic steps;
flow predicates, timers, data and resourcing are not modeled (choices are
uniform). Only the root net is mapped.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Any
from xml.etree.ElementTree import Element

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
from gnn_connector.connectors import xmlsafe
from gnn_connector.connectors.base import Connector, Options, Source
from gnn_connector.connectors.xmlsafe import child, child_text, children, local, namespace
from gnn_connector.core.diagnostics import Diagnostic, Span, error
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import OperationResult

YAWL_NS = "http://www.yawlfoundation.org/yawlschema"
XSI_TYPE = "{http://www.w3.org/2001/XMLSchema-instance}type"
YAWL_TERMS = Terms(place="condition", system="YAWL net", loss_prefix="LOSS-YAWL")
OBSERVATION_NOISE = 0.02
MAX_OR_BRANCHES = 6  # an OR-split over n flows has 2^n - 1 branches
DESCRIPTIONS = {
    "marking": "conditions holding tokens after the last observed task",
    "activity": "name of the last completed task",
    "B": "uniform scheduler over enabled tasks; empty (silent) tasks closed per time step",
}


class YawlError(ValueError):
    pass


@dataclass
class Task:
    id: str
    name: str | None
    join: str
    split: str
    observable: bool
    flows: list[str] = field(default_factory=list)
    decomposition: str | None = None
    cancels: int = 0
    multiple: bool = False


@dataclass
class YawlNet:
    id: str
    name: str | None
    input: str
    output: str
    conditions: dict[str, str | None] = field(default_factory=dict)  # id -> name
    tasks: dict[str, Task] = field(default_factory=dict)
    condition_flows: dict[str, list[str]] = field(default_factory=dict)
    predicates: int = 0


def _element_id(element: Element, what: str) -> str:
    ident = element.get("id")
    if not ident:
        raise YawlError(f"{what} without an id")
    return ident


def parse_yawl(data: bytes) -> tuple[YawlNet, dict[str, int], dict[str, str]]:
    """(root net, unmapped element counts, decomposition id -> xsi:type)."""
    try:
        root = xmlsafe.parse(data)
    except xmlsafe.XmlError as exc:
        raise YawlError(str(exc)) from exc
    if local(root.tag) != "specificationSet" or namespace(root.tag) != YAWL_NS:
        raise YawlError(f"root element is not {{{YAWL_NS}}}specificationSet")
    specs = children(root, "specification")
    if not specs:
        raise YawlError("no specification")
    unmapped: dict[str, int] = {}
    if len(specs) > 1:
        unmapped["further specification"] = len(specs) - 1
    if child(root, "layout") is not None:
        unmapped["layout"] = 1
    spec = specs[0]
    decompositions = {
        str(d.get("id")): str(d.get(XSI_TYPE) or "") for d in children(spec, "decomposition")
    }
    roots = [d for d in children(spec, "decomposition") if d.get("isRootNet") == "true"]
    if len(roots) != 1:
        raise YawlError(f"{len(roots)} root nets (exactly one expected)")
    nets = [k for k, v in decompositions.items() if v.endswith("NetFactsType")]
    if len(nets) > 1:
        unmapped["sub-net decomposition"] = len(nets) - 1
    element = roots[0]
    pce = child(element, "processControlElements")
    if pce is None:
        raise YawlError("root net has no processControlElements")
    start, end = child(pce, "inputCondition"), child(pce, "outputCondition")
    if start is None or end is None:
        raise YawlError("root net needs an inputCondition and an outputCondition")
    net = YawlNet(
        _element_id(element, "net"),
        child_text(spec, "name") or child_text(element, "name"),
        _element_id(start, "inputCondition"),
        _element_id(end, "outputCondition"),
    )
    if child(element, "localVariable") is not None:
        unmapped["net variable"] = len(children(element, "localVariable"))
    for item in pce:
        tag = local(item.tag)
        ident = _element_id(item, tag)
        if ident in net.conditions or ident in net.tasks:
            raise YawlError(f"duplicate element id {ident!r}")
        flows = []
        for flow in children(item, "flowsInto"):
            target = child(flow, "nextElementRef")
            if target is None or not target.get("id"):
                raise YawlError(f"{ident}: flowsInto without nextElementRef")
            flows.append(str(target.get("id")))
            if child(flow, "predicate") is not None:
                net.predicates += 1
        if tag in ("inputCondition", "condition", "outputCondition"):
            net.conditions[ident] = child_text(item, "name")
            net.condition_flows[ident] = flows
        elif tag == "task":
            join, split = child(item, "join"), child(item, "split")
            if join is None or split is None:
                raise YawlError(f"task {ident} needs join and split codes")
            decomposition = child(item, "decomposesTo")
            task = Task(
                ident,
                child_text(item, "name"),
                str(join.get("code")),
                str(split.get("code")),
                decomposition is not None,
                flows,
                str(decomposition.get("id")) if decomposition is not None else None,
                len(children(item, "removesTokens")) + len(children(item, "removesTokensFromFlow")),
                item.get(XSI_TYPE, "").endswith("MultipleInstanceExternalTaskFactsType"),
            )
            if child(item, "timer") is not None:
                unmapped["timer"] = unmapped.get("timer", 0) + 1
            net.tasks[ident] = task
        else:
            unmapped[tag] = unmapped.get(tag, 0) + 1
    return net, unmapped, decompositions


def petri_net(net: YawlNet, diagnostics: list[Diagnostic]) -> PetriNet:
    """The net as places and steps; OR-joins raise :class:`YawlError` (unsupported)."""
    places: list[str] = list(net.conditions)
    inputs: dict[str, list[int]] = {t: [] for t in net.tasks}
    outputs: dict[str, list[int]] = {t: [] for t in net.tasks}
    index = {c: i for i, c in enumerate(places)}
    for condition, flows in net.condition_flows.items():
        for target in flows:
            if target not in net.tasks:
                diagnostics.append(
                    error(
                        "GC-YAWL-002", f"condition {condition} flows into unknown task {target!r}"
                    )
                )
                continue
            inputs[target].append(index[condition])
    for task in net.tasks.values():
        for target in task.flows:
            if target in net.conditions:
                outputs[task.id].append(index[target])
            elif target in net.tasks:  # task -> task: an implicit condition
                places.append(f"c_{task.id}_{target}")
                outputs[task.id].append(len(places) - 1)
                inputs[target].append(len(places) - 1)
            else:
                diagnostics.append(
                    error("GC-YAWL-002", f"task {task.id} flows into unknown element {target!r}")
                )
    steps = []
    for task in net.tasks.values():
        ins, outs = inputs[task.id], outputs[task.id]
        if task.join == "or" and len(ins) > 1:
            raise YawlError(f"task {task.id}: OR-join (non-local semantics) is not supported")
        if task.split == "or" and len(outs) > MAX_OR_BRANCHES:
            raise YawlError(f"task {task.id}: OR-split over {len(outs)} flows is too large")
        if task.split == "and" or len(outs) <= 1:
            branches: tuple[tuple[int, ...], ...] = (tuple(outs),)
        elif task.split == "xor":
            branches = tuple((o,) for o in outs)
        else:  # or: any non-empty subset of the outgoing flows
            branches = tuple(
                combo for k in range(1, len(outs) + 1) for combo in itertools.combinations(outs, k)
            )
        label = (task.name or task.id) if task.observable else None
        consumes = [tuple(ins)] if task.join == "and" or len(ins) <= 1 else [(p,) for p in ins]
        for consume in consumes:
            steps.append(Step(task.id, consume, branches, label, len(branches) > 1))
    initial = tuple(1 if p == net.input else 0 for p in places)
    return PetriNet(
        places, initial, steps, final_places=frozenset({index[net.output]}), terms=YAWL_TERMS
    )


def net_to_cir(net: YawlNet, graph: CIRGraph, origin: Origin) -> None:
    order = 0
    for ident, name in net.conditions.items():
        variant = {net.input: "input", net.output: "output"}.get(ident, "condition")
        attrs: dict[str, Any] = {"yawl_id": ident, "variant": variant, "order": order}
        if name:
            attrs["name"] = name
        graph.add_node(Node(f"yawl:{ident}", NodeKind.RESOURCE, origin, attrs))
        order += 1
    for task in net.tasks.values():
        attrs = {
            "yawl_id": task.id,
            "variant": "task",
            "join": task.join,
            "split": task.split,
            "silent": not task.observable,
            "order": order,
        }
        if task.name:
            attrs["name"] = task.name
        if task.decomposition:
            attrs["decomposition"] = task.decomposition
        graph.add_node(Node(f"yawl:{task.id}", NodeKind.PROCESS, origin, attrs))
        order += 1
    position = 0
    sources = [(c, f) for c, flows in net.condition_flows.items() for f in flows]
    sources += [(t.id, f) for t in net.tasks.values() for f in t.flows]
    for source, target in sources:
        if f"yawl:{target}" in graph.nodes:
            graph.add_edge(
                Edge(
                    f"yawl:{source}",
                    f"yawl:{target}",
                    EdgeKind.FLOWS_TO,
                    origin,
                    {"order": position},
                )
            )
            position += 1


class YawlConnector(Connector):
    def import_(self, src: Source, opts: Options | None = None) -> OperationResult:
        params = dict(opts.params) if opts else {}
        try:
            net, unmapped, decompositions = parse_yawl(src.data)
        except YawlError as exc:
            return OperationResult.failed(
                "import", self.id, str(exc), [error("GC-YAWL-001", str(exc), span=Span(src.name))]
            )
        diagnostics: list[Diagnostic] = []
        try:
            petri = petri_net(net, diagnostics)
        except YawlError as exc:
            return OperationResult.unsupported("import", self.id, f"{self.id}: {exc}")
        loss = LossReport(self.id, "import", self.claimed_level("import"))
        origin = Origin(self.id, src.hash)
        graph = CIRGraph(metadata={"model_name": net.name or net.id, "model_kind": "discrete"})
        net_to_cir(net, graph, origin)
        result = OperationResult(
            "import", self.id, Outcome.OK, inputs=[src.ref()], diagnostics=diagnostics, loss=loss
        )
        if diagnostics:
            result.cir = graph
            return result.settle()
        try:
            reach = reachability(
                petri,
                controllable=False,
                max_states=int(params.get("max_states", MAX_STATES)),
                max_tokens=int(params.get("max_tokens", MAX_TOKENS)),
            )
        except PetriError as exc:
            return OperationResult.unsupported("import", self.id, f"{self.id}: {exc}")
        noise = float(params.get("observation_noise", OBSERVATION_NOISE))
        spec = model_spec(
            petri, reach, controllable=False, observation_noise=noise, descriptions=DESCRIPTIONS
        )
        build_discrete_model(
            spec,
            Origin(self.id, src.hash, "semantics"),
            graph=graph,
            metadata={
                "assumptions": {
                    "scheduler": "uniform over enabled tasks",
                    "time_step": "one task with a decomposition; empty tasks closed",
                    "choice": "XOR and OR splits uniform over their branches; predicates ignored",
                    "final_marking": "one token in the output condition",
                    "observation_noise": noise,
                }
            },
        )
        loss.extend(reach.loss)
        self._report(net, unmapped, decompositions, loss)
        result.cir = graph
        result.data["net"] = {
            "conditions": len(net.conditions),
            "tasks": len(net.tasks),
            "places": len(petri.places),
            "reachable_states": len(reach.states),
        }
        result.diagnostics.extend(validate(graph))
        return result.settle()

    @staticmethod
    def _report(
        net: YawlNet, unmapped: dict[str, int], decompositions: dict[str, str], loss: LossReport
    ) -> None:
        def add(code: str, severity: LossSeverity, detail: str, scope: list[str]) -> None:
            if scope:
                loss.add(LossItem(code, severity, detail, scope=",".join(sorted(scope))))

        tasks = list(net.tasks.values())
        add(
            "LOSS-YAWL-CANCELLATION",
            LossSeverity.WARN,
            "cancellation regions ignored: the model may reach markings YAWL would cancel",
            [t.id for t in tasks if t.cancels],
        )
        add(
            "LOSS-YAWL-COMPOSITE",
            LossSeverity.WARN,
            "composite tasks read as one atomic step (sub-nets not unfolded)",
            [
                t.id
                for t in tasks
                if t.decomposition
                and decompositions.get(t.decomposition, "").endswith("NetFactsType")
            ],
        )
        add(
            "LOSS-YAWL-MULTI-INSTANCE",
            LossSeverity.WARN,
            "multiple-instance tasks read as one instance",
            [t.id for t in tasks if t.multiple],
        )
        add(
            "LOSS-YAWL-OR-SPLIT",
            LossSeverity.INFO,
            "OR-splits read as a uniform choice among non-empty subsets of their flows",
            [t.id for t in tasks if t.split == "or" and len(t.flows) > 1],
        )
        if net.predicates:
            loss.add(
                LossItem(
                    "LOSS-YAWL-PREDICATE",
                    LossSeverity.INFO,
                    f"{net.predicates} flow predicate(s) not evaluated; choices are uniform",
                )
            )
        for what, count in sorted(unmapped.items()):
            code = "LOSS-LAYOUT" if what == "layout" else "LOSS-YAWL-UNMAPPED"
            loss.add(LossItem(code, LossSeverity.INFO, f"{count} {what} not mapped"))
