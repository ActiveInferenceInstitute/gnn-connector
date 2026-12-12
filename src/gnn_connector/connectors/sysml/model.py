"""The SysML v2 subset both SysML connectors read, and its mapping to CIR.

``sysml.v2.text`` (textual notation) and ``sysml.v2.api`` (API element JSON)
fill the same :class:`SysmlModel`; :func:`to_cir` maps it once:

* one state machine (``options.state_machine``, else the first state
  definition or usage that has states) goes through the statechart service
  (:mod:`cir.statechart`): its states are the values of a categorical
  hidden-state factor named after it, nested states become gated child
  factors, every transition's accepted signal is an action value (``noop``
  when it accepts nothing), ``entry; then S;`` gives the initial states and
  ``then done`` the terminal ones; guards and effects are statechart loss;
* part definitions and usages become ``Agent`` nodes (usages contained in
  their owner); a part that ``exhibit``s the selected machine contains its
  factor;
* attribute usages of parts become observation variables: enumerations and
  ``Boolean`` categorical, numeric types continuous (a ``[unit]`` on the value
  through the unit registry);
* connections and interfaces between parts become ``communicates_with`` edges.

Everything else the readers saw but do not map (other state machines,
actions, calculations, constraints, requirements, ...) arrives as ``dropped``
and is reported with stable loss codes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from gnn_connector.cir.graph import CIRGraph, EdgeKind, Node, NodeKind, Origin, Role
from gnn_connector.cir.statechart import Statechart
from gnn_connector.connectors.schemabuild import SchemaBuilder, categorical, continuous, identifier
from gnn_connector.core.loss import LossItem, LossSeverity

REAL_TYPES = frozenset({"Real", "Integer", "Natural", "Positive", "Rational", "Number", "Complex"})
BOOLEAN_TYPES = frozenset({"Boolean"})
DONE = "done"
LOSS_SEVERITY = {
    "LOSS-SYSML-STATE-MACHINE": LossSeverity.WARN,
    "LOSS-SYSML-CALC": LossSeverity.WARN,
    "LOSS-SYSML-CONSTRAINT": LossSeverity.WARN,
    "LOSS-SYSML-PARALLEL": LossSeverity.WARN,
    "LOSS-SYSML-UNRESOLVED": LossSeverity.WARN,
}
LOSS_DETAIL = {
    "LOSS-SYSML-STATE-MACHINE": "state machine(s) not selected (one factor per import)",
    "LOSS-SYSML-CALC": "calculation(s) not imported",
    "LOSS-SYSML-CONSTRAINT": "constraint(s) and requirement(s) not imported",
    "LOSS-SYSML-ACTION": "action definition(s) or usage(s) not imported (behaviour)",
    "LOSS-SYSML-PARALLEL": "parallel state(s): concurrent substates read as alternatives",
    "LOSS-SYSML-UNRESOLVED": "transition end(s) naming no state of the machine",
    "LOSS-SYSML-ATTRIBUTE": "attribute(s) of string, structured or unknown types",
    "LOSS-SYSML-PORT": "port(s) kept only as metadata",
    "LOSS-SYSML-CONNECTION": "connection(s) whose ends name no part",
    "LOSS-SYSML-UNMAPPED": "element(s) of kinds this reader does not map",
    "LOSS-SYSML-TRIGGER": "time or change trigger(s) read as named events",
    "LOSS-SYSML-METADATA": "metadata usage(s) other than Belief not imported",
}


@dataclass
class Transition:
    source: tuple[str, ...]
    target: tuple[str, ...]
    trigger: str | None = None
    guard: str | None = None
    effect: str | None = None
    name: str | None = None


@dataclass
class StateNode:
    name: str
    children: list[StateNode] = field(default_factory=list)
    parallel: bool = False
    transitions: list[Transition] = field(default_factory=list)
    entry: list[tuple[str, ...]] = field(default_factory=list)
    behaviours: list[str] = field(default_factory=list)  # entry/do/exit actions
    doc: str | None = None


@dataclass
class StateMachine:
    name: str
    qualified: str
    kind: str  # "def" or "usage"
    root: StateNode
    beliefs: dict[str, Any] | None = None

    def count(self) -> int:
        def visit(node: StateNode) -> int:
            return len(node.children) + sum(visit(c) for c in node.children)

        return visit(self.root)


@dataclass
class Attribute:
    name: str
    type: str | None = None
    value: Any = None
    unit: str | None = None
    direction: str | None = None
    doc: str | None = None


@dataclass
class Part:
    name: str
    qualified: str
    kind: str  # "def" or "usage"
    type: str | None = None
    parent: str | None = None  # qualified name of the owning part
    attributes: list[Attribute] = field(default_factory=list)
    ports: list[dict[str, Any]] = field(default_factory=list)
    exhibits: list[tuple[str, str | None]] = field(default_factory=list)
    doc: str | None = None


@dataclass
class Connection:
    owner: str | None
    name: str | None
    ends: list[str]
    kind: str  # connection, interface, connect


@dataclass
class SysmlModel:
    name: str
    parts: list[Part] = field(default_factory=list)
    machines: list[StateMachine] = field(default_factory=list)
    enums: dict[str, list[str]] = field(default_factory=dict)
    signals: list[str] = field(default_factory=list)  # attribute defs, in declaration order
    connections: list[Connection] = field(default_factory=list)
    actions: list[str] = field(default_factory=list)
    imports: list[str] = field(default_factory=list)
    packages: list[str] = field(default_factory=list)
    dropped: dict[str, list[str]] = field(default_factory=dict)

    def drop(self, code: str, what: str) -> None:
        self.dropped.setdefault(code, []).append(what)


def _short(name: str | None) -> str | None:
    return None if name is None else name.split("::")[-1]


class _Emitter:
    """One state machine into the statechart service, with qualified state names."""

    def __init__(self, machine: StateMachine, model: SysmlModel) -> None:
        self.machine, self.model = machine, model
        self.chart = Statechart()
        self.names: dict[tuple[str, ...], str] = {}
        self.parents: dict[tuple[str, ...], tuple[str, ...]] = {}
        self.triggers: list[str] = []

    def emit(self) -> Statechart:
        if self.machine.root.parallel:
            self.model.drop("LOSS-SYSML-PARALLEL", self.machine.qualified)
        self._declare(self.machine.root, ())
        self._edges(self.machine.root, ())
        return self.chart

    def _declare(self, node: StateNode, path: tuple[str, ...]) -> None:
        for child in node.children:
            here = (*path, child.name)
            name = "_".join(here)
            self.names[here] = name
            self.parents[here] = path
            if child.doc:
                self.chart.describe(name, child.doc)
            if child.children:
                if child.parallel:
                    self.model.drop("LOSS-SYSML-PARALLEL", f"{self.machine.name}.{'.'.join(here)}")
                self.chart.open(name)
                self._declare(child, here)
                self.chart.close()
            else:
                self.chart.state(name)
            for behaviour in child.behaviours:
                self.chart.describe(name, f"{behaviour} /")

    def resolve(self, ref: tuple[str, ...], scope: tuple[str, ...]) -> str | None:
        if ref == (DONE,):
            return "[*]"
        probe = scope
        while True:
            candidate = (*probe, *ref)
            if candidate in self.names:
                return self.names[candidate]
            if not probe:
                return None
            probe = probe[:-1]

    def _edges(self, node: StateNode, path: tuple[str, ...]) -> None:
        for entry in node.entry:
            resolved = self.resolve(entry, path)
            if resolved is None or resolved == "[*]":
                self.model.drop(
                    "LOSS-SYSML-UNRESOLVED", f"{self.machine.name}: entry then {'.'.join(entry)}"
                )
            else:
                self.chart.transition("[*]", resolved, "")
        for t in node.transitions:
            source = self.resolve(t.source, path)
            target = self.resolve(t.target, path)
            where = f"{self.machine.name}: {'.'.join(t.source)} -> {'.'.join(t.target)}"
            if source is None or target is None or source == "[*]":
                self.model.drop("LOSS-SYSML-UNRESOLVED", where)
                continue
            if t.guard is not None:
                self.chart.loss.append(
                    LossItem(
                        "LOSS-SC-GUARD", LossSeverity.WARN, f"{where}: guard if {t.guard} dropped"
                    )
                )
            if t.effect is not None:
                self.chart.loss.append(
                    LossItem(
                        "LOSS-SC-EXECUTABLE",
                        LossSeverity.WARN,
                        f"{where}: effect do {t.effect} dropped",
                    )
                )
            if target == "[*]":
                self.chart.transition(source, "[*]", "")
                continue
            action = t.trigger or "noop"
            if action not in self.triggers:
                self.triggers.append(action)
            self.chart.transition(source, target, f"a={action}")
        for child in node.children:
            self._edges(child, (*path, child.name))


def select(model: SysmlModel, wanted: str | None) -> tuple[StateMachine | None, list[StateMachine]]:
    candidates = [m for m in model.machines if m.root.children]
    if wanted:
        chosen = [m for m in model.machines if wanted in (m.name, m.qualified)]
        if not chosen:
            raise KeyError(f"no state machine named {wanted!r}")
        return chosen[0], [m for m in candidates if m is not chosen[0]]
    if not candidates:
        return None, []
    defs = [m for m in candidates if m.kind == "def"]
    first = (defs or candidates)[0]
    return first, [m for m in candidates if m is not first]


def to_cir(
    model: SysmlModel, origin: Origin, connector: str, state_machine: str | None = None
) -> tuple[CIRGraph, list[LossItem], dict[str, Any]]:
    """The CIR graph, its loss items and summary data for ``model``."""
    machine, others = select(model, state_machine)
    for other in others:
        model.drop("LOSS-SYSML-STATE-MACHINE", other.qualified)
    loss: list[LossItem] = []
    factor: str | None = None
    if machine is not None:
        emitter = _Emitter(machine, model)
        chart = emitter.emit()
        factor = identifier(machine.name, "s")
        declared = [s for s in model.signals if s in emitter.triggers]
        order = declared + [t for t in emitter.triggers if t not in declared]
        head = {"factor": factor, "actions": ",".join(order)}
        graph = chart.build(head, model.name, origin)
        loss.extend(chart.loss)
    else:
        graph = CIRGraph()
        graph.metadata.update({"model_name": model.name, "model_kind": "structural"})
    builder = SchemaBuilder(origin)
    builder.adopt(graph)
    agents: dict[str, Node] = {}
    for part in sorted(model.parts, key=lambda p: p.qualified.count("::")):
        owner = agents.get(part.parent) if part.parent else None
        attrs: dict[str, Any] = {"sysml_name": part.name, "sysml_kind": f"part {part.kind}"}
        if part.type:
            attrs["sysml_type"] = part.type
        if part.doc:
            attrs["description"] = part.doc
        if part.ports:
            attrs["ports"] = part.ports
            model.drop("LOSS-SYSML-PORT", part.qualified)
        label = part.name if owner is None else f"{owner.get('name')}_{part.name}"
        agent = builder.agent(label, "part" if part.kind == "usage" else "part_def", attrs)
        if owner is not None:
            builder.contain(owner.id, agent.id)
        agents[part.qualified] = agent
        for attribute in part.attributes:
            _attribute(builder, model, agent, part, attribute)
    if machine is not None and factor is not None:
        holder = next(
            (
                agents[p.qualified]
                for p in model.parts
                for _, typ in p.exhibits
                if typ is not None and _short(typ) == machine.name
            ),
            None,
        )
        if holder is not None and f"v:{factor}" in graph.nodes:
            builder.contain(holder.id, f"v:{factor}")
    by_name: dict[tuple[str | None, str], Node] = {}
    for part in model.parts:
        by_name[(part.parent, part.name)] = agents[part.qualified]
    for connection in model.connections:
        ends = [by_name.get((connection.owner, end.split(".")[0])) for end in connection.ends]
        if len(ends) != 2 or None in ends:
            model.drop(
                "LOSS-SYSML-CONNECTION",
                f"{connection.name or connection.kind}: {', '.join(connection.ends)}",
            )
            continue
        a, b = (end for end in ends if end is not None)
        builder.connect(
            a.id,
            b.id,
            directed=False,
            kind=EdgeKind.COMMUNICATES_WITH,
            attrs={"sysml_connection": connection.kind, "ends": connection.ends,
                   **({"sysml_name": connection.name} if connection.name else {})},
        )  # fmt: skip
    for code, items in sorted(model.dropped.items()):
        loss.append(
            LossItem(
                code,
                LOSS_SEVERITY.get(code, LossSeverity.INFO),
                f"{len(items)} {LOSS_DETAIL[code]}",
                scope=",".join(sorted(set(items))),
            )
        )
    graph.metadata["sysml"] = {
        "packages": model.packages,
        "state_machines": [m.qualified for m in model.machines],
        **({"selected_state_machine": machine.qualified} if machine else {}),
        **(
            {"beliefs": {factor: machine.beliefs}} if machine and machine.beliefs and factor else {}
        ),
        "parts": [p.qualified for p in model.parts],
        **({"actions": model.actions} if model.actions else {}),
        **({"imports": model.imports} if model.imports else {}),
    }
    loss.extend(builder.loss)
    data = {
        "state_machine": machine.qualified if machine else None,
        "states": machine.count() if machine else 0,
        "parts": len(model.parts),
        "connections": sum(1 for e in graph.edges if e.get("sysml_connection")),
    }
    return graph, loss, data


def _attribute(
    builder: SchemaBuilder, model: SysmlModel, agent: Node, part: Part, attr: Attribute
) -> None:
    typ = _short(attr.type)
    where = f"{part.qualified}::{attr.name}"
    attrs: dict[str, Any] = {"sysml_name": attr.name}
    if attr.type:
        attrs["sysml_type"] = attr.type
    if attr.direction:
        attrs["direction"] = attr.direction
    if attr.doc:
        attrs["description"] = attr.doc
    if typ in model.enums:
        domain = categorical(model.enums[typ])
        if isinstance(attr.value, str) and attr.value in model.enums[typ]:
            attrs["value"] = attr.value
    elif typ in BOOLEAN_TYPES:
        domain = categorical(["false", "true"])
        if isinstance(attr.value, bool):
            attrs["value"] = attr.value
    elif (
        typ in REAL_TYPES
        or (typ or "").endswith("Value")
        or (attr.type or "").startswith(("ISQ::", "SI::"))
        or attr.unit
        or isinstance(attr.value, float)
    ):
        domain = continuous()
        if isinstance(attr.value, (int, float)) and not isinstance(attr.value, bool):
            attrs["value"] = float(attr.value)
    else:
        model.drop("LOSS-SYSML-ATTRIBUTE", f"{where} ({attr.type or 'untyped'})")
        return
    node = builder.variable(
        f"{agent.get('name')}_{attr.name}", Role.OBSERVATION, domain, attrs, unit=attr.unit
    )
    builder.contain(agent.id, node.id)


__all__ = [
    "Attribute",
    "Connection",
    "NodeKind",
    "Part",
    "StateMachine",
    "StateNode",
    "SysmlModel",
    "Transition",
    "select",
    "to_cir",
]
