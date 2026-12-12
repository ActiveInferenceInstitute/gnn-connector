"""``uml.xmi.statemachine``: UML 2 state machines from XMI (import only; SPEC 23.6, W4).

Reads one ``uml:StateMachine`` of a UML 2.5 model serialized as XMI (Eclipse
UML2, as written by Papyrus, and the OMG namespaces) into the hierarchical
statechart service (:mod:`gnn_connector.cir.statechart`). Element and
attribute names are the metamodel's (Eclipse UML2 ``UML.ecore``):

* a machine's ``region`` is the top region (several regions: one top state
  owning them as parallel regions); a ``subvertex`` of type ``uml:State``
  with one ``region`` is a composite state, with several an orthogonal state
  (each region a gated factor); ``uml:FinalState`` is a terminal state;
* ``uml:Pseudostate`` ``initial`` (the default kind) gives its region's initial
  state through its outgoing transition; ``shallowHistory``/``deepHistory``
  targets enter their state afresh (``LOSS-SC-HISTORY``); ``choice``,
  ``junction``, ``fork``, ``join``, ``entryPoint`` and ``exitPoint`` are passed
  through: every incoming segment is composed with every outgoing one
  (``LOSS-UML-PSEUDOSTATE``); ``terminate`` is a terminal state;
* a transition's ``trigger`` names its event (the signal's or operation's
  name, else the event's, else the trigger's); a transition
  without a trigger is a completion transition, the action ``noop``
  (``transition_names_as_events`` reads diagram-style transition names as
  events instead);
* ``guard`` constraints, ``effect``, ``entry``, ``exit`` and ``doActivity``
  behaviours, deferrable triggers and state invariants are never evaluated:
  loss items. Elements and attributes of other namespaces (profiles,
  stereotype applications, ``xmi:Extension``) are vendor extensions, reported.

XML is parsed with DTDs, entities and external references forbidden.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any
from xml.etree.ElementTree import Element, ParseError

from defusedxml import DefusedXmlException
from defusedxml.ElementTree import fromstring

from gnn_connector.cir.chartview import projection
from gnn_connector.cir.graph import CIRGraph, Origin
from gnn_connector.cir.statechart import Statechart
from gnn_connector.cir.validate import validate
from gnn_connector.connectors.base import Connector, Options, Source
from gnn_connector.core.diagnostics import Diagnostic, Span, error, has_errors, warning
from gnn_connector.core.fidelity import Level
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import OperationResult

MAX_ELEMENTS = 200_000  # GC-PRF-001
MAX_DEPTH = 64
MAX_STATES = 2_000
MAX_TENSOR_ENTRIES = 4_000_000
PASS_THROUGH = {"choice", "junction", "fork", "join", "entryPoint", "exitPoint"}
BEHAVIOURS = ("entry", "exit", "doActivity")
_WORD = re.compile(r"\W+")
# UML metamodel namespaces (Eclipse UML2 x.y.z, OMG UML) and EMF's Ecore: not extensions.
_UML_NS = re.compile(r"(uml2/\d+\.\d+\.\d+/UML|/spec/UML/\d+|/emf/2002/Ecore)$")


class XmiError(ValueError):
    pass


def _local(tag: str) -> tuple[str | None, str]:
    if tag.startswith("{"):
        namespace, name = tag[1:].split("}", 1)
        return namespace, name
    return None, tag


@dataclass
class _Vertex:
    xid: str
    kind: str  # State, FinalState, Pseudostate:<kind>
    name: str  # statechart name (unique)
    label: str
    element: Element
    region: _Region


@dataclass
class _Region:
    owner: _Vertex | None
    element: Element
    vertices: list[_Vertex] = field(default_factory=list)


@dataclass
class _Segment:
    source: str
    target: str
    events: list[str] | None  # None: no trigger (completion)
    guard: str | None
    effect: bool
    name: str | None
    xid: str


@dataclass
class ParsedXmi:
    chart: Statechart
    title: str
    loss: list[LossItem] = field(default_factory=list)
    diagnostics: list[Diagnostic] = field(default_factory=list)
    machines: list[str] = field(default_factory=list)
    transitions: int = 0


class _Reader:
    def __init__(self, root: Element, file: str, names_as_events: bool) -> None:
        self.root = root
        self.file = file
        self.names_as_events = names_as_events
        self.xmi_ns = self._xmi_namespace(root)
        self.uml_ns: str | None = None
        self.by_id: dict[str, Element] = {}
        self.vertices: dict[str, _Vertex] = {}
        self.regions: list[_Region] = []
        self.segments: list[_Segment] = []
        self.used: set[str] = set()
        self.extensions: set[str] = set()
        for element in root.iter():
            xid = self.attr(element, "id")
            if xid:
                self.by_id[xid] = element
        self.chart = Statechart()
        self.out = ParsedXmi(self.chart, "")

    @staticmethod
    def _xmi_namespace(root: Element) -> str | None:
        for element in root.iter():
            for key in element.attrib:
                namespace, name = _local(key)
                if namespace and "XMI" in namespace.upper() and name in ("id", "type", "version"):
                    return namespace
        return None

    def attr(self, element: Element, name: str) -> str | None:
        return element.get(f"{{{self.xmi_ns}}}{name}") if self.xmi_ns else element.get(name)

    def xmi_type(self, element: Element) -> str:
        value = self.attr(element, "type") or ""
        if not value:
            namespace, name = _local(str(element.tag))
            if namespace and "UML" in namespace.upper():  # <uml:StateMachine> as an element
                return name
        return value.split(":", 1)[-1]

    def lose(self, code: str, severity: LossSeverity, detail: str, scope: str | None) -> None:
        self.out.loss.append(LossItem(code, severity, detail, scope=scope))

    def problem(self, code: str, message: str, path: str | None = None) -> None:
        self.out.diagnostics.append(error(code, message, span=Span(file=self.file, path=path)))

    def warn(self, code: str, message: str, path: str | None = None) -> None:
        self.out.diagnostics.append(warning(code, message, span=Span(file=self.file, path=path)))

    def children(self, element: Element, name: str) -> list[Element]:
        return [
            c
            for c in element
            if _local(str(c.tag))[1] == name and _local(str(c.tag))[0] in (None, self.uml_ns)
        ]

    # -- machines ----------------------------------------------------------
    def machines(self) -> list[Element]:
        return [e for e in self.root.iter() if self.xmi_type(e) == "StateMachine"]

    def read(self, machine: Element) -> None:
        self.uml_ns = _local(str(machine.tag))[0]
        title = machine.get("name") or self.attr(machine, "id") or "state machine"
        self.out.title = title
        self._extensions(self.root)
        regions = self.children(machine, "region")
        if not regions:
            raise XmiError(f"state machine {title!r} has no region")
        for kind in ("connectionPoint",):
            if self.children(machine, kind):
                self.lose(
                    "LOSS-UML-PSEUDOSTATE",
                    LossSeverity.INFO,
                    "connection points of the machine passed through",
                    title,
                )
        if len(regions) == 1:
            self._region(regions[0], None, 0)
            return
        top = self._name(title, "machine")
        self.chart.state(top)
        if top != title:
            self.chart.descriptions[top] = title
        holder = _Vertex(
            self.attr(machine, "id") or top, "State", top, title, machine, _Region(None, machine)
        )
        holder.region.vertices.append(holder)
        self.regions.append(holder.region)
        self.lose(
            "LOSS-UML-ORTHOGONAL-MACHINE",
            LossSeverity.INFO,
            f"a machine with {len(regions)} regions is read as one top state owning them",
            top,
        )
        self._orthogonal(holder, regions, 1)

    def _name(self, label: str, fallback: str) -> str:
        stem = _WORD.sub("_", label).strip("_") or fallback
        if stem[0].isdigit():
            stem = f"s_{stem}"
        name, number = stem, 1
        while name in self.used:
            number += 1
            name = f"{stem}_{number}"
        self.used.add(name)
        return name

    def _region(self, element: Element, owner: _Vertex | None, depth: int) -> _Region:
        if depth > MAX_DEPTH:
            raise XmiError(f"states nested deeper than {MAX_DEPTH} (GC-PRF-001)")
        region = _Region(owner, element)
        self.regions.append(region)
        for sub in self.children(element, "subvertex"):
            kind = self.xmi_type(sub)
            xid = self.attr(sub, "id")
            if not xid:
                self.problem("GC-UML-002", "a subvertex without xmi:id")
                continue
            if kind == "Pseudostate":
                kind = f"Pseudostate:{sub.get('kind', 'initial')}"
            elif kind not in ("State", "FinalState"):
                self.warn("GC-UML-003", f"subvertex {xid} of type {kind!r} read as a state")
                kind = "State"
            unnamed = {"FinalState": "Final", "Pseudostate:terminate": "Terminate"}
            label = sub.get("name") or unnamed.get(kind, "" if "Pseudostate" in kind else xid)
            state = kind in ("State", "FinalState", "Pseudostate:terminate")
            name = self._name(label or xid, "state") if state else xid
            vertex = _Vertex(xid, kind, name, label or name, sub, region)
            self.vertices[xid] = vertex
            if len(self.vertices) > MAX_STATES:
                raise XmiError(f"more than {MAX_STATES} vertices (GC-PRF-001)")
            if not state:
                continue
            region.vertices.append(vertex)
            self.chart.state(name)
            if vertex.label != name:
                self.chart.descriptions[name] = vertex.label
            self._state(vertex, depth)
        for transition in self.children(element, "transition"):
            self._segment(transition)
        return region

    def _state(self, vertex: _Vertex, depth: int) -> None:
        element = vertex.element
        where = vertex.label
        if vertex.kind == "Pseudostate:terminate":
            self.lose(
                "LOSS-UML-TERMINATE", LossSeverity.INFO, "terminate read as a final state", where
            )
        for behaviour in BEHAVIOURS:
            if self.children(element, behaviour):
                self.lose(
                    "LOSS-SC-EXECUTABLE",
                    LossSeverity.WARN,
                    f"{behaviour} behaviour of {where} dropped; never evaluated",
                    where,
                )
        if self.children(element, "deferrableTrigger"):
            self.lose("LOSS-UML-DEFERRED", LossSeverity.WARN, f"deferred events of {where}", where)
        if element.get("stateInvariant") or self.children(element, "ownedRule"):
            self.lose("LOSS-UML-CONSTRAINT", LossSeverity.INFO, f"invariant of {where}", where)
        if element.get("submachine"):
            self.lose(
                "LOSS-UML-SUBMACHINE",
                LossSeverity.WARN,
                f"submachine state {where} read as a simple state",
                where,
            )
        for point in self.children(element, "connectionPoint"):
            xid = self.attr(point, "id") or ""
            kind = f"Pseudostate:{point.get('kind', 'entryPoint')}"
            self.vertices[xid] = _Vertex(xid, kind, xid, xid, point, vertex.region)
        for point in self.children(element, "connection"):  # entering or leaving a submachine
            xid = self.attr(point, "id") or ""
            self.vertices[xid] = _Vertex(
                xid, "ConnectionPointReference", vertex.name, vertex.label, point, vertex.region
            )
        regions = self.children(element, "region")
        if len(regions) == 1:
            self.chart.open(vertex.name)
            self._region(regions[0], vertex, depth + 1)
            self.chart.close()
        elif regions:
            self._orthogonal(vertex, regions, depth + 1)

    def _orthogonal(self, vertex: _Vertex, regions: list[Element], depth: int) -> None:
        self.chart.open(vertex.name)
        for index, region in enumerate(regions):
            if index:
                self.chart.split()
            self._region(region, vertex, depth)
        self.chart.close()

    def _segment(self, element: Element) -> None:
        xid = self.attr(element, "id") or ""
        source = element.get("source") or self._ref(element, "source")
        target = element.get("target") or self._ref(element, "target")
        if not source or not target:
            self.problem("GC-UML-004", f"transition {xid} without source or target", xid)
            return
        triggers = self.children(element, "trigger")
        events = [self._event(t) for t in triggers] if triggers else None
        guard = element.get("guard")
        text = None
        if guard:
            rule = self.by_id.get(guard)
            text = (rule.get("name") if rule is not None else None) or guard
            if rule is not None:
                bodies = [b.text or "" for b in rule.iter() if _local(str(b.tag))[1] == "body"]
                text = bodies[0].strip() if bodies and bodies[0].strip() else text
        self.segments.append(
            _Segment(
                source,
                target,
                events,
                text,
                bool(self.children(element, "effect")),
                element.get("name"),
                xid,
            )
        )

    def _ref(self, element: Element, name: str) -> str | None:
        for child in self.children(element, name):
            ref = self.attr(child, "idref") or child.get("href", "").split("#")[-1]
            if ref:
                return ref
        return None

    def _event(self, trigger: Element) -> str:
        ref = trigger.get("event") or self._ref(trigger, "event")
        event = self.by_id.get(ref) if ref else None
        if event is None:
            return trigger.get("name") or (ref or "event")
        kind = self.xmi_type(event)
        name = event.get("name")
        if kind in ("SignalEvent", "CallEvent"):  # the signal or operation is the event
            linked = self.by_id.get(event.get("signal") or event.get("operation") or "")
            name = (linked.get("name") if linked is not None else None) or name
        elif kind in ("TimeEvent", "ChangeEvent"):
            self.lose(
                "LOSS-UML-EVENT",
                LossSeverity.INFO,
                f"{kind} {name or ref} read as a named event",
                ref,
            )
        elif kind == "AnyReceiveEvent":
            self.lose("LOSS-UML-EVENT", LossSeverity.INFO, "AnyReceiveEvent read as 'any'", ref)
            name = name or "any"
        return name or trigger.get("name") or str(ref)

    def _extensions(self, root: Element) -> None:
        def known(namespace: str | None) -> bool:
            return namespace in (None, self.xmi_ns) or bool(_UML_NS.search(namespace or ""))

        for element in root.iter():
            namespace, name = _local(str(element.tag))
            if not known(namespace):
                self.extensions.add(f"{namespace}:{name}")
            elif name == "Extension" and namespace == self.xmi_ns:
                self.extensions.add(f"xmi:Extension {element.get('extender', '')}".strip())
            for key in element.attrib:
                attr_ns, attr = _local(key)
                if not known(attr_ns):
                    self.extensions.add(f"{attr_ns}:{attr}")

    # -- pass 2 -------------------------------------------------------------
    def resolve(self) -> None:
        if self.extensions:
            self.lose(
                "LOSS-UML-EXTENSION",
                LossSeverity.INFO,
                f"{len(self.extensions)} vendor extension(s): "
                + ", ".join(sorted(self.extensions)[:12]),
                None,
            )
        outgoing: dict[str, list[_Segment]] = {}
        for segment in self.segments:
            outgoing.setdefault(segment.source, []).append(segment)
        for region in self.regions:
            initials = [
                v
                for v in self.vertices.values()
                if v.region is region and v.kind == "Pseudostate:initial"
            ]
            targets: list[str] = []
            for initial in initials:
                for path in self._paths(initial.xid, outgoing, set()):
                    member = self._member(path[-1].target, region)
                    if member is not None and member not in targets:
                        targets.append(member)
            for name in targets or [v.name for v in region.vertices[:1]]:
                self.chart.transition("[*]", name, "")
        for vertex in self.vertices.values():
            if vertex.kind in ("FinalState", "Pseudostate:terminate"):
                self.chart.transition(vertex.name, "[*]", "")
        for vertex in list(self.vertices.values()):
            if vertex.kind.startswith("Pseudostate"):
                continue
            for path in self._paths(vertex.xid, outgoing, set()):
                self._transition(vertex, path)

    def _member(self, xid: str, region: _Region) -> str | None:
        vertex = self.vertices.get(xid)
        while vertex is not None and vertex.region is not region:
            vertex = vertex.region.owner
        if vertex is None or (
            vertex.kind.startswith("Pseudostate") and vertex.kind != "Pseudostate:terminate"
        ):
            return None
        return vertex.name

    def _paths(
        self, xid: str, outgoing: dict[str, list[_Segment]], seen: set[str]
    ) -> list[list[_Segment]]:
        """Every chain of segments from ``xid`` through pass-through pseudostates."""
        out: list[list[_Segment]] = []
        for segment in outgoing.get(xid, []):
            target = self.vertices.get(segment.target)
            if target is not None and target.kind.split(":")[-1] in PASS_THROUGH:
                if segment.target in seen:
                    self.warn("GC-UML-005", f"a cycle through pseudostate {segment.target}")
                    continue
                rest = self._paths(segment.target, outgoing, seen | {segment.target})
                out += [[segment, *tail] for tail in rest]
            else:
                out.append([segment])
        return out

    def _transition(self, source: _Vertex, path: list[_Segment]) -> None:
        first, last = path[0], path[-1]
        target = self.vertices.get(last.target)
        if target is None:
            self.problem("GC-UML-004", f"transition {last.xid}: unknown target {last.target}")
            return
        through = [self.vertices[s.target].kind.split(":")[-1] for s in path[:-1]]
        if through:
            self.lose(
                "LOSS-UML-PSEUDOSTATE",
                LossSeverity.INFO,
                f"{source.label} -> {target.label} through {', '.join(through)}",
                first.xid,
            )
        if target.kind in ("Pseudostate:shallowHistory", "Pseudostate:deepHistory"):
            owner = target.region.owner
            name = self.chart.history(
                owner.name if owner else None, target.kind.endswith("deepHistory")
            )
            if name is None:
                return
            target_name = name
        elif target.kind.startswith("Pseudostate") and target.kind != "Pseudostate:terminate":
            self.problem("GC-UML-004", f"transition into {target.kind} {target.xid} not supported")
            return
        else:
            target_name = target.name
        for segment in path:
            if segment.guard is not None:
                self.lose(
                    "LOSS-SC-GUARD",
                    LossSeverity.WARN,
                    f"guard {segment.guard!r} of {segment.xid} dropped; never evaluated",
                    segment.xid,
                )
            if segment.effect:
                self.lose(
                    "LOSS-SC-EXECUTABLE",
                    LossSeverity.WARN,
                    f"effect of {segment.xid} dropped; never evaluated",
                    segment.xid,
                )
        events = first.events
        if events is None and self.names_as_events and first.name:
            events = [first.name]
        elif events is None and first.name:
            self.lose(
                "LOSS-UML-COMPLETION",
                LossSeverity.INFO,
                f"transition {first.name!r} has no trigger: a completion transition (noop)",
                first.xid,
            )
        for event in events or ["noop"]:
            self.chart.transition(source.name, target_name, f"a={event}")
            self.out.transitions += 1


def parse_xmi(data: bytes, file: str, machine: str | None, names_as_events: bool) -> ParsedXmi:
    try:
        root = fromstring(data, forbid_dtd=True, forbid_entities=True, forbid_external=True)
    except DefusedXmlException as exc:
        raise XmiError(f"unsafe XML refused (GC-SAF-010): {type(exc).__name__}") from exc
    except ParseError as exc:
        raise XmiError(f"malformed XML: {exc}") from exc
    count = sum(1 for _ in root.iter())
    if count > MAX_ELEMENTS:
        raise XmiError(f"{count} elements exceed the cap of {MAX_ELEMENTS} (GC-PRF-001)")
    reader = _Reader(root, file, names_as_events)
    machines = reader.machines()
    if not machines:
        raise XmiError("no uml:StateMachine in the document")
    names = [m.get("name") or reader.attr(m, "id") or "" for m in machines]
    chosen = machines[0]
    if machine is not None:
        matches = [m for m in machines if machine in (m.get("name"), reader.attr(m, "id"))]
        if not matches:
            raise XmiError(f"no state machine named {machine!r} (found {', '.join(names)})")
        chosen = matches[0]
    reader.read(chosen)
    if len(machines) > 1:
        others = [n for m, n in zip(machines, names, strict=True) if m is not chosen]
        reader.lose(
            "LOSS-UML-MACHINES",
            LossSeverity.INFO,
            f"{len(others)} other state machine(s) not read: {', '.join(others)}",
            None,
        )
    reader.resolve()
    reader.out.machines = names
    return reader.out


class UmlXmiStatemachineConnector(Connector):
    """Implements the directions declared in ``uml.xmi.statemachine.yaml``."""

    def import_(self, src: Source, opts: Options | None = None) -> OperationResult:
        params: dict[str, Any] = dict(opts.params) if opts else {}
        try:
            parsed = parse_xmi(
                src.data,
                src.name,
                params.get("machine"),
                bool(params.get("transition_names_as_events", False)),
            )
        except XmiError as exc:
            return OperationResult.failed(
                "import", self.id, str(exc), [error("GC-UML-001", str(exc), span=Span(src.name))]
            )
        if has_errors(parsed.diagnostics):
            return OperationResult.failed(
                "import", self.id, "the state machine is not well formed", parsed.diagnostics
            )
        chart = parsed.chart
        if not chart.states:
            return OperationResult.failed("import", self.id, "the state machine has no states")
        actions = max(1, len(chart.actions))
        largest = max(
            len(r.states) ** 2
            * actions
            * (len(chart.region_of[str(r.owner)].states) if r.owner else 1)
            for r in [chart.root, *(r for rs in chart.children.values() for r in rs)]
        )
        if largest > MAX_TENSOR_ENTRIES:
            return OperationResult.failed(
                "import", self.id, f"a transition tensor would hold {largest} entries (GC-PRF-001)"
            )
        result = OperationResult(
            "import", self.id, Outcome.OK, inputs=[src.ref()], diagnostics=parsed.diagnostics
        )
        loss = LossReport(self.id, "import", self.claimed_level("import"), list(parsed.loss))
        graph = chart.build({}, parsed.title, Origin(self.id, src.hash))
        loss.extend(chart.loss)
        result.data["statechart"] = {
            "machine": parsed.title,
            "machines": parsed.machines,
            "states": len(chart.states),
            "transitions": parsed.transitions,
            "events": len(chart.actions),
        }
        result.cir, result.loss = graph, loss
        result.diagnostics.extend(validate(graph))
        return result.settle()

    def projection(self, graph: CIRGraph, level: Level) -> dict[str, Any]:
        return projection(graph)
