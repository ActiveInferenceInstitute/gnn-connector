"""SCXML XML -> :class:`gnn_connector.cir.statechart.Statechart` (W3C SCXML 1.0).

The document is read with ``defusedxml``: DTDs, entities and external
references are refused (GC-SAF-010), never resolved. Nothing is evaluated:
``<script>`` (inline or ``src``), the datamodel, ``cond`` expressions and
executable content are reported and dropped.

Mapping (the structure of SCXML section 3):

* ``<state>`` with child states is a composite state of the service; its
  ``initial`` attribute, ``<initial>`` element or first child state in document
  order is its region's initial state;
* ``<parallel>`` owns one region per child: a compound child ``<state>`` is a
  region whose states are its children (its id is kept as the region's
  ``region_id``), any other child is a region of that one state;
* ``<final>`` is a state of its region and a terminal state;
* ``<history>`` targets enter their composite afresh (``LOSS-SC-HISTORY``);
* ``<transition event="e1 e2" target="...">``: one action per event
  descriptor; descriptors match known events by token prefix and ``*`` matches
  every event (section 3.12.1); a transition without ``event`` is the action
  ``noop``; a transition without ``target`` stays. Of several unconditioned
  transitions of one state on one event only the first in document order is
  ever taken (section 3.13); later ones are dropped and reported.

``gnn-connector`` extension attributes (namespace ``urn:aii:gnn-connector``,
allowed by the schema's ``##other`` attributes) carry what SCXML cannot say
and gnn-connector exports write: ``gc:initial`` (an initial distribution's
support, possibly several states or none), ``gc:terminal`` (a terminal state
that still has transitions), ``gc:branch`` (alternatives of one
nondeterministic transition) and ``gc:label``. The ``<gc:cir>`` element is
the versioned sidecar header.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from xml.etree.ElementTree import Element, ParseError

from defusedxml import DefusedXmlException
from defusedxml.ElementTree import fromstring

from gnn_connector.cir import sidecar
from gnn_connector.cir.statechart import Statechart
from gnn_connector.core.diagnostics import Diagnostic, Span, error, warning
from gnn_connector.core.loss import LossItem, LossSeverity

SCXML_NS = "http://www.w3.org/2005/07/scxml"
GC_NS = "urn:aii:gnn-connector"
MAX_ELEMENTS = 100_000  # GC-PRF-001
MAX_DEPTH = 64
MAX_STATES = 2_000
STATES = ("state", "parallel", "final")
EXECUTABLE = {
    "onentry",
    "onexit",
    "raise",
    "send",
    "assign",
    "log",
    "script",
    "if",
    "elseif",
    "else",
    "foreach",
    "cancel",
    "finalize",
}
DATA = {"datamodel", "data", "donedata", "content", "param"}
# Children allowed by the W3C schema modules (core, data, external, script).
CHILDREN = {
    "scxml": {"state", "parallel", "final", "datamodel", "script"},
    "state": {
        "onentry",
        "onexit",
        "transition",
        "initial",
        "state",
        "parallel",
        "final",
        "history",
        "datamodel",
        "invoke",
    },
    "parallel": {
        "onentry",
        "onexit",
        "transition",
        "state",
        "parallel",
        "history",
        "datamodel",
        "invoke",
    },
    "final": {"onentry", "onexit", "donedata"},
    "initial": {"transition"},
    "history": {"transition"},
}
_ID = re.compile(r"^[A-Za-z_][\w.-]*$")


class ScxmlError(ValueError):
    pass


@dataclass
class _Transition:
    source: str
    events: list[str] | None  # None: eventless
    targets: list[str]
    cond: str | None
    branch: bool
    path: str


@dataclass
class _Region:
    owner: str | None  # the composite (or parallel) state, None at the top
    states: list[str]
    initial: list[str] | None  # declared initial ids; None: first state
    gc_initial: bool = False  # declared by gc:initial (may be empty: no initial state)


@dataclass
class ParsedScxml:
    chart: Statechart
    header: sidecar.Header
    title: str | None
    region_ids: dict[tuple[str, int], str] = field(default_factory=dict)
    loss: list[LossItem] = field(default_factory=list)
    diagnostics: list[Diagnostic] = field(default_factory=list)
    states: int = 0
    transitions: int = 0


def local(tag: str) -> tuple[str | None, str]:
    if tag.startswith("{"):
        namespace, name = tag[1:].split("}", 1)
        return namespace, name
    return None, tag


def parse_xml(data: bytes) -> Element:
    try:
        root: Element = fromstring(
            data, forbid_dtd=True, forbid_entities=True, forbid_external=True
        )
    except DefusedXmlException as exc:
        raise ScxmlError(f"unsafe XML refused (GC-SAF-010): {type(exc).__name__}") from exc
    except ParseError as exc:
        raise ScxmlError(f"malformed XML: {exc}") from exc
    count = sum(1 for _ in root.iter())
    if count > MAX_ELEMENTS:
        raise ScxmlError(f"{count} elements exceed the cap of {MAX_ELEMENTS} (GC-PRF-001)")
    return root


class _Reader:
    def __init__(self, file: str, namespace: str | None) -> None:
        self.file = file
        self.ns = namespace
        self.chart = Statechart()
        self.out = ParsedScxml(self.chart, sidecar.Header(), None)
        self.kind: dict[str, str] = {}
        self.parent: dict[str, str | None] = {}  # structural parent state (wrappers included)
        self.alias: dict[str, str] = {}  # region wrapper -> its parallel state
        self.history: dict[str, tuple[str | None, bool]] = {}
        self.regions: list[_Region] = []
        self.transitions: list[_Transition] = []
        self.terminal: list[str] = []
        self.generated = 0
        self.lost: dict[str, set[str]] = {}

    # -- reporting ---------------------------------------------------------
    def problem(self, code: str, message: str, path: str | None = None) -> None:
        self.out.diagnostics.append(error(code, message, span=Span(file=self.file, path=path)))

    def warn(self, code: str, message: str, path: str | None = None) -> None:
        self.out.diagnostics.append(warning(code, message, span=Span(file=self.file, path=path)))

    def lose(self, code: str, severity: LossSeverity, detail: str, scope: str | None) -> None:
        self.out.loss.append(LossItem(code, severity, detail, scope=scope))

    def tag(self, element: Element) -> str | None:
        """The SCXML local name, or None for elements of other namespaces."""
        namespace, name = local(str(element.tag))
        return name if namespace == self.ns else None

    def gc(self, element: Element, name: str) -> str | None:
        return element.get(f"{{{GC_NS}}}{name}")

    # -- pass 1: structure ---------------------------------------------------
    def read(self, root: Element) -> None:
        if root.get("version") not in ("1.0", None):
            self.warn("GC-SCXML-003", f"SCXML version {root.get('version')!r}; read as 1.0")
        model = root.get("datamodel", "null")
        if model != "null":
            self.lose(
                "LOSS-SCXML-DATAMODEL",
                LossSeverity.WARN,
                f"datamodel {model!r} is never evaluated",
                None,
            )
        self.out.title = root.get("name")
        self._attributes(root, "scxml")
        region = _Region(None, [], _ids(root.get("initial")))
        if (declared := self.gc(root, "initial")) is not None:
            region.initial, region.gc_initial = _ids(declared) or [], True
        self._body(root, "scxml", None, region, 1)
        self.regions.append(region)

    def _new_id(self, kind: str) -> str:
        self.generated += 1
        candidate = f"_{kind}_{self.generated}"
        while candidate in self.kind:
            self.generated += 1
            candidate = f"_{kind}_{self.generated}"
        return candidate

    def _attributes(self, element: Element, kind: str) -> None:
        for name in element.attrib:
            namespace, attr = local(name)
            if namespace is None or namespace == GC_NS:
                continue
            self.lost.setdefault("extension attribute", set()).add(f"{namespace}:{attr}")

    def _declare(self, element: Element, kind: str, parent: str | None, depth: int) -> str:
        sid = element.get("id") or self._new_id(kind)
        if sid in self.kind:
            self.problem("GC-SCXML-002", f"duplicate id {sid!r}", sid)
            sid = self._new_id(kind)
        if not _ID.match(sid):
            self.warn("GC-SCXML-002", f"id {sid!r} is not an XML name", sid)
        self.kind[sid] = kind
        self.parent[sid] = parent
        if len(self.kind) > MAX_STATES:
            raise ScxmlError(f"more than {MAX_STATES} states (GC-PRF-001)")
        self._attributes(element, kind)
        if (label := self.gc(element, "label")) is not None:
            self.chart.descriptions[sid] = label
        return sid

    def _state(self, element: Element, kind: str, parent: str | None, depth: int) -> str:
        """Declare a state (and everything below it) in the current region of the chart."""
        if depth > MAX_DEPTH:
            raise ScxmlError(f"states nested deeper than {MAX_DEPTH} (GC-PRF-001)")
        sid = self._declare(element, kind, parent, depth)
        self.chart.state(sid)
        if kind == "final" or self.gc(element, "terminal") == "true":
            self.terminal.append(sid)
        if kind == "parallel":
            self._parallel(element, sid, depth)
        elif kind == "state" and any(self.tag(c) in STATES for c in element):
            region = _Region(sid, [], _ids(element.get("initial")))
            if (declared := self.gc(element, "initial")) is not None:
                region.initial, region.gc_initial = _ids(declared) or [], True
            self.chart.open(sid)
            self._body(element, "state", sid, region, depth + 1)
            self.chart.close()
            self.regions.append(region)
        else:
            self._body(element, kind, sid, None, depth + 1)
        return sid

    def _body(
        self, element: Element, kind: str, owner: str | None, region: _Region | None, depth: int
    ) -> None:
        """Children of ``element`` (a document, compound, atomic or final state)."""
        allowed = CHILDREN.get(kind, set())
        for child in element:
            tag = self.tag(child)
            path = owner or "scxml"
            if tag is None:
                self._foreign(child)
                continue
            if tag not in allowed:
                self.problem("GC-SCXML-001", f"<{tag}> is not allowed in <{kind}>", path)
                continue
            if tag in STATES and region is not None:
                region.states.append(self._state(child, tag, owner, depth))
            elif tag == "transition":
                self._transition(child, str(owner), path)
            elif tag == "initial":
                self._initial(child, region, path)
            elif tag == "history":
                self._history(child, owner, depth)
            else:
                self._dropped(child, tag, path)

    def _parallel(self, element: Element, pid: str, depth: int) -> None:
        members = [c for c in element if self.tag(c) in ("state", "parallel")]
        if not members:
            self._body(element, "parallel", pid, None, depth + 1)
            return
        self.chart.open(pid)
        index = 0
        for child in element:
            tag = self.tag(child)
            if tag is None:
                self._foreign(child)
                continue
            if tag not in CHILDREN["parallel"]:
                self.problem("GC-SCXML-001", f"<{tag}> is not allowed in <parallel>", pid)
                continue
            if tag in ("state", "parallel"):
                if index:
                    self.chart.split()
                self._region(child, tag, pid, index, depth + 1)
                index += 1
            elif tag == "transition":
                self._transition(child, pid, pid)
            elif tag == "history":
                self._history(child, pid, depth)
            else:
                self._dropped(child, tag, pid)
        self.chart.close()

    def _region(self, child: Element, tag: str, pid: str, index: int, depth: int) -> None:
        """One child of a ``<parallel>``: a compound ``<state>`` wraps its region."""
        if tag == "state" and any(self.tag(c) in STATES for c in child):
            wrapper = self._declare(child, "region", pid, depth)
            self.alias[wrapper] = pid
            self.out.region_ids[(pid, index)] = wrapper
            region = _Region(wrapper, [], _ids(child.get("initial")))
            if (declared := self.gc(child, "initial")) is not None:
                region.initial, region.gc_initial = _ids(declared) or [], True
            self._body(child, "state", wrapper, region, depth + 1)
            self.regions.append(region)
        else:
            sid = self._state(child, tag, pid, depth)
            self.regions.append(_Region(pid, [sid], [sid]))

    def _initial(self, element: Element, region: _Region | None, path: str) -> None:
        transitions = [c for c in element if self.tag(c) == "transition"]
        for child in element:
            if self.tag(child) is None:
                self._foreign(child)
        if region is None or len(transitions) != 1:
            self.problem("GC-SCXML-001", "<initial> needs exactly one <transition>", path)
            return
        transition = transitions[0]
        self._executable(transition, path)
        if region.initial is None or not region.gc_initial:
            region.initial = _ids(transition.get("target")) or []

    def _history(self, element: Element, owner: str | None, depth: int) -> None:
        hid = self._declare(element, "history", owner, depth)
        deep = element.get("type", "shallow") == "deep"
        self.history[hid] = (owner, deep)
        for child in element:
            if self.tag(child) == "transition":
                self._executable(child, hid)
                self.lose(
                    "LOSS-SC-HISTORY",
                    LossSeverity.WARN,
                    f"default history transition of {hid} dropped",
                    hid,
                )

    def _transition(self, element: Element, source: str, path: str) -> None:
        self._attributes(element, "transition")
        events = element.get("event")
        self.transitions.append(
            _Transition(
                source=source,
                events=None if events is None else events.split(),
                targets=_ids(element.get("target")) or [],
                cond=element.get("cond"),
                branch=self.gc(element, "branch") is not None,
                path=path,
            )
        )
        self._executable(element, path)

    def _executable(self, element: Element, path: str) -> None:
        for child in element:
            tag = self.tag(child)
            if tag is None:
                self._foreign(child)
            else:
                self._dropped(child, tag, path)

    def _dropped(self, element: Element, tag: str, path: str) -> None:
        for inner in element.iter():  # scripts anywhere inside executable content
            if self.tag(inner) == "script":
                self.warn(
                    "GC-SCXML-010",
                    "<script> is never evaluated"
                    + (
                        f" and its src {inner.get('src')!r} never fetched"
                        if inner.get("src")
                        else ""
                    ),
                    path,
                )
            elif inner is not element and self.tag(inner) is None:
                self._foreign(inner)
        if tag in EXECUTABLE:
            self.lose(
                "LOSS-SC-EXECUTABLE",
                LossSeverity.WARN,
                f"<{tag}> of {path} is executable content; never evaluated",
                path,
            )
        elif tag in DATA:
            self.lose("LOSS-SCXML-DATAMODEL", LossSeverity.WARN, f"<{tag}> of {path} dropped", path)
        elif tag == "invoke":
            self.lose(
                "LOSS-SCXML-INVOKE",
                LossSeverity.WARN,
                f"<invoke> of {path} (an external service) dropped",
                path,
            )
        else:
            self.lose("LOSS-SCXML-UNMAPPED", LossSeverity.INFO, f"<{tag}> of {path}", path)

    def _foreign(self, element: Element) -> None:
        namespace, name = local(str(element.tag))
        if namespace == GC_NS and name == "cir":
            head = sidecar.decode_attributes(element.attrib)
            self.out.header = (
                head if head.get("sidecar") or not self.out.header else self.out.header
            )
            return
        self.lost.setdefault("extension element", set()).add(f"{namespace}:{name}")

    # -- pass 2: initial states, transitions ---------------------------------
    def resolve(self) -> None:
        for kind, names in sorted(self.lost.items()):
            self.lose(
                "LOSS-SCXML-EXTENSION",
                LossSeverity.INFO,
                f"{len(names)} {kind}(s) of other namespaces: {', '.join(sorted(names))}",
                None,
            )
        for region in self.regions:
            self._resolve_initial(region)
        for sid in self.terminal:
            self.chart.transition(sid, "[*]", "")
        self._resolve_transitions()

    def _member(self, target: str, region: _Region) -> str | None:
        """The state of ``region`` that is ``target`` or contains it."""
        state: str | None = target
        while state is not None and state not in region.states:
            state = self.parent.get(state)
        return state

    def _resolve_initial(self, region: _Region) -> None:
        where = region.owner or "the document"
        if not region.states:
            return
        if region.initial is None:
            chosen = [region.states[0]]
        else:
            chosen = []
            for target in region.initial:
                if target in self.history:
                    self.lose(
                        "LOSS-SC-HISTORY",
                        LossSeverity.WARN,
                        f"initial history {target} of {where} read as entering afresh",
                        target,
                    )
                    target = str(self.history[target][0] or "")
                member = self._member(target, region)
                if member is None:
                    self.problem(
                        "GC-SCXML-004", f"initial {target!r} is not a state of {where}", where
                    )
                    continue
                if member != target:
                    self.lose(
                        "LOSS-SCXML-DEEP-INITIAL",
                        LossSeverity.INFO,
                        f"initial {target} of {where} read as entering {member}",
                        where,
                    )
                if member not in chosen:
                    chosen.append(member)
            if not chosen and not region.gc_initial:
                chosen = [region.states[0]]
        for state in chosen:
            self.chart.transition("[*]", state, "")

    def _endpoint(self, ident: str, path: str, role: str) -> str | None:
        if ident in self.history:
            owner, deep = self.history[ident]
            return self.chart.history(self.alias.get(str(owner), owner), deep)
        if ident in self.alias:
            self.lose(
                "LOSS-SCXML-REGION",
                LossSeverity.INFO,
                f"{role} {ident} (a region of {self.alias[ident]}) read as {self.alias[ident]}",
                ident,
            )
            return self.alias[ident]
        if ident not in self.kind:
            self.problem("GC-SCXML-004", f"{role} {ident!r} is not a state", path)
            return None
        return ident

    def _resolve_transitions(self) -> None:
        known: list[str] = []
        for t in self.transitions:
            for descriptor in t.events or []:
                name = _normal(descriptor)
                if name != "*" and name not in known:
                    known.append(name)
        taken: set[tuple[str, str]] = set()
        handled: dict[str, set[str]] = {}
        for t in self.transitions:
            source = self._endpoint(t.source, t.path, "source")
            targets = [self._endpoint(x, t.path, "target") for x in t.targets] or [source]
            if source is None or any(x is None for x in targets):
                continue
            if t.events is None:
                actions = ["noop"]
                self.lose(
                    "LOSS-SCXML-EVENTLESS",
                    LossSeverity.INFO,
                    f"eventless transition of {t.source} read as the noop action",
                    t.source,
                )
            else:
                actions = self._actions(t, known)
            if t.cond is not None:
                self.lose(
                    "LOSS-SC-GUARD",
                    LossSeverity.WARN,
                    f"transition of {t.source}: cond {t.cond!r} dropped; never evaluated",
                    t.source,
                )
            for action in actions:
                key = (source, action)
                if key in taken and not t.branch:
                    self.lose(
                        "LOSS-SCXML-SHADOWED",
                        LossSeverity.WARN,
                        f"transition of {t.source} on {action} follows an unconditioned one "
                        "and is never taken (document order)",
                        t.source,
                    )
                    continue
                if t.cond is None and not t.branch:
                    taken.add(key)
                for target in targets:
                    self.chart.transition(source, str(target), f"a={action}")
                    self.out.transitions += 1
                handled.setdefault(t.source, set()).add(action)
        self._priority(handled)

    def _actions(self, t: _Transition, known: list[str]) -> list[str]:
        out: list[str] = []
        for descriptor in t.events or []:
            name = _normal(descriptor)
            matched = [e for e in known if name == "*" or e == name or e.startswith(name + ".")]
            if name == "*":
                self.lose(
                    "LOSS-SCXML-WILDCARD",
                    LossSeverity.INFO,
                    f"event '*' of {t.source} read as the {len(matched)} event(s) of the document",
                    t.source,
                )
            elif matched != [name]:
                self.lose(
                    "LOSS-SCXML-EVENT-PREFIX",
                    LossSeverity.INFO,
                    f"descriptor {descriptor!r} of {t.source} matches {', '.join(matched)}",
                    t.source,
                )
            out += [e for e in matched if e not in out]
        return out

    def _priority(self, handled: dict[str, set[str]]) -> None:
        """SCXML prefers a descendant's transition; the factored model applies both."""
        for state in sorted(handled):
            ancestor = self.parent.get(state)
            while ancestor is not None:
                shared = handled[state] & handled.get(ancestor, set())
                if shared:
                    self.lose(
                        "LOSS-SCXML-PRIORITY",
                        LossSeverity.WARN,
                        f"{', '.join(sorted(shared))} handled by {state} and its ancestor "
                        f"{ancestor}: SCXML takes only the descendant's transition",
                        state,
                    )
                ancestor = self.parent.get(ancestor)


def _ids(value: str | None) -> list[str] | None:
    return None if value is None else value.split()


def _normal(descriptor: str) -> str:
    """``foo.*`` and ``foo.`` match exactly what ``foo`` matches (section 3.12.1)."""
    if descriptor.endswith(".*"):
        return descriptor[:-2]
    return descriptor.rstrip(".") or descriptor


def parse_scxml(data: bytes, file: str) -> ParsedScxml:
    """Read an SCXML document; raises :class:`ScxmlError` when it cannot be read at all."""
    root = parse_xml(data)
    namespace, name = local(str(root.tag))
    if name != "scxml":
        raise ScxmlError(f"root element is <{name}>, not <scxml>")
    reader = _Reader(file, namespace)
    if namespace != SCXML_NS:
        reader.warn("GC-SCXML-003", f"root namespace {namespace!r} is not {SCXML_NS}")
    reader.read(root)
    reader.resolve()
    reader.out.states = len([k for k in reader.kind.values() if k in STATES])
    return reader.out
