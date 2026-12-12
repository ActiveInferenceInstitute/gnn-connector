"""``xstate.machine``: XState 5 machine configurations (JSON) <-> hierarchical discrete models.

Import reads the JSON subset of a machine configuration into the hierarchical
statechart service (:mod:`gnn_connector.cir.statechart`), with XState's own
rules (xstate 5.33.4):

* ``states`` with child ``states`` is a compound state (its ``initial`` names a
  child key), ``type: "parallel"`` a parallel state whose children are its
  regions (a compound child's states form the region, any other child a
  one-state region), ``type: "final"`` a terminal state, ``type: "history"`` a
  history pseudo-state (entering its parent afresh, ``LOSS-SC-HISTORY``);
* ``on: {EVENT: target}`` are transitions; targets are a sibling key path
  (``"a.b"``), a child path (``".a"``) or an id (``"#id"``, ``"#id.a"``);
  descriptors are exact, ``"x.*"`` (``x`` and every ``x.``-event) or ``"*"``;
  exact matches come first, then wildcards from the longest, and of several
  unguarded candidates only the first is taken;
* ``always`` is the action ``noop``, ``after`` the action ``after.<delay>``,
  ``onDone`` the action ``done.state.<id>`` (each reported);
* ``guard`` (or XState 4 ``cond``), ``actions``, ``entry``, ``exit``,
  ``invoke`` and ``context`` are never evaluated: loss items.

Export writes the statechart view of a CIR (:mod:`gnn_connector.cir.chartview`)
as a machine configuration. What XState cannot express goes into the
``meta["gnn-connector"]`` of the machine, a state or a transition (``meta`` is
XState's place for static data): several or no initial states, terminal
states with transitions, the alternatives of a nondeterministic transition
(an XState interpreter takes the first) and labels that are not keys.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

from gnn_connector.cir import sidecar
from gnn_connector.cir.chartview import (
    KEY,
    ChartView,
    chart_view,
    export_loss,
    projection,
    region_names,
    state_names,
)
from gnn_connector.cir.graph import CIRGraph, Origin
from gnn_connector.cir.statechart import Statechart
from gnn_connector.cir.validate import validate
from gnn_connector.cir.views import SelectionError
from gnn_connector.connectors.base import Connector, Options, Source
from gnn_connector.core.diagnostics import Diagnostic, Span, error, has_errors, warning
from gnn_connector.core.fidelity import Level
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import Artifact, OperationResult

MEDIA_TYPE = "application/json"
GC = "gnn-connector"
MAX_STATES = 2_000  # GC-PRF-001
MAX_DEPTH = 64
MAX_TENSOR_ENTRIES = 4_000_000
SCHEMA = Path(__file__).resolve().parents[1] / "data" / "schemas" / "xstate.machine.schema.json"
NODE_KEYS = {
    "id",
    "type",
    "initial",
    "states",
    "on",
    "always",
    "after",
    "entry",
    "exit",
    "invoke",
    "onDone",
    "history",
    "target",
    "tags",
    "meta",
    "description",
}
MACHINE_KEYS = NODE_KEYS | {"context", "version"}
TRANSITION_KEYS = {
    "target",
    "guard",
    "cond",
    "actions",
    "reenter",
    "internal",
    "meta",
    "description",
}
_NON_KEY = re.compile(r"[^\w-]+")


class XStateError(ValueError):
    pass


@cache
def subset_validator() -> Draft202012Validator:
    schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


def subset_errors(doc: Any) -> list[str]:
    return sorted(
        f"{'/'.join(str(p) for p in e.absolute_path) or '<root>'}: {e.message}"
        for e in subset_validator().iter_errors(doc)
    )


@dataclass
class _Node:
    key: str
    path: tuple[str, ...]
    id: str
    config: dict[str, Any]
    parent: _Node | None
    kind: str
    children: dict[str, _Node] = field(default_factory=dict)
    name: str = ""

    @property
    def gc(self) -> dict[str, Any]:
        meta = self.config.get("meta")
        value = meta.get(GC) if isinstance(meta, dict) else None
        return value if isinstance(value, dict) else {}


@dataclass
class _Region:
    owner: str | None
    states: list[_Node]
    initial: list[_Node] | None  # None: the first state
    declared_empty: bool = False  # meta gnn-connector initial: [] (no initial distribution)


@dataclass
class ParsedMachine:
    chart: Statechart
    header: sidecar.Header
    title: str | None
    region_ids: dict[tuple[str, int], str] = field(default_factory=dict)
    loss: list[LossItem] = field(default_factory=list)
    diagnostics: list[Diagnostic] = field(default_factory=list)
    transitions: int = 0


def _split(target: str) -> list[str]:
    """XState's ``toStatePath``: ``.``-separated, ``\\`` escapes the next character."""
    parts, current, escaped = [], "", False
    for char in target:
        if escaped:
            current, escaped = current + char, False
        elif char == "\\":
            escaped = True
        elif char == ".":
            parts.append(current)
            current = ""
        else:
            current += char
    parts.append(current)
    return parts


def _configs(value: Any) -> list[Any]:
    return list(value) if isinstance(value, list) else [value]


class _Reader:
    def __init__(self, file: str) -> None:
        self.file = file
        self.chart = Statechart()
        self.out = ParsedMachine(self.chart, sidecar.Header(), None)
        self.nodes: list[_Node] = []
        self.ids: dict[str, _Node] = {}
        self.alias: dict[str, _Node] = {}  # region wrapper id -> its parallel node
        self.regions: list[_Region] = []
        self.unmapped: set[str] = set()

    def lose(self, code: str, severity: LossSeverity, detail: str, scope: str | None) -> None:
        self.out.loss.append(LossItem(code, severity, detail, scope=scope))

    def warn(self, code: str, message: str, path: str | None = None) -> None:
        self.out.diagnostics.append(warning(code, message, span=Span(file=self.file, path=path)))

    def problem(self, code: str, message: str, path: str | None = None) -> None:
        self.out.diagnostics.append(error(code, message, span=Span(file=self.file, path=path)))

    # -- tree -----------------------------------------------------------------
    def tree(self, doc: dict[str, Any]) -> _Node:
        machine_id = str(doc.get("id", "(machine)"))
        root = self._node("", (), doc, None, machine_id, 0)
        keys: dict[str, int] = {}
        for node in self.nodes[1:]:
            keys[node.key] = keys.get(node.key, 0) + 1
        for node in self.nodes[1:]:
            node.name = node.key if keys[node.key] == 1 else ".".join(node.path)
        return root

    def _node(
        self,
        key: str,
        path: tuple[str, ...],
        config: Any,
        parent: _Node | None,
        machine_id: str,
        depth: int,
    ) -> _Node:
        where = ".".join(path) or "machine"
        if not isinstance(config, dict):
            raise XStateError(f"state {where} is not an object")
        if depth > MAX_DEPTH:
            raise XStateError(f"states nested deeper than {MAX_DEPTH} (GC-PRF-001)")
        if len(self.nodes) >= MAX_STATES:
            raise XStateError(f"more than {MAX_STATES} states (GC-PRF-001)")
        states = config.get("states")
        states = {} if states is None else states
        if not isinstance(states, dict):
            raise XStateError(f"{where}: states is not an object")
        kind = config.get("type") or (
            "compound" if states else "history" if config.get("history") else "atomic"
        )
        if kind not in ("atomic", "compound", "parallel", "final", "history"):
            raise XStateError(f"{where}: unknown state type {kind!r}")
        ident = str(config.get("id") or ".".join([machine_id, *path]))
        node = _Node(key, path, ident, config, parent, str(kind))
        self.nodes.append(node)
        if ident in self.ids:
            self.problem("GC-XSTATE-002", f"duplicate state id {ident!r}", where)
        self.ids[ident] = node
        allowed = MACHINE_KEYS if parent is None else NODE_KEYS
        self.unmapped |= {f"{where}:{k}" for k in config if k not in allowed}
        for child_key, child in states.items():
            node.children[str(child_key)] = self._node(
                str(child_key), (*path, str(child_key)), child, node, machine_id, depth + 1
            )
        return node

    # -- structure ------------------------------------------------------------
    def structure(self, root: _Node) -> None:
        if root.kind == "parallel":
            name = _NON_KEY.sub("_", root.id).strip("_") or "machine"
            root.name = name
            self.chart.state(name)
            self.lose(
                "LOSS-XSTATE-PARALLEL-ROOT",
                LossSeverity.INFO,
                "a parallel machine is read as one top-level state owning its regions",
                name,
            )
            self.regions.append(_Region(None, [root], [root]))
            self._parallel(root)
            return
        self.regions.append(self._region(root, None))

    def _region(self, owner: _Node, owner_name: str | None) -> _Region:
        states = [c for c in owner.children.values() if c.kind != "history"]
        region = _Region(owner_name, states, self._initial(owner, states))
        for child in owner.children.values():
            if child.kind == "history":
                continue
            self.chart.state(child.name)
            if child.gc.get("label") is not None:
                self.chart.descriptions[child.name] = str(child.gc["label"])
            if child.kind == "compound":
                self.chart.open(child.name)
                self.regions.append(self._region(child, child.name))
                self.chart.close()
            elif child.kind == "parallel":
                self._parallel(child)
        return region

    def _parallel(self, node: _Node) -> None:
        members = [c for c in node.children.values() if c.kind != "history"]
        if not members:
            return
        self.chart.open(node.name)
        for index, child in enumerate(members):
            if index:
                self.chart.split()
            if child.kind == "compound":
                self.alias[child.id] = node
                self.out.region_ids[(node.name, index)] = child.key
                self.regions.append(self._region(child, child.name))
            else:
                self.chart.state(child.name)
                if child.kind == "parallel":
                    self._parallel(child)
                self.regions.append(_Region(node.name, [child], [child]))
        self.chart.close()

    def _initial(self, owner: _Node, states: list[_Node]) -> list[_Node] | None:
        declared = owner.gc.get("initial")
        if isinstance(declared, list):
            return [owner.children[k] for k in declared if k in owner.children]
        initial = owner.config.get("initial")
        if isinstance(initial, dict):
            if initial.get("actions"):
                self.lose(
                    "LOSS-SC-EXECUTABLE",
                    LossSeverity.WARN,
                    f"actions of the initial transition of {owner.id} dropped",
                    owner.id,
                )
            initial = initial.get("target")
        if initial is None:
            if states and owner.kind == "compound":
                self.warn(
                    "GC-XSTATE-004",
                    f"{owner.id} has no initial state (XState 5 cannot enter it); "
                    "read as entering its first child",
                    owner.id,
                )
            return None
        if not isinstance(initial, str) or initial not in owner.children:
            self.problem("GC-XSTATE-003", f"initial {initial!r} is not a child of {owner.id}")
            return None
        return [owner.children[initial]]

    # -- transitions ------------------------------------------------------------
    def resolve(self, root: _Node) -> None:
        if self.unmapped:
            self.lose(
                "LOSS-XSTATE-UNMAPPED",
                LossSeverity.INFO,
                f"{len(self.unmapped)} unknown key(s): {', '.join(sorted(self.unmapped)[:20])}",
                None,
            )
        for region in self.regions:
            if region.initial is not None and not region.initial and region.owner is None:
                continue  # meta: no initial distribution
            for state in region.initial if region.initial is not None else region.states[:1]:
                self.chart.transition("[*]", state.name, "")
        for node in self.nodes[1:]:
            if node.kind == "final" or node.gc.get("terminal") is True:
                self.chart.transition(node.name, "[*]", "")
        handlers = self._handlers()
        known = list(
            dict.fromkeys(
                d
                for _, descriptor, _ in handlers
                for d in [descriptor]
                if d is not None and d != "*" and not d.endswith(".*")
            )
        )
        self.chart.actions.extend(a for a in known if a not in self.chart.actions)
        handled: dict[str, set[str]] = {}
        for node in self.nodes:
            mine = [(d, c) for n, d, c in handlers if n is node]
            if not mine:
                continue
            eventless = [c for d, c in mine if d is None]
            for action in [*known, *(["noop"] if eventless and "noop" not in known else [])]:
                candidates = [c for d, c in mine if d == action]
                if action == "noop":
                    candidates += eventless
                wild = sorted(
                    (
                        (d, c)
                        for d, c in mine
                        if action in known
                        and d is not None
                        and d != action
                        and (d == "*" or (d.endswith(".*") and _prefix(d[:-2], action)))
                    ),
                    key=lambda dc: -len(str(dc[0])),
                )
                for d, c in wild:
                    self.lose(
                        "LOSS-XSTATE-WILDCARD",
                        LossSeverity.INFO,
                        f"descriptor {d!r} of {node.id} read as event {action!r}",
                        node.id,
                    )
                    candidates.append(c)
                if candidates and self._take(node, action, candidates, root):
                    handled.setdefault(node.id, set()).add(action)
        self._priority(handled)

    def _handlers(self) -> list[tuple[_Node, str | None, Any]]:
        """(node, descriptor or None for eventless, transition config) in document order."""
        out: list[tuple[_Node, str | None, Any]] = []
        for node in self.nodes:
            config = node.config
            if node.kind == "history":
                if config.get("target") is not None:
                    self.lose(
                        "LOSS-SC-HISTORY",
                        LossSeverity.WARN,
                        f"default target of history {node.id} dropped",
                        node.id,
                    )
                continue
            on = config.get("on") or {}
            if not isinstance(on, dict):
                raise XStateError(f"{node.id}: on is not an object")
            for descriptor, value in on.items():
                out += [(node, str(descriptor), c) for c in _configs(value)]
            if "always" in config:
                self.lose(
                    "LOSS-XSTATE-EVENTLESS",
                    LossSeverity.INFO,
                    f"always transitions of {node.id} read as the noop action",
                    node.id,
                )
                out += [(node, None, c) for c in _configs(config["always"])]
            after = config.get("after") or {}
            if not isinstance(after, dict):
                raise XStateError(f"{node.id}: after is not an object")
            for delay, value in after.items():
                self.lose(
                    "LOSS-XSTATE-DELAYED",
                    LossSeverity.WARN,
                    f"after {delay} of {node.id} read as the event after.{delay}",
                    node.id,
                )
                out += [(node, f"after.{delay}", c) for c in _configs(value)]
            if "onDone" in config:
                self.lose(
                    "LOSS-XSTATE-DONE",
                    LossSeverity.INFO,
                    f"onDone of {node.id} read as the event done.state.{node.id}",
                    node.id,
                )
                out += [(node, f"done.state.{node.id}", c) for c in _configs(config["onDone"])]
            for key, code in (("entry", "entry"), ("exit", "exit")):
                if config.get(key):
                    self.lose(
                        "LOSS-SC-EXECUTABLE",
                        LossSeverity.WARN,
                        f"{code} actions of {node.id} dropped; never evaluated",
                        node.id,
                    )
            if config.get("invoke"):
                self.lose(
                    "LOSS-XSTATE-INVOKE",
                    LossSeverity.WARN,
                    f"invoked actor(s) of {node.id} and their transitions dropped",
                    node.id,
                )
            if config.get("context") and node.parent is None:
                self.lose(
                    "LOSS-XSTATE-CONTEXT",
                    LossSeverity.WARN,
                    "machine context (extended state) dropped",
                    None,
                )
            other = {k for k in ("tags", "description") if config.get(k)}
            meta = config.get("meta")
            if isinstance(meta, dict) and set(meta) - {GC}:
                other.add("meta")
            if other:
                self.lose(
                    "LOSS-XSTATE-METADATA",
                    LossSeverity.INFO,
                    f"{', '.join(sorted(other))} of {node.id} dropped",
                    node.id,
                )
        return out

    def _take(self, node: _Node, action: str, candidates: list[Any], root: _Node) -> bool:
        taken = False
        added = False
        for config in candidates:
            if isinstance(config, str) or config is None:
                config = {"target": config}
            if not isinstance(config, dict):
                raise XStateError(f"{node.id}: a transition is a string, null or an object")
            unknown = set(config) - TRANSITION_KEYS
            if unknown:
                self.unmapped |= {f"{node.id}:{k}" for k in unknown}
            branch = isinstance(config.get("meta"), dict) and GC in config["meta"]
            guard = config.get("guard", config.get("cond"))
            if "cond" in config:
                self.warn("GC-XSTATE-005", f"{node.id}: cond is XState 4 syntax (5 names it guard)")
            if taken and not branch:
                self.lose(
                    "LOSS-XSTATE-SHADOWED",
                    LossSeverity.WARN,
                    f"transition of {node.id} on {action} follows an unguarded one "
                    "and is never taken",
                    node.id,
                )
                continue
            if guard is not None:
                self.lose(
                    "LOSS-SC-GUARD",
                    LossSeverity.WARN,
                    f"transition of {node.id} on {action}: guard {guard!r} dropped",
                    node.id,
                )
            if config.get("actions"):
                self.lose(
                    "LOSS-SC-EXECUTABLE",
                    LossSeverity.WARN,
                    f"actions of a transition of {node.id} on {action} dropped",
                    node.id,
                )
            targets = config.get("target")
            names = [self._target(node, t) for t in _configs(targets)] if targets else []
            sources = self._sources(node, root)
            if any(n is None for n in names):
                continue
            for source in sources:
                for target in names or [source]:
                    self.chart.transition(source, str(target), f"a={action}")
                    self.out.transitions += 1
                    added = True
            if guard is None and not branch:
                taken = True
        return added

    def _sources(self, node: _Node, root: _Node) -> list[str]:
        if node is root:
            if root.kind == "parallel":
                return [root.name]
            self.lose(
                "LOSS-XSTATE-ROOT-TRANSITION",
                LossSeverity.INFO,
                "a machine-level transition is read as a transition of every top-level state",
                root.id,
            )
            return [c.name for c in root.children.values() if c.kind != "history"]
        if node.id in self.alias:
            parallel = self.alias[node.id]
            self.lose(
                "LOSS-XSTATE-REGION",
                LossSeverity.INFO,
                f"transition of region {node.id} read as of {parallel.id}",
                node.id,
            )
            return [parallel.name]
        return [node.name]

    def _target(self, source: _Node, target: Any) -> str | None:
        node = self._find(source, target)
        if node is None:
            self.problem("GC-XSTATE-006", f"{source.id}: target {target!r} not found", source.id)
            return None
        if node.kind == "history":
            owner = node.parent
            deep = node.config.get("history") == "deep"
            name = self.chart.history(owner.name if owner else None, deep)
            if owner is not None and owner.id in self.alias:
                return self.alias[owner.id].name
            return name or (owner.name if owner else None)
        if node.id in self.alias:
            parallel = self.alias[node.id]
            self.lose(
                "LOSS-XSTATE-REGION",
                LossSeverity.INFO,
                f"target {node.id} (a region of {parallel.id}) read as {parallel.id}",
                node.id,
            )
            return parallel.name
        if node.parent is None:
            self.problem("GC-XSTATE-006", f"{source.id}: the machine itself is not a target")
            return None
        return node.name

    def _find(self, source: _Node, target: Any) -> _Node | None:
        if not isinstance(target, str) or not target:
            return None
        parts = _split(target)
        if target.startswith("#"):
            node = self.ids.get(parts[0][1:])
            rest = parts[1:]
        elif target.startswith("."):
            node, rest = source, parts[1:]
        elif source.parent is not None:
            node, rest = source.parent, parts
        else:
            return None
        for key in rest:
            if node is None:
                return None
            node = node.children.get(key)
        return node

    def _priority(self, handled: dict[str, set[str]]) -> None:
        for node in self.nodes:
            mine = handled.get(node.id, set())
            ancestor = node.parent
            while ancestor is not None and mine:
                shared = mine & handled.get(ancestor.id, set())
                if shared:
                    self.lose(
                        "LOSS-XSTATE-PRIORITY",
                        LossSeverity.WARN,
                        f"{', '.join(sorted(shared))} handled by {node.id} and its ancestor "
                        f"{ancestor.id}: XState takes only the descendant's transition",
                        node.id,
                    )
                ancestor = ancestor.parent


def _prefix(stem: str, event: str) -> bool:
    return event == stem or event.startswith(stem + ".")


def parse_machine(data: bytes, file: str) -> ParsedMachine:
    try:
        doc = json.loads(data)
    except (ValueError, UnicodeDecodeError, RecursionError) as exc:
        raise XStateError(f"malformed JSON: {str(exc)[:200]}") from None
    if not isinstance(doc, dict) or not isinstance(doc.get("states"), dict):
        raise XStateError("not an XState machine configuration (no states object)")
    reader = _Reader(file)
    root = reader.tree(doc)
    meta = doc.get("meta")
    gc = meta.get(GC) if isinstance(meta, dict) else None
    if isinstance(gc, dict) and isinstance(gc.get("header"), dict):
        reader.out.header = sidecar.decode_attributes(gc["header"])
    reader.out.title = str(doc["id"]) if isinstance(doc.get("id"), str) else None
    reader.structure(root)
    reader.resolve(root)
    return reader.out


# -- export ----------------------------------------------------------------------
class _Writer:
    def __init__(self, view: ChartView) -> None:
        self.view = view
        self.keys = state_names(view, KEY)
        self.wrappers = region_names(view, self.keys, KEY)
        self.events = view.event_names()

    def initial(self, node: dict[str, Any], region: int, top: bool) -> None:
        support = self.view.regions[region].initial
        keys = self.keys[region]
        if support:
            node["initial"] = keys[support[0]]
        if (support is None and top) or (support is not None and len(support) != 1):
            if support is None and keys:
                node["initial"] = keys[0]
            gc = node.setdefault("meta", {}).setdefault(GC, {})
            gc["initial"] = [keys[i] for i in support or []]

    def region(self, region: int) -> dict[str, Any]:
        view = self.view.regions[region]
        keys = self.keys[region]
        targets = view.targets()
        out: dict[str, Any] = {}
        for state, label in enumerate(view.labels):
            node: dict[str, Any] = {}
            children = self.view.children(region, state)
            moves = [
                (a, nexts)
                for (j, a), nexts in sorted(targets.items(), key=lambda kv: (kv[0][1], kv[0][0]))
                if j == state and nexts != [state]
            ]
            terminal = state in view.terminal
            if len(children) > 1:
                node["type"] = "parallel"
            elif terminal and not moves and not children:
                node["type"] = "final"
            if len(children) == 1:
                self.initial(node, children[0], False)
            on: dict[str, Any] = {}
            for action, nexts in moves:
                if len(nexts) == 1:
                    on[self.events[action]] = keys[nexts[0]]
                    continue
                on[self.events[action]] = [
                    {
                        **({"target": keys[nxt]} if nxt != state else {}),
                        "meta": {GC: {"branch": f"{number}/{len(nexts)}"}},
                    }
                    for number, nxt in enumerate(nexts, start=1)
                ]
            if on:
                node["on"] = on
            if len(children) == 1:
                node["states"] = self.region(children[0])
            elif len(children) > 1:
                node["states"] = {}
                for child in children:
                    wrapper: dict[str, Any] = {}
                    self.initial(wrapper, child, False)
                    wrapper["states"] = self.region(child)
                    node["states"][self.wrappers[child]] = wrapper
            gc: dict[str, Any] = {}
            if label != keys[state]:
                gc["label"] = label
            if terminal and node.get("type") != "final":
                gc["terminal"] = True
            if gc:
                node.setdefault("meta", {})[GC] = {**node.get("meta", {}).get(GC, {}), **gc}
            out[keys[state]] = node
        return out


def write_machine(view: ChartView, title: str | None, header: dict[str, str]) -> dict[str, Any]:
    writer = _Writer(view)
    machine: dict[str, Any] = {"id": _NON_KEY.sub("_", title or "machine").strip("_") or "machine"}
    writer.initial(machine, 0, True)
    gc = machine.setdefault("meta", {}).setdefault(GC, {})
    gc["header"] = header
    machine["states"] = writer.region(0)
    return machine


class XStateMachineConnector(Connector):
    def import_(self, src: Source, opts: Options | None = None) -> OperationResult:
        try:
            parsed = parse_machine(src.data, src.name)
        except XStateError as exc:
            return OperationResult.failed(
                "import", self.id, str(exc), [error("GC-XSTATE-001", str(exc), span=Span(src.name))]
            )
        if has_errors(parsed.diagnostics):
            return OperationResult.failed(
                "import", self.id, "the machine configuration is not valid", parsed.diagnostics
            )
        chart = parsed.chart
        if not chart.states:
            return OperationResult.failed("import", self.id, "the machine declares no states")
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
        head = dict(parsed.header)
        title = head.get("title") or parsed.title or f"{src.name} (XState)"
        graph = chart.build(head, title, Origin(self.id, src.hash))
        for record in (graph.metadata.get("statechart") or {}).get("factors", [])[1:]:
            wrapper = parsed.region_ids.get((record["parent_state"], record["region"]))
            if wrapper is not None:
                record["region_id"] = wrapper
        loss.extend(chart.loss)
        result.data["statechart"] = {
            "states": len(chart.states),
            "transitions": parsed.transitions,
            "events": len(chart.actions),
        }
        graph = self.reattach_sidecar(graph, parsed.header, opts, result, loss)
        result.cir, result.loss = graph, loss
        result.diagnostics.extend(validate(graph))
        return result.settle()

    def export(self, cir: CIRGraph, opts: Options | None = None) -> OperationResult:
        try:
            view = chart_view(cir, (opts.params if opts else {}).get("factor"))
        except SelectionError as exc:
            return OperationResult.unsupported("export", self.id, str(exc))
        loss = export_loss(cir, view, self.id)
        side = sidecar.build(cir)
        loss.sidecars.append(sidecar.ref(side))
        title = cir.metadata.get("model_name")
        header = sidecar.header_attributes(
            cir=cir.graph_id,
            title=str(title) if title else None,
            factor=view.top.factor,
            b=view.b_name,
            d=view.d_name,
            action=view.action_variable,
            actions=",".join(view.event_names()),
            sidecar=side.hash,
        )
        machine = write_machine(view, str(title) if title else None, header)
        text = json.dumps(machine, indent=2, ensure_ascii=False) + "\n"
        return OperationResult(
            "export",
            self.id,
            Outcome.OK,
            loss=loss,
            artifacts=[Artifact("model.xstate.json", MEDIA_TYPE, text), side],
            data={"factors": len(view.regions)},
        ).settle()

    def validate_target(self, artifact: Artifact) -> OperationResult:
        """The JSON Schema of the supported subset, then the reader's structural checks."""
        try:
            doc = json.loads(artifact.data)
        except ValueError as exc:
            return OperationResult.failed("validate_target", self.id, f"malformed JSON: {exc}")
        problems = subset_errors(doc)
        diagnostics = [error("GC-XSTATE-007", p) for p in problems]
        if not problems:
            try:
                diagnostics += parse_machine(artifact.data, artifact.name).diagnostics
            except XStateError as exc:
                diagnostics.append(error("GC-XSTATE-001", str(exc)))
        result = OperationResult(
            "validate_target",
            self.id,
            Outcome.OK,
            diagnostics=diagnostics,
            data={"checked": "xstate.machine subset schema and target resolution", "xstate": False},
        )
        if has_errors(diagnostics):
            result.outcome = Outcome.FAILED
            result.reasons.append("the configuration is outside the supported XState subset")
        return result

    def projection(self, graph: CIRGraph, level: Level) -> dict[str, Any]:
        return projection(graph)
