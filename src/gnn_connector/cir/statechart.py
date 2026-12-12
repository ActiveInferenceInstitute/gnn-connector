"""Statechart service: one hierarchical intermediate form, mapped to CIR once (issue #23).

Mermaid ``stateDiagram-v2`` and PlantUML state diagrams (and later SCXML,
XState, UML and SysML state machines) parse into a :class:`Statechart`:
regions of states, where a composite state owns one region and a parallel
state owns two or more. :meth:`Statechart.build` maps it to GNN-shaped CIR:

* the top region is one categorical hidden-state factor (``s``) with ``B``/``D``
  built by :func:`cir.builders.build_discrete_model`; a chart without composite
  states is exactly the flat single-factor model state diagrams always made;
* every region of a composite state is a child factor (``s_<state>``, or
  ``s_<state>_<n>`` for the regions of a parallel state) gated by its parent:
  ``B_<factor>[next, previous, action, parent]`` follows the region's own
  transitions while the parent's previous value is the composite state, and
  resets to the region's initial states otherwise (entering a composite starts
  it afresh, as UML without history);
* all factors share the one action variable: an event is dispatched to every
  region.

What a factored model cannot hold becomes a loss item, never a silent drop:
history states (``LOSS-SC-HISTORY``), executable content such as ``entry /``
behaviours and transition effects (``LOSS-SC-EXECUTABLE``), guards
(``LOSS-SC-GUARD``), transitions that cross region boundaries
(``LOSS-SC-CROSS-LEVEL``, lifted to the common ancestor region) and completion
of a composite (``LOSS-SC-COMPLETION``). The view helpers (identifiers, the
single-factor loss) are shared with the exporters.
"""

from __future__ import annotations

import re
from typing import Any

from gnn_connector.cir.builders import (
    CANONICAL_B,
    DiscreteModelSpec,
    build_discrete_model,
    transitions_to_b,
)
from gnn_connector.cir.graph import CIRGraph, Edge, EdgeKind, Node, NodeKind, Origin, Role
from gnn_connector.cir.views import TransitionView
from gnn_connector.core.fidelity import Level
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity

SAFE = re.compile(r"^[A-Za-z_][\w]*$")
GATED_B = [*CANONICAL_B, "parent_state"]
_LABEL = re.compile(r"^(?P<event>[^\[/]*?)\s*(?:\[(?P<guard>[^\]]*)\])?\s*(?:/\s*(?P<effect>.*))?$")
_BEHAVIOUR = re.compile(r"^(?P<kind>entry|exit|do)\s*/", re.IGNORECASE)
_NON_WORD = re.compile(r"\W+")


def state_ids(view: TransitionView) -> list[str]:
    labels = view.state_labels
    if labels is None:
        return [f"S{i}" for i in range(view.n_states)]
    ids = [lbl if SAFE.match(lbl) else f"S{i}" for i, lbl in enumerate(labels)]
    return ids if len(set(ids)) == len(ids) else [f"S{i}" for i in range(view.n_states)]


def action_ids(view: TransitionView) -> list[str]:
    labels = view.action_labels
    if labels and all(SAFE.match(x) for x in labels) and len(set(labels)) == len(labels):
        return list(labels)
    return [f"a{i}" for i in range(view.n_actions)]


def view_loss(cir: CIRGraph, view: TransitionView, connector: str) -> LossReport:
    loss = LossReport(connector, "export", Level.L1)
    loss.add(
        LossItem(
            "LOSS-PROBABILITIES-DROPPED",
            LossSeverity.INFO,
            "transition probabilities reduced to support",
            scope=f"d:{view.b_name}",
            recoverable_via="sidecar",
        )
    )
    shown = {f"v:{view.factor}", f"d:{view.b_name}", *([f"d:{view.d_name}"] if view.d_name else [])}
    others = sorted(set(cir.nodes) - shown)
    if others:
        loss.add(
            LossItem(
                "LOSS-NOT-IN-VIEW",
                LossSeverity.INFO,
                f"{len(others)} node(s) outside the single-factor view",
                scope=",".join(others),
                recoverable_via="sidecar",
            )
        )
    return loss


class Region:
    """States sharing one factor: the top level, or one region of a composite state."""

    def __init__(self, owner: str | None = None, index: int = 0) -> None:
        self.owner = owner  # the composite state, None for the top region
        self.index = index  # region number within a parallel state
        self.states: list[str] = []
        self.initial: list[str] = []
        self.terminal: list[str] = []
        self.transitions: list[tuple[str, str, str]] = []

    @property
    def key(self) -> str:
        return "" if self.owner is None else f"{self.owner}#{self.index}"


class Statechart:
    """Hierarchical intermediate form read from a state-diagram body.

    Connectors call :meth:`state`, :meth:`describe`, :meth:`transition`,
    :meth:`open`, :meth:`split` and :meth:`close` while they read, then
    :meth:`build`. A state belongs to the region where it first appears.
    """

    def __init__(self) -> None:
        self.root = Region()
        self.descriptions: dict[str, str] = {}
        self.actions: list[str] = []
        self.region_of: dict[str, Region] = {}
        self.children: dict[str, list[Region]] = {}
        self.loss: list[LossItem] = []
        self._edges: list[tuple[str, str, str]] = []
        self._stack: list[Region] = [self.root]

    # -- reading -----------------------------------------------------------
    @property
    def current(self) -> Region:
        return self._stack[-1]

    @property
    def states(self) -> list[str]:
        """Every state, in the order first seen."""
        return list(self.region_of)

    @property
    def transitions(self) -> list[tuple[str, str, str]]:
        return list(self._edges)

    @property
    def initial(self) -> list[str]:
        return self.root.initial

    @property
    def terminal(self) -> list[str]:
        return self.root.terminal

    @property
    def hierarchical(self) -> bool:
        return bool(self.children)

    def state(self, name: str) -> str:
        if name not in self.region_of:
            self.current.states.append(name)
            self.region_of[name] = self.current
        return name

    def describe(self, name: str, text: str) -> None:
        """A state description; ``entry /``, ``exit /`` and ``do /`` are executable content."""
        self.state(name)
        behaviour = _BEHAVIOUR.match(text.strip())
        if behaviour:
            self.loss.append(
                LossItem(
                    "LOSS-SC-EXECUTABLE",
                    LossSeverity.WARN,
                    f"state {name}: {behaviour.group('kind').lower()} behaviour dropped",
                    scope=name,
                )
            )
            return
        self.descriptions[name] = text

    def action(self, label: str, where: str) -> str:
        """The event of ``event [guard] / effect``; ``a=<action>`` names an action exactly."""
        if label.startswith("a="):
            return label[2:].strip()
        match = _LABEL.match(label)
        if match and (match.group("guard") is not None or match.group("effect") is not None):
            if match.group("guard") is not None:
                self.loss.append(
                    LossItem(
                        "LOSS-SC-GUARD",
                        LossSeverity.WARN,
                        f"{where}: guard [{match.group('guard')}] dropped",
                    )
                )
            if match.group("effect") is not None:
                self.loss.append(
                    LossItem(
                        "LOSS-SC-EXECUTABLE",
                        LossSeverity.WARN,
                        f"{where}: effect /{match.group('effect')} dropped",
                    )
                )
            return match.group("event").strip() or "noop"
        return label or "noop"

    def transition(self, a: str, b: str, label: str) -> None:
        if a == "[*]" and b != "[*]":
            name = self.state(b)
            self.region_of[name].initial.append(name)
        elif b == "[*]" and a != "[*]":
            name = self.state(a)
            self.region_of[name].terminal.append(name)
        elif a != "[*]":
            action = self.action(label, f"transition {a} -> {b}")
            if action not in self.actions:
                self.actions.append(action)
            self._edges.append((self.state(a), self.state(b), action))

    def history(self, owner: str | None, deep: bool) -> str | None:
        """A history pseudo-state of ``owner`` (or of the enclosing composite): its state."""
        target = owner if owner is not None else self.current.owner
        self.loss.append(
            LossItem(
                "LOSS-SC-HISTORY",
                LossSeverity.WARN,
                f"{'deep' if deep else 'shallow'} history of {target or 'the top level'} "
                "read as entering it afresh",
                scope=target,
            )
        )
        return target

    def open(self, name: str) -> None:
        """``state NAME {``: enter the (first, or a continued) region of a composite."""
        self.state(name)
        regions = self.children.setdefault(name, [])
        if not regions:
            regions.append(Region(name, 0))
        self._stack.append(regions[-1])

    def split(self) -> bool:
        """``--`` (or PlantUML ``||``): start the next parallel region; False at top level."""
        if len(self._stack) == 1:
            return False
        owner = str(self._stack.pop().owner)  # below the top, every region has an owner
        region = Region(owner, len(self.children[owner]))
        self.children[owner].append(region)
        self._stack.append(region)
        return True

    def close(self) -> bool:
        """``}``: leave the composite; False when none is open."""
        if len(self._stack) == 1:
            return False
        self._stack.pop()
        return True

    # -- mapping to CIR ------------------------------------------------------
    def build(self, head: dict[str, str], title: str, origin: Origin) -> CIRGraph:
        if not self.hierarchical:
            return self._build_flat(head, title, origin)
        return self._build_hierarchical(head, title, origin)

    def _actions(self, head: dict[str, str]) -> list[str]:
        declared = [a for a in head.get("actions", "").split(",") if a]
        actions = declared if declared and set(self.actions) <= set(declared) else self.actions
        return actions or ["noop"]

    def _build_flat(self, head: dict[str, str], title: str, origin: Origin) -> CIRGraph:
        actions = self._actions(head)
        states = self.root.states
        index = {s: i for i, s in enumerate(states)}
        targets: dict[tuple[int, int], list[int]] = {}
        for a_state, b_state, action in self._edges:
            targets.setdefault((index[a_state], actions.index(action)), []).append(index[b_state])
        n = len(states)
        b, implicit = transitions_to_b(n, len(actions), targets)
        starts = set(self.root.initial)
        d = [1.0 / len(starts) if s in starts else 0.0 for s in states] if starts else None
        spec = DiscreteModelSpec(
            states=[self.descriptions.get(s, s) for s in states],
            b=b,
            actions=actions,
            d=d,
            factor=head.get("factor", "s"),
            action=head.get("action", "u"),
            names={"B": head.get("b", "B"), "D": head.get("d", "D")},
        )
        return build_discrete_model(
            spec,
            origin,
            metadata={
                "model_name": title,
                "terminal_states": sorted({index[s] for s in self.root.terminal}),
                "assumptions": {
                    "implicit_stay": implicit,
                    "nondeterministic": "uniform over targets",
                },
            },
        )

    def _ancestors(self, region: Region) -> list[Region]:
        chain = [region]
        while chain[-1].owner is not None:
            chain.append(self.region_of[chain[-1].owner])
        return chain

    def _lift(self, state: str, region: Region) -> str:
        """The state of ``region`` that contains ``state`` (itself, or a composite ancestor)."""
        while self.region_of[state] is not region:
            state = str(self.region_of[state].owner)  # region is an ancestor: never the top
        return state

    def _place_transitions(self) -> None:
        for region in self._regions():
            region.transitions = []
        for a, b, action in self._edges:
            source, target = self.region_of[a], self.region_of[b]
            if source is target:
                source.transitions.append((a, b, action))
                continue
            above = self._ancestors(target)
            common = next(r for r in self._ancestors(source) if r in above)
            lifted = (self._lift(a, common), self._lift(b, common), action)
            common.transitions.append(lifted)
            self.loss.append(
                LossItem(
                    "LOSS-SC-CROSS-LEVEL",
                    LossSeverity.WARN,
                    f"{a} -> {b} crosses regions; read as {lifted[0]} -> {lifted[1]} "
                    f"({'top level' if common.owner is None else common.key})",
                    scope=f"{a}->{b}",
                )
            )

    def _regions(self) -> list[Region]:
        """Depth first, in the order composite states were first seen."""
        out: list[Region] = []

        def visit(region: Region) -> None:
            out.append(region)
            for state in region.states:
                for child in self.children.get(state, []):
                    visit(child)

        visit(self.root)
        return out

    def _build_hierarchical(self, head: dict[str, str], title: str, origin: Origin) -> CIRGraph:
        self._place_transitions()
        actions = self._actions(head)
        factor = head.get("factor", "s")
        graph = self._factor_graph(head, title, origin, actions)
        used = {str(n.get("name")) for n in graph.nodes.values()}
        names: dict[str, str] = {"": factor}
        records: list[dict[str, Any]] = [
            {
                "factor": factor,
                "states": list(self.root.states),
                "b": head.get("b", "B"),
                "d": head.get("d", "D"),
                "terminal": sorted({self.root.states.index(s) for s in self.root.terminal}),
            }
        ]
        for region in self._regions()[1:]:
            owner = str(region.owner)  # every region below the top has an owner
            parent_region = self.region_of[owner]
            parent = names[parent_region.key]
            stem = f"{parent}_{_NON_WORD.sub('_', owner).strip('_') or 'state'}"
            if len(self.children[owner]) > 1:
                stem += f"_{region.index + 1}"
            name = stem
            while {name, f"B_{name}", f"D_{name}"} & used:
                name += "_"
            used |= {name, f"B_{name}", f"D_{name}"}
            names[region.key] = name
            records.append(
                self._add_child(graph, region, name, parent, parent_region, actions, head, origin)
            )
        completion = sorted(
            owner
            for owner, regions in self.children.items()
            if any(r.terminal for r in regions)
            and any(
                src == owner and act == "noop" for src, _, act in self.region_of[owner].transitions
            )
        )
        for owner in completion:
            self.loss.append(
                LossItem(
                    "LOSS-SC-COMPLETION",
                    LossSeverity.INFO,
                    f"completion of {owner} read as the noop action, not as its regions finishing",
                    scope=owner,
                )
            )
        params = graph.metadata["model_parameters"]
        params["num_factors"] = len(records)
        for number, record in enumerate(records):
            params[f"num_hidden_states_factor{number}"] = len(record["states"])
        graph.metadata["statechart"] = {"factors": records}
        return graph

    def _factor_graph(
        self, head: dict[str, str], title: str, origin: Origin, actions: list[str]
    ) -> CIRGraph:
        region = self.root
        index = {s: i for i, s in enumerate(region.states)}
        targets: dict[tuple[int, int], list[int]] = {}
        for a_state, b_state, action in region.transitions:
            targets.setdefault((index[a_state], actions.index(action)), []).append(index[b_state])
        b, implicit = transitions_to_b(len(region.states), len(actions), targets)
        starts = set(region.initial)
        d = [1.0 / len(starts) if s in starts else 0.0 for s in region.states] if starts else None
        spec = DiscreteModelSpec(
            states=[self.descriptions.get(s, s) for s in region.states],
            b=b,
            actions=actions,
            d=d,
            factor=head.get("factor", "s"),
            action=head.get("action", "u"),
            names={"B": head.get("b", "B"), "D": head.get("d", "D")},
        )
        return build_discrete_model(
            spec,
            origin,
            metadata={
                "model_name": title,
                "terminal_states": sorted({index[s] for s in region.terminal}),
                "assumptions": {
                    "implicit_stay": implicit,
                    "nondeterministic": "uniform over targets",
                    "gating": "a child factor follows its region while the parent's previous "
                    "value is its composite state, and resets to the region's initial "
                    "states otherwise",
                },
            },
        )

    def _add_child(
        self,
        graph: CIRGraph,
        region: Region,
        name: str,
        parent: str,
        parent_region: Region,
        actions: list[str],
        head: dict[str, str],
        origin: Origin,
    ) -> dict[str, Any]:
        owner = str(region.owner)
        n, k, m = len(region.states), len(actions), len(parent_region.states)
        index = {s: i for i, s in enumerate(region.states)}
        targets: dict[tuple[int, int], list[int]] = {}
        for a_state, b_state, action in region.transitions:
            targets.setdefault((index[a_state], actions.index(action)), []).append(index[b_state])
        inside, implicit = transitions_to_b(n, k, targets)
        starts = [s for s in region.states if s in set(region.initial)]
        entry = starts or region.states[:1]
        reset = [1.0 / len(entry) if s in entry else 0.0 for s in region.states]
        active = parent_region.states.index(owner)
        b = [
            [
                [[inside[i][j][a] if p == active else reset[i] for p in range(m)] for a in range(k)]
                for j in range(n)
            ]
            for i in range(n)
        ]
        order = 1 + max((int(x.get("order", -1)) for x in graph.nodes.values()), default=-1)
        b_name, d_name = f"B_{name}", f"D_{name}"
        labels = [self.descriptions.get(s, s) for s in region.states]
        nodes = [
            Node(
                f"d:{b_name}",
                NodeKind.DISTRIBUTION,
                origin,
                {
                    "name": b_name,
                    "family": "B",
                    "normalization": "column",
                    "shape": [n, n, k, m],
                    "values": b,
                    "orientation": GATED_B,
                    "gated_by": {"factor": parent, "value": active},
                },
            ),
            Node(
                f"d:{d_name}",
                NodeKind.DISTRIBUTION,
                origin,
                {
                    "name": d_name,
                    "family": "D",
                    "normalization": "sum",
                    "shape": [n],
                    "values": reset,
                },
            ),
            Node(
                f"v:{name}",
                NodeKind.VARIABLE,
                origin,
                {
                    "name": name,
                    "role": Role.HIDDEN_STATE.value,
                    "dimensions": [n, 1],
                    "dtype": "float",
                    "domain": {"type": "categorical", "size": n, "labels": labels},
                    "parent": {"factor": parent, "state": owner},
                },
            ),
        ]
        for offset, node in enumerate(nodes):
            node.attrs["order"] = order + offset
            graph.add_node(node)
        action = head.get("action", "u")
        wiring = [
            (f"d:{d_name}", f"v:{name}", ">", d_name, name),
            (f"v:{name}", f"d:{b_name}", "-", name, b_name),
            (f"v:{action}", f"d:{b_name}", ">", action, b_name),
            (f"v:{parent}", f"d:{b_name}", ">", parent, b_name),
        ]
        first = 1 + max(
            (e.get("connection", -1) for e in graph.edges if isinstance(e.get("connection"), int)),
            default=-1,
        )
        for number, (tail, tip, op, tail_name, tip_name) in enumerate(wiring, start=first):
            graph.add_edge(
                Edge(
                    tail,
                    tip,
                    EdgeKind.DEPENDS_ON,
                    origin,
                    {
                        "gnn_op": op,
                        "directed": op == ">",
                        "connection": number,
                        "group_sources": [tail_name],
                        "group_targets": [tip_name],
                        "position": 0,
                    },
                )
            )
        if not starts:
            graph.metadata["assumptions"].setdefault("entry_without_initial", []).append(name)
        return {
            "factor": name,
            "parent": parent,
            "parent_state": owner,
            "parent_index": active,
            "region": region.index,
            "states": list(region.states),
            "b": b_name,
            "d": d_name,
            "terminal": sorted({index[s] for s in region.terminal}),
            "implicit_stay": implicit,
        }


# Backwards-compatible name: the flat reader every state-diagram connector used.
ParsedStates = Statechart
