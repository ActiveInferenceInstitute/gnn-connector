"""PNML place/transition nets as data, as CIR and as :mod:`cir.petri` nets.

CIR convention (``pnml.petri``):

* a place is a ``Resource`` node ``pnml:<id>`` with ``variant: place``,
  ``pnml_id``, optional ``name`` and ``initial_marking`` (tokens);
* a transition is a ``Process`` node ``pnml:<id>`` with ``variant: transition``,
  ``pnml_id``, optional ``name`` and ``silent`` (no name, a ``tau`` name, or
  marked invisible by ProM's ``$invisible$`` tool-specific attribute);
* an arc is a ``flows_to`` edge with ``pnml_id`` and ``weight``;
* ``metadata.pnml`` keeps the net id and type, ``model_name`` the net name.

As a :class:`cir.petri.PetriNet`, labeled transitions are observable, silent
ones are closed over, and a marking is final when every token sits on a sink
place (a place without outgoing arcs).

A GNN model with no net of its own is drawn as a *state machine net* from its
transition view (:func:`derive_net`): one place per state, one transition per
nonzero ``B[next, previous, action]``, one token on the initial state (or a
start place with a silent choice when D supports several states).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from gnn_connector.cir.graph import CIRGraph, Edge, EdgeKind, Node, NodeKind, Origin
from gnn_connector.cir.petri import PetriNet, Step, Terms
from gnn_connector.cir.statechart import action_ids, state_ids
from gnn_connector.cir.views import transition_view

PTNET = "http://www.pnml.org/version-2009/grammar/ptnet"
PNML_TERMS = Terms(place="place", system="net", loss_prefix="LOSS-PNML")
_SILENT = re.compile(r"^(tau|τ)(\d*|[\s_.:-].*)$", re.IGNORECASE)  # tau, tau_1, "tau split"


def is_silent_name(name: str | None) -> bool:
    return not name or not name.strip() or bool(_SILENT.match(name.strip()))


@dataclass
class Place:
    id: str
    name: str | None = None
    initial: int = 0


@dataclass
class Transition:
    id: str
    name: str | None = None
    silent: bool = False


@dataclass
class Arc:
    id: str
    source: str
    target: str
    weight: int = 1


@dataclass
class PnmlNet:
    id: str = "net1"
    name: str | None = None
    type: str | None = PTNET
    places: list[Place] = field(default_factory=list)
    transitions: list[Transition] = field(default_factory=list)
    arcs: list[Arc] = field(default_factory=list)

    def structure(self) -> dict[str, Any]:
        """The L1 round-trip view: places, transitions and weighted arcs by id."""
        return {
            "places": sorted([p.id, p.name or "", p.initial] for p in self.places),
            "transitions": sorted([t.id, t.name or "", t.silent] for t in self.transitions),
            "arcs": sorted([a.source, a.target, a.weight] for a in self.arcs),
        }

    def petri(self) -> PetriNet:
        index = {p.id: i for i, p in enumerate(self.places)}
        steps = []
        for t in self.transitions:
            consume = tuple(
                index[a.source] for a in self.arcs if a.target == t.id for _ in range(a.weight)
            )
            produce = tuple(
                index[a.target] for a in self.arcs if a.source == t.id for _ in range(a.weight)
            )
            label = None if t.silent else (t.name or t.id)
            steps.append(Step(t.id, consume, (produce,), label, False))
        sources = {a.source for a in self.arcs}
        sinks = frozenset(i for i, p in enumerate(self.places) if p.id not in sources)
        return PetriNet(
            [p.id for p in self.places],
            tuple(p.initial for p in self.places),
            steps,
            final_places=sinks,
            terms=PNML_TERMS,
        )

    def to_cir(self, graph: CIRGraph, origin: Origin) -> CIRGraph:
        """Add this net's places, transitions and arcs to ``graph``."""
        order = 0
        for place in self.places:
            attrs: dict[str, Any] = {
                "pnml_id": place.id,
                "variant": "place",
                "initial_marking": place.initial,
                "order": order,
            }
            if place.name is not None:
                attrs["name"] = place.name
            graph.add_node(Node(f"pnml:{place.id}", NodeKind.RESOURCE, origin, attrs))
            order += 1
        for transition in self.transitions:
            attrs = {
                "pnml_id": transition.id,
                "variant": "transition",
                "silent": transition.silent,
                "order": order,
            }
            if transition.name is not None:
                attrs["name"] = transition.name
            graph.add_node(Node(f"pnml:{transition.id}", NodeKind.PROCESS, origin, attrs))
            order += 1
        for position, arc in enumerate(self.arcs):
            graph.add_edge(
                Edge(
                    f"pnml:{arc.source}",
                    f"pnml:{arc.target}",
                    EdgeKind.FLOWS_TO,
                    origin,
                    {"pnml_id": arc.id, "weight": arc.weight, "order": position},
                )
            )
        graph.metadata["pnml"] = {"net_id": self.id, "net_type": self.type}
        return graph


def _net_nodes(graph: CIRGraph, variant: str) -> list[Node]:
    return sorted(
        (n for n in graph.nodes.values() if n.get("pnml_id") and n.get("variant") == variant),
        key=lambda n: (n.get("order", 0), n.id),
    )


def has_net(graph: CIRGraph) -> bool:
    return bool(_net_nodes(graph, "place") or _net_nodes(graph, "transition"))


def net_from_cir(graph: CIRGraph) -> PnmlNet:
    """The net a ``pnml.petri`` import put into CIR."""
    meta = graph.metadata.get("pnml") or {}
    pid = {n.id: str(n.get("pnml_id")) for n in graph.nodes.values() if n.get("pnml_id")}
    arcs = sorted(
        (e for e in graph.edges_of(EdgeKind.FLOWS_TO) if e.source in pid and e.target in pid),
        key=lambda e: (e.get("order", 0), str(e.get("pnml_id"))),
    )
    return PnmlNet(
        id=str(meta.get("net_id") or "net1"),
        name=graph.metadata.get("model_name"),
        type=meta.get("net_type", PTNET),
        places=[
            Place(str(n.get("pnml_id")), n.get("name"), int(n.get("initial_marking") or 0))
            for n in _net_nodes(graph, "place")
        ],
        transitions=[
            Transition(str(n.get("pnml_id")), n.get("name"), bool(n.get("silent")))
            for n in _net_nodes(graph, "transition")
        ],
        arcs=[
            Arc(
                str(e.get("pnml_id") or f"arc{i + 1}"),
                pid[e.source],
                pid[e.target],
                int(e.get("weight") or 1),
            )
            for i, e in enumerate(arcs)
        ],
    )


def _unique(candidate: str, used: set[str]) -> str:
    while candidate in used:
        candidate = "_" + candidate
    used.add(candidate)
    return candidate


def derive_net(graph: CIRGraph, factor: str | None = None) -> PnmlNet:
    """A GNN model's transition view as a state machine net (raises ``SelectionError``)."""
    view = transition_view(graph, factor)
    ids, actions = state_ids(view), action_ids(view)
    used = set(ids)
    labels = view.state_labels
    named_actions = view.action_labels is not None or view.n_actions > 1
    initial = list(view.initial) if view.initial else list(range(view.n_states))
    places = [
        Place(ids[i], labels[i] if labels else f"state {i}", int(initial == [i]))
        for i in range(view.n_states)
    ]
    transitions: list[Transition] = []
    arcs: list[Arc] = []

    def arc(source: str, target: str) -> None:
        arcs.append(Arc(_unique(f"arc{len(arcs) + 1}", used), source, target))

    if len(initial) > 1:
        start = _unique("start", used)
        places.insert(0, Place(start, "start", 1))
        for i in initial:
            tid = _unique(f"init_{ids[i]}", used)
            transitions.append(Transition(tid, None, True))
            arc(start, tid)
            arc(tid, ids[i])
    for j, i, a in view.transitions:
        tid = _unique(f"t_{ids[j]}_{ids[i]}_{actions[a]}", used)
        transitions.append(Transition(tid, actions[a] if named_actions else ids[i], False))
        arc(ids[j], tid)
        arc(tid, ids[i])
    return PnmlNet(
        name=graph.metadata.get("model_name"), places=places, transitions=transitions, arcs=arcs
    )


def native_net(graph: CIRGraph, factor: str | None = None) -> PnmlNet:
    """The CIR's own net if it has one, else its state machine net."""
    return net_from_cir(graph) if has_net(graph) else derive_net(graph, factor)
