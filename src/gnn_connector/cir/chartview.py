"""The hierarchical view of a statechart CIR: what statechart exporters can write.

:meth:`gnn_connector.cir.statechart.Statechart.build` maps a chart to CIR: the
top region is a categorical hidden-state factor with ``B``/``D``, every region
of a composite state a child factor gated by its parent
(``B_<f>[next, previous, action, parent]``, ``metadata.statechart.factors``).
:func:`chart_view` reads that back: one :class:`RegionView` per factor, with
the support of its transitions while its parent is in the composite state,
the support of its initial distribution and its terminal states. A model
without ``metadata.statechart`` (any single-factor GNN model) is one region:
the transition view of :mod:`gnn_connector.cir.views`.

:meth:`ChartView.comparable` is what an L1 statechart connector preserves:
sizes, supports, and where every region sits, never names. SCXML and XState
exports write this view and their imports rebuild it through the statechart
service, so the round-trip suite compares exactly what both directions keep.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from gnn_connector.cir.graph import CIRGraph
from gnn_connector.cir.statechart import action_ids
from gnn_connector.cir.views import SelectionError, transition_view
from gnn_connector.core.fidelity import Level, nested_shape
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity

NAME = re.compile(r"^[A-Za-z_][\w.-]*$")  # XML NCName subset, also a JSON key
KEY = re.compile(r"^[A-Za-z_][\w-]*$")  # no "." (a path delimiter in XState)
EVENT = re.compile(r"^[A-Za-z_][\w-]*(?:\.[\w-]+)*$")  # dot-separated event tokens


@dataclass
class RegionView:
    """One factor of the chart: the top region or one region of a composite state."""

    factor: str
    labels: list[str]
    transitions: list[tuple[int, int, int]]  # (previous, next, action), support only
    initial: list[int] | None  # support of D; None when D is absent or unspecified
    terminal: list[int]
    parent: int | None = None  # index of the parent region in ChartView.regions
    parent_state: int | None = None  # the composite state's index in the parent region
    region: int = 0  # region number within a parallel state
    names: list[str] = field(default_factory=list)  # state names recorded by the service
    region_id: str | None = None  # the region's own name (SCXML/XState parallel children)

    @property
    def n_states(self) -> int:
        return len(self.labels)

    def comparable(self) -> dict[str, Any]:
        return {
            "n_states": self.n_states,
            "transitions": [list(t) for t in sorted(self.transitions)],
            "initial": None if self.initial is None else sorted(self.initial),
            "terminal": sorted(self.terminal),
            "parent": self.parent,
            "parent_state": self.parent_state,
            "region": self.region,
        }

    def targets(self) -> dict[tuple[int, int], list[int]]:
        """(previous, action) -> next states, in index order."""
        out: dict[tuple[int, int], list[int]] = {}
        for j, i, a in sorted(self.transitions):
            out.setdefault((j, a), []).append(i)
        return out


@dataclass
class ChartView:
    regions: list[RegionView]
    actions: list[str]  # action identifiers (labels when they are safe names)
    action_labels: list[str] | None
    action_variable: str | None
    shown: set[str]  # node ids the view covers
    b_name: str = "B"  # the top factor's tensors
    d_name: str | None = "D"

    @property
    def top(self) -> RegionView:
        return self.regions[0]

    def children(self, region: int, state: int) -> list[int]:
        """Indices of the regions of composite state ``state`` of ``region``, in order."""
        found = [
            k for k, r in enumerate(self.regions) if r.parent == region and r.parent_state == state
        ]
        return sorted(found, key=lambda k: self.regions[k].region)

    def comparable(self) -> dict[str, Any]:
        return {
            "n_actions": len(self.actions),
            "regions": [r.comparable() for r in self.regions],
        }

    @property
    def hierarchical(self) -> bool:
        return len(self.regions) > 1

    def event_names(self) -> list[str]:
        """Action labels as event names when they are dotted tokens, distinct, and no one is a
        token prefix of another (SCXML and XState match event descriptors by prefix)."""
        labels = self.action_labels or []
        if (
            labels
            and len(set(labels)) == len(labels)
            and all(EVENT.match(x) for x in labels)
            and not any(b.startswith(a + ".") for a in labels for b in labels)
        ):
            return list(labels)
        return list(self.actions)


def _labels(graph: CIRGraph, factor: str, n: int) -> list[str]:
    node = graph.nodes.get(f"v:{factor}")
    labels = (node.get("domain") or {}).get("labels") if node is not None else None
    if isinstance(labels, list) and len(labels) == n:
        return [str(x) for x in labels]
    return [f"{factor}_{i}" for i in range(n)]


def _child(
    graph: CIRGraph, record: dict[str, Any], parent: int, n_actions: int, m: int
) -> RegionView | None:
    """A gated child factor from its ``metadata.statechart.factors`` record."""
    b = graph.nodes.get(f"d:{record.get('b')}")
    d = graph.nodes.get(f"d:{record.get('d')}")
    states = record.get("states")
    active = record.get("parent_index")
    if b is None or not isinstance(states, list) or not isinstance(active, int):
        return None
    values = b.get("values")
    n = len(states)
    if not isinstance(values, list) or nested_shape(values) != [n, n, n_actions, m]:
        return None
    transitions = [
        (j, i, a)
        for i in range(n)
        for j in range(n)
        for a in range(n_actions)
        if float(values[i][j][a][active]) > 0.0
    ]
    reset = d.get("values") if d is not None else None
    initial = (
        [i for i, p in enumerate(reset) if float(p) > 0.0]
        if isinstance(reset, list) and len(reset) == n
        else None
    )
    return RegionView(
        factor=str(record["factor"]),
        labels=_labels(graph, str(record["factor"]), n),
        transitions=transitions,
        initial=initial,
        terminal=[int(t) for t in record.get("terminal", [])],
        parent=parent,
        parent_state=active,
        region=int(record.get("region", 0)),
        names=[str(s) for s in states],
        region_id=record.get("region_id"),
    )


def chart_view(graph: CIRGraph, factor: str | None = None) -> ChartView:
    """The top factor's transition view plus every gated child factor below it.

    Raises :class:`SelectionError` when the graph has no categorical
    hidden-state factor with a matching ``B`` (continuous models).
    """
    view = transition_view(graph, factor)
    top = RegionView(
        factor=view.factor,
        labels=list(view.state_labels)
        if view.state_labels
        else _labels(graph, view.factor, view.n_states),
        transitions=[(j, i, a) for j, i, a in view.transitions],
        initial=None if view.initial is None else list(view.initial),
        terminal=list(view.terminal),
    )
    records = (graph.metadata.get("statechart") or {}).get("factors") or []
    if records and isinstance(records[0], dict) and records[0].get("factor") == view.factor:
        top.names = [str(s) for s in records[0].get("states", [])]
    regions = [top]
    shown = {f"v:{view.factor}", f"d:{view.b_name}"}
    if view.d_name:
        shown.add(f"d:{view.d_name}")
    index = {view.factor: 0}
    for record in records[1:] if regions[0].names else []:
        if not isinstance(record, dict) or record.get("parent") not in index:
            continue
        parent = index[str(record["parent"])]
        child = _child(graph, record, parent, view.n_actions, regions[parent].n_states)
        if child is None:
            continue
        index[child.factor] = len(regions)
        regions.append(child)
        shown |= {f"v:{child.factor}", f"d:{record['b']}", f"d:{record['d']}"}
    action_node = next(
        (
            n
            for n in graph.variables()
            if n.get("role") == "action"
            and len((n.get("domain") or {}).get("labels") or []) == view.n_actions
        ),
        None,
    )
    if action_node is not None:
        shown.add(action_node.id)
    return ChartView(
        regions=regions,
        actions=action_ids(view),
        action_labels=list(view.action_labels) if view.action_labels else None,
        action_variable=str(action_node.get("name")) if action_node is not None else None,
        shown=shown,
        b_name=view.b_name,
        d_name=view.d_name,
    )


def projection(graph: CIRGraph) -> dict[str, Any]:
    """The L1 view statechart connectors claim; an error entry when there is none."""
    try:
        return chart_view(graph).comparable()
    except SelectionError as exc:
        return {"error": str(exc)}


def export_loss(graph: CIRGraph, view: ChartView, connector: str) -> LossReport:
    """Probabilities reduced to support; nodes outside the chart (recoverable by sidecar)."""
    loss = LossReport(connector, "export", Level.L1)
    loss.add(
        LossItem(
            "LOSS-PROBABILITIES-DROPPED",
            LossSeverity.INFO,
            "transition and initial probabilities reduced to their support",
            scope=",".join(sorted(n for n in view.shown if n.startswith("d:"))),
            recoverable_via="sidecar",
        )
    )
    others = sorted(set(graph.nodes) - view.shown)
    if others:
        loss.add(
            LossItem(
                "LOSS-NOT-IN-VIEW",
                LossSeverity.INFO,
                f"{len(others)} node(s) outside the statechart view",
                scope=",".join(others),
                recoverable_via="sidecar",
            )
        )
    return loss


class Names:
    """Document-wide unique identifiers: a label when it is a safe name, else a fallback."""

    def __init__(self, reserved: set[str] | None = None, pattern: re.Pattern[str] = NAME) -> None:
        self.used: set[str] = set(reserved or ())
        self.pattern = pattern

    def take(self, *candidates: str) -> str:
        for candidate in candidates:
            if candidate and self.pattern.match(candidate) and candidate not in self.used:
                self.used.add(candidate)
                return candidate
        stem = next((c for c in candidates if c and self.pattern.match(c)), "S")
        number = 1
        while f"{stem}_{number}" in self.used:
            number += 1
        self.used.add(f"{stem}_{number}")
        return f"{stem}_{number}"


def state_names(view: ChartView, pattern: re.Pattern[str] = NAME) -> list[list[str]]:
    """Per region, a document-wide unique identifier for every state."""
    names = Names(pattern=pattern)
    out = []
    for region in view.regions:
        ids = []
        for i, label in enumerate(region.labels):
            recorded = region.names[i] if i < len(region.names) else ""
            ids.append(names.take(label, recorded, f"{region.factor}_{i}"))
        out.append(ids)
    return out


def region_names(
    view: ChartView, states: list[list[str]], pattern: re.Pattern[str] = NAME
) -> dict[int, str]:
    """Identifiers for the regions of parallel states (their SCXML/XState wrapper states)."""
    names = Names({s for region in states for s in region}, pattern)
    out: dict[int, str] = {}
    for k, region in enumerate(view.regions[1:], start=1):
        if region.parent is None or region.parent_state is None:
            continue
        siblings = view.children(region.parent, region.parent_state)
        if len(siblings) < 2:
            continue
        owner = states[region.parent][region.parent_state]
        out[k] = names.take(region.region_id or "", f"{owner}_region{region.region + 1}")
    return out
