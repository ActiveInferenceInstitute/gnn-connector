"""Read-only views over a CIR graph shared by several connectors.

A *transition view* is the support of one categorical hidden-state factor's B
tensor (plus the support of its D): what state diagrams, PlantUML and BPMN
processes can show. Selecting the factor is deterministic so export, import
and round-trip projections agree.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from gnn_connector.cir.graph import CIRGraph, Node, NodeKind, Role
from gnn_connector.core.fidelity import nested_shape


class SelectionError(ValueError):
    """No categorical hidden-state factor with a matching B tensor."""


def _suffix(name: str) -> str:
    return name.split("_", 1)[1] if "_" in name else ""


def categorical_factors(graph: CIRGraph) -> list[Node]:
    return [
        n
        for n in graph.variables(Role.HIDDEN_STATE)
        if (n.get("domain") or {}).get("type") == "categorical"
        and isinstance((n.get("domain") or {}).get("size"), int)
    ]


def select_factor(graph: CIRGraph, factor: str | None = None) -> tuple[Node, Node, Node | None]:
    """(hidden-state factor, its B, its D). Prefers name-suffix matches (``s_loc``/``B_loc``)."""
    factors = categorical_factors(graph)
    if factor:
        factors = [n for n in factors if n.get("name") == factor]
    b_family = [  # (next, previous[, action]); gated statechart tensors have a fourth axis
        n
        for n in graph.distributions()
        if n.get("family") == "B"
        and isinstance(n.get("values"), list)
        and len(n.get("shape") or nested_shape(n.get("values"))) <= 3
    ]
    for node in factors:
        if node.get("parent") is not None:
            continue  # a gated statechart factor: its B has a parent axis (cir.statechart)
        size = node.get("domain")["size"]
        fits = [
            b
            for b in b_family
            if (b.get("shape") or nested_shape(b.get("values")))[:2] == [size, size]
        ]
        named = [b for b in fits if _suffix(str(b.get("name"))) == _suffix(str(node.get("name")))]
        chosen = named[0] if named else (fits[0] if len(fits) == 1 else None)
        if chosen is None:
            continue
        d_name = "D" + str(chosen.get("name"))[1:]
        d_nodes = [d for d in graph.distributions() if d.get("name") == d_name]
        return node, chosen, d_nodes[0] if d_nodes else None
    raise SelectionError("no categorical hidden-state factor with a matching B tensor")


@dataclass(frozen=True)
class TransitionView:
    factor: str
    b_name: str
    d_name: str | None
    n_states: int
    n_actions: int
    transitions: tuple[tuple[int, int, int], ...]  # (previous, next, action) with B > 0
    initial: tuple[int, ...] | None  # support of D, None when D is absent or unspecified
    terminal: tuple[int, ...]
    state_labels: tuple[str, ...] | None
    action_labels: tuple[str, ...] | None

    def comparable(self) -> dict[str, Any]:
        """What an L1 transition view preserves: sizes and supports, not names."""
        return {
            "n_states": self.n_states,
            "n_actions": self.n_actions,
            "transitions": [list(t) for t in self.transitions],
            "initial": list(self.initial) if self.initial is not None else None,
            "terminal": list(self.terminal),
        }

    def successors(self) -> dict[int, dict[int, list[int]]]:
        """previous -> next -> actions."""
        out: dict[int, dict[int, list[int]]] = {}
        for j, i, a in self.transitions:
            out.setdefault(j, {}).setdefault(i, []).append(a)
        return out


def transition_view(graph: CIRGraph, factor: str | None = None) -> TransitionView:
    state, b, d = select_factor(graph, factor)
    values = b.get("values")
    n = int(state.get("domain")["size"])
    shape = nested_shape(values)
    k = shape[2] if len(shape) == 3 else 1
    transitions = tuple(
        sorted(
            (j, i, a)
            for i in range(n)
            for j in range(n)
            for a in range(k)
            if float(values[i][j][a] if len(shape) == 3 else values[i][j]) > 0.0
        )
    )
    initial = (
        tuple(sorted(i for i, p in enumerate(d.get("values")) if float(p) > 0))
        if d is not None and isinstance(d.get("values"), list)
        else None
    )
    labels = (state.get("domain") or {}).get("labels")
    actions = next(
        (
            tuple(str(x) for x in (a.get("domain") or {}).get("labels") or [])
            for a in graph.variables(Role.ACTION)
            if len((a.get("domain") or {}).get("labels") or []) == k
        ),
        None,
    )
    return TransitionView(
        factor=str(state.get("name")),
        b_name=str(b.get("name")),
        d_name=str(d.get("name")) if d is not None else None,
        n_states=n,
        n_actions=k,
        transitions=transitions,
        initial=initial,
        terminal=tuple(sorted(graph.metadata.get("terminal_states", []))),
        state_labels=tuple(str(x) for x in labels) if labels and len(labels) == n else None,
        action_labels=actions,
    )


def action_variable(graph: CIRGraph) -> Node | None:
    actions = graph.variables(Role.ACTION)
    return actions[0] if actions else None


def has_kind(graph: CIRGraph, *kinds: NodeKind) -> bool:
    return any(n.kind in kinds for n in graph.nodes.values())
