"""Build GNN-shaped CIR for discrete models from structural sources.

Several connectors (state diagrams, PlantUML, BPMN profiles) end in the same
place: one categorical hidden-state factor, an optional action factor, an
optional observation modality, and B/D (and possibly A/C) tensors wired with
GNN connections. :func:`build_discrete_model` is that one place; it records the
conventions used (uniform over nondeterministic targets, implicit stay) in
``metadata.assumptions`` so no connector re-implements them differently.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from gnn_connector.cir.graph import CIRGraph, Edge, EdgeKind, Node, NodeKind, Origin, Role
from gnn_connector.cir.validate import UNSPECIFIED

CANONICAL_B = ["next_state", "previous_state", "action"]


def transitions_to_b(
    n: int,
    k: int,
    targets: Mapping[tuple[int, int], Sequence[int]],
    *,
    stay_when_missing: bool = True,
) -> tuple[list[list[list[float]]], int]:
    """B[next][previous][action] from (previous, action) -> next targets.

    Mass is uniform over a (previous, action)'s targets; a pair without targets
    stays in place. Returns (B, number of implicit stays).
    """
    b = [[[0.0] * k for _ in range(n)] for _ in range(n)]
    implicit = 0
    for j in range(n):
        for a in range(k):
            dest = list(dict.fromkeys(targets.get((j, a), [])))
            if not dest:
                if not stay_when_missing:
                    raise ValueError(f"state {j} has no successor under action {a}")
                dest, implicit = [j], implicit + 1
            for i in dest:
                b[i][j][a] += 1.0 / len(dest)
    return b, implicit


@dataclass
class DiscreteModelSpec:
    """A single-factor discrete model, ready to become CIR."""

    states: list[str]
    b: list[list[list[float]]]
    actions: list[str] = field(default_factory=lambda: ["noop"])
    d: list[float] | None = None
    observations: list[str] | None = None
    a: list[list[float]] | None = None
    c: list[float] | None = None
    factor: str = "s"
    action: str = "u"
    observation: str = "o"
    names: dict[str, str] = field(default_factory=lambda: {"B": "B", "D": "D", "A": "A", "C": "C"})
    descriptions: dict[str, str] = field(default_factory=dict)
    controllable: bool = True


def build_discrete_model(
    spec: DiscreteModelSpec,
    origin: Origin,
    *,
    graph: CIRGraph | None = None,
    metadata: dict[str, Any] | None = None,
) -> CIRGraph:
    """Add the model's variables, distributions and GNN connections to ``graph``."""
    out = graph if graph is not None else CIRGraph()
    n, k = len(spec.states), len(spec.actions)
    names = {"B": "B", "D": "D", "A": "A", "C": "C", **spec.names}
    order = [0]

    def add(node_id: str, kind: NodeKind, attrs: dict[str, Any]) -> None:
        desc = spec.descriptions.get(attrs["name"])
        out.add_node(
            Node(
                node_id,
                kind,
                origin,
                {**attrs, "order": order[0], **({"description": desc} if desc else {})},
            )
        )
        order[0] += 1

    def dist(key: str, family: str, norm: str, shape: list[int], values: Any) -> str:
        name = names[key]
        add(
            f"d:{name}",
            NodeKind.DISTRIBUTION,
            {
                "name": name,
                "family": family,
                "normalization": norm,
                "shape": shape,
                "values": UNSPECIFIED if values is None else values,
                **({"orientation": CANONICAL_B} if family == "B" else {}),
            },
        )
        return name

    m = len(spec.observations or [])
    if spec.observations is not None:
        dist("A", "A", "column", [m, n], spec.a)
    dist("B", "B", "column", [n, n, k], spec.b)
    if spec.observations is not None:
        dist("C", "C", "none", [m], spec.c)
    dist("D", "D", "sum", [n], spec.d)
    add(
        f"v:{spec.factor}",
        NodeKind.VARIABLE,
        {
            "name": spec.factor,
            "role": Role.HIDDEN_STATE.value,
            "dimensions": [n, 1],
            "dtype": "float",
            "domain": {"type": "categorical", "size": n, "labels": list(spec.states)},
        },
    )
    if spec.observations is not None:
        add(
            f"v:{spec.observation}",
            NodeKind.VARIABLE,
            {
                "name": spec.observation,
                "role": Role.OBSERVATION.value,
                "dimensions": [m, 1],
                "dtype": "integer",
                "domain": {"type": "categorical", "size": m, "labels": list(spec.observations)},
            },
        )
    if spec.controllable:
        add(
            f"v:{spec.action}",
            NodeKind.VARIABLE,
            {
                "name": spec.action,
                "role": Role.ACTION.value,
                "dtype": "integer",
                "domain": {"type": "categorical", "size": k, "labels": list(spec.actions)},
            },
        )
    wiring = [("d", names["D"], "v", spec.factor, ">")]
    if spec.observations is not None:
        wiring += [
            ("v", spec.factor, "d", names["A"], "-"),
            ("d", names["A"], "v", spec.observation, "-"),
            ("d", names["C"], "v", spec.observation, ">"),
        ]
    wiring.append(("v", spec.factor, "d", names["B"], "-"))
    if spec.controllable:
        wiring.append(("v", spec.action, "d", names["B"], ">"))
    first = 1 + max(
        (e.get("connection", -1) for e in out.edges if isinstance(e.get("connection"), int)),
        default=-1,
    )
    for c, (tail_kind, tail, head_kind, head, op) in enumerate(wiring, start=first):
        out.add_edge(
            Edge(
                f"{tail_kind}:{tail}",
                f"{head_kind}:{head}",
                EdgeKind.DEPENDS_ON,
                origin,
                {
                    "gnn_op": op,
                    "directed": op == ">",
                    "connection": c,
                    "group_sources": [tail],
                    "group_targets": [head],
                    "position": 0,
                },
            )
        )
    completion = []
    if spec.observations is None:
        completion.append("A: observation model (the source carries no observations)")
        completion.append("C: preferences over observations")
    elif spec.c is None:
        completion.append("C: preferences over observations")
    if spec.d is None:
        completion.append(f"{names['D']}: no initial state in the source")
    meta = {
        "gnn_section": "ActInfPOMDP",
        "model_kind": "discrete",
        "model_parameters": {
            "num_hidden_states": n,
            **({"num_obs": m} if spec.observations is not None else {}),
            "num_actions": k,
        },
        **(metadata or {}),
    }
    if completion:
        meta["completion_required"] = [*meta.get("completion_required", []), *completion]
    out.metadata.update(meta)
    return out
