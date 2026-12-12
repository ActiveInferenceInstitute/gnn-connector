"""Task designs as GNN-shaped task models (``psychopy.experiment``, ``jspsych.timeline``).

A task design gives a generative process its *spaces* before any data exists:
the phases a trial moves through, the responses a participant can make and the
stimulus values they can see. :func:`build_task_model` turns a
:class:`TaskDesign` into CIR the same way for every experiment builder:

* hidden-state factor ``phase``: the design's phases (routines, trials), with
  ``B`` the support of the flow (uniform over a phase's successors: a loop's
  last phase repeats the loop or leaves it) and ``D`` on the first phase; the
  phases the design can end in are terminal (ending is staying);
* one action variable per response (``u_<name>``), its values the allowed
  responses;
* one observation variable per stimulus condition (``o_<name>``), its values
  the condition's values in order of first appearance.

Responses do not choose the next phase in these designs (only code could), so
``B`` has one trivial action; the action variables are the control factors a
model of the task completes. How phases and conditions generate observations
(``A``), preferences (``C``) and how responses change outcomes are left to
the modeller (``completion_required``).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from gnn_connector.cir.builders import DiscreteModelSpec, build_discrete_model, transitions_to_b
from gnn_connector.cir.graph import CIRGraph, Node, NodeKind, Origin, Role

_IDENT = re.compile(r"[^A-Za-z0-9_]+")


def identifier(text: str) -> str:
    """A GNN-safe variable suffix: letters, digits and underscores."""
    out = _IDENT.sub("_", text).strip("_")
    return out or "x"


@dataclass
class TaskDesign:
    name: str
    phases: list[str]
    successors: dict[int, list[int]]
    controls: dict[str, list[str]] = field(default_factory=dict)  # variable -> values
    modalities: dict[str, list[str]] = field(default_factory=dict)  # variable -> values
    phase_info: list[dict[str, Any]] = field(default_factory=list)
    assumptions: dict[str, Any] = field(default_factory=dict)
    source: dict[str, Any] = field(default_factory=dict)  # builder name, version, file
    final: list[int] | None = None  # phases the design can end in (default: no successors)

    @property
    def terminal(self) -> list[int]:
        if self.final is not None:
            return sorted(set(self.final))
        return [i for i in range(len(self.phases)) if not self.successors.get(i)]


def build_task_model(design: TaskDesign, origin: Origin) -> CIRGraph:
    n = len(design.phases)
    targets = {(j, 0): list(dict.fromkeys(design.successors.get(j, []))) for j in range(n)}
    for j in design.terminal:  # ending is staying: a final phase inside a loop may also stay
        if targets[(j, 0)] and j not in targets[(j, 0)]:
            targets[(j, 0)].append(j)
    b, _ = transitions_to_b(n, 1, targets)
    spec = DiscreteModelSpec(
        states=list(design.phases),
        b=b,
        actions=["none"],
        d=[1.0 if i == 0 else 0.0 for i in range(n)],
        factor="phase",
        controllable=False,
        descriptions={
            "phase": f"phase of the {design.source.get('builder', 'task')} design",
            "B": "flow of the design: uniform over a phase's successors; terminal phases stay",
            "D": "the design starts in its first phase",
        },
    )
    graph = CIRGraph()
    build_discrete_model(
        spec,
        origin,
        graph=graph,
        metadata={
            "model_name": design.name,
            "terminal_states": design.terminal,
            "assumptions": {
                "phases": "one hidden state per phase of the design",
                "transitions": "uniform over a phase's successors; loop counts are not modeled",
                "responses": "responses do not choose the next phase",
                **design.assumptions,
            },
            "task": {**design.source, "phases": design.phase_info},
        },
    )
    order = len(graph.nodes)
    for role, block in ((Role.ACTION, design.controls), (Role.OBSERVATION, design.modalities)):
        for name, values in block.items():
            graph.add_node(
                Node(
                    f"v:{name}",
                    NodeKind.VARIABLE,
                    origin,
                    {
                        "name": name,
                        "role": role.value,
                        "order": order,
                        "dimensions": [len(values), 1],
                        "dtype": "integer",
                        "domain": {"type": "categorical", "size": len(values), "labels": values},
                    },
                )
            )
            order += 1
    completion = [
        "A: how phases and stimulus conditions generate each observation variable",
        "how responses (the action variables) change outcomes",
    ]
    graph.metadata["completion_required"] = [
        *[c for c in graph.metadata.get("completion_required", []) if not c.startswith("A:")],
        *completion,
    ]
    graph.metadata["model_parameters"] = {
        "num_hidden_states": n,
        **({"num_controls": [len(v) for v in design.controls.values()]} if design.controls else {}),
        **({"num_obs": [len(v) for v in design.modalities.values()]} if design.modalities else {}),
    }
    return graph


def spaces(graph: CIRGraph) -> dict[str, dict[str, list[str]]]:
    """Action and observation variables with their labels: what a design fixes."""
    out: dict[str, dict[str, list[str]]] = {"actions": {}, "observations": {}}
    for key, role in (("actions", Role.ACTION), ("observations", Role.OBSERVATION)):
        for node in graph.variables(role):
            out[key][str(node.get("name"))] = list((node.get("domain") or {}).get("labels") or [])
    return out
