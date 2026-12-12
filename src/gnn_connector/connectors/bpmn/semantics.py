"""BPMN execution semantics as a labeled workflow net (SPEC 22.3 reactive/agentic profiles).

The ``bpmn.skeleton`` profile puts one token on one flow node, which cannot
represent concurrency. The reactive and agentic profiles instead use the
standard token semantics of BPMN as a Petri net:

* places are sequence flows; the start event puts a token on its outgoing flows;
* an activity (task, call activity, collapsed sub-process) consumes a token
  from any one incoming flow (XOR-join) and produces on all outgoing flows
  (uncontrolled AND-split); it is the only *observable* step, labeled with
  the activity name;
* exclusive, event-based, complex and inclusive gateways are XOR: one incoming
  token, one outgoing branch (inclusive is approximated and reported);
* parallel gateways consume one token per incoming flow and produce one per
  outgoing flow; events other than start and end pass tokens through silently;
  an end event consumes a token.

The reachability itself (silent closure, limits, the discrete model) is the
generic labeled Petri-net service :mod:`gnn_connector.cir.petri`; this module
only builds the net from BPMN. A *time step* is one observable activity,
preceded by any number of silent steps. Hidden states are (marking, last
activity) pairs of the reachability graph; ``A`` reads the last activity
(with optional noise), ``B`` gives the probability of the next (marking,
activity) under a uniform scheduler over enabled steps. In the agentic
profile, the action chooses the branch at an exclusive split (``route_i``
takes the i-th outgoing flow; an out-of-range route is uniform).
Interleavings of parallel branches are therefore exact.
"""

from __future__ import annotations

from gnn_connector.cir.builders import DiscreteModelSpec
from gnn_connector.cir.graph import CIRGraph, EdgeKind, Node
from gnn_connector.cir.petri import (
    END_LABEL,
    Marking,
    PetriError,
    PetriNet,
    Reachability,
    State,
    Step,
    Terms,
    model_spec,
    state_label,
)
from gnn_connector.cir.petri import fire as _fire
from gnn_connector.cir.petri import reachability as _reachability
from gnn_connector.connectors.bpmn.parse import flow_nodes
from gnn_connector.core.loss import LossItem, LossSeverity

__all__ = [
    "END_LABEL",
    "Marking",
    "Reachability",
    "SemanticsError",
    "State",
    "Step",
    "WorkflowNet",
    "_fire",
    "profile_model",
    "reachability",
    "state_label",
    "workflow_net",
]

ACTIVITIES = frozenset({"task", "call", "subprocess"})
XOR_GATEWAYS = frozenset({"exclusive", "event", "complex", "inclusive"})
BPMN_TERMS = Terms(place="flow", system="process", loss_prefix="LOSS-BPMN")

# Backwards-compatible names: these lived here before cir.petri existed.
SemanticsError = PetriError
WorkflowNet = PetriNet


def workflow_net(graph: CIRGraph) -> PetriNet:
    nodes = flow_nodes(graph)
    ids = {n.id for n in nodes}
    flows = [e for e in graph.edges_of(EdgeKind.FLOWS_TO) if e.source in ids and e.target in ids]
    flows.sort(key=lambda e: (e.get("order", 0), str(e.get("bpmn_id"))))
    place = {id(e): i for i, e in enumerate(flows)}
    incoming: dict[str, list[int]] = {n.id: [] for n in nodes}
    outgoing: dict[str, list[int]] = {n.id: [] for n in nodes}
    for e in flows:
        outgoing[e.source].append(place[id(e)])
        incoming[e.target].append(place[id(e)])
    initial = [0] * len(flows)
    steps: list[Step] = []
    loss: list[LossItem] = []
    for node in nodes:
        variant = str(node.get("variant"))
        ins, outs = tuple(incoming[node.id]), tuple(outgoing[node.id])
        if variant == "start":
            for p in outs:
                initial[p] += 1
            continue
        if variant == "parallel":
            if ins:
                steps.append(Step(node.id, ins, (outs,), None, False))
            continue
        if variant in XOR_GATEWAYS:
            if variant == "inclusive":
                loss.append(
                    LossItem(
                        "LOSS-BPMN-INCLUSIVE-APPROX",
                        LossSeverity.WARN,
                        "inclusive gateway read as exclusive",
                        scope=node.id,
                    )
                )
            for p in ins:
                branches = tuple((q,) for q in outs) or ((),)
                steps.append(Step(node.id, (p,), branches, None, len(outs) > 1))
            continue
        if variant == "boundary" and not ins:
            loss.append(
                LossItem(
                    "LOSS-BPMN-BOUNDARY-IGNORED",
                    LossSeverity.WARN,
                    "boundary events are not part of the token semantics",
                    scope=node.id,
                )
            )
            continue
        label = _label(node) if variant in ACTIVITIES else None
        for p in ins or ():
            steps.append(Step(node.id, (p,), (outs,), label, False))
    return PetriNet(
        [str(e.get("bpmn_id")) for e in flows], tuple(initial), steps, loss, terms=BPMN_TERMS
    )


def _label(node: Node) -> str:
    return str(node.get("name") or node.get("bpmn_id"))


def reachability(
    net: PetriNet, *, controllable: bool, max_states: int = 512, max_tokens: int = 3
) -> Reachability:
    """Labeled reachability graph with silent closure (:func:`cir.petri.reachability`)."""
    return _reachability(
        net, controllable=controllable, max_states=max_states, max_tokens=max_tokens
    )


def profile_model(
    graph: CIRGraph,
    *,
    controllable: bool,
    observation_noise: float = 0.0,
    completion_preference: float = 0.0,
    max_states: int = 512,
) -> tuple[DiscreteModelSpec, list[LossItem]]:
    """A fully specified single-factor model (A, B, C, D) from the process semantics."""
    net = workflow_net(graph)
    reach = reachability(net, controllable=controllable, max_states=max_states)
    spec = model_spec(
        net,
        reach,
        controllable=controllable,
        observation_noise=observation_noise,
        completion_preference=completion_preference,
        descriptions={
            "marking": "token marking of the workflow net after the last activity",
            "activity": "completed activity (event-log label)",
            "route": "branch chosen at exclusive splits",
            "B": "uniform scheduler over enabled steps; silent steps closed per time step",
        },
    )
    return spec, reach.loss
