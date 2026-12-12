"""BPMN-native CIR -> GNN model under a mapping profile (SPEC 22.3).

* ``bpmn.skeleton``: one token on one flow node ("marking position"); the
  declarative rules decide how each node splits the token (deterministic, by
  action, uniform, absorbing). B and D only; A and C need human completion.
* ``bpmn.reactive`` / ``bpmn.agentic``: the token semantics of
  :mod:`gnn_connector.connectors.bpmn.semantics`; fully specified A, B, C, D.
  Reactive is passive (no action factor): it explains an event log and flags
  deviations by surprise. Agentic makes exclusive splits controllable and
  prefers completion, so expected free energy can choose branches.

Both paths emit loss codes from the profile's rules and build the GNN side
with :func:`gnn_connector.cir.builders.build_discrete_model`.
"""

from __future__ import annotations

from typing import Any

from gnn_connector.cir.builders import DiscreteModelSpec, build_discrete_model
from gnn_connector.cir.graph import CIRGraph, Edge, EdgeKind, Origin
from gnn_connector.connectors.bpmn.parse import flow_nodes, successors
from gnn_connector.connectors.bpmn.semantics import profile_model
from gnn_connector.core.diagnostics import Diagnostic
from gnn_connector.core.loss import LossItem, LossSeverity
from gnn_connector.mapping.engine import Profile, apply


def build_profile_model(
    graph: CIRGraph, profile: Profile, connector: str, source_hash: str
) -> tuple[list[Diagnostic], list[LossItem]]:
    mapped = apply(profile, graph)
    loss: list[LossItem] = []
    rule_losses = {r.id: r.loss_codes for r in profile.rules}
    for emission in mapped.emissions:
        for code in rule_losses[emission.rule_id]:
            loss.append(
                LossItem(
                    code, LossSeverity.WARN, f"rule {emission.rule_id}", scope=emission.node_id
                )
            )
    params = profile.parameters
    origin = Origin(connector, source_hash, "profile")
    meta: dict[str, Any] = {
        "mapping_profile": {"name": profile.name, "version": profile.version, "hash": profile.hash},
    }
    if params.get("semantics") == "token":
        spec, semantic_loss = profile_model(
            graph,
            controllable=bool(params.get("controllable", False)),
            observation_noise=float(params.get("observation_noise", 0.0)),
            completion_preference=float(params.get("completion_preference", 0.0)),
            max_states=int(params.get("max_states", 512)),
        )
        loss.extend(semantic_loss)
        meta["assumptions"] = {
            "scheduler": "uniform over enabled steps",
            "time_step": "one activity, silent steps closed",
            "invalid_route": "uniform over the gateway's branches",
            "observation_noise": float(params.get("observation_noise", 0.0)),
        }
        build_discrete_model(spec, origin, graph=graph, metadata=meta)
        return mapped.diagnostics, loss
    spec = _marking_position_spec(graph, {e.node_id: e.payload for e in mapped.emissions}, loss)
    meta["assumptions"] = {
        "invalid_route": "uniform over the gateway's branches",
        "dead_end": "absorbing",
    }
    build_discrete_model(spec, origin, graph=graph, metadata=meta)
    for i, label in enumerate(spec.states):
        graph.add_edge(
            Edge(
                f"bpmn:{label}",
                "v:marking",
                EdgeKind.MAPS_TO,
                origin,
                {"value": i, "derived": True},
            )
        )
    return mapped.diagnostics, loss


def _marking_position_spec(
    graph: CIRGraph, emitted: dict[str, dict[str, object]], loss: list[LossItem]
) -> DiscreteModelSpec:
    positions = [n for n in flow_nodes(graph) if emitted.get(n.id, {}).get("marking")]
    index = {n.id: i for i, n in enumerate(positions)}
    n = len(positions)
    k = max(
        [
            1,
            *(
                int(str(emitted[p.id].get("branches") or 0))
                for p in positions
                if emitted[p.id].get("split") == "by_action"
            ),
        ]
    )
    b = [[[0.0] * k for _ in range(n)] for _ in range(n)]
    for j, node in enumerate(positions):
        payload = emitted[node.id]
        targets = [index[t] for t in successors(graph, node.id) if t in index]
        for a in range(k):
            if payload.get("absorbing") or not targets:
                dest = [j]
            elif payload.get("split") == "by_action" and a < len(targets):
                dest = [targets[a]]
            else:
                dest = targets
            for i in dest:
                b[i][j][a] += 1.0 / len(dest)
        if payload.get("split") == "deterministic" and len(targets) > 1:
            loss.append(
                LossItem(
                    "LOSS-BPMN-IMPLICIT-SPLIT",
                    LossSeverity.WARN,
                    "uncontrolled multiple outgoing flows read as uniform",
                    scope=node.id,
                )
            )
    initial = [index[p.id] for p in positions if emitted[p.id].get("initial")]
    return DiscreteModelSpec(
        states=[str(p.get("bpmn_id")) for p in positions],
        b=b,
        actions=[f"route_{a}" for a in range(k)],
        d=[1.0 / len(initial) if i in initial else 0.0 for i in range(n)] if initial else None,
        factor="marking",
        action="route",
        descriptions={
            "B": "token moves along sequence flows; route selects exclusive branches",
            "D": "token starts on the start event(s)",
            "marking": "flow node holding the token",
            "route": "branch chosen at exclusive gateways",
        },
    )
