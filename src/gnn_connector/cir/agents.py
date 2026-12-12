"""Multi-agent CIR convention: agent ownership of actions, observations, preferences (#144).

Uses existing CIR primitives (``NodeKind.AGENT``, ``EdgeKind.CONTROLS``,
``EdgeKind.OBSERVES``, and ``EdgeKind.DEPENDS_ON`` with ``{"relation": "prefers"}``)
plus optional ``metadata["agents"] = {"moves": "simultaneous"|"sequential", "order": [...]}``.

Single-agent models without ``Agent`` ownership edges are completely untouched
and keep their exact ``graph_id``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from gnn_connector.cir.graph import CIRGraph, Edge, EdgeKind, Node, NodeKind, Origin, Role
from gnn_connector.core.diagnostics import Diagnostic, Span, error

VALID_MOVES = ("simultaneous", "sequential")


@dataclass(frozen=True)
class AgentSpec:
    """One agent's declared ownership in a CIR graph."""

    node_id: str
    name: str
    actions: tuple[str, ...] = ()
    observations: tuple[str, ...] = ()
    preferences: tuple[str, ...] = ()
    team: str | None = None

    @property
    def is_observer_only(self) -> bool:
        return not self.actions


@dataclass(frozen=True)
class MultiAgentView:
    """Typed multi-agent view derived from a CIR graph."""

    agents: tuple[AgentSpec, ...] = ()
    moves: str = "simultaneous"
    order: tuple[str, ...] = ()
    unowned_actions: tuple[str, ...] = ()
    unowned_observations: tuple[str, ...] = ()
    unowned_preferences: tuple[str, ...] = ()

    @property
    def has_declared_agents(self) -> bool:
        return any(a.actions or a.observations or a.preferences for a in self.agents)

    def owner_of_action(self, node_id: str) -> AgentSpec | None:
        for agent in self.agents:
            if node_id in agent.actions:
                return agent
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "moves": self.moves,
            "order": list(self.order),
            "agents": [
                {
                    "node_id": a.node_id,
                    "name": a.name,
                    "team": a.team,
                    "actions": list(a.actions),
                    "observations": list(a.observations),
                    "preferences": list(a.preferences),
                }
                for a in self.agents
            ],
            "unowned_actions": list(self.unowned_actions),
            "unowned_observations": list(self.unowned_observations),
            "unowned_preferences": list(self.unowned_preferences),
        }


def _agent_nodes(graph: CIRGraph) -> list[Node]:
    return sorted(graph.nodes_of(NodeKind.AGENT), key=lambda n: n.id)


def agents_of(graph: CIRGraph) -> MultiAgentView:
    """Read multi-agent ownership from ``graph``."""
    agent_nodes = _agent_nodes(graph)
    by_id: dict[str, Node] = {n.id: n for n in agent_nodes}
    actions_map: dict[str, list[str]] = {nid: [] for nid in by_id}
    obs_map: dict[str, list[str]] = {nid: [] for nid in by_id}
    pref_map: dict[str, list[str]] = {nid: [] for nid in by_id}

    for edge in graph.edges:
        if edge.source not in by_id or edge.target not in graph.nodes:
            continue
        if edge.kind is EdgeKind.CONTROLS:
            actions_map[edge.source].append(edge.target)
        elif edge.kind is EdgeKind.OBSERVES:
            obs_map[edge.source].append(edge.target)
        elif edge.kind is EdgeKind.DEPENDS_ON and edge.get("relation") == "prefers":
            pref_map[edge.source].append(edge.target)

    raw_meta = graph.metadata.get("agents")
    meta: Mapping[str, Any] = raw_meta if isinstance(raw_meta, Mapping) else {}
    moves = str(meta.get("moves") or "simultaneous")
    raw_order = meta.get("order")
    order_names: tuple[str, ...] = (
        tuple(str(x) for x in raw_order) if isinstance(raw_order, list) else ()
    )

    specs: list[AgentSpec] = []
    for node in agent_nodes:
        name = str(node.get("name") or node.id.removeprefix("agent:"))
        team_val = node.get("team")
        specs.append(
            AgentSpec(
                node_id=node.id,
                name=name,
                actions=tuple(sorted(set(actions_map[node.id]))),
                observations=tuple(sorted(set(obs_map[node.id]))),
                preferences=tuple(sorted(set(pref_map[node.id]))),
                team=str(team_val) if team_val is not None else None,
            )
        )

    if order_names:
        rank = {name: i for i, name in enumerate(order_names)}
        specs.sort(key=lambda a: (rank.get(a.name, len(rank)), a.node_id))

    owned_actions = {nid for a in specs for nid in a.actions}
    owned_obs = {nid for a in specs for nid in a.observations}
    owned_prefs = {nid for a in specs for nid in a.preferences}

    all_actions = [n.id for n in graph.variables(Role.ACTION)]
    all_obs = [n.id for n in graph.variables(Role.OBSERVATION)]
    all_prefs = [
        n.id
        for n in graph.distributions()
        if str(n.get("family") or n.get("name") or "").startswith("C")
    ]

    return MultiAgentView(
        agents=tuple(specs),
        moves=moves,
        order=order_names or tuple(a.name for a in specs),
        unowned_actions=tuple(nid for nid in all_actions if nid not in owned_actions),
        unowned_observations=tuple(nid for nid in all_obs if nid not in owned_obs),
        unowned_preferences=tuple(nid for nid in all_prefs if nid not in owned_prefs),
    )


def assign_agents(
    graph: CIRGraph,
    assignments: Sequence[Mapping[str, Any]],
    *,
    origin: Origin | None = None,
    moves: str = "simultaneous",
    order: Sequence[str] | None = None,
) -> CIRGraph:
    """Return a copy of ``graph`` with multi-agent nodes, ownership edges, and move metadata."""
    out = graph.copy()
    edge_origin = origin or Origin("cir.agents")
    names: list[str] = []
    for spec in assignments:
        name = str(spec["name"])
        names.append(name)
        node_id = str(spec.get("node_id") or f"agent:{name}")
        if node_id not in out.nodes:
            attrs: dict[str, Any] = {"name": name}
            if spec.get("team") is not None:
                attrs["team"] = str(spec["team"])
            out.add_node(Node(node_id, NodeKind.AGENT, edge_origin, attrs))
        for target in spec.get("actions", ()):
            out.add_edge(Edge(node_id, str(target), EdgeKind.CONTROLS, edge_origin))
        for target in spec.get("observations", ()):
            out.add_edge(Edge(node_id, str(target), EdgeKind.OBSERVES, edge_origin))
        for target in spec.get("preferences", ()):
            out.add_edge(
                Edge(
                    node_id, str(target), EdgeKind.DEPENDS_ON, edge_origin, {"relation": "prefers"}
                )
            )
    out.metadata["agents"] = {
        "moves": moves,
        "order": list(order) if order is not None else names,
    }
    return out


def validate_agents(graph: CIRGraph) -> list[Diagnostic]:
    """Validate multi-agent CIR ownership and move order (GC-AGT-001..004).

    Returns an empty list on graphs that declare no multi-agent edges or ``metadata.agents``.
    """
    out: list[Diagnostic] = []
    has_agent_edges = any(
        e.kind in (EdgeKind.CONTROLS, EdgeKind.OBSERVES)
        or (e.kind is EdgeKind.DEPENDS_ON and e.get("relation") == "prefers")
        for e in graph.edges
        if e.source in graph.nodes and graph.nodes[e.source].kind is NodeKind.AGENT
    )
    raw_meta = graph.metadata.get("agents")
    if not has_agent_edges and raw_meta is None:
        return out

    # Track action controllers (each action variable controlled by at most one agent)
    controllers: dict[str, list[str]] = {}
    for edge in graph.edges:
        src = graph.nodes.get(edge.source)
        dst = graph.nodes.get(edge.target)
        if src is None or dst is None:
            continue
        if edge.kind is EdgeKind.CONTROLS:
            if src.kind is NodeKind.AGENT:
                if dst.kind is not NodeKind.VARIABLE or dst.get("role") != Role.ACTION.value:
                    out.append(
                        error(
                            "GC-AGT-001",
                            f"agent {src.id} controls {dst.id}, which is not an action variable",
                            span=Span(path=f"{edge.source}->{edge.target}"),
                        )
                    )
                else:
                    controllers.setdefault(dst.id, []).append(src.id)
        elif edge.kind is EdgeKind.OBSERVES and src.kind is NodeKind.AGENT:
            if dst.kind is not NodeKind.VARIABLE or dst.get("role") != Role.OBSERVATION.value:
                out.append(
                    error(
                        "GC-AGT-002",
                        f"agent {src.id} observes {dst.id}, which is not an observation variable",
                        span=Span(path=f"{edge.source}->{edge.target}"),
                    )
                )
        elif (
            edge.kind is EdgeKind.DEPENDS_ON
            and edge.get("relation") == "prefers"
            and src.kind is NodeKind.AGENT
        ):
            family = str(dst.get("family") or dst.get("name") or "")
            if dst.kind is not NodeKind.DISTRIBUTION or not family.startswith("C"):
                out.append(
                    error(
                        "GC-AGT-004",
                        f"agent {src.id} prefers {dst.id}, not a C preference distribution",
                        span=Span(path=f"{edge.source}->{edge.target}"),
                    )
                )

    for action_id, owners in sorted(controllers.items()):
        if len(set(owners)) > 1:
            out.append(
                error(
                    "GC-AGT-001",
                    f"action variable {action_id} has multiple controllers: "
                    + ", ".join(sorted(set(owners))),
                    span=Span(path=action_id),
                )
            )

    if raw_meta is not None:
        if not isinstance(raw_meta, Mapping):
            out.append(error("GC-AGT-003", "metadata.agents must be an object"))
        else:
            moves = raw_meta.get("moves", "simultaneous")
            if moves not in VALID_MOVES:
                out.append(
                    error(
                        "GC-AGT-003",
                        f"metadata.agents.moves {moves!r} must be one of {', '.join(VALID_MOVES)}",
                    )
                )
            known_names = {
                str(n.get("name") or n.id.removeprefix("agent:"))
                for n in graph.nodes_of(NodeKind.AGENT)
            }
            known_ids = {n.id for n in graph.nodes_of(NodeKind.AGENT)}
            order = raw_meta.get("order")
            if order is not None:
                if not isinstance(order, list):
                    out.append(error("GC-AGT-003", "metadata.agents.order must be a list"))
                else:
                    for item in order:
                        if str(item) not in known_names and str(item) not in known_ids:
                            out.append(
                                error(
                                    "GC-AGT-003",
                                    f"metadata.agents.order names unknown agent {item!r}",
                                )
                            )
    return out
