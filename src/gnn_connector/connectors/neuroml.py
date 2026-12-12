"""``neuroml.model``: NeuroML v2 network structure as CIR structure (W8, import only).

NeuroML v2 (``http://www.neuroml.org/schema/neuroml2``) describes cells,
synapses, inputs and networks. This connector keeps the *structure* (L0):

* every ``network`` is an ``Agent`` (``variant: network``) containing its
  populations;
* every ``population`` is a ``Variable`` (``role: hidden_state``) whose
  continuous domain has one dimension per cell (``size``, or the number of
  ``instance`` elements), with the cell component in ``neuroml_component``;
* every ``projection`` (chemical), ``electricalProjection`` (gap junctions,
  undirected) and ``continuousProjection`` is a ``depends_on`` edge from the
  presynaptic to the postsynaptic population, with the synapse and the
  number of cell-level connections;
* every input source used by an ``inputList`` or ``explicitInput`` is an
  ``auxiliary`` Variable with a directed edge to its population.

Cell, synapse, channel and input *dynamics* (all component definitions) are
not imported (``LOSS-NEUROML-DYNAMICS``); cell positions, individual
connections and weights are summarized and reported. ``include`` elements are
never followed. The model needs a generative model of population activity
before it can run (``completion_required``).
"""

from __future__ import annotations

import re
from typing import Any
from xml.etree.ElementTree import Element

from gnn_connector.cir.graph import CIRGraph, Edge, EdgeKind, Node, NodeKind, Origin, Role
from gnn_connector.cir.validate import validate
from gnn_connector.connectors import xmlsafe
from gnn_connector.connectors.base import Connector, Options, Source
from gnn_connector.connectors.xmlsafe import local, namespace
from gnn_connector.core.diagnostics import Diagnostic, Span, error
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import OperationResult

NEUROML_NS = "http://www.neuroml.org/schema/neuroml2"
PROJECTIONS = {
    "projection": ("chemical", True, ("connection", "connectionWD")),
    "electricalProjection": (
        "electrical",
        False,
        ("electricalConnection", "electricalConnectionInstance", "electricalConnectionInstanceW"),
    ),
    "continuousProjection": (
        "continuous",
        True,
        ("continuousConnection", "continuousConnectionInstance", "continuousConnectionInstanceW"),
    ),
}
_TARGET = re.compile(r"^(?:\.\./)?(?P<pop>[A-Za-z_]\w*)(?:\[\d+\]|/.*)?$")


class DuplicateIdError(ValueError):
    """Two NeuroML elements of one kind share an id (ids must be unique)."""


class _Builder:
    def __init__(self, origin: Origin) -> None:
        self.origin = origin
        self.graph = CIRGraph()
        self.loss: list[LossItem] = []
        self.diagnostics: list[Diagnostic] = []
        self.order = 0
        self.connection = 0
        self.unmapped: dict[str, int] = {}

    def lose(
        self, code: str, severity: LossSeverity, detail: str, scope: str | None = None
    ) -> None:
        self.loss.append(LossItem(code, severity, detail, scope=scope))

    def add(self, node_id: str, kind: NodeKind, attrs: dict[str, Any]) -> Node:
        if node_id in self.graph.nodes:
            raise DuplicateIdError(f"duplicate NeuroML id {node_id.split(':', 1)[-1]!r}")
        node = self.graph.add_node(Node(node_id, kind, self.origin, {**attrs, "order": self.order}))
        self.order += 1
        return node

    def connect(self, a: str, b: str, directed: bool, attrs: dict[str, Any]) -> None:
        self.graph.add_edge(
            Edge(
                a,
                b,
                EdgeKind.DEPENDS_ON,
                self.origin,
                {
                    "gnn_op": ">" if directed else "-",
                    "directed": directed,
                    "connection": self.connection,
                    "group_sources": [self.graph.nodes[a].get("name")],
                    "group_targets": [self.graph.nodes[b].get("name")],
                    "position": 0,
                    **attrs,
                },
            )
        )
        self.connection += 1

    def network(self, element: Element, components: dict[str, str]) -> None:
        net = str(element.get("id") or f"network{self.order}")
        agent = self.add(
            f"agent:{net}",
            NodeKind.AGENT,
            {"name": net, "variant": "network", "neuroml_id": net},
        )
        if element.get("temperature"):
            agent.attrs["neuroml_temperature"] = element.get("temperature")
        populations: dict[str, str] = {}
        instances = connections = 0
        inputs: dict[str, str] = {}
        for child in element:
            if namespace(child.tag) != NEUROML_NS:
                self.unmapped[f"foreign {local(child.tag)}"] = (
                    self.unmapped.get(f"foreign {local(child.tag)}", 0) + 1
                )
                continue
            tag = local(child.tag)
            ident = str(child.get("id") or "")
            if tag == "population":
                found = [i for i in child if local(i.tag) == "instance"]
                instances += len(found)
                raw = child.get("size")
                size = int(raw) if raw and raw.isdigit() else len(found)
                component = str(child.get("component") or "")
                node_id = f"v:{ident}"
                if not ident or node_id in self.graph.nodes:
                    self.diagnostics.append(
                        error("GC-NEUROML-002", f"population id {ident!r} missing or repeated")
                    )
                    continue
                self.add(
                    node_id,
                    NodeKind.VARIABLE,
                    {
                        "name": ident,
                        "role": Role.HIDDEN_STATE.value,
                        "dtype": "float",
                        "dimensions": [size, 1] if size else [],
                        "domain": {"type": "continuous", "dim": size or None},
                        "neuroml_component": component,
                        "neuroml_component_type": components.get(component),
                        "description": f"activity of population {ident} ({size} x {component})",
                    },
                )
                populations[ident] = node_id
                self.graph.add_edge(Edge(agent.id, node_id, EdgeKind.CONTAINS, self.origin))
            elif tag in PROJECTIONS:
                variant, directed, inner = PROJECTIONS[tag]
                pre = str(child.get("presynapticPopulation"))
                post = str(child.get("postsynapticPopulation"))
                if pre not in populations or post not in populations:
                    self.diagnostics.append(
                        error(
                            "GC-NEUROML-003",
                            f"{tag} {ident}: unknown population {pre!r} or {post!r}",
                            span=Span(path=f"{net}/{ident}"),
                        )
                    )
                    continue
                count = sum(1 for c in child if local(c.tag) in inner)
                connections += count
                attrs: dict[str, Any] = {
                    "neuroml_id": ident,
                    "projection": variant,
                    "connections": count,
                }
                if child.get("synapse"):
                    attrs["synapse"] = child.get("synapse")
                self.connect(populations[pre], populations[post], directed, attrs)
            elif tag in ("inputList", "explicitInput"):
                source = str(child.get("component") or child.get("input") or "")
                target = child.get("population")
                if target is None:
                    match = _TARGET.match(str(child.get("target") or ""))
                    target = match.group("pop") if match else None
                if not source or target not in populations:
                    self.diagnostics.append(
                        error(
                            "GC-NEUROML-003", f"{tag} {ident or source}: unknown target {target!r}"
                        )
                    )
                    continue
                if source not in inputs:
                    name = source if f"v:{source}" not in self.graph.nodes else f"{source}_input"
                    inputs[source] = self.add(
                        f"v:{name}",
                        NodeKind.VARIABLE,
                        {
                            "name": name,
                            "role": Role.AUXILIARY.value,
                            "dtype": "float",
                            "domain": {"type": "continuous", "dim": 1},
                            "neuroml_input": True,
                            "neuroml_component_type": components.get(source),
                            "description": f"external input {source}",
                        },
                    ).id
                count = sum(1 for c in child if local(c.tag) in ("input", "inputW")) or 1
                self.connect(
                    inputs[source],
                    populations[str(target)],
                    True,
                    {"neuroml_id": ident or source, "projection": "input", "connections": count},
                )
            else:
                self.unmapped[tag] = self.unmapped.get(tag, 0) + 1
        if instances:
            self.lose(
                "LOSS-LAYOUT", LossSeverity.INFO, f"{instances} cell position(s) dropped", net
            )
        if connections:
            self.lose(
                "LOSS-NEUROML-CONNECTIONS",
                LossSeverity.INFO,
                f"{connections} cell-level connection(s) summarized as counts per projection "
                "(targets, segments, weights and delays dropped)",
                net,
            )


def parse_neuroml(data: bytes, origin: Origin) -> _Builder:
    root = xmlsafe.parse(data)
    if local(root.tag) != "neuroml" or namespace(root.tag) != NEUROML_NS:
        raise xmlsafe.XmlError(f"root element is not {{{NEUROML_NS}}}neuroml")
    builder = _Builder(origin)
    components = {
        str(c.get("id")): local(c.tag)
        for c in root
        if c.get("id") and local(c.tag) not in ("network", "include")
    }
    networks = [c for c in root if local(c.tag) == "network" and namespace(c.tag) == NEUROML_NS]
    includes = [c.get("href") for c in root if local(c.tag) == "include"]
    for network in networks:
        builder.network(network, components)
    if components:
        builder.lose(
            "LOSS-NEUROML-DYNAMICS",
            LossSeverity.WARN,
            f"{len(components)} component definition(s) (cells, synapses, channels, inputs) "
            "not imported: dynamics stay with simulators",
            ",".join(sorted(components)),
        )
    if includes:
        builder.lose(
            "LOSS-NEUROML-INCLUDE",
            LossSeverity.WARN,
            f"{len(includes)} include(s) not followed (no file or network access)",
            ",".join(str(h) for h in includes),
        )
    for what, count in sorted(builder.unmapped.items()):
        builder.lose("LOSS-NEUROML-UNMAPPED", LossSeverity.INFO, f"{count} {what} not mapped")
    builder.graph.metadata = {
        "model_name": root.get("id") or "NeuroML model",
        "model_kind": "continuous",
        "neuroml": {"id": root.get("id"), "networks": [n.get("id") for n in networks]},
        "completion_required": [
            "dynamics: a generative model of each population's activity "
            "(NeuroML dynamics are not imported)"
        ],
    }
    return builder


class NeuroMlConnector(Connector):
    def import_(self, src: Source, opts: Options | None = None) -> OperationResult:
        try:
            builder = parse_neuroml(src.data, Origin(self.id, src.hash))
        except xmlsafe.XmlError as exc:
            return OperationResult.failed(
                "import",
                self.id,
                str(exc),
                [error("GC-NEUROML-001", str(exc), span=Span(src.name))],
            )
        except DuplicateIdError as exc:
            return OperationResult.failed(
                "import",
                self.id,
                str(exc),
                [error("GC-NEUROML-002", str(exc), span=Span(src.name))],
            )
        graph = builder.graph
        if not any(n.kind is NodeKind.VARIABLE for n in graph.nodes.values()):
            return OperationResult.unsupported(
                "import", self.id, "no network with populations (only component definitions)"
            )
        loss = LossReport(self.id, "import", self.claimed_level("import"), builder.loss)
        result = OperationResult(
            "import",
            self.id,
            Outcome.OK,
            inputs=[src.ref()],
            diagnostics=builder.diagnostics,
            cir=graph,
            loss=loss,
            data={
                "populations": sum(1 for n in graph.nodes.values() if n.get("neuroml_component")),
                "projections": sum(
                    1 for e in graph.edges if e.get("projection") not in (None, "input")
                ),
            },
        )
        result.diagnostics.extend(validate(graph))
        return result.settle()
