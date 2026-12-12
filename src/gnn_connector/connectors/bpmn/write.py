"""BPMN-native CIR -> BPMN 2.0 XML, and GNN-derived CIR -> process (SPEC 22.4)."""

from __future__ import annotations

from typing import Any
from xml.etree.ElementTree import Element, SubElement, indent, register_namespace, tostring

from gnn_connector.cir import sidecar
from gnn_connector.cir.graph import CIRGraph, Edge, EdgeKind, Node, NodeKind, Origin
from gnn_connector.cir.views import transition_view
from gnn_connector.connectors.bpmn.parse import BPMN_NS, GC_NS, flow_nodes

register_namespace("bpmn", BPMN_NS)
register_namespace("gc", GC_NS)
_DEFAULT_TAG = {
    ("Process", "task"): "task",
    ("Process", "call"): "callActivity",
    ("Process", "subprocess"): "subProcess",
    ("Event", "start"): "startEvent",
    ("Event", "end"): "endEvent",
    ("Event", "intermediate"): "intermediateCatchEvent",
    ("Event", "boundary"): "boundaryEvent",
    ("Control", "exclusive"): "exclusiveGateway",
    ("Control", "parallel"): "parallelGateway",
    ("Control", "inclusive"): "inclusiveGateway",
    ("Control", "event"): "eventBasedGateway",
    ("Control", "complex"): "complexGateway",
}
_TRIGGER_TAG = {
    "timer": "timerEventDefinition",
    "message": "messageEventDefinition",
    "signal": "signalEventDefinition",
    "error": "errorEventDefinition",
    "escalation": "escalationEventDefinition",
    "compensation": "compensateEventDefinition",
    "condition": "conditionalEventDefinition",
    "terminate": "terminateEventDefinition",
    "cancel": "cancelEventDefinition",
    "link": "linkEventDefinition",
}


def has_process(graph: CIRGraph) -> bool:
    """BPMN-native flow nodes (with a ``bpmn_id``); other notations' nodes do not count."""
    return any(
        n.kind in (NodeKind.PROCESS, NodeKind.EVENT, NodeKind.CONTROL) and n.get("bpmn_id")
        for n in graph.nodes.values()
    )


def derive_process(cir: CIRGraph, factor: str | None = None) -> CIRGraph:
    """A GNN model's first categorical factor as a process: states are tasks, D's
    support follows the start event, multi-successor states end in an exclusive
    gateway (the policy chooses), absorbing states flow to the end event."""
    view = transition_view(cir, factor)
    n = view.n_states
    origin = Origin("bpmn.process", None, "derived")
    out = CIRGraph(
        metadata={"model_name": cir.metadata.get("model_name"), "source_cir": cir.graph_id}
    )
    order = [0]

    def add(xml_id: str, kind: NodeKind, attrs: dict[str, Any]) -> str:
        order[0] += 1
        out.add_node(
            Node(f"bpmn:{xml_id}", kind, origin, {"bpmn_id": xml_id, "order": order[0], **attrs})
        )
        return f"bpmn:{xml_id}"

    flows: list[tuple[str, str, str | None]] = []
    start = add(
        "StartEvent_1",
        NodeKind.EVENT,
        {"bpmn_type": "startEvent", "variant": "start", "name": "start"},
    )
    tasks = [
        add(
            f"Task_S{i}",
            NodeKind.PROCESS,
            {"bpmn_type": "task", "variant": "task", "name": f"S{i}"},
        )
        for i in range(n)
    ]
    end_needed = False
    initial = list(view.initial) if view.initial else list(range(n))
    if len(initial) == 1:
        flows.append((start, tasks[initial[0]], None))
    else:
        gate = add(
            "Gateway_initial",
            NodeKind.CONTROL,
            {"bpmn_type": "exclusiveGateway", "variant": "exclusive", "name": "initial"},
        )
        flows.append((start, gate, None))
        flows.extend((gate, tasks[i], None) for i in initial)
    successors: dict[int, dict[int, list[int]]] = {}
    for j, i, a in view.transitions:
        successors.setdefault(j, {}).setdefault(i, []).append(a)
    for j in range(n):
        nxt = successors.get(j, {})
        if not nxt or set(nxt) == {j}:
            flows.append((tasks[j], "bpmn:EndEvent_1", None))
            end_needed = True
        elif len(nxt) == 1:
            ((i, actions),) = nxt.items()
            flows.append((tasks[j], tasks[i], _actions(actions)))
        else:
            gate = add(
                f"Gateway_S{j}",
                NodeKind.CONTROL,
                {
                    "bpmn_type": "exclusiveGateway",
                    "variant": "exclusive",
                    "name": f"choose after S{j}",
                },
            )
            flows.append((tasks[j], gate, None))
            flows.extend((gate, tasks[i], _actions(acts)) for i, acts in sorted(nxt.items()))
    if end_needed:
        add(
            "EndEvent_1", NodeKind.EVENT, {"bpmn_type": "endEvent", "variant": "end", "name": "end"}
        )
    for index, (tail, head, name) in enumerate(flows):
        attrs: dict[str, Any] = {"bpmn_id": f"Flow_{index + 1}", "order": index}
        if name:
            attrs["name"] = name
        out.add_edge(Edge(tail, head, EdgeKind.FLOWS_TO, origin, attrs))
    return out


def _actions(actions: list[int]) -> str:
    return "a=" + ",".join(f"a{a}" for a in sorted(actions))


def write_bpmn(graph: CIRGraph, *, sidecar_hash: str | None = None) -> str:
    definitions = Element(
        f"{{{BPMN_NS}}}definitions",
        {
            "id": "Definitions_1",
            "targetNamespace": "urn:aii:gnn-connector:bpmn",
            "exporter": "gnn-connector",
            "exporterVersion": "0.1.0",
        },
    )
    processes = [n for n in graph.nodes_of(NodeKind.AGENT) if n.get("variant") == "process"]
    pid = str(processes[0].get("bpmn_id")) if processes else "Process_1"
    process = SubElement(
        definitions,
        f"{{{BPMN_NS}}}process",
        {
            "id": pid,
            "isExecutable": "false",
            **(
                {"name": str(processes[0].get("name"))}
                if processes and processes[0].get("name")
                else {}
            ),
        },
    )
    ext = SubElement(process, f"{{{BPMN_NS}}}extensionElements")
    SubElement(  # the versioned gnn-connector header (cir.sidecar codec), as attributes
        ext,
        f"{{{GC_NS}}}cir",
        sidecar.header_attributes(
            graph=str(graph.metadata.get("source_cir") or graph.graph_id), sidecar=sidecar_hash
        ),
    )
    lanes = [n for n in graph.nodes_of(NodeKind.AGENT) if n.get("variant") == "lane"]
    if lanes:
        lane_set = SubElement(process, f"{{{BPMN_NS}}}laneSet", {"id": "LaneSet_1"})
        for lane in lanes:
            el = SubElement(
                lane_set,
                f"{{{BPMN_NS}}}lane",
                {
                    "id": str(lane.get("bpmn_id")),
                    **({"name": str(lane.get("name"))} if lane.get("name") else {}),
                },
            )
            for edge in graph.out_edges(lane.id, EdgeKind.CONTAINS):
                ref = SubElement(el, f"{{{BPMN_NS}}}flowNodeRef")
                ref.text = str(graph.nodes[edge.target].get("bpmn_id"))
    for node in flow_nodes(graph):
        _write_node(process, node)
    for node in sorted(graph.nodes.values(), key=lambda n: (n.get("order", 0), n.id)):
        if node.kind is NodeKind.ANNOTATION and node.get("bpmn_type") == "textAnnotation":
            el = SubElement(
                process, f"{{{BPMN_NS}}}textAnnotation", {"id": str(node.get("bpmn_id"))}
            )
            SubElement(el, f"{{{BPMN_NS}}}text").text = str(node.get("text", ""))
    flows = sorted(
        graph.edges_of(EdgeKind.FLOWS_TO), key=lambda e: (e.get("order", 0), e.get("bpmn_id", ""))
    )
    for index, edge in enumerate(flows):
        _write_flow(process, graph, edge, index)
    for edge in graph.edges_of(EdgeKind.ANNOTATED_BY):
        SubElement(
            process,
            f"{{{BPMN_NS}}}association",
            {
                "id": f"Association_{graph.nodes[edge.target].get('bpmn_id')}",
                "sourceRef": str(graph.nodes[edge.target].get("bpmn_id")),
                "targetRef": str(graph.nodes[edge.source].get("bpmn_id")),
            },
        )
    indent(definitions)
    return tostring(definitions, encoding="unicode", xml_declaration=True) + "\n"


def _write_node(process: Element, node: Node) -> None:
    tag = node.get("bpmn_type") or _DEFAULT_TAG.get((node.kind.value, node.get("variant")), "task")
    attrs = {"id": str(node.get("bpmn_id"))}
    if node.get("name"):
        attrs["name"] = str(node.get("name"))
    if node.get("default_flow"):
        attrs["default"] = str(node.get("default_flow"))
    if node.get("attached_to"):
        attrs["attachedToRef"] = str(node.get("attached_to"))
    if node.get("called_element"):
        attrs["calledElement"] = str(node.get("called_element"))
    el = SubElement(process, f"{{{BPMN_NS}}}{tag}", attrs)
    if node.get("trigger") in _TRIGGER_TAG:
        SubElement(el, f"{{{BPMN_NS}}}{_TRIGGER_TAG[node.get('trigger')]}")
    if node.get("loop"):
        loop_tag = (
            "multiInstanceLoopCharacteristics"
            if node.get("loop") == "multi_instance"
            else "standardLoopCharacteristics"
        )
        SubElement(el, f"{{{BPMN_NS}}}{loop_tag}")


def _write_flow(process: Element, graph: CIRGraph, edge: Edge, index: int) -> None:
    attrs = {
        "id": str(edge.get("bpmn_id") or f"Flow_{index + 1}"),
        "sourceRef": str(graph.nodes[edge.source].get("bpmn_id")),
        "targetRef": str(graph.nodes[edge.target].get("bpmn_id")),
    }
    if edge.get("name"):
        attrs["name"] = str(edge.get("name"))
    el = SubElement(process, f"{{{BPMN_NS}}}sequenceFlow", attrs)
    if edge.get("guard"):
        cond = SubElement(el, f"{{{BPMN_NS}}}conditionExpression")
        cond.text = str(edge.get("guard"))
