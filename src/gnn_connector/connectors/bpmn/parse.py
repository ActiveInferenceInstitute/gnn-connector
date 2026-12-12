"""BPMN 2.0 XML -> BPMN-native CIR (SPEC 22.2), with the SPEC 22.6 checks.

XML is parsed with ``defusedxml`` with DTDs, entities and external references
forbidden (GC-SAF-010): XXE and entity-expansion inputs are refused, not
sanitized. Diagram interchange (layout) is dropped and reported.
"""

from __future__ import annotations

import hashlib
from collections import deque
from dataclasses import dataclass, field
from typing import Any
from xml.etree.ElementTree import Element, ParseError, tostring

from defusedxml import DefusedXmlException
from defusedxml.ElementTree import fromstring

from gnn_connector.cir import sidecar
from gnn_connector.cir.graph import CIRGraph, Edge, EdgeKind, Node, NodeKind, Origin
from gnn_connector.core.diagnostics import Diagnostic, Span, error, info, warning
from gnn_connector.core.loss import LossItem, LossSeverity

BPMN_NS = "http://www.omg.org/spec/BPMN/20100524/MODEL"
GC_NS = "urn:aii:gnn-connector"
XSI_NS = "http://www.w3.org/2001/XMLSchema-instance"
DI_NAMESPACES = (  # diagram interchange: layout, reported once as LOSS-LAYOUT
    "http://www.omg.org/spec/BPMN/20100524/DI",
    "http://www.omg.org/spec/DD/20100524/DC",
    "http://www.omg.org/spec/DD/20100524/DI",
)
TASKS = {
    "task",
    "userTask",
    "serviceTask",
    "scriptTask",
    "manualTask",
    "sendTask",
    "receiveTask",
    "businessRuleTask",
}
SUBPROCESSES = {"subProcess", "transaction", "adHocSubProcess"}
EVENTS = {
    "startEvent": "start",
    "endEvent": "end",
    "intermediateCatchEvent": "intermediate",
    "intermediateThrowEvent": "intermediate",
    "boundaryEvent": "boundary",
}
GATEWAYS = {
    "exclusiveGateway": "exclusive",
    "parallelGateway": "parallel",
    "inclusiveGateway": "inclusive",
    "eventBasedGateway": "event",
    "complexGateway": "complex",
}
TRIGGERS = {
    "timerEventDefinition": "timer",
    "messageEventDefinition": "message",
    "signalEventDefinition": "signal",
    "errorEventDefinition": "error",
    "escalationEventDefinition": "escalation",
    "compensateEventDefinition": "compensation",
    "conditionalEventDefinition": "condition",
    "terminateEventDefinition": "terminate",
    "cancelEventDefinition": "cancel",
    "linkEventDefinition": "link",
}
DATA = {
    "dataObject": "Artifact",
    "dataObjectReference": "Artifact",
    "dataStoreReference": "Resource",
}
IGNORED = {
    "laneSet",
    "lane",
    "sequenceFlow",
    "textAnnotation",
    "association",
    "documentation",
    "extensionElements",
    "ioSpecification",
    "property",
    "dataInputAssociation",
    "dataOutputAssociation",
    "incoming",
    "outgoing",
    "flowNodeRef",
}
MAX_ELEMENTS = 100_000  # GC-PRF-001


class BpmnError(ValueError):
    pass


@dataclass
class ParsedBpmn:
    graph: CIRGraph
    diagnostics: list[Diagnostic] = field(default_factory=list)
    loss: list[LossItem] = field(default_factory=list)
    process_ids: list[str] = field(default_factory=list)
    header: sidecar.Header = field(default_factory=sidecar.Header)

    @property
    def sidecar_hash(self) -> str | None:
        return self.header.get("sidecar")


def local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def node_id(xml_id: str) -> str:
    return f"bpmn:{xml_id}"


def parse_bpmn(data: bytes, source_hash: str, connector: str, file: str) -> ParsedBpmn:
    try:
        root = fromstring(data, forbid_dtd=True, forbid_entities=True, forbid_external=True)
    except DefusedXmlException as exc:
        raise BpmnError(f"unsafe XML refused (GC-SAF-010): {type(exc).__name__}") from exc
    except ParseError as exc:
        raise BpmnError(f"malformed XML: {exc}") from exc
    if local(root.tag) != "definitions" or not root.tag.startswith("{" + BPMN_NS):
        raise BpmnError("root element is not bpmn:definitions")
    if sum(1 for _ in root.iter()) > MAX_ELEMENTS:
        raise BpmnError(f"more than {MAX_ELEMENTS} elements (GC-PRF-001)")
    origin = Origin(connector, source_hash)
    out = ParsedBpmn(CIRGraph())
    graph = out.graph
    counter = [0]

    def add(xml_id: str, kind: NodeKind, attrs: dict[str, Any], span: str) -> Node:
        if node_id(xml_id) in graph.nodes:  # XML ids are unique; a duplicate is malformed
            raise BpmnError(f"duplicate id {xml_id!r}")
        counter[0] += 1
        return graph.add_node(
            Node(
                node_id(xml_id),
                kind,
                Origin(connector, source_hash, span),
                {"bpmn_id": xml_id, "order": counter[0], **attrs},
            )
        )

    for child in root:
        tag = local(child.tag)
        if tag == "BPMNDiagram":
            out.loss.append(
                LossItem("LOSS-LAYOUT", LossSeverity.INFO, "diagram interchange (layout) discarded")
            )
        elif tag == "collaboration":
            _collaboration(child, graph, origin, add, out)
        elif tag == "process":
            out.process_ids.append(child.get("id", f"process_{len(out.process_ids)}"))
            add(
                out.process_ids[-1],
                NodeKind.AGENT,
                {"variant": "process", "name": child.get("name") or out.process_ids[-1]},
                out.process_ids[-1],
            )
            _container(child, graph, origin, add, out, out.process_ids[-1])
        elif tag not in (
            "message",
            "signal",
            "error",
            "escalation",
            "itemDefinition",
            "dataStore",
            "extensionElements",
            "documentation",
        ):
            out.loss.append(
                LossItem(
                    "LOSS-BPMN-UNMAPPED-ELEMENT",
                    LossSeverity.INFO,
                    f"top-level {tag} not mapped",
                    scope=child.get("id"),
                )
            )
        for ext in child.iter(f"{{{GC_NS}}}cir"):  # the versioned header, as attributes
            head = sidecar.decode_attributes(ext.attrib)
            graph.metadata["source_cir"] = head.get("graph")
            out.header = head if head.get("sidecar") or not out.header else out.header
    if not out.process_ids:
        raise BpmnError("no bpmn:process element")
    _foreign(root, out)
    _check(graph, out, file)
    return out


def _namespace(name: str) -> str | None:
    return name[1:].split("}", 1)[0] if name.startswith("{") else None


def _foreign(root: Element, out: ParsedBpmn) -> None:
    """Report what vendor tools add and the CIR does not hold: attributes in other
    namespaces (``camunda:assignee``), extension elements below the process level
    and documentation (GC-FID-002: nothing is dropped silently)."""
    attributes: dict[str, set[str]] = {}
    nested_extensions: list[str] = []
    documented = 0
    stack = [(root, False, 0)]
    while stack:
        element, in_extension, depth = stack.pop()
        tag = local(element.tag)
        if _namespace(element.tag) in DI_NAMESPACES:
            continue
        for key in element.attrib:
            namespace = _namespace(key)
            if namespace not in (None, BPMN_NS, XSI_NS, GC_NS) and not in_extension:
                attributes.setdefault(str(namespace), set()).add(local(key))
        if tag == "documentation" and (element.text or "").strip():
            documented += 1
        children = list(element)
        if not in_extension and tag not in ("process", "subProcess", "transaction"):
            for child in children:
                if (
                    local(child.tag) == "extensionElements"
                    and depth > 0
                    and not any(local(g.tag) == "cir" for g in child.iter())
                ):
                    nested_extensions.append(str(element.get("id") or tag))
        for child in reversed(children):
            stack.append((child, in_extension or tag == "extensionElements", depth + 1))
    for namespace, names in sorted(attributes.items()):
        out.loss.append(
            LossItem(
                "LOSS-BPMN-EXTENSION-ATTRIBUTE",
                LossSeverity.INFO,
                f"{len(names)} vendor attribute(s) not modeled: {', '.join(sorted(names))}",
                scope=namespace,
            )
        )
    for owner in nested_extensions:
        out.loss.append(
            LossItem(
                "LOSS-BPMN-EXTENSION-OPAQUE",
                LossSeverity.INFO,
                "vendor extension elements not modeled",
                scope=owner,
            )
        )
    if documented:
        out.loss.append(
            LossItem(
                "LOSS-BPMN-DOCUMENTATION",
                LossSeverity.INFO,
                f"{documented} documentation text(s) not carried into CIR",
            )
        )


def _collaboration(
    element: Element, graph: CIRGraph, origin: Origin, add: Any, out: ParsedBpmn
) -> None:
    for child in element:
        tag = local(child.tag)
        if tag == "participant":
            add(
                child.get("id", ""),
                NodeKind.AGENT,
                {
                    "variant": "pool",
                    "name": child.get("name"),
                    "process_ref": child.get("processRef"),
                },
                child.get("id", ""),
            )
        elif tag == "messageFlow":
            graph.metadata.setdefault("message_flows", []).append(
                {
                    "id": child.get("id"),
                    "source": child.get("sourceRef"),
                    "target": child.get("targetRef"),
                    "name": child.get("name"),
                }
            )


def _container(
    element: Element, graph: CIRGraph, origin: Origin, add: Any, out: ParsedBpmn, parent: str
) -> None:
    flows: list[Element] = []
    for child in element:
        tag = local(child.tag)
        xml_id = child.get("id")
        if xml_id is None and tag not in IGNORED:
            continue
        attrs: dict[str, Any] = {"bpmn_type": tag}
        if child.get("name"):
            attrs["name"] = child.get("name")
        loop = next((g for g in child if local(g.tag).endswith("LoopCharacteristics")), None)
        if loop is not None:
            attrs["loop"] = "multi_instance" if local(loop.tag).startswith("multi") else "standard"
            bounded = any(
                local(g.tag) in ("loopCardinality", "loopMaximum") for g in loop
            ) or loop.get("loopMaximum")
            if not bounded:
                out.loss.append(
                    LossItem(
                        "LOSS-BPMN-LOOP-UNBOUNDED",
                        LossSeverity.WARN,
                        "loop without a bound; the skeleton ignores repetition",
                        scope=xml_id,
                    )
                )
        if tag in TASKS or tag == "callActivity":
            attrs["variant"] = "task" if tag in TASKS else "call"
            if tag == "callActivity" and child.get("calledElement"):
                attrs["called_element"] = child.get("calledElement")
            add(xml_id, NodeKind.PROCESS, attrs, f"{parent}/{xml_id}")
        elif tag in SUBPROCESSES:
            attrs["variant"] = "subprocess"
            add(xml_id, NodeKind.PROCESS, attrs, f"{parent}/{xml_id}")
            out.loss.append(
                LossItem(
                    "LOSS-BPMN-SUBPROCESS-FLATTENED",
                    LossSeverity.WARN,
                    "sub-process is one marking position; inner flow kept in CIR",
                    scope=xml_id,
                )
            )
            _container(child, graph, origin, add, out, f"{parent}/{xml_id}")
            for inner in child:
                if inner.get("id") and node_id(inner.get("id", "")) in graph.nodes:
                    graph.add_edge(
                        Edge(
                            node_id(str(xml_id)),
                            node_id(inner.get("id", "")),
                            EdgeKind.CONTAINS,
                            origin,
                        )
                    )
        elif tag in EVENTS:
            attrs["variant"] = EVENTS[tag]
            trigger = next(
                (TRIGGERS[local(g.tag)] for g in child if local(g.tag) in TRIGGERS), None
            )
            if trigger:
                attrs["trigger"] = trigger
            if tag == "boundaryEvent":
                attrs["attached_to"] = child.get("attachedToRef")
            add(xml_id, NodeKind.EVENT, attrs, f"{parent}/{xml_id}")
        elif tag in GATEWAYS:
            attrs["variant"] = GATEWAYS[tag]
            if child.get("default"):
                attrs["default_flow"] = child.get("default")
            add(xml_id, NodeKind.CONTROL, attrs, f"{parent}/{xml_id}")
        elif tag in DATA:
            add(xml_id, NodeKind(DATA[tag]), attrs, f"{parent}/{xml_id}")
        elif tag == "textAnnotation":
            text = "".join(t.text or "" for t in child if local(t.tag) == "text")
            add(xml_id, NodeKind.ANNOTATION, {"bpmn_type": tag, "text": text}, f"{parent}/{xml_id}")
        elif tag == "extensionElements":
            payload = tostring(child, encoding="utf-8")
            digest = "sha256:" + hashlib.sha256(payload).hexdigest()
            if not any(local(g.tag) == "cir" for g in child.iter()):
                out.loss.append(
                    LossItem(
                        "LOSS-BPMN-EXTENSION-OPAQUE",
                        LossSeverity.INFO,
                        f"vendor extension kept as hash {digest}",
                        scope=parent,
                    )
                )
        elif tag == "sequenceFlow":
            flows.append(child)
        elif tag == "laneSet":
            for lane in child.iter(f"{{{BPMN_NS}}}lane"):
                lane_id = lane.get("id", "")
                add(
                    lane_id,
                    NodeKind.AGENT,
                    {"variant": "lane", "name": lane.get("name")},
                    f"{parent}/{lane_id}",
                )
                for ref in lane:
                    if local(ref.tag) == "flowNodeRef" and ref.text:
                        graph.metadata.setdefault("_lane_refs", []).append((lane_id, ref.text))
        elif tag == "association":
            graph.metadata.setdefault("_associations", []).append(
                (child.get("sourceRef"), child.get("targetRef"))
            )
        elif tag not in IGNORED:
            out.loss.append(
                LossItem(
                    "LOSS-BPMN-UNMAPPED-ELEMENT",
                    LossSeverity.INFO,
                    f"{tag} not mapped",
                    scope=xml_id,
                )
            )
    for index, flow in enumerate(flows):
        source, target = flow.get("sourceRef", ""), flow.get("targetRef", "")
        attrs = {"bpmn_id": flow.get("id"), "order": index}
        if flow.get("name"):
            attrs["name"] = flow.get("name")
        condition = next((g for g in flow if local(g.tag) == "conditionExpression"), None)
        guard = (condition.text or "").strip() if condition is not None else ""
        if guard:
            attrs["guard"] = guard
        if node_id(source) not in graph.nodes or node_id(target) not in graph.nodes:
            out.diagnostics.append(
                error(
                    "GC-BPMN-024",
                    f"sequence flow {flow.get('id')} references a missing node",
                    span=Span(path=str(flow.get("id"))),
                )
            )
            continue
        graph.add_edge(
            Edge(
                node_id(source),
                node_id(target),
                EdgeKind.FLOWS_TO,
                Origin(origin.connector, origin.source_hash, str(flow.get("id"))),
                attrs,
            )
        )


def flow_nodes(graph: CIRGraph) -> list[Node]:
    kinds = (NodeKind.PROCESS, NodeKind.EVENT, NodeKind.CONTROL)
    top = {
        e.target
        for e in graph.edges_of(EdgeKind.CONTAINS)
        if graph.nodes[e.source].kind is NodeKind.PROCESS
    }  # inside a sub-process
    return sorted(
        (n for n in graph.nodes.values() if n.kind in kinds and n.id not in top),
        key=lambda n: (n.get("order", 0), n.id),
    )


def successors(graph: CIRGraph, nid: str) -> list[str]:
    edges = sorted(graph.out_edges(nid, EdgeKind.FLOWS_TO), key=lambda e: e.get("order", 0))
    return [e.target for e in edges]


def _check(graph: CIRGraph, out: ParsedBpmn, file: str) -> None:
    for lane_id, ref in graph.metadata.pop("_lane_refs", []):
        if node_id(ref) in graph.nodes:
            graph.add_edge(
                Edge(node_id(lane_id), node_id(ref), EdgeKind.CONTAINS, Origin("bpmn.process"))
            )
    for source, target in graph.metadata.pop("_associations", []):
        if source and target and node_id(source) in graph.nodes and node_id(target) in graph.nodes:
            graph.add_edge(
                Edge(
                    node_id(target), node_id(source), EdgeKind.ANNOTATED_BY, Origin("bpmn.process")
                )
            )
    nodes = flow_nodes(graph)
    starts = [n.id for n in nodes if n.get("variant") == "start"]
    if not starts:
        out.diagnostics.append(warning("GC-BPMN-023", "process has no start event; D unspecified"))
    seen = set(starts)
    queue = deque(starts)
    while queue:
        for nxt in successors(graph, queue.popleft()):
            if nxt not in seen:
                seen.add(nxt)
                queue.append(nxt)
    for node in nodes:
        if starts and node.id not in seen and node.get("variant") != "boundary":
            out.diagnostics.append(
                warning(
                    "GC-BPMN-020",
                    f"{node.get('bpmn_id')} is unreachable from every start event",
                    span=Span(file=file, path=node.id),
                )
            )
        if node.get("variant") != "end" and not successors(graph, node.id):
            out.diagnostics.append(
                warning(
                    "GC-BPMN-021",
                    f"{node.get('bpmn_id')} has no outgoing "
                    "flow and is not an end event (treated as absorbing)",
                    span=Span(file=file, path=node.id),
                    repair_hint="add a sequence flow to an end event",
                )
            )
    parallel = [n for n in nodes if n.get("variant") == "parallel"]
    splits = sum(1 for n in parallel if len(successors(graph, n.id)) > 1)
    joins = sum(1 for n in parallel if len(graph.in_edges(n.id, EdgeKind.FLOWS_TO)) > 1)
    if splits != joins:
        out.diagnostics.append(
            warning(
                "GC-BPMN-022",
                f"unbalanced parallel gateways: {splits} split(s), {joins} join(s)",
                repair_hint="add the matching join gateway",
            )
        )
    if _has_cycle(graph, nodes):
        out.diagnostics.append(
            info("GC-BPMN-025", "process contains a cycle; the finite marking factor bounds it")
        )


def _has_cycle(graph: CIRGraph, nodes: list[Node]) -> bool:
    state: dict[str, int] = {}

    def visit(nid: str) -> bool:
        state[nid] = 1
        for nxt in successors(graph, nid):
            if state.get(nxt) == 1 or (nxt not in state and visit(nxt)):
                return True
        state[nid] = 2
        return False

    return any(n.id not in state and visit(n.id) for n in nodes)
