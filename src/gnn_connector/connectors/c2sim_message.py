"""``c2sim.message``: C2SIM 1.1 exercise messages (simulation only, W6, SPEC 23.8).

Audited against MIT-licensed ``OpenC2SIM/C2SIMArtifacts`` commit ``947d8b5``
(``Derived products/C2SIM_SMX_LOX.xsd``, namespace
``http://www.sisostds.org/schemas/C2SIM/1.1``; ``docs/audits/c2sim.message.md``).

* **Import** reads ``C2SIMInitializationBody``, ``ObjectInitializationBody``,
  and ``DomainMessageBody/OrderBody``: units and entities become ``Agent`` nodes
  (``c2sim:<UUID>``) with command/affiliation edges, ``OperationalStatusCode`` and
  optional ``GeodeticCoordinate`` locations (via ``core.spatial`` ``index``)
  become one-hot ``D`` priors, and ``ManeuverWarfareTask`` orders become
  ``Process`` nodes and a categorical ``ACTION`` factor.
* **Ingest** reads ``DomainMessageBody/ReportBody`` (``PositionReportContent``,
  ``TaskStatus``, ``ObservationReportContent``) into trust-tiered
  ``observation.jsonl`` records stamped with each item's ``TimeOfObservation``
  in UTC (``core.time``).
* **Export** writes the CIR's initial-state beliefs (``D``) as an ``Unclassified``
  C2SIM 1.1 ``ReportBody``: one ``ObservationReportContent`` per belief, one
  observation per state with its probability as ``ConfidenceLevel``.
* **Dispatch** is S2-gated and strictly simulation-only: non-simulation targets
  and classified headers are refused in both ``admit()`` and ``dispatch()``.

XML is parsed through :mod:`gnn_connector.connectors.xmlsafe` (no DTDs or
entities, bounded element count). The XSD is vendored unchanged in
``data/vendor/c2sim/`` (MIT); the code lists the connector checks come from
it (:func:`schema_vocabulary`). The examples and the export conform to it: the
test suite validates them with the pinned ``xmlschema`` (XSD 1.1). The connector
does not load a schema validator into the parent process (GC-ARCH-002).
"""

from __future__ import annotations

import functools
import json
import math
import numbers
import re
import uuid
import xml.etree.ElementTree as ET
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from xml.etree.ElementTree import Element

from gnn_connector.cir.graph import CIRGraph, Edge, EdgeKind, Node, NodeKind, Origin, Role
from gnn_connector.cir.validate import validate
from gnn_connector.connectors import xmlsafe
from gnn_connector.connectors.base import Options, Source
from gnn_connector.connectors.observation import ObservationJsonlConnector
from gnn_connector.core.admission import AdmissionRequest, AdmissionResult, evaluate
from gnn_connector.core.diagnostics import Diagnostic, Span, error, warning
from gnn_connector.core.fidelity import Level
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import Artifact, OperationResult
from gnn_connector.core.spatial import SpatialError, index_from_declaration, index_hash
from gnn_connector.core.time import TimeError, normalize

CODE = "GC-C2SIM"
C2SIM_NS = "http://www.sisostds.org/schemas/C2SIM/1.1"
MEDIA_TYPE = "application/xml"
DEFAULT_TIME = "1970-01-01T00:00:00Z"
MAX_ENTITIES = 50_000
SCHEMA = Path(__file__).resolve().parents[1] / "data" / "vendor" / "c2sim" / "C2SIM_SMX_LOX.xsd"
XSD = "http://www.w3.org/2001/XMLSchema"
# The simple types whose enumerations this connector reads or writes, and the complex type
# whose choice lists the observation kinds.
SCHEMA_TYPES = (
    "CommunicativeActTypeCodeType",
    "SecurityClassificationCodeType",
    "OperationalStatusCodeType",
    "TaskStatusCodeType",
)
OBSERVATION_TYPE = "ObservationType"


@functools.cache
def schema_vocabulary() -> dict[str, frozenset[str]]:
    """The vendored XSD's enumerations of :data:`SCHEMA_TYPES` and the element names of
    :data:`OBSERVATION_TYPE`'s choice."""
    root = xmlsafe.parse(SCHEMA.read_bytes())
    out: dict[str, frozenset[str]] = {}
    for simple in root.iter(f"{{{XSD}}}simpleType"):
        if simple.get("name") in SCHEMA_TYPES:
            values = {e.get("value", "") for e in simple.iter(f"{{{XSD}}}enumeration")}
            out[str(simple.get("name"))] = frozenset(values)
    for complex_type in root.iter(f"{{{XSD}}}complexType"):
        if complex_type.get("name") == OBSERVATION_TYPE:
            refs = {e.get("ref", "") for e in complex_type.iter(f"{{{XSD}}}element")}
            out[OBSERVATION_TYPE] = frozenset(refs)
    return out


# The same values in the orders the connector's factors use (degrees of capability, then the
# XSD's order); tests/unit/test_c2sim_message.py checks them against the vendored XSD.
COMMUNICATIVE_ACTS = frozenset(
    {"Accept", "Agree", "Confirm", "Inform", "Propose", "Refuse", "Request"}
)
SECURITY_CLASSIFICATIONS = frozenset({"Unclassified", "Confidential", "Secret", "TopSecret"})
OPERATIONAL_STATUSES = (
    "FullyOperational",
    "MostlyOperational",
    "PartlyOperational",
    "NotOperational",
)
TASK_STATUSES = ("TASKABRT", "TASKCMPLT", "TASKINPRG", "TASKPEND", "TASKSTRT")
OBSERVATION_KINDS = (
    "ActivityObservation",
    "HealthObservation",
    "LocationObservation",
    "NameObservation",
    "ResourceObservation",
    "SubjectTypeObservation",
)
# What each observation kind reports, as child paths tried in order.
OBSERVATION_VALUES: dict[str, tuple[tuple[str, ...], ...]] = {
    "ActivityObservation": (("ActionCode", "TaskActionCode"), ("ActionCode", "EventCode")),
    "HealthObservation": (
        ("EntityHealthStatus", "OperationalStatus", "OperationalStatusCode"),
        ("EntityHealthStatus", "Strength", "StrengthPercentage"),
    ),
    "LocationObservation": (),
    "NameObservation": (("Name",),),
    "ResourceObservation": (("Resource", "Name"),),
    "SubjectTypeObservation": (("APP6CSymbol", "APP6C-SIDC"),),
}
# The XSD's UUIDBaseType and IsoDateTimeBaseType patterns.
UUID_TEXT = re.compile(
    r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
)
ISO_DATE_TIME = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z")
NO_OPERATIONAL = (
    "c2sim.message is restricted to simulation exercises (SPEC 23.8): "
    "dispatch to non-simulation targets is refused"
)


def _text(element: Element | None, *path: str) -> str | None:
    node = element
    for name in path:
        if node is None:
            return None
        node = xmlsafe.child(node, name)
    if node is None:
        return None
    text = (node.text or "").strip()
    return text or None


def _find_text(element: Element, local_name: str) -> str | None:
    found = element.find(f".//{{*}}{local_name}")
    if found is None:
        return None
    text = (found.text or "").strip()
    return text or None


def _namespace(tag: str) -> str | None:
    if tag.startswith("{") and "}" in tag:
        return tag[1 : tag.index("}")]
    return None


def _concrete(entity: Element) -> Element:
    """The element that carries an entity's ``UUID``. ``Entity`` wraps a chain of one-child
    choices, for example ``ActorEntity/CollectiveEntity/MilitaryOrganization/Unit``."""
    node = entity
    while xmlsafe.child(node, "UUID") is None:
        children = list(node)
        if len(children) != 1:
            break
        node = children[0]
    return node


def _observation_value(kind: str, element: Element) -> str | None:
    """What an observation of ``kind`` reports (:data:`OBSERVATION_VALUES`)."""
    if kind == "LocationObservation":
        geo = element.find("./{*}Location/{*}GeodeticCoordinate")
        lat, lon = _text(geo, "Latitude"), _text(geo, "Longitude")
        return f"{lat},{lon}" if lat is not None and lon is not None else None
    for path in OBSERVATION_VALUES[kind]:
        value = _text(element, *path)
        if value is not None:
            return value
    return None


def _safe_name(text: str, used: set[str]) -> str:
    base = re.sub(r"\W+", "_", text).strip("_") or "entity"
    if base[0].isdigit():
        base = f"u_{base}"
    name, idx = base, 2
    while name in used:
        name, idx = f"{base}_{idx}", idx + 1
    used.add(name)
    return name


def _header_info(root: Element) -> tuple[dict[str, str], list[Diagnostic]]:
    header = xmlsafe.child(root, "C2SIMHeader")
    diagnostics: list[Diagnostic] = []
    if header is None:
        diagnostics.append(error(f"{CODE}-002", "missing C2SIMHeader"))
        return {}, diagnostics
    info: dict[str, str] = {}
    for key in (
        "CommunicativeActTypeCode",
        "ConversationID",
        "FromSendingSystem",
        "MessageID",
        "Protocol",
        "ProtocolVersion",
        "SecurityClassificationCode",
        "ToReceivingSystem",
    ):
        val = _text(header, key)
        if val is not None:
            info[key] = val
    sending = xmlsafe.child(header, "SendingTime")
    if sending is not None:
        stamp = _text(sending, "IsoDateTime")
        if stamp is None:
            diagnostics.append(error(f"{CODE}-003", "SendingTime holds no IsoDateTime"))
        else:
            info["SendingTime"] = stamp
    act = info.get("CommunicativeActTypeCode")
    vocabulary = schema_vocabulary()
    if act is not None and act not in vocabulary["CommunicativeActTypeCodeType"]:
        diagnostics.append(error(f"{CODE}-002", f"unknown CommunicativeActTypeCode {act!r}"))
    sec = info.get("SecurityClassificationCode")
    if sec is not None and sec not in vocabulary["SecurityClassificationCodeType"]:
        diagnostics.append(error(f"{CODE}-002", f"unknown SecurityClassificationCode {sec!r}"))
    return info, diagnostics


def _geodetic(
    container: Element, diagnostics: list[Diagnostic], span: Span, counts: dict[str, int]
) -> tuple[float, float] | None:
    loc = container.find(".//{*}Location")
    if loc is None:
        return None
    geo = loc.find("./{*}GeodeticCoordinate")
    if geo is None:
        if loc.find("./{*}RelativeLocation") is not None:
            counts["relative_coords"] = counts.get("relative_coords", 0) + 1
        return None
    try:
        lat = float(_text(geo, "Latitude") or "nan")
        lon = float(_text(geo, "Longitude") or "nan")
    except ValueError:
        lat = lon = float("nan")
    if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
        diagnostics.append(
            error(
                f"{CODE}-004",
                "GeodeticCoordinate latitude/longitude missing or out of range",
                span=span,
            )
        )
        return None
    if _text(geo, "AltitudeAGL") or _text(geo, "AltitudeMSL"):
        counts["elevation"] = counts.get("elevation", 0) + 1
    return lat, lon


def _add_prior_factor(
    graph: CIRGraph,
    origin: Origin,
    owner: str,
    name: str,
    labels: list[str],
    state: int,
    description: str,
    order: list[int],
) -> None:
    n = len(labels)
    graph.add_node(
        Node(
            f"v:{name}",
            NodeKind.VARIABLE,
            origin,
            {
                "name": name,
                "role": Role.HIDDEN_STATE.value,
                "dtype": "integer",
                "dimensions": [n, 1],
                "domain": {"type": "categorical", "size": n, "labels": labels},
                "description": description,
                "order": order[0],
            },
        )
    )
    graph.add_node(
        Node(
            f"d:D_{name}",
            NodeKind.DISTRIBUTION,
            origin,
            {
                "name": f"D_{name}",
                "family": "D",
                "normalization": "sum",
                "shape": [n],
                "values": [1.0 if i == state else 0.0 for i in range(n)],
                "description": f"initial state of {name} from C2SIM message",
                "order": order[0] + 1,
            },
        )
    )
    order[0] += 2
    conn = len([e for e in graph.edges if e.kind is EdgeKind.DEPENDS_ON])
    graph.add_edge(
        Edge(
            f"d:D_{name}",
            f"v:{name}",
            EdgeKind.DEPENDS_ON,
            origin,
            {
                "gnn_op": ">",
                "directed": True,
                "connection": conn,
                "group_sources": [f"D_{name}"],
                "group_targets": [name],
                "position": 0,
            },
        )
    )
    graph.add_edge(Edge(owner, f"v:{name}", EdgeKind.CONTAINS, origin, {"relation": "state"}))


def _belief(cir: CIRGraph, dist: Node) -> tuple[str, list[float], list[str], str | None] | None:
    """The categorical variable a ``D`` distribution is the initial belief over (by name),
    its probabilities, the state labels, and the UUID of the C2SIM entity that holds the
    variable (``contains``), or None when ``dist`` is not such a belief."""
    targets = sorted(
        {e.target for e in cir.edges if e.source == dist.id and e.kind is EdgeKind.DEPENDS_ON}
    )
    linked = [cir.nodes[t] for t in targets if cir.nodes[t].kind is NodeKind.VARIABLE]
    if len(linked) != 1:
        return None
    variable = linked[0]
    values = dist.get("values")
    while isinstance(values, list) and len(values) == 1 and isinstance(values[0], list):
        values = values[0]
    if not isinstance(values, list) or not values:
        return None
    probabilities: list[float] = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, numbers.Real):
            return None
        probability = float(value)
        if not 0.0 <= probability <= 1.0:
            return None
        probabilities.append(probability)
    domain = variable.get("domain") or {}
    if domain.get("type") != "categorical" or domain.get("size") not in (None, len(values)):
        return None
    labels = [str(label) for label in domain.get("labels") or []]
    if len(labels) != len(probabilities):
        labels = [str(i) for i in range(len(probabilities))]
    actor = None
    for edge in cir.edges:
        if edge.target == variable.id and edge.kind is EdgeKind.CONTAINS:
            holder = cir.nodes.get(edge.source)
            uid = str(holder.get("uuid") or "") if holder is not None else ""
            if UUID_TEXT.fullmatch(uid):
                actor = uid
                break
    return str(variable.get("name") or variable.id), probabilities, labels, actor


class C2SimMessageConnector(ObservationJsonlConnector):
    """Implements ``import``, ``ingest``, ``export``, ``validate_target``, and S2 ``dispatch``."""

    # ---------------------------------------------------------- admission
    def admit(self, request: AdmissionRequest) -> AdmissionResult:
        result = evaluate(self.manifest, request, missing_tools=self.missing_tools())
        if result.outcome is not Outcome.OK:
            return result
        if request.direction == "dispatch" and not request.target_is_simulation:
            result.outcome = Outcome.REFUSED
            result.reasons.append(NO_OPERATIONAL)
        result.checks.append(
            {
                "check": "c2sim_simulation_only",
                "passed": result.outcome is Outcome.OK,
                "detail": "simulation-only exercise guardrail (SPEC 23.8)",
            }
        )
        return result

    # ------------------------------------------------------------ import
    def import_(self, src: Source, opts: Options | None = None) -> OperationResult:
        params = dict(opts.params) if opts else {}
        try:
            root = xmlsafe.parse(src.data)
        except xmlsafe.XmlError as exc:
            return OperationResult.failed(
                "import", self.id, str(exc), [error(f"{CODE}-001", str(exc))]
            )
        if xmlsafe.local(root.tag) != "Message":
            reason = f"root element {xmlsafe.local(root.tag)!r} is not Message"
            return OperationResult.failed("import", self.id, reason, [error(f"{CODE}-001", reason)])
        header, diagnostics = _header_info(root)
        sec = header.get("SecurityClassificationCode", "Unclassified")
        if sec != "Unclassified":
            reason = (
                f"SecurityClassificationCode {sec!r} refused: "
                "simulation exercises must be Unclassified"
            )
            return OperationResult.refused("import", self.id, [reason])
        body = xmlsafe.child(root, "MessageBody")
        if body is None:
            return OperationResult.failed(
                "import",
                self.id,
                "missing MessageBody",
                [error(f"{CODE}-002", "missing MessageBody")],
            )
        try:
            index = index_from_declaration(params["index"]) if params.get("index") else None
        except (SpatialError, TypeError, AttributeError) as exc:
            return OperationResult.failed("import", self.id, f"index declaration: {exc}")

        origin = Origin(self.id, src.hash)
        graph = CIRGraph()
        counts: dict[str, int] = {}
        order = [0]

        def add_node(node: Node) -> None:
            node.attrs.setdefault("order", order[0])
            order[0] += 1
            graph.add_node(node)

        if body.find("./{*}SystemMessageBody") is not None:
            counts["system_messages"] = counts.get("system_messages", 0) + 1

        entity_elements = (
            body.findall("./{*}C2SIMInitializationBody/{*}ObjectDefinitions/{*}Entity")
            + body.findall("./{*}ObjectInitializationBody/{*}ObjectDefinitions/{*}Entity")
            + body.findall("./{*}DomainMessageBody/{*}OrderBody/{*}Entity")
        )
        task_elements = body.findall(
            "./{*}DomainMessageBody/{*}OrderBody/{*}Task/{*}ManeuverWarfareTask"
        )
        if len(entity_elements) + len(task_elements) > MAX_ENTITIES:
            return OperationResult.failed(
                "import", self.id, f"more than {MAX_ENTITIES} entities and tasks (GC-PRF-001)"
            )

        sides = {
            uid: _text(side, "Name") or uid
            for side in body.findall("./*/{*}ObjectDefinitions/{*}AbstractObject/{*}ForceSide")
            if (uid := _text(side, "UUID")) is not None
        }
        located: list[tuple[str, str, float, float]] = []
        health: list[tuple[str, str, str]] = []
        pending_edges: list[tuple[str, str, str, str]] = []
        used: set[str] = set()
        units_count = 0

        for ent in entity_elements:
            target = _concrete(ent)
            uid = _text(target, "UUID")
            span = Span(file=src.name, path=f"Entity/{uid}")
            if not uid:
                diagnostics.append(error(f"{CODE}-002", "Entity without UUID", span=span))
                continue
            node_id = f"c2sim:{uid}"
            if node_id in graph.nodes:
                diagnostics.append(
                    warning(f"{CODE}-002", f"duplicate entity UUID {uid}", span=span)
                )
                continue
            name = _text(target, "Name") or uid
            attrs: dict[str, Any] = {
                "name": name,
                "c2sim_type": xmlsafe.local(target.tag),
                "uuid": uid,
            }
            echelon = _text(target, "EchelonCode")
            if echelon:
                attrs["echelon"] = echelon
            descriptor = xmlsafe.child(target, "EntityDescriptor")
            side = _text(descriptor, "Side")
            if side:
                attrs["side"] = side
                if side in sides:
                    attrs["side_name"] = sides[side]
            add_node(Node(node_id, NodeKind.AGENT, origin, attrs))
            units_count += 1
            superior = _text(descriptor, "Superior")
            if superior:
                pending_edges.append((f"c2sim:{superior}", node_id, "contains", "command"))
            affiliations = (
                [] if descriptor is None else xmlsafe.children(descriptor, "AffiliatedWith")
            )
            for affiliated in affiliations:
                other = (affiliated.text or "").strip()
                if other:
                    pending_edges.append(
                        (node_id, f"c2sim:{other}", "communicates_with", "affiliated")
                    )
            pos = _geodetic(target, diagnostics, span, counts)
            if pos is not None:
                located.append((node_id, name, *pos))
            status = _find_text(target, "OperationalStatusCode")
            if status:
                if status in OPERATIONAL_STATUSES:
                    health.append((node_id, name, status))
                else:
                    diagnostics.append(
                        warning(
                            f"{CODE}-003",
                            f"OperationalStatus {status!r} is not a C2SIM 1.1 status",
                            span=span,
                        )
                    )

        for src_id, dst_id, kind_name, rel in pending_edges:
            if src_id not in graph.nodes or dst_id not in graph.nodes:
                counts["dangling"] = counts.get("dangling", 0) + 1
                diagnostics.append(
                    warning(f"{CODE}-005", f"dangling relation {src_id} -> {dst_id}")
                )
                continue
            edge_kind = EdgeKind.CONTAINS if kind_name == "contains" else EdgeKind.COMMUNICATES_WITH
            graph.add_edge(Edge(src_id, dst_id, edge_kind, origin, {"relation": rel}))

        task_names: list[str] = []
        performers: list[str] = []
        for task in task_elements:
            t_uid = _text(task, "UUID") or f"task-{len(task_names) + 1}"
            t_name = _text(task, "Name") or t_uid
            performer = _text(task, "PerformingEntity")
            if xmlsafe.child(task, "RuleOfEngagement") is not None:
                counts["roe"] = counts.get("roe", 0) + 1
            t_node_id = f"c2sim:task:{t_uid}"
            t_attrs: dict[str, Any] = {
                "name": t_name,
                "c2sim_type": "ManeuverWarfareTask",
                "uuid": t_uid,
            }
            action_code = _text(task, "TaskActionCode")
            if action_code:
                t_attrs["action_code"] = action_code
            add_node(Node(t_node_id, NodeKind.PROCESS, origin, t_attrs))
            task_names.append(t_name)
            if performer and f"c2sim:{performer}" in graph.nodes:
                performers.append(f"c2sim:{performer}")
                graph.add_edge(
                    Edge(
                        f"c2sim:{performer}",
                        t_node_id,
                        EdgeKind.CONTAINS,
                        origin,
                        {"relation": "task"},
                    )
                )

        if task_names:
            u_id = "v:u_c2sim_task"
            add_node(
                Node(
                    u_id,
                    NodeKind.VARIABLE,
                    origin,
                    {
                        "name": "u_c2sim_task",
                        "role": Role.ACTION.value,
                        "dtype": "integer",
                        "dimensions": [len(task_names), 1],
                        "domain": {
                            "type": "categorical",
                            "size": len(task_names),
                            "labels": task_names,
                        },
                        "description": "C2SIM ordered tasks",
                    },
                )
            )
            for p_id in sorted(set(performers)):
                graph.add_edge(Edge(p_id, u_id, EdgeKind.CONTROLS, origin, {"relation": "action"}))

        if units_count == 0 and not task_names:
            return OperationResult.failed(
                "import",
                self.id,
                "no C2SIM entities or tasks found",
                [*diagnostics, error(f"{CODE}-002", "no entities or tasks")],
            )

        priors = 0
        if index is not None:
            labels = [index.label(c) for c in range(index.size)]
            for node_id, name, lat, lon in located:
                try:
                    cell = index.cell((lat, lon))
                except SpatialError as exc:
                    diagnostics.append(warning(f"{CODE}-006", f"{name}: {exc}"))
                    continue
                _add_prior_factor(
                    graph,
                    origin,
                    node_id,
                    _safe_name(f"pos_{name}", used),
                    labels,
                    cell,
                    f"position of {name}",
                    order,
                )
                priors += 1
        elif located:
            counts["unindexed"] = len(located)

        for node_id, name, status in health:
            _add_prior_factor(
                graph,
                origin,
                node_id,
                _safe_name(f"health_{name}", used),
                list(OPERATIONAL_STATUSES),
                OPERATIONAL_STATUSES.index(status),
                f"operational status of {name}",
                order,
            )
            priors += 1

        graph.metadata = {
            "model_kind": "discrete",
            "model_kinds": ["factored", "multi_agent"],
            "c2sim": {
                "namespace": _namespace(root.tag) or C2SIM_NS,
                "protocol": header.get("Protocol", "C2SIM"),
                "protocol_version": header.get("ProtocolVersion"),
                "message_id": header.get("MessageID"),
                "conversation_id": header.get("ConversationID"),
                "sending_time": header.get("SendingTime"),
                "security_classification": sec,
                **(
                    {"index": {"declaration": index.declaration(), "hash": index_hash(index)}}
                    if index is not None
                    else {}
                ),
            },
            "completion_required": [
                "dynamics (B) of every position and operational-status factor",
                "observation models (A) and preferences (C)",
            ],
        }
        loss = self._import_loss(counts)
        return OperationResult(
            "import",
            self.id,
            Outcome.OK,
            diagnostics=diagnostics + validate(graph),
            inputs=[src.ref()],
            cir=graph,
            loss=loss,
            data={
                "units": units_count,
                "tasks": len(task_names),
                "priors": priors,
            },
        ).settle()

    # ------------------------------------------------------------ ingest
    def ingest(self, src: Source, opts: Options | None = None) -> OperationResult:
        params = dict(opts.params) if opts else {}
        try:
            root = xmlsafe.parse(src.data)
        except xmlsafe.XmlError as exc:
            return OperationResult.failed(
                "ingest", self.id, str(exc), [error(f"{CODE}-001", str(exc))]
            )
        if xmlsafe.local(root.tag) != "Message":
            reason = f"root element {xmlsafe.local(root.tag)!r} is not Message"
            return OperationResult.failed("ingest", self.id, reason, [error(f"{CODE}-001", reason)])
        header, diagnostics = _header_info(root)
        sec = header.get("SecurityClassificationCode", "Unclassified")
        if sec != "Unclassified":
            return OperationResult.refused(
                "ingest",
                self.id,
                [
                    f"SecurityClassificationCode {sec!r} refused: "
                    "exercise reports must be Unclassified"
                ],
            )
        try:
            index = index_from_declaration(params["index"]) if params.get("index") else None
        except (SpatialError, TypeError, AttributeError) as exc:
            return OperationResult.failed("ingest", self.id, f"index declaration: {exc}")

        stamp_raw = header.get("SendingTime") or DEFAULT_TIME
        try:
            stamp = normalize(stamp_raw).utc
        except TimeError as exc:
            return OperationResult.failed(
                "ingest", self.id, f"SendingTime: {exc}", [error(f"{CODE}-003", str(exc))]
            )

        reports = root.findall("./{*}MessageBody/{*}DomainMessageBody/{*}ReportBody")
        if not reports:
            return OperationResult.unsupported("ingest", self.id, "no ReportBody in C2SIM message")

        signed = bool(params.get("signed", False))
        trust_mapping = str(params.get("trust_mapping", "generic"))
        counts: dict[str, int] = {}
        lines: list[str] = []
        obs_map: dict[str, Any] = {
            k: dict(v) for k, v in (params.get("observation_map") or {}).items()
        }

        # Each report item is stamped with its TimeOfObservation when that is a DateTime.
        times: dict[int, str] = {}
        for report in reports:
            for item in report.iterfind("./{*}ReportContent/*"):
                observed = _text(item, "TimeOfObservation", "DateTime", "IsoDateTime")
                if observed is None:
                    continue
                try:
                    times[id(item)] = normalize(observed).utc
                except TimeError as exc:
                    return OperationResult.failed(
                        "ingest",
                        self.id,
                        f"TimeOfObservation: {exc}",
                        [error(f"{CODE}-003", str(exc))],
                    )

        def when(item: Element) -> str:
            if id(item) in times:
                return times[id(item)]
            counts["report_time"] = counts.get("report_time", 0) + 1
            return stamp

        def emit_reading(factor: str, source: str, at: str, payload: dict[str, Any]) -> None:
            obs_map.setdefault(factor, {}).setdefault("trust_mapping", trust_mapping)
            rec = {
                "time": at,
                "time_source": "declared",
                "factor": factor,
                "source": source,
                "signed": signed,
                "native_trust": "T1" if signed else "T0",
                **payload,
            }
            lines.append(json.dumps(rec, sort_keys=True) + "\n")

        has_disc = bool((obs_map.get("o_c2sim_observation") or {}).get("discretize"))
        for report in reports:
            reporter = (
                _text(report, "ReportingEntity")
                or header.get("FromSendingSystem")
                or "c2sim:unknown"
            )
            report_id = _text(report, "ReportID") or ""
            for content in xmlsafe.children(report, "ReportContent"):
                pos_rep = xmlsafe.child(content, "PositionReportContent")
                if pos_rep is not None:
                    at = when(pos_rep)
                    subject = _text(pos_rep, "SubjectEntity") or reporter
                    span = Span(file=src.name, path=f"ReportBody/{report_id}/PositionReportContent")
                    coords = _geodetic(pos_rep, diagnostics, span, counts)
                    if coords is not None:
                        if index is not None:
                            try:
                                cell = index.cell(coords)
                                emit_reading(
                                    "o_c2sim_position",
                                    reporter,
                                    at,
                                    {
                                        "index": cell,
                                        "c2sim": {"subject": subject, "report_id": report_id},
                                    },
                                )
                            except SpatialError as exc:
                                diagnostics.append(warning(f"{CODE}-006", f"{subject}: {exc}"))
                        else:
                            counts["unindexed"] = counts.get("unindexed", 0) + 1
                            emit_reading(
                                "o_c2sim_position",
                                reporter,
                                at,
                                {
                                    "vector": [coords[0], coords[1]],
                                    "c2sim": {"subject": subject, "report_id": report_id},
                                },
                            )
                    status = _find_text(pos_rep, "OperationalStatusCode")
                    if status in OPERATIONAL_STATUSES:
                        emit_reading(
                            "o_c2sim_health",
                            reporter,
                            at,
                            {
                                "index": OPERATIONAL_STATUSES.index(status),
                                "c2sim": {
                                    "subject": subject,
                                    "status": status,
                                    "report_id": report_id,
                                },
                            },
                        )
                    if _text(pos_rep, "Speed") or _text(pos_rep, "HeadingAngle"):
                        counts["kinematics"] = counts.get("kinematics", 0) + 1

                task_status = xmlsafe.child(content, "TaskStatus")
                if task_status is not None:
                    code = _text(task_status, "TaskStatusCode")
                    current_task = _text(task_status, "CurrentTask") or ""
                    if code in TASK_STATUSES:
                        emit_reading(
                            "o_c2sim_task_status",
                            reporter,
                            when(task_status),
                            {
                                "index": TASK_STATUSES.index(code),
                                "c2sim": {
                                    "task": current_task,
                                    "status": code,
                                    "report_id": report_id,
                                },
                            },
                        )
                    else:
                        diagnostics.append(
                            warning(f"{CODE}-003", f"unknown TaskStatusCode {code!r}")
                        )

                obs_rep = xmlsafe.child(content, "ObservationReportContent")
                if obs_rep is not None:
                    at = when(obs_rep)
                    for obs_el in xmlsafe.children(obs_rep, "Observation"):
                        for kind in OBSERVATION_KINDS:
                            observation = xmlsafe.child(obs_el, kind)
                            if observation is None:
                                continue
                            val = _observation_value(kind, observation)
                            if val is None:
                                diagnostics.append(
                                    warning(f"{CODE}-003", f"{kind} reports no value")
                                )
                                continue
                            detail: dict[str, Any] = {
                                "observation_kind": kind,
                                "value": val,
                                "report_id": report_id,
                            }
                            observed_actor = _text(observation, "ActorReference")
                            if observed_actor is not None:
                                detail["subject"] = observed_actor
                            confidence = _text(observation, "ConfidenceLevel")
                            if confidence is not None:
                                try:
                                    level = float(confidence)
                                except ValueError:
                                    level = math.nan
                                if math.isfinite(level):
                                    detail["confidence"] = level
                                else:
                                    diagnostics.append(
                                        warning(
                                            f"{CODE}-003",
                                            f"{kind} ConfidenceLevel {confidence!r} is not finite",
                                        )
                                    )
                            counts["observations"] = counts.get("observations", 0) + 1
                            emit_reading(
                                "o_c2sim_observation",
                                reporter,
                                at,
                                {
                                    **(
                                        {"label": val}
                                        if has_disc
                                        else {"index": OBSERVATION_KINDS.index(kind)}
                                    ),
                                    "c2sim": detail,
                                },
                            )

        if not lines:
            return OperationResult.failed(
                "ingest", self.id, "no usable report items in ReportBody", diagnostics
            )

        inner_params = {
            k: v
            for k, v in params.items()
            if k in ("trust_profile", "stream", "model", "model_cir", "session")
        }
        inner_params["observation_map"] = obs_map
        result = super().ingest(
            Source(f"{src.name}.readings.jsonl", "".join(lines).encode("utf-8")),
            Options(params=inner_params),
        )
        result.inputs = [src.ref()]
        result.diagnostics = diagnostics + result.diagnostics
        result.loss = self._ingest_loss(counts)
        if result.outcome in (Outcome.OK, Outcome.OK_WITH_WARNINGS):
            result.outcome = Outcome.OK
        return result.settle()

    # ------------------------------------------------------------ export
    def export(self, cir: CIRGraph, opts: Options | None = None) -> OperationResult:
        params = dict(opts.params) if opts else {}
        nodes = sorted(cir.nodes.values(), key=lambda x: x.id)
        beliefs = [n for n in nodes if n.kind is NodeKind.DISTRIBUTION and n.get("family") == "D"]
        variables = [n for n in nodes if n.kind is NodeKind.VARIABLE]
        if not beliefs and not variables:
            return OperationResult.unsupported(
                "export",
                self.id,
                "CIR has no initial-state beliefs (D) or variables to export as an overlay",
            )

        sender = str(params.get("sender") or "GNN-CONNECTOR-SIM")
        receiver = str(params.get("receiver") or "SIM-EX-OVERLAY")
        try:
            sending_time = normalize(str(params.get("sending_time") or DEFAULT_TIME)).utc
        except TimeError as exc:
            return OperationResult.failed(
                "export", self.id, f"sending_time: {exc}", [error(f"{CODE}-003", str(exc))]
            )
        if not ISO_DATE_TIME.fullmatch(sending_time):
            reason = f"sending_time {sending_time!r}: C2SIM IsoDateTime has whole seconds"
            return OperationResult.failed("export", self.id, reason, [error(f"{CODE}-003", reason)])
        seed = cir.graph_id
        ids: dict[str, str] = {}
        for key, prefix in (("message_id", "msg"), ("conversation_id", "conv")):
            ids[key] = str(
                params.get(key) or uuid.uuid5(uuid.NAMESPACE_URL, f"c2sim:{prefix}:{seed}")
            )
            if not UUID_TEXT.fullmatch(ids[key]):
                reason = f"{key} {ids[key]!r} is not a UUID"
                return OperationResult.failed(
                    "export", self.id, reason, [error(f"{CODE}-003", reason)]
                )
        rep_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"c2sim:rep:{seed}"))
        # FromSender, ToReceiver and ReportingEntity are UUIDs; the systems get name-based ones.
        from_sender = str(uuid.uuid5(uuid.NAMESPACE_URL, f"c2sim:system:{sender}"))
        to_receiver = str(uuid.uuid5(uuid.NAMESPACE_URL, f"c2sim:system:{receiver}"))

        def sub(parent: Element, tag: str, text: str | None = None) -> Element:
            element = ET.SubElement(parent, f"{{{C2SIM_NS}}}{tag}")
            element.text = text
            return element

        root = ET.Element(f"{{{C2SIM_NS}}}Message")
        hdr = sub(root, "C2SIMHeader")
        for tag, val in (
            ("CommunicativeActTypeCode", "Inform"),
            ("ConversationID", ids["conversation_id"]),
            ("FromSendingSystem", sender),
            ("MessageID", ids["message_id"]),
            ("Protocol", "C2SIM"),
            ("ProtocolVersion", "1.0.2"),
            ("SecurityClassificationCode", "Unclassified"),
        ):
            sub(hdr, tag, val)
        sub(sub(hdr, "SendingTime"), "IsoDateTime", sending_time)
        sub(hdr, "ToReceivingSystem", receiver)
        rbody = sub(sub(sub(root, "MessageBody"), "DomainMessageBody"), "ReportBody")
        sub(rbody, "FromSender", from_sender)
        sub(rbody, "ToReceiver", to_receiver)

        def report_content() -> Element:
            content = sub(sub(rbody, "ReportContent"), "ObservationReportContent")
            sub(sub(sub(content, "TimeOfObservation"), "DateTime"), "IsoDateTime", sending_time)
            return content

        exported = unexpressed = observations = 0
        for dist in beliefs:
            belief = _belief(cir, dist)
            if belief is None:
                unexpressed += 1
                continue
            name, probabilities, labels, actor = belief
            content = report_content()
            health = tuple(labels) == OPERATIONAL_STATUSES
            for label, probability in zip(labels, probabilities, strict=True):
                obs = sub(
                    sub(content, "Observation"),
                    "HealthObservation" if health else "NameObservation",
                )
                if actor is not None:
                    sub(obs, "ActorReference", actor)
                sub(obs, "ConfidenceLevel", repr(probability))
                if health:
                    status = sub(sub(obs, "EntityHealthStatus"), "OperationalStatus")
                    sub(status, "OperationalStatusCode", label)
                else:
                    sub(obs, "Name", f"{name}={label}")
                observations += 1
            exported += 1
        if exported == 0:
            if not variables:
                return OperationResult.unsupported(
                    "export",
                    self.id,
                    "no D distribution is a probability vector over one categorical variable",
                )
            for var in variables:
                obs = sub(sub(report_content(), "Observation"), "NameObservation")
                sub(obs, "Name", str(var.get("name") or var.id))
                observations += 1
        sub(rbody, "ReportID", rep_id)
        sub(rbody, "ReportingEntity", from_sender)

        ET.indent(root, space="  ")
        xml_bytes = (
            b'<?xml version="1.0" encoding="UTF-8"?>\n'
            + ET.tostring(
                root,
                encoding="utf-8",
                xml_declaration=False,
                default_namespace=C2SIM_NS,
            )
            + b"\n"
        )

        loss = LossReport(self.id, "export", self.claimed_level("export") or Level.L1)
        loss.add(
            LossItem(
                "LOSS-C2SIM-GENERATIVE-MODEL",
                LossSeverity.INFO,
                "likelihood (A), transition (B) and preference (C) tensors and the GNN "
                "dynamics stay GNN-side; the C2SIM overlay carries initial-state beliefs (D) "
                "as observation confidence levels",
                recoverable_via="GNN source",
            )
        )
        if unexpressed:
            loss.add(
                LossItem(
                    "LOSS-C2SIM-BELIEF",
                    LossSeverity.WARN,
                    f"{unexpressed} D distribution(s) that are not a probability vector over "
                    "one categorical variable were not exported",
                )
            )
        name = str(params.get("name") or "overlay")
        artifact = Artifact(f"{name}.c2sim.xml", MEDIA_TYPE, xml_bytes)
        return OperationResult(
            "export",
            self.id,
            Outcome.OK,
            artifacts=[artifact],
            loss=loss,
            data={
                "message_id": ids["message_id"],
                "conversation_id": ids["conversation_id"],
                "overlay_entries": exported or len(variables),
                "beliefs": exported,
                "observations": observations,
                "security_classification": "Unclassified",
            },
        ).settle()

    # ---------------------------------------------------- validate_target
    def validate_target(self, artifact: Artifact) -> OperationResult:
        try:
            root = xmlsafe.parse(artifact.data)
        except xmlsafe.XmlError as exc:
            return OperationResult.failed(
                "validate_target", self.id, str(exc), [error(f"{CODE}-001", str(exc))]
            )
        diagnostics: list[Diagnostic] = []
        if xmlsafe.local(root.tag) != "Message":
            diagnostics.append(
                error(f"{CODE}-001", f"root element {xmlsafe.local(root.tag)!r} is not Message")
            )
        ns = _namespace(root.tag)
        if ns != C2SIM_NS:
            diagnostics.append(error(f"{CODE}-001", f"namespace {ns!r} is not {C2SIM_NS!r}"))
        header, hdr_diags = _header_info(root)
        diagnostics.extend(hdr_diags)
        sec = header.get("SecurityClassificationCode")
        if sec is not None and sec != "Unclassified":
            diagnostics.append(
                error(
                    f"{CODE}-007",
                    f"SecurityClassificationCode {sec!r} refused: "
                    "simulation exercises must be Unclassified",
                )
            )
        if xmlsafe.child(root, "MessageBody") is None:
            diagnostics.append(error(f"{CODE}-002", "missing MessageBody"))
        return OperationResult(
            "validate_target",
            self.id,
            Outcome.OK,
            inputs=[artifact.ref()],
            diagnostics=diagnostics,
            data={
                "namespace": ns,
                "message_id": header.get("MessageID"),
                "security_classification": sec,
                "valid": not diagnostics,
            },
        ).settle()

    # ----------------------------------------------------------- dispatch
    def dispatch(self, artifact: Artifact, target: str) -> OperationResult:
        if target.split(":", 1)[0] != "simulation":
            return OperationResult.refused(
                "dispatch", self.id, [f"{NO_OPERATIONAL}; got {target!r}"]
            )
        checked = self.validate_target(artifact)
        if not checked.outcome.succeeded:
            return OperationResult(
                "dispatch",
                self.id,
                Outcome.REFUSED
                if any(d.code == f"{CODE}-007" for d in checked.diagnostics)
                else Outcome.FAILED,
                inputs=[artifact.ref()],
                diagnostics=checked.diagnostics,
                reasons=checked.reasons or ["C2SIM artifact failed validation"],
            )
        return OperationResult(
            "dispatch",
            self.id,
            Outcome.OK,
            inputs=[artifact.ref()],
            data={
                "target": target,
                "message_id": checked.data.get("message_id"),
                "receipt": {
                    "kind": "simulation",
                    "artifact_hash": artifact.hash,
                    "message_id": checked.data.get("message_id"),
                    "target": target,
                },
            },
        ).settle()

    # ------------------------------------------------------------ helpers
    def _import_loss(self, counts: Mapping[str, int]) -> LossReport:
        loss = LossReport(self.id, "import", self.claimed_level("import") or Level.L1)
        table = {
            "relative_coords": (
                "LOSS-C2SIM-COORDINATES",
                "RelativeLocation coordinate(s) not converted",
                LossSeverity.WARN,
            ),
            "unindexed": (
                "LOSS-C2SIM-POSITION",
                "GeodeticCoordinate location(s) without a declared spatial index",
                LossSeverity.INFO,
            ),
            "elevation": ("LOSS-C2SIM-ELEVATION", "altitude value(s) dropped", LossSeverity.INFO),
            "roe": (
                "LOSS-C2SIM-ROE",
                "RuleOfEngagement annotation(s) not modeled as constraints",
                LossSeverity.INFO,
            ),
            "system_messages": (
                "LOSS-C2SIM-SYSTEM-MESSAGE",
                "SystemMessageBody control frame(s) skipped",
                LossSeverity.INFO,
            ),
            "dangling": (
                "LOSS-C2SIM-DANGLING",
                "relation(s) referencing entity UUIDs not in the message",
                LossSeverity.WARN,
            ),
        }
        for key, (code, detail, severity) in table.items():
            if counts.get(key):
                loss.add(LossItem(code, severity, f"{counts[key]} {detail}"))
        return loss

    def _ingest_loss(self, counts: Mapping[str, int]) -> LossReport:
        loss = LossReport(self.id, "ingest", self.claimed_level("ingest") or Level.L1)
        if counts.get("relative_coords"):
            loss.add(
                LossItem(
                    "LOSS-C2SIM-COORDINATES",
                    LossSeverity.WARN,
                    f"{counts['relative_coords']} RelativeLocation report(s) not converted",
                )
            )
        if counts.get("unindexed"):
            loss.add(
                LossItem(
                    "LOSS-C2SIM-POSITION",
                    LossSeverity.INFO,
                    f"{counts['unindexed']} GeodeticCoordinate report(s) kept as "
                    "raw [lat, lon] without spatial index",
                )
            )
        if counts.get("report_time"):
            loss.add(
                LossItem(
                    "LOSS-C2SIM-TIME",
                    LossSeverity.WARN,
                    f"{counts['report_time']} report item(s) without a DateTime "
                    "TimeOfObservation stamped with the SendingTime",
                )
            )
        if counts.get("observations"):
            loss.add(
                LossItem(
                    "LOSS-C2SIM-OBSERVATION",
                    LossSeverity.INFO,
                    f"{counts['observations']} observation(s) recorded by kind, or by value "
                    "under a declared discretization; their subjects and confidence levels "
                    "are kept only in each record's raw hash",
                )
            )
        if counts.get("kinematics"):
            loss.add(
                LossItem(
                    "LOSS-C2SIM-KINEMATICS",
                    LossSeverity.INFO,
                    f"{counts['kinematics']} Speed/HeadingAngle report field(s) not modeled",
                )
            )
        return loss
