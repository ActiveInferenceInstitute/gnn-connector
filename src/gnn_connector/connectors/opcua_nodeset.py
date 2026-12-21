"""``opcua.nodeset``: OPC UA information models (NodeSet2 XML) as observation and action schemas.

A NodeSet2 document (``UANodeSet.xsd``, namespace
``http://opcfoundation.org/UA/2011/03/UANodeSet.xsd``) publishes an address
space: objects and their types, variables, methods and data types. Companion
specifications are published this way. ``import`` reads one document (S0,
pure data; nothing is read from a server and no method is ever called):

* every ``UAObjectType`` and ``UAObject`` is an ``Agent`` (``variant:
  object_type`` / ``object``) nested by the hierarchical references
  ``HasComponent``, ``HasOrderedComponent``, ``HasProperty``, ``Organizes``
  and ``HasAddIn`` (either direction) or ``ParentNodeId``;
* every scalar data variable becomes a variable of its object: ``Boolean`` and
  enumerations (``UADataType`` subtypes of ``Enumeration`` with their
  ``Definition`` fields, or ``EnumStrings`` / ``TrueState``-``FalseState``) are
  categorical, numeric types continuous; ``HasProperty`` children are
  parameters, component variables observations, writable ones
  (``AccessLevel`` bit ``CurrentWrite``) actions (set-points);
* a variable's ``EngineeringUnits`` (``EUInformation`` display name, through
  the unit registry) and ``EURange`` (``Low``/``High``) become ``units`` and
  ``domain.bounds``; a scalar ``Value`` becomes ``value``;
* the methods of an object -> one categorical action of method names.

Arrays, structures, strings and other non-numeric values, views, reference
types, variable types and method arguments are loss items.

``ingest`` reads the same document's variables through OPC UA, from a local
test server only. A separate interpreter with asyncua runs
``data/tools/opcua_read.py`` in a lease. It starts asyncua's
server on the loopback interface with the NodeSet loaded and, for each declared
sample, sets the sample's values on that server and reads the variables back
through an asyncua client. Each ``Good`` reading becomes an observation record
stamped with its source timestamp. No other server is contacted, nothing is
written anywhere else, and no method is called. Reading a remote endpoint is
not implemented.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any
from xml.etree.ElementTree import Element

from gnn_connector.cir.graph import Node, Origin, Role
from gnn_connector.connectors import xmlsafe
from gnn_connector.connectors.base import Connector, Options, Source
from gnn_connector.connectors.observation import ObservationJsonlConnector
from gnn_connector.connectors.schemabuild import (
    SchemaBuilder,
    categorical,
    continuous,
    finite,
    import_result,
)
from gnn_connector.connectors.toolscript import ScriptResult, run_script
from gnn_connector.connectors.xmlsafe import child, children, local
from gnn_connector.core.admission import AdmissionRequest, AdmissionResult, evaluate
from gnn_connector.core.diagnostics import Diagnostic, Span, error, warning
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import OperationResult
from gnn_connector.core.time import TimeError, normalize

ID = "opcua.nodeset"
UANS = "http://opcfoundation.org/UA/2011/03/UANodeSet.xsd"
TYPES = "http://opcfoundation.org/UA/2008/02/Types.xsd"
NODE_TAGS = (
    "UAObject", "UAVariable", "UAMethod", "UAView", "UAObjectType", "UAVariableType",
    "UADataType", "UAReferenceType",
)  # fmt: skip
# Standard reference types (namespace 0) by NodeId and by alias name
HIERARCHICAL = {"i=47": "HasComponent", "i=46": "HasProperty", "i=35": "Organizes",
                "i=49": "HasOrderedComponent", "i=17604": "HasAddIn"}  # fmt: skip
HAS_SUBTYPE, HAS_TYPE_DEFINITION = "i=45", "i=40"
BOOLEAN, ENUMERATION, STRUCTURE = "i=1", "i=29", "i=22"
NUMERIC = {
    "i=2": "SByte", "i=3": "Byte", "i=4": "Int16", "i=5": "UInt16", "i=6": "Int32",
    "i=7": "UInt32", "i=8": "Int64", "i=9": "UInt64", "i=10": "Float", "i=11": "Double",
    "i=26": "Number", "i=27": "Integer", "i=28": "UInteger", "i=50": "Decimal",
}  # fmt: skip
INTEGERS = {"i=2", "i=3", "i=4", "i=5", "i=6", "i=7", "i=8", "i=9", "i=27", "i=28"}
METADATA_PROPERTIES = {"EngineeringUnits", "EURange", "EnumStrings", "TrueState", "FalseState",
                       "InstrumentRange", "ValuePrecision", "Definition", "EnumValues",
                       "InputArguments", "OutputArguments"}  # fmt: skip
UNIT_ALIASES = {"°C": "Cel", "°F": "[degF]", "1/min": "/min", "1/s": "/s", "rpm": "[rpm]",
                "l": "L", "l/min": "L/min", "l/h": "L/h", "m³/h": "m3/h", "Nm": "N.m",
                "kWh": "kW.h", "Ω": "Ohm", "°": "deg", "µm": "um", "µs": "us", "psi": "[psi]",
                "percent": "%"}  # fmt: skip
TOOL, SCRIPT = "opcua", "opcua_read.py"
NODESET_FILE, REQUEST_FILE = "model.NodeSet2.xml", "request.json"
MAX_SAMPLES = 1000
PASSED_ON = ("trust_profile", "stream", "model_cir", "factor", "session")


class NodesetError(ValueError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass
class UaNode:
    tag: str
    node_id: str
    browse_name: str
    element: Element
    refs: list[tuple[str, str, bool]] = field(default_factory=list)  # (type, target, forward)

    @property
    def name(self) -> str:
        return self.browse_name.split(":", 1)[-1] if ":" in self.browse_name else self.browse_name


def _kids(element: Element, block: str, name: str) -> list[Element]:
    """The ``name`` children of ``element``'s ``block`` child (none when it is absent)."""
    found = child(element, block)
    return children(found, name) if found is not None else []


def _text(element: Element | None) -> str | None:
    return None if element is None else (element.text or "").strip()


def _body(value: Element | None) -> Iterator[Element]:
    """Elements inside a ``Value`` (any namespace, the ``uax`` types included)."""
    if value is not None:
        yield from value.iter()


def _boolean(text: str, where: str) -> bool:
    value = text.strip().lower()
    if value not in ("true", "1", "false", "0"):
        raise NodesetError("GC-OPCUA-003", f"{where}: invalid Boolean {text!r}")
    return value in ("true", "1")


def _integer(element: Element, key: str, default: str) -> int:
    try:
        return int(element.get(key, default))
    except ValueError as exc:
        raise NodesetError("GC-OPCUA-003", f"{element.get('NodeId')}: invalid {key}") from exc


class _Reader:
    def __init__(self, root: Element, origin: Origin) -> None:
        self.root = root
        self.b = SchemaBuilder(origin, unit_aliases=UNIT_ALIASES)
        self.aliases = {
            str(a.get("Alias")): _text(a) or "" for a in _kids(root, "Aliases", "Alias")
        }
        self.nodes: dict[str, UaNode] = {}
        self.dropped: dict[str, list[str]] = {}
        for element in root:
            if local(element.tag) not in NODE_TAGS:
                continue
            node_id = element.get("NodeId")
            if not node_id or node_id in self.nodes:
                raise NodesetError("GC-OPCUA-002", f"NodeId {node_id!r} missing or repeated")
            node = UaNode(
                local(element.tag), node_id, str(element.get("BrowseName") or node_id), element
            )
            refs = child(element, "References")
            for ref in children(refs, "Reference") if refs is not None else []:
                kind = self.resolve(str(ref.get("ReferenceType")))
                forward = _boolean(ref.get("IsForward", "true"), f"{node_id} IsForward")
                node.refs.append((kind, self.resolve(_text(ref) or ""), forward))
            self.nodes[node_id] = node
        if not self.nodes:
            raise NodesetError("UNSUPPORTED", "the NodeSet defines no node")
        self.children: dict[str, list[tuple[str, str]]] = {}
        self.parent: dict[str, str] = {}
        self.supertype: dict[str, str] = {}
        self.typedef: dict[str, str] = {}
        self._link()

    def resolve(self, node_id: str) -> str:
        """An alias (``HasComponent``, ``Double``) to its NodeId; NodeIds pass through."""
        node_id = node_id.strip()
        return self.aliases.get(node_id, node_id)

    def drop(self, code: str, what: str) -> None:
        self.dropped.setdefault(code, []).append(what)

    def _link(self) -> None:
        for node in self.nodes.values():
            for kind, target, forward in node.refs:
                if kind in HIERARCHICAL:
                    parent, kid = (node.node_id, target) if forward else (target, node.node_id)
                    if kid not in self.parent and parent != kid:
                        self.parent[kid] = parent
                        self.children.setdefault(parent, []).append((HIERARCHICAL[kind], kid))
                elif kind == HAS_SUBTYPE and not forward:
                    self.supertype[node.node_id] = target
                elif kind == HAS_SUBTYPE and forward:
                    self.supertype.setdefault(target, node.node_id)
                elif kind == HAS_TYPE_DEFINITION and forward:
                    self.typedef[node.node_id] = target
            parent_attr = node.element.get("ParentNodeId")
            if parent_attr and node.node_id not in self.parent:
                parent_id = self.resolve(parent_attr)
                self.parent[node.node_id] = parent_id
                self.children.setdefault(parent_id, []).append(("HasComponent", node.node_id))

    # -- data types --------------------------------------------------------------
    def base_type(self, data_type: str, depth: int = 0) -> str:
        """The nearest standard base of ``data_type`` (its own id when not resolvable)."""
        if depth > 32 or data_type in NUMERIC or data_type in (BOOLEAN, ENUMERATION, STRUCTURE):
            return data_type
        parent = self.supertype.get(data_type)
        return self.base_type(parent, depth + 1) if parent else data_type

    def enum_fields(self, data_type: str) -> tuple[list[str], list[int | None]] | None:
        """(names, wire values) of an enumeration defined in the NodeSet."""
        node = self.nodes.get(data_type)
        if node is None or node.tag != "UADataType":
            return None
        definition = child(node.element, "Definition")
        fields = children(definition, "Field") if definition is not None else []
        if not fields:
            return None
        values = [
            int(str(f.get("Value"))) if str(f.get("Value")).lstrip("-").isdigit() else None
            for f in fields
        ]
        return [str(f.get("Name")) for f in fields], values

    # -- variables ---------------------------------------------------------------
    def properties(self, node_id: str) -> dict[str, UaNode]:
        return {
            self.nodes[kid].name: self.nodes[kid]
            for _, kid in self.children.get(node_id, [])
            if kid in self.nodes and self.nodes[kid].tag == "UAVariable"
        }

    def domain(self, var: UaNode, where: str) -> tuple[dict[str, Any], dict[str, Any]] | None:
        element = var.element
        data_type = self.resolve(element.get("DataType", "i=24"))
        rank = _integer(element, "ValueRank", "-1")
        if rank != -1:
            self.drop("LOSS-OPCUA-ARRAY", where)
            return None
        base = self.base_type(data_type)
        props = self.properties(var.node_id)
        attrs: dict[str, Any] = {"opcua_data_type": data_type}
        if base == BOOLEAN:
            labels = ["false", "true"]
            false, true = props.get("FalseState"), props.get("TrueState")
            if false is not None and true is not None:
                texts = [self.localized(false), self.localized(true)]
                if all(texts):
                    attrs["state_names"] = texts
            return categorical(labels), attrs
        if base == ENUMERATION:
            fields = self.enum_fields(data_type)
            if fields is None:
                self.drop(
                    "LOSS-OPCUA-TYPE", f"{where} (enumeration {data_type} not in the NodeSet)"
                )
                return None
            return categorical(fields[0]), {**attrs, "enum_values": fields[1]}
        if base in NUMERIC:
            strings = props.get("EnumStrings")
            strings_list = self.localized_list(strings) if strings is not None else []
            if strings_list:
                return categorical(strings_list), {**attrs, "enum_strings": True}
            if base in INTEGERS:
                attrs["dtype"] = "integer"
            low = high = None
            eurange = props.get("EURange")
            if eurange is not None:
                low, high = self.range(eurange, where)
            units = props.get("EngineeringUnits")
            if units is not None:
                symbol, unece = self.eu_information(units)
                if unece is not None:
                    attrs["unece_unit_id"] = unece
                if symbol:
                    attrs["_unit"] = symbol
            return continuous(1, low, high), attrs
        if base == STRUCTURE:
            self.drop("LOSS-OPCUA-STRUCTURE", where)
        else:
            self.drop("LOSS-OPCUA-TYPE", f"{where} ({data_type})")
        return None

    def localized(self, var: UaNode) -> str | None:
        for element in _body(child(var.element, "Value")):
            if local(element.tag) == "Text":
                return _text(element)
        return None

    def localized_list(self, var: UaNode) -> list[str]:
        return [
            _text(e) or "" for e in _body(child(var.element, "Value")) if local(e.tag) == "Text"
        ]

    def range(self, var: UaNode, where: str) -> tuple[float | None, float | None]:
        values = {local(e.tag): _text(e) or "" for e in _body(child(var.element, "Value"))}
        try:
            low = float(values["Low"]) if values.get("Low") else None
            high = float(values["High"]) if values.get("High") else None
        except ValueError:
            raise NodesetError("GC-OPCUA-003", f"{where}: EURange is not numeric") from None
        return finite(low), finite(high)

    def eu_information(self, var: UaNode) -> tuple[str | None, int | None]:
        symbol = unece = None
        for element in _body(child(var.element, "Value")):
            tag = local(element.tag)
            if tag == "UnitId" and (_text(element) or "").lstrip("-").isdigit():
                unece = int(str(_text(element)))
            elif tag == "DisplayName":
                text = next((t for t in element.iter() if local(t.tag) == "Text"), None)
                symbol = _text(text) if text is not None else _text(element)
        return symbol, unece

    def value(self, var: UaNode, domain: dict[str, Any]) -> Any:
        value = child(var.element, "Value")
        if value is None or len(value) == 0:
            return None
        scalar = value[0]
        text = _text(scalar)
        if not text or len(scalar):
            return None
        if domain["type"] == "categorical" and local(scalar.tag) == "Boolean":
            return _boolean(text, var.node_id)
        try:
            if domain["type"] == "categorical":
                return int(text)
            number = float(text)
            if not math.isfinite(number):
                raise ValueError("non-finite number")
            return number
        except ValueError as exc:
            raise NodesetError("GC-OPCUA-003", f"{var.node_id}: invalid value {text!r}") from exc

    # -- building ----------------------------------------------------------------
    def build(self) -> None:
        agents: dict[str, Node] = {}
        holders = [n for n in self.nodes.values() if n.tag in ("UAObject", "UAObjectType")]
        for node in sorted(holders, key=lambda n: self._depth(n.node_id)):
            parent = self._holder(node.node_id, agents)
            label = node.name if parent is None else f"{parent.get('name')}_{node.name}"
            attrs: dict[str, Any] = {"node_id": node.node_id, "browse_name": node.browse_name}
            if node.node_id in self.typedef:
                target = self.typedef[node.node_id]
                attrs["type_definition"] = (
                    self.nodes[target].browse_name if target in self.nodes else target
                )
            if _boolean(node.element.get("IsAbstract", "false"), f"{node.node_id} IsAbstract"):
                attrs["abstract"] = True
            agent = self.b.agent(
                label, "object_type" if node.tag == "UAObjectType" else "object", attrs
            )
            if parent is not None:
                self.b.contain(parent.id, agent.id)
            agents[node.node_id] = agent
        methods: dict[str, list[UaNode]] = {}
        for node in self.nodes.values():
            parent_id = self.parent.get(node.node_id)
            owner = agents.get(parent_id) if parent_id else None
            if node.tag == "UAVariable":
                self.variable(node, owner, parent_id)
            elif node.tag == "UAMethod":
                methods.setdefault(owner.id if owner is not None else "", []).append(node)
            elif node.tag in ("UAView", "UAReferenceType", "UAVariableType"):
                self.drop("LOSS-OPCUA-NODECLASS", f"{node.tag} {node.browse_name}")
            elif node.tag == "UADataType" and self.base_type(node.node_id) == STRUCTURE:
                self.drop("LOSS-OPCUA-STRUCTURE", f"data type {node.browse_name}")
        for owner_id, nodes in sorted(methods.items()):
            names = list(dict.fromkeys(n.name for n in nodes))
            owner = self.b.graph.nodes.get(owner_id)
            label = f"{owner.get('name')}_method" if owner is not None else "method"
            action = self.b.variable(
                label,
                Role.ACTION,
                categorical(names),
                {"opcua_kind": "Method", "method_node_ids": [n.node_id for n in nodes]},
            )
            if owner is not None:
                self.b.contain(owner.id, action.id)
            args = [n.browse_name for n in nodes if any(
                self.nodes[k].name in ("InputArguments", "OutputArguments")
                for _, k in self.children.get(n.node_id, []) if k in self.nodes
            )]  # fmt: skip
            for name in args:
                self.drop("LOSS-OPCUA-ARGUMENTS", name)

    def _depth(self, node_id: str) -> int:
        depth, seen = 0, {node_id}
        while node_id in self.parent and depth < 64:
            node_id = self.parent[node_id]
            if node_id in seen:
                raise NodesetError(
                    "GC-OPCUA-003", f"hierarchical references form a cycle at {node_id}"
                )
            seen.add(node_id)
            depth += 1
        return depth

    def _holder(self, node_id: str, agents: dict[str, Node]) -> Node | None:
        parent = self.parent.get(node_id)
        return agents.get(parent) if parent else None

    def variable(self, var: UaNode, owner: Node | None, parent_id: str | None) -> None:
        relation = next(
            (rel for rel, kid in self.children.get(parent_id or "", []) if kid == var.node_id),
            "HasComponent",
        )
        parent_node = self.nodes.get(parent_id or "")
        if parent_node is not None and parent_node.tag == "UAVariable":
            if var.name not in METADATA_PROPERTIES:
                self.drop("LOSS-OPCUA-NESTED", f"{parent_node.browse_name}/{var.browse_name}")
            return  # a variable's own properties describe it (units, ranges, labels)
        if var.name in ("InputArguments", "OutputArguments"):
            return
        where = f"{owner.get('name') if owner is not None else ''}.{var.name}"
        found = self.domain(var, where)
        if found is None:
            return
        domain, attrs = found
        unit = attrs.pop("_unit", None)
        writable = bool(_integer(var.element, "AccessLevel", "1") & 2)
        role = (
            Role.PARAMETER
            if relation == "HasProperty"
            else Role.ACTION
            if writable
            else Role.OBSERVATION
        )
        attrs.update(node_id=var.node_id, browse_name=var.browse_name, opcua_reference=relation)
        if writable:
            attrs["writable"] = True
        value = self.value(var, domain)
        if value is not None:
            attrs["value"] = value
        if var.node_id in self.typedef:
            target = self.typedef[var.node_id]
            attrs["type_definition"] = (
                self.nodes[target].browse_name if target in self.nodes else target
            )
        description = _text(child(var.element, "Description"))
        if description:
            attrs["description"] = description
        label = f"{owner.get('name')}_{var.name}" if owner is not None else var.name
        node = self.b.variable(
            label, role, domain, attrs, unit=unit if domain["type"] == "continuous" else None
        )
        if owner is not None:
            self.b.contain(owner.id, node.id)

    def losses(self) -> None:
        warn = {"LOSS-OPCUA-ARRAY", "LOSS-OPCUA-STRUCTURE"}
        details = {
            "LOSS-OPCUA-ARRAY": "array variable(s) not mapped",
            "LOSS-OPCUA-STRUCTURE": "structure-typed variable(s) or structure data type(s)",
            "LOSS-OPCUA-TYPE": "variable(s) of strings, times, identifiers or unknown types",
            "LOSS-OPCUA-NESTED": "variable(s) below other variables "
            "(other than unit, range and label properties)",
            "LOSS-OPCUA-NODECLASS": "view(s), reference type(s) or variable type(s) not mapped",
            "LOSS-OPCUA-ARGUMENTS": "method(s) whose arguments are not modeled",
        }
        for code, items in sorted(self.dropped.items()):
            self.b.lose(
                code,
                LossSeverity.WARN if code in warn else LossSeverity.INFO,
                f"{len(items)} {details[code]}",
                sorted(items),
            )


def read_nodeset(data: bytes, origin: Origin) -> _Reader:
    root = xmlsafe.parse(data)
    if local(root.tag) != "UANodeSet" or xmlsafe.namespace(root.tag) != UANS:
        raise xmlsafe.XmlError(f"root element is not {{{UANS}}}UANodeSet")
    reader = _Reader(root, origin)
    reader.build()
    reader.losses()
    uris = [_text(u) for u in _kids(root, "NamespaceUris", "Uri")]
    models = [
        {k: m.get(k) for k in ("ModelUri", "Version", "PublicationDate") if m.get(k)}
        for m in _kids(root, "Models", "Model")
    ]
    reader.b.finish(
        {
            "model_name": (models[0].get("ModelUri") if models else None)
            or "OPC UA information model",
            "model_kind": "structural",
            "opcua": {"namespace_uris": uris, "models": models, "nodes": len(reader.nodes)},
        },
        [
            "dynamics: hidden states and their transitions (an information model describes "
            "data points and types)",
            "likelihood: how each observed variable depends on the hidden states",
        ],
    )
    return reader


def _number(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise ValueError(f"{value!r} is not a finite number")
    return float(value)


@dataclass(frozen=True)
class _Point:
    """A variable ``ingest`` reads: its CIR name, NodeSet node id and how values map."""

    name: str
    node_id: str
    kind: str  # boolean, enumeration, enum_strings or continuous (as ``domain`` maps them)
    labels: tuple[str, ...] = ()
    enum_values: tuple[int | None, ...] = ()
    integer: bool = False
    units: str | None = None

    @classmethod
    def of(cls, node: Node) -> _Point:
        domain = node.get("domain") or {}
        name, node_id = str(node.get("name")), str(node.get("node_id"))
        if domain.get("type") == "continuous":
            units = node.get("units")
            return cls(
                name,
                node_id,
                "continuous",
                integer=node.get("dtype") == "integer",
                units=str(units) if units else None,
            )
        labels = tuple(str(label) for label in domain.get("labels") or ())
        if node.get("enum_values") is not None:
            return cls(name, node_id, "enumeration", labels, tuple(node.get("enum_values")))
        if node.get("enum_strings"):
            return cls(name, node_id, "enum_strings", labels)
        return cls(name, node_id, "boolean", labels)

    def wire(self, value: Any) -> bool | int | float:
        """A sample's value (a number, a boolean or a state label) as the server holds it."""
        if self.kind == "continuous":
            number = _number(value)
            if not self.integer:
                return number
            if number != int(number):
                raise ValueError(f"{value!r} is not an integer")
            return int(number)
        if self.kind == "boolean":
            if isinstance(value, bool):
                return value
            if value in ("false", "true"):
                return bool(value == "true")
            raise ValueError(f"{value!r} is not true, false, 'false' or 'true'")
        if isinstance(value, str) and value in self.labels:
            index = self.labels.index(value)
            wire = self.enum_values[index] if self.kind == "enumeration" else index
            if wire is None:
                raise ValueError(f"the enumeration field {value!r} has no integer value")
            return wire
        self.index(value)
        return int(value)

    def index(self, value: Any) -> int:
        """The state index of a categorical value the server holds."""
        if self.kind == "boolean" and isinstance(value, bool):
            return int(value)
        if self.kind != "boolean" and isinstance(value, int) and not isinstance(value, bool):
            if self.kind == "enumeration" and value in self.enum_values:
                return self.enum_values.index(value)
            if self.kind == "enum_strings" and 0 <= value < len(self.labels):
                return value
        raise ValueError(f"{value!r} is not a state of {self.name} ({', '.join(self.labels)})")

    def reading(self, value: Any, discretized: bool) -> dict[str, Any]:
        """The value fields of a reading line: ``index``, ``magnitude`` or ``vector``."""
        if self.kind != "continuous":
            return {"index": self.index(value)}
        number = _number(value)
        if discretized:
            return {"magnitude": number, **({"units": self.units} if self.units else {})}
        return {"vector": [number]}


def _points(reader: _Reader, names: Any, *, observations_only: bool = False) -> list[_Point]:
    """The variables to read: ``names``, or every observation of an object instance."""
    readable = {
        str(n.get("name")): n
        for n in reader.b.graph.nodes.values()
        if n.get("role") and n.get("node_id") and n.get("domain")
    }
    if names is None or observations_only:

        def instance_observation(node: Node) -> bool:
            holder = reader.nodes.get(reader.parent.get(str(node.get("node_id")), ""))
            return (
                node.get("role") == "observation"
                and holder is not None
                and holder.tag == "UAObject"
            )

        readable = {name: n for name, n in readable.items() if instance_observation(n)}
    if names is None and not observations_only:
        chosen = sorted(readable)
        if not chosen:
            raise NodesetError("UNSUPPORTED", "no observation variable of an object to read")
    else:
        chosen = list(names) if isinstance(names, list | tuple) else [names]
        unknown = [name for name in chosen if not isinstance(name, str) or name not in readable]
        if unknown or len(set(chosen)) != len(chosen) or not chosen:
            raise NodesetError(
                "GC-OPCUA-004",
                f"variables must name distinct variables of the NodeSet; unknown: {unknown}",
            )
    return [_Point.of(readable[name]) for name in chosen]


def _samples(points: list[_Point], raw: Any) -> list[dict[str, Any]]:
    """The read request's samples: UTC times in increasing order and the values to set."""
    if not isinstance(raw, list) or not raw or len(raw) > MAX_SAMPLES:
        raise NodesetError(
            "GC-OPCUA-004", f"ingest needs samples: 1 to {MAX_SAMPLES} {{time, values}} objects"
        )
    by_name = {p.name: p for p in points}
    out: list[dict[str, Any]] = []
    last: datetime | None = None
    for number, sample in enumerate(raw, start=1):
        where = f"sample {number}"
        if not isinstance(sample, Mapping) or "time" not in sample:
            raise NodesetError("GC-OPCUA-004", f"{where} has no time")
        try:
            utc = normalize(sample["time"]).utc
        except (TimeError, TypeError, ValueError, AttributeError) as exc:
            raise NodesetError("GC-OPCUA-004", f"{where}: time: {exc}") from None
        moment = datetime.fromisoformat(utc.replace("Z", "+00:00"))
        if last is not None and moment <= last:
            raise NodesetError("GC-OPCUA-004", f"{where}: sample times must increase")
        last = moment
        values = sample.get("values") or {}
        if not isinstance(values, Mapping):
            raise NodesetError("GC-OPCUA-004", f"{where}: values must map variable names")
        writes = []
        for name, value in sorted(values.items(), key=lambda item: str(item[0])):
            point = by_name.get(name) if isinstance(name, str) else None
            if point is None:
                raise NodesetError("GC-OPCUA-004", f"{where}: {name!r} is not a variable read")
            try:
                writes.append({"node": point.node_id, "value": point.wire(value)})
            except ValueError as exc:
                raise NodesetError("GC-OPCUA-004", f"{where}: {name}: {exc}") from None
        out.append({"time": utc, "write": writes})
    return out


def _answers(payload: Mapping[str, Any], samples: int, nodes: list[str]) -> bool:
    """Whether the read script's output has one reading per variable, in order, per sample."""
    returned = payload.get("samples")
    return (
        isinstance(returned, list)
        and len(returned) == samples
        and all(
            isinstance(sample, Mapping)
            and isinstance(sample.get("readings"), list)
            and all(isinstance(r, Mapping) for r in sample["readings"])
            and [r.get("node") for r in sample["readings"]] == nodes
            for sample in returned
        )
    )


def _expanded(node_id: str, uris: list[str]) -> str:
    """``ns=1;i=6101`` with the NodeSet's first namespace URI as ``nsu=<uri>;i=6101``."""
    head, sep, rest = node_id.partition(";")
    index = head[3:] if head.startswith("ns=") else ""
    if sep and index.isdigit() and 0 < int(index) <= len(uris):
        return f"nsu={uris[int(index) - 1]};{rest}"
    return node_id


class OpcuaNodesetConnector(Connector):
    """Import of NodeSet2 information models and ingest from a local test server
    (``opcua.nodeset.yaml``)."""

    def admit(self, request: AdmissionRequest) -> AdmissionResult:
        # Only ingest needs the separate asyncua interpreter.
        missing = self.missing_tools() if request.direction == "ingest" else []
        return evaluate(self.manifest, request, missing_tools=missing)

    def import_(self, src: Source, opts: Options | None = None) -> OperationResult:
        try:
            reader = read_nodeset(src.data, Origin(self.id, src.hash))
        except xmlsafe.XmlError as exc:
            return OperationResult.failed(
                "import", self.id, str(exc), [error("GC-OPCUA-001", str(exc), span=Span(src.name))]
            )
        except NodesetError as exc:
            if exc.code == "UNSUPPORTED":
                return OperationResult.unsupported("import", self.id, str(exc))
            return OperationResult.failed(
                "import", self.id, str(exc), [error(exc.code, str(exc), span=Span(src.name))]
            )
        graph = reader.b.graph
        roles = [n.get("role") for n in graph.nodes.values()]
        if not any(roles):
            return OperationResult.unsupported(
                "import", self.id, "no variable or method with a modality in the NodeSet"
            )
        return import_result(
            self.id,
            self.claimed_level("import"),
            src,
            reader.b,
            {
                "nodes": len(reader.nodes),
                "agents": sum(
                    1 for n in graph.nodes.values() if n.get("variant") in ("object", "object_type")
                ),
                "observations": roles.count("observation"),
                "parameters": roles.count("parameter"),
                "actions": roles.count("action"),
            },
        )

    def ingest(self, src: Source, opts: Options | None = None) -> OperationResult:
        params = dict(opts.params) if opts else {}
        try:
            reader = read_nodeset(src.data, Origin(self.id, src.hash))
            points = _points(reader, params.get("variables"))
            samples = _samples(points, params.get("samples"))
        except xmlsafe.XmlError as exc:
            return OperationResult.failed(
                "ingest", self.id, str(exc), [error("GC-OPCUA-001", str(exc), span=Span(src.name))]
            )
        except NodesetError as exc:
            if exc.code == "UNSUPPORTED":
                return OperationResult.unsupported("ingest", self.id, str(exc))
            return OperationResult.failed(
                "ingest", self.id, str(exc), [error(exc.code, str(exc), span=Span(src.name))]
            )
        uris = [_text(u) or "" for u in _kids(reader.root, "NamespaceUris", "Uri")]
        nodes = [p.node_id for p in points]
        request = {"namespaces": uris, "read": nodes, "samples": samples}
        run = run_script(
            TOOL,
            SCRIPT,
            [NODESET_FILE, REQUEST_FILE],
            {NODESET_FILE: src.data, REQUEST_FILE: json.dumps(request, sort_keys=True).encode()},
        )
        return OpcuaReadings(self.manifest).convert(src, params, points, uris, len(samples), run)


class OpcuaReadings(ObservationJsonlConnector):
    """Map the same ordered read results from replay and read-only simulation."""

    def convert(
        self,
        src: Source,
        params: Mapping[str, Any],
        points: list[_Point],
        uris: list[str],
        sample_count: int,
        run: ScriptResult,
        *,
        simulation: bool = False,
    ) -> OperationResult:
        nodes = [p.node_id for p in points]
        if run.outcome is Outcome.UNAVAILABLE:
            return OperationResult.unavailable("ingest", self.id, run.reason or f"{TOOL} missing")
        if not run.ok or run.payload is None or not _answers(run.payload, sample_count, nodes):
            reason = run.reason or "the read script's output does not answer the request"
            failed = OperationResult(
                "ingest",
                self.id,
                Outcome.REFUSED if run.outcome is Outcome.REFUSED else Outcome.FAILED,
                inputs=[src.ref()],
                reasons=[f"the local OPC UA test server was not read: {reason}"],
                tools=run.tool,
            )
            if run.lease is not None:
                failed.data["lease"] = run.lease
            return failed

        obs_map: dict[str, Any] = {
            k: dict(v) for k, v in (params.get("observation_map") or {}).items()
        }
        trust_mapping = str(params.get("trust_mapping", "generic"))
        by_node = {p.node_id: p for p in points}
        lines: list[str] = []
        seen: set[str] = set()
        repeats = 0
        skipped: dict[str, list[str]] = {}
        readings = 0
        for number, sample in enumerate(run.payload["samples"], start=1):
            for reading in sample["readings"]:
                point = by_node[reading["node"]]
                readings += 1
                status, value = reading.get("status"), reading.get("value")
                try:
                    if status != "Good" or value is None:
                        raise ValueError(f"status {status}" if status != "Good" else "no value")
                    stamp = reading.get("source_time")
                    if simulation:
                        if not isinstance(stamp, str) or not stamp.endswith("Z"):
                            raise ValueError("missing or invalid source timestamp")
                        stamp = normalize(stamp).utc
                        if point.integer and type(value) is not int:
                            raise ValueError("expected an integer")
                        if (
                            point.kind == "continuous"
                            and type(value) is int
                            and float(value) != value
                        ):
                            raise ValueError("integer is not exactly representable")
                    discretized = bool((obs_map.get(point.name) or {}).get("discretize"))
                    fields = point.reading(value, discretized)
                except (ValueError, OverflowError) as exc:
                    when = sample.get("time", f"sample {number}")
                    skipped.setdefault(point.name, []).append(f"{when}: {exc}")
                    continue
                obs_map.setdefault(point.name, {}).setdefault("trust_mapping", trust_mapping)
                record = {
                    "time": stamp or sample.get("time"),
                    "time_source": "simulation" if simulation else "declared",
                    "factor": point.name,
                    "source": _expanded(point.node_id, uris),
                    "signed": False,
                    "native_trust": "T0",
                    **fields,
                }
                line = json.dumps(record, sort_keys=True) + "\n"
                if simulation:
                    if line in seen:
                        repeats += 1
                        continue
                    seen.add(line)
                lines.append(line)
        diagnostics: list[Diagnostic] = [
            warning(
                "GC-OPCUA-005",
                f"{name}: {len(items)} reading(s) not recorded ({items[0]}"
                f"{', ...' if len(items) > 1 else ''})",
                span=Span(src.name),
            )
            for name, items in sorted(skipped.items())
        ]
        summary = {
            "server": "simulation" if simulation else "local",
            "asyncua": run.payload.get("asyncua"),
            "samples": sample_count,
            "variables": [p.name for p in points],
            "readings": readings,
            "skipped": sum(len(items) for items in skipped.values()),
        }
        loss = self._ingest_loss(skipped)
        if simulation:
            summary.update(
                port=params["port"],
                namespace_indexes=dict(params["namespace_indexes"]),
                repeats=repeats,
            )
            if repeats:
                loss.add(
                    LossItem(
                        "LOSS-OPCUA-REPEAT",
                        LossSeverity.INFO,
                        f"{repeats} repeated reading(s) at the same source time collapsed",
                    )
                )
        if not lines:
            failed = OperationResult.failed(
                "ingest", self.id, "no reading of the local test server was recorded", diagnostics
            )
            failed.inputs, failed.tools, failed.data["opcua"] = [src.ref()], run.tool, summary
            failed.loss = loss
            if run.lease is not None:
                failed.data["lease"] = run.lease
            return failed

        inner = {k: params[k] for k in PASSED_ON if k in params}
        inner["observation_map"] = obs_map
        result = super().ingest(
            Source(f"{src.name}.readings.jsonl", "".join(lines).encode("utf-8")),
            Options(params=inner),
        )
        result.inputs = [src.ref()]
        result.tools = run.tool
        result.diagnostics = diagnostics + result.diagnostics
        result.loss = loss
        result.data["opcua"] = summary
        if run.lease is not None:
            result.data["lease"] = run.lease
        if result.outcome is Outcome.OK_WITH_WARNINGS:
            result.outcome = Outcome.OK
        return result.settle()

    def _ingest_loss(self, skipped: Mapping[str, list[str]]) -> LossReport:
        loss = LossReport(self.id, "ingest", self.claimed_level("ingest"))
        loss.add(
            LossItem(
                "LOSS-OPCUA-READ-METADATA",
                LossSeverity.INFO,
                "status codes and server timestamps are not recorded: only Good readings "
                "become records, stamped with their source timestamp",
            )
        )
        if skipped:
            loss.add(
                LossItem(
                    "LOSS-OPCUA-READ",
                    LossSeverity.WARN,
                    f"{sum(len(v) for v in skipped.values())} reading(s) without a Good status "
                    "or a usable timestamp and value not recorded",
                    scope=", ".join(sorted(skipped)),
                )
            )
        return loss
