"""``aas.asset``: Asset Administration Shell submodels as observation and action schemas (import).

The AAS metamodel (IDTA-01001 3.2, JSON schema ``aas.json`` and XML schema
``AAS.xsd``) and its package format AASX (IDTA-01005) describe industrial
assets as shells holding submodels of typed elements. This connector reads an
AAS environment as JSON, as XML (namespaces ``https://admin-shell.io/aas/3/0``
to ``.../3/2``) or from an AASX package, and keeps what an agent can observe
and do:

* every Asset Administration Shell is an ``Agent`` (``variant: asset``) that
  contains the agents of the submodels it references; every Submodel is an
  agent (``variant: submodel``);
* ``Property`` with a numeric ``valueType`` -> a continuous observation
  (integers with ``dtype: integer``), ``xs:boolean`` -> a categorical one; the
  current ``value`` is kept. ``category`` ``PARAMETER``/``CONSTANT`` makes it a
  parameter; ``Range`` is a parameter with ``bounds`` (a specified interval);
* units come from an embedded IEC 61360 data specification (``unit``) or
  from the concept description the element's ``semanticId`` names, through the
  unit registry (with the common IEC 61360 spellings ``°C``, ``1/min``, ...);
* the Operations of a submodel -> one categorical action whose values are
  the operation names (never invoked; their variables are listed, not modeled);
* ``SubmodelElementCollection`` and ``Entity`` statements are flattened with
  their path in the name.

Text, files, blobs, references, relationships, events, capabilities, lists,
qualifiers and extensions are loss items. AASX packages are read in memory
(``connectors/zipsafe.py``: traversal, bombs and symbolic links refused) by
following ``aasx-origin`` and ``aas-spec`` relationships; supplementary files
and thumbnails are never opened.
"""

from __future__ import annotations

import json
import posixpath
from collections.abc import Mapping
from typing import Any
from xml.etree.ElementTree import Element

from gnn_connector.cir.graph import Node, Origin, Role
from gnn_connector.connectors import xmlsafe, zipsafe
from gnn_connector.connectors.base import Connector, Options, Source
from gnn_connector.connectors.schemabuild import (
    SchemaBuilder,
    categorical,
    continuous,
    import_result,
)
from gnn_connector.core.diagnostics import Span, error
from gnn_connector.core.loss import LossSeverity
from gnn_connector.core.results import OperationResult

ID = "aas.asset"
NAMESPACES = tuple(f"https://admin-shell.io/aas/3/{minor}" for minor in (0, 1, 2))
RELS = "http://schemas.openxmlformats.org/package/2006/relationships"
AASX_REL = (
    "http://admin-shell.io/aasx/relationships/",
    "http://www.admin-shell.io/aasx/relationships/",
)
MAX_BYTES = 32 * 1024 * 1024
MAX_ELEMENTS = 200_000
MAX_DEPTH = 64
MAX_PATH = 8  # nested collections and entities
FLOAT_TYPES = ("xs:double", "xs:float", "xs:decimal")
INT_TYPES = (
    "xs:integer", "xs:int", "xs:long", "xs:short", "xs:byte", "xs:nonNegativeInteger",
    "xs:positiveInteger", "xs:nonPositiveInteger", "xs:negativeInteger", "xs:unsignedLong",
    "xs:unsignedInt", "xs:unsignedShort", "xs:unsignedByte",
)  # fmt: skip
# Common IEC 61360 unit spellings -> UCUM (anything the registry resolves passes through).
UNIT_ALIASES = {
    "°C": "Cel", "degC": "Cel", "°F": "[degF]", "1/min": "/min", "1/s": "/s", "rpm": "[rpm]",
    "l": "L", "l/min": "L/min", "l/h": "L/h", "m³/h": "m3/h", "m³": "m3", "m²": "m2",
    "mm²": "mm2", "Nm": "N.m", "kWh": "kW.h", "Wh": "W.h", "Ω": "Ohm", "kΩ": "kOhm",
    "°": "deg", "µm": "um", "µs": "us", "µA": "uA", "µV": "uV", "psi": "[psi]",
}  # fmt: skip
NO_MODALITY = (
    "MultiLanguageProperty", "File", "Blob", "ReferenceElement", "RelationshipElement",
    "AnnotatedRelationshipElement", "Capability", "BasicEventElement",
)  # fmt: skip
# XML: containers whose children are list items (the JSON arrays of the metamodel)
XML_LISTS = frozenset(
    {
        "assetAdministrationShells", "submodels", "conceptDescriptions", "submodelElements",
        "keys", "displayName", "description", "qualifiers", "extensions",
        "embeddedDataSpecifications", "supplementalSemanticIds", "inputVariables",
        "outputVariables", "inoutputVariables", "statements", "preferredName", "shortName",
        "definition", "isCaseOf", "specificAssetIds", "refersTo", "annotations",
        "valueReferencePairs", "levelType",
    }
)  # fmt: skip
SME_TAGS = frozenset(
    t[0].lower() + t[1:]
    for t in (
        "Property", "Range", "Operation", "SubmodelElementCollection", "SubmodelElementList",
        "Entity", *NO_MODALITY,
    )
)  # fmt: skip


class AasError(ValueError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


# --------------------------------------------------------------------- reading
def _count(value: Any, depth: int = 0) -> int:
    if depth > MAX_DEPTH:
        raise AasError("GC-AAS-001", f"nesting deeper than {MAX_DEPTH}")
    if isinstance(value, Mapping):
        return 1 + sum(_count(v, depth + 1) for v in value.values())
    if isinstance(value, list):
        return 1 + sum(_count(v, depth + 1) for v in value)
    return 1


def _xml_value(element: Element, parent: str) -> Any:
    name = xmlsafe.local(element.tag)
    kids = list(element)
    if not kids:
        return (element.text or "").strip()
    if name in XML_LISTS:
        return [_xml_item(k) for k in kids]
    if name == "value":  # collections and lists hold elements; an operation variable holds one
        items = [_xml_item(k) for k in kids]
        return items[0] if parent == "operationVariable" else items
    if name == "dataSpecificationContent":
        return _xml_item(kids[0])
    return _xml_object(element)


def _xml_object(element: Element) -> dict[str, Any]:
    name = xmlsafe.local(element.tag)
    return {xmlsafe.local(k.tag): _xml_value(k, name) for k in element}


def _xml_item(element: Element) -> Any:
    name = xmlsafe.local(element.tag)
    out = _xml_object(element)
    if name in SME_TAGS or name in (
        "submodel", "assetAdministrationShell", "conceptDescription",
        "dataSpecificationIec61360", "dataSpecificationUom",
    ):  # fmt: skip
        out["modelType"] = name[0].upper() + name[1:]
    return out


def environment_from_xml(data: bytes) -> dict[str, Any]:
    root = xmlsafe.parse(data)
    if xmlsafe.local(root.tag) != "environment" or xmlsafe.namespace(root.tag) not in NAMESPACES:
        raise xmlsafe.XmlError("root element is not an AAS 3.x <environment>")
    return _xml_object(root)


def environment_from_json(data: bytes) -> dict[str, Any]:
    if len(data) > MAX_BYTES:
        raise AasError("GC-AAS-001", f"document over {MAX_BYTES} bytes (GC-PRF-001)")
    try:
        env = json.loads(data.decode("utf-8-sig"))
    except (UnicodeDecodeError, ValueError, RecursionError) as exc:
        raise AasError("GC-AAS-001", f"not JSON: {exc}") from None
    if not isinstance(env, dict):
        raise AasError("GC-AAS-002", "an AAS environment is a JSON object")
    if _count(env) > MAX_ELEMENTS:
        raise AasError("GC-AAS-001", f"more than {MAX_ELEMENTS} values (GC-PRF-001)")
    return env


def _relationships(package: zipsafe.Package, part: str) -> list[tuple[str, str]]:
    """(type, absolute target) of the relationships of ``part`` (``""`` = the package)."""
    directory, name = posixpath.split(part)
    rels = posixpath.join(directory, "_rels", f"{name}.rels")
    if not package.has(rels):
        return []
    root = xmlsafe.parse(package.read(rels))
    out = []
    for rel in root:
        if xmlsafe.local(rel.tag) != "Relationship" or xmlsafe.namespace(rel.tag) != RELS:
            continue
        target = str(rel.get("Target") or "")
        resolved = posixpath.normpath(
            target.lstrip("/") if target.startswith("/") else posixpath.join(directory, target)
        )
        if not zipsafe.safe_name(resolved):
            raise zipsafe.ZipError(
                f"relationship target {target!r} leaves the package (path traversal)"
            )
        out.append((str(rel.get("Type") or ""), resolved))
    return out


def environment_from_aasx(data: bytes) -> tuple[dict[str, Any], list[str]]:
    package = zipsafe.open_package(data)
    origins = [
        t
        for kind, t in _relationships(package, "")
        if kind.endswith("aasx-origin") and kind.startswith(AASX_REL)
    ]
    if len(origins) != 1:
        raise AasError("GC-AAS-002", "an AASX package needs exactly one aasx-origin relationship")
    specs = [
        t
        for kind, t in _relationships(package, origins[0])
        if kind.startswith(AASX_REL) and kind.endswith("aas-spec")
    ]
    if not specs:
        raise AasError("GC-AAS-002", "the aasx-origin has no aas-spec relationship")
    merged: dict[str, Any] = {}
    for spec in specs:
        raw = package.read(spec)
        env = environment_from_json(raw) if spec.endswith(".json") else environment_from_xml(raw)
        for key in ("assetAdministrationShells", "submodels", "conceptDescriptions"):
            merged.setdefault(key, []).extend(env.get(key) or [])
    return merged, specs


# --------------------------------------------------------------------- mapping
def _text(langs: Any) -> str | None:
    if isinstance(langs, list):
        by = {str(x.get("language")): str(x.get("text")) for x in langs if isinstance(x, Mapping)}
        return by.get("en") or (by[sorted(by)[0]] if by else None)
    return None


def _first_key(reference: Any) -> str | None:
    if isinstance(reference, Mapping):
        keys = reference.get("keys")
        if isinstance(keys, list) and keys and isinstance(keys[0], Mapping):
            return str(keys[0].get("value"))
    return None


def _iec_unit(element: Mapping[str, Any]) -> str | None:
    for spec in element.get("embeddedDataSpecifications") or []:
        content = spec.get("dataSpecificationContent") if isinstance(spec, Mapping) else None
        if isinstance(content, Mapping) and content.get("modelType") in (
            "DataSpecificationIec61360",
            None,
        ):
            unit = content.get("unit")
            if isinstance(unit, str) and unit:
                return unit
    return None


class _Reader:
    def __init__(self, env: Mapping[str, Any], origin: Origin) -> None:
        self.env = env
        self.b = SchemaBuilder(origin, unit_aliases=UNIT_ALIASES)
        self.dropped: dict[str, list[str]] = {}
        self.concepts: dict[str, str] = {}
        for cd in self._list("conceptDescriptions"):
            unit = _iec_unit(cd)
            if unit and isinstance(cd.get("id"), str):
                self.concepts[cd["id"]] = unit

    def _list(self, key: str) -> list[Mapping[str, Any]]:
        value = self.env.get(key) or []
        if not isinstance(value, list) or not all(isinstance(v, Mapping) for v in value):
            raise AasError("GC-AAS-002", f"{key} is not a list of objects")
        return value

    def drop(self, code: str, what: str) -> None:
        self.dropped.setdefault(code, []).append(what)

    def build(self) -> None:
        shells = self._list("assetAdministrationShells")
        submodels = self._list("submodels")
        by_id: dict[str, Mapping[str, Any]] = {}
        for sm in submodels:
            ident = sm.get("id")
            if not isinstance(ident, str) or ident in by_id:
                raise AasError("GC-AAS-002", f"submodel id {ident!r} missing or repeated")
            by_id[ident] = sm
        if not submodels:
            raise AasError("UNSUPPORTED", "no submodel: nothing to observe or do")
        owned: set[str] = set()
        for shell in shells:
            short = str(shell.get("idShort") or shell.get("id") or "aas")
            info = shell.get("assetInformation") or {}
            attrs: dict[str, Any] = {"aas_id": shell.get("id")}
            if isinstance(info, Mapping) and info.get("globalAssetId"):
                attrs["global_asset_id"] = info.get("globalAssetId")
            if isinstance(info, Mapping) and info.get("assetKind"):
                attrs["asset_kind"] = info.get("assetKind")
            agent = self.b.agent(short, "asset", attrs)
            for ref in shell.get("submodels") or []:
                target = _first_key(ref)
                if target in by_id:
                    owned.add(str(target))
                    self.submodel(by_id[str(target)], agent)
                else:
                    self.drop("LOSS-AAS-UNRESOLVED", f"{short} -> {target}")
        for ident, sm in by_id.items():
            if ident not in owned:
                self.submodel(sm, None)

    def submodel(self, sm: Mapping[str, Any], shell: Node | None) -> None:
        short = str(sm.get("idShort") or sm.get("id"))
        attrs: dict[str, Any] = {"aas_id": sm.get("id")}
        semantic = _first_key(sm.get("semanticId"))
        if semantic:
            attrs["semantic_id"] = semantic
        if _text(sm.get("description")):
            attrs["description"] = _text(sm.get("description"))
        name = f"{shell.get('name')}_{short}" if shell is not None else short
        agent = self.b.agent(name, "submodel", attrs)
        if shell is not None:
            self.b.contain(shell.id, agent.id)
        operations: list[tuple[str, Mapping[str, Any]]] = []
        self.elements(sm.get("submodelElements") or [], agent, (), operations)
        if operations:
            labels = [path for path, _ in operations]
            args = {
                path: {
                    side: [
                        str((v.get("value") or {}).get("idShort"))
                        for v in op.get(side) or []
                        if isinstance(v, Mapping) and isinstance(v.get("value"), Mapping)
                    ]
                    for side in ("inputVariables", "outputVariables", "inoutputVariables")
                    if op.get(side)
                }
                for path, op in operations
            }
            args = {k: v for k, v in args.items() if v}
            node = self.b.variable(
                f"{agent.get('name')}_operation",
                Role.ACTION,
                categorical(labels),
                {"aas_kind": "Operation", "description": f"operations of submodel {short}",
                 **({"aas_operation_variables": args} if args else {})},
            )  # fmt: skip
            self.b.contain(agent.id, node.id)
            for path in sorted(args):
                self.drop("LOSS-AAS-OPERATION-ARGS", f"{short}.{path}")

    def elements(
        self,
        items: Any,
        agent: Node,
        path: tuple[str, ...],
        operations: list[tuple[str, Mapping[str, Any]]],
    ) -> None:
        if not isinstance(items, list):
            raise AasError("GC-AAS-002", f"{agent.get('name')}: elements are not a list")
        if len(path) > MAX_PATH:
            raise AasError("GC-AAS-002", f"collections nested deeper than {MAX_PATH}")
        for element in items:
            if not isinstance(element, Mapping):
                raise AasError("GC-AAS-002", f"{agent.get('name')}: an element is not an object")
            kind = str(element.get("modelType"))
            short = element.get("idShort")
            if not isinstance(short, str) or not short:
                raise AasError("GC-AAS-002", f"{agent.get('name')}: a {kind} without idShort")
            here = (*path, short)
            where = f"{agent.get('name')}.{'.'.join(here)}"
            if element.get("qualifiers") or element.get("extensions"):
                self.drop("LOSS-AAS-QUALIFIER", where)
            if kind in ("Property", "Range"):
                self.data_element(element, kind, agent, here, where)
            elif kind == "Operation":
                operations.append(("_".join(here), element))
            elif kind == "SubmodelElementCollection":
                self.elements(element.get("value") or [], agent, here, operations)
            elif kind == "Entity":
                self.elements(element.get("statements") or [], agent, here, operations)
            elif kind == "SubmodelElementList":
                self.drop("LOSS-AAS-LIST", where)
            elif kind in NO_MODALITY:
                self.drop("LOSS-AAS-ELEMENT", f"{where} ({kind})")
            else:
                raise AasError("GC-AAS-002", f"{where}: unknown modelType {kind!r}")

    def data_element(
        self, element: Mapping[str, Any], kind: str, agent: Node, path: tuple[str, ...], where: str
    ) -> None:
        value_type = str(element.get("valueType"))
        attrs: dict[str, Any] = {
            "aas_kind": kind,
            "aas_path": ".".join(path),
            "value_type": value_type,
        }
        semantic = _first_key(element.get("semanticId"))
        if semantic:
            attrs["semantic_id"] = semantic
        described = _text(element.get("description")) or _text(element.get("displayName"))
        if described:
            attrs["description"] = described
        category = str(element.get("category") or "VARIABLE")
        role = (
            Role.PARAMETER
            if category in ("PARAMETER", "CONSTANT") or kind == "Range"
            else Role.OBSERVATION
        )
        unit = _iec_unit(element) or (self.concepts.get(semantic) if semantic else None)
        if value_type == "xs:boolean":
            domain = categorical(["false", "true"])
            if element.get("value") is not None:
                attrs["value"] = str(element.get("value")).lower() in ("true", "1")
            unit = None
        elif value_type in FLOAT_TYPES or value_type in INT_TYPES:
            number = int if value_type in INT_TYPES else float
            if value_type in INT_TYPES:
                attrs["dtype"] = "integer"
            try:
                if kind == "Range":
                    low, high = (
                        number(element[k]) if element.get(k) not in (None, "") else None
                        for k in ("min", "max")
                    )
                    domain = continuous(1, low, high)
                else:
                    domain = continuous()
                    if element.get("value") not in (None, ""):
                        attrs["value"] = number(str(element.get("value")))
            except ValueError:
                raise AasError("GC-AAS-002", f"{where}: a value is not a {value_type}") from None
        else:
            self.drop("LOSS-AAS-TEXT", f"{where} ({value_type})")
            return
        node = self.b.variable(
            f"{agent.get('name')}_{'_'.join(path)}", role, domain, attrs, unit=unit
        )
        self.b.contain(agent.id, node.id)

    def losses(self, specs: list[str]) -> None:
        warn = {"LOSS-AAS-UNRESOLVED", "LOSS-AAS-LIST"}
        details = {
            "LOSS-AAS-UNRESOLVED": "submodel reference(s) not in the environment",
            "LOSS-AAS-LIST": "SubmodelElementList(s) not mapped",
            "LOSS-AAS-ELEMENT": "element(s) without a modality (text, files, references, events)",
            "LOSS-AAS-TEXT": "string, date or binary data element(s) carry no modality",
            "LOSS-AAS-OPERATION-ARGS": "operation(s) whose variables are listed, not modeled",
            "LOSS-AAS-QUALIFIER": "element(s) with qualifiers or extensions not read",
        }
        for code, items in sorted(self.dropped.items()):
            self.b.lose(
                code,
                LossSeverity.WARN if code in warn else LossSeverity.INFO,
                f"{len(items)} {details[code]}",
                sorted(items),
            )
        unused = len(self.env.get("conceptDescriptions") or []) - len(self.concepts)
        if unused > 0:
            self.b.lose(
                "LOSS-AAS-CONCEPT",
                LossSeverity.INFO,
                f"{unused} concept description(s) read only for units",
            )


class AasAssetConnector(Connector):
    """Import of AAS environments: JSON, XML or AASX (``aas.asset.yaml``)."""

    def import_(self, src: Source, opts: Options | None = None) -> OperationResult:
        specs: list[str] = []
        try:
            if zipsafe.is_zip(src.data):
                env, specs = environment_from_aasx(src.data)
            elif src.data.lstrip(b"\xef\xbb\xbf \t\r\n")[:1] == b"<":
                env = environment_from_xml(src.data)
            else:
                env = environment_from_json(src.data)
            reader = _Reader(env, Origin(self.id, src.hash))
            reader.build()
        except zipsafe.ZipError as exc:
            return OperationResult.refused("import", self.id, [f"GC-AAS-001: {exc}"])
        except xmlsafe.XmlError as exc:
            return OperationResult.failed(
                "import", self.id, str(exc), [error("GC-AAS-001", str(exc), span=Span(src.name))]
            )
        except AasError as exc:
            if exc.code == "UNSUPPORTED":
                return OperationResult.unsupported("import", self.id, str(exc))
            return OperationResult.failed(
                "import", self.id, str(exc), [error(exc.code, str(exc), span=Span(src.name))]
            )
        reader.losses(specs)
        graph = reader.b.finish(
            {
                "model_name": ", ".join(
                    str(s.get("idShort") or s.get("id"))
                    for s in env.get("assetAdministrationShells") or []
                )
                or "AAS environment",
                "model_kind": "structural",
                "aas": {
                    "shells": [s.get("id") for s in env.get("assetAdministrationShells") or []],
                    "submodels": [s.get("id") for s in env.get("submodels") or []],
                    **({"aasx_specs": specs} if specs else {}),
                },
            },
            [
                "dynamics: hidden states and their transitions (AAS describes data points)",
                "likelihood: how each observed element depends on the hidden states",
            ],
        )
        roles = [n.get("role") for n in graph.nodes.values()]
        if not any(roles):
            return OperationResult.unsupported(
                "import", self.id, "no data element or operation with a modality in the submodels"
            )
        return import_result(
            self.id,
            self.claimed_level("import"),
            src,
            reader.b,
            {
                "shells": len(env.get("assetAdministrationShells") or []),
                "submodels": len(env.get("submodels") or []),
                "observations": roles.count("observation"),
                "parameters": roles.count("parameter"),
                "actions": roles.count("action"),
                "package": bool(specs),
            },
        )
