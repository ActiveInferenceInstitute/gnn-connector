"""``ssp.system``: SSP system structures (components, connectors, connections) as CIR (import).

SSP 2.0 (Modelica Association, schema ``SystemStructureDescription.xsd`` 2.0.1;
SSD format versions 1.0 and 2.0) describes how components, usually FMUs, are
wired into a system. A ``.ssd`` document or a ``.ssp`` package (a ZIP with
``SystemStructure.ssd`` at its root) imports as structure for co-simulation:

* the root ``System`` and nested ``System`` elements are ``Agent`` nodes
  (``variant: system`` / ``subsystem``); every ``Component`` is an agent
  (``variant: component``) with its ``source`` (an FMU handled by ``fmi.fmu``,
  never opened here), ``type`` and ``implementation``;
* every connector is a variable ``<element>_<connector>``: ``Real`` and the
  float types continuous, integer types continuous with ``dtype: integer``,
  ``Boolean`` and ``Enumeration`` categorical (enumeration items as labels);
  the roles are ``action`` for the root system's inputs, ``observation`` for
  its outputs, ``parameter`` for every (calculated, structural) parameter and
  constant, and ``hidden_state`` for every other signal;
* every ``Connection`` is a directed ``depends_on`` edge from its start
  connector to its end connector, with a ``LinearTransformation`` kept on the
  edge;
* units: a connector's unit name is resolved through the unit registry, or
  composed from the declared ``BaseUnit`` exponents (``kg.m2.s-3``) when the
  name is not a known code; declared base units that contradict a known code
  are diagnosed;
* inline ``ParameterValues`` (``ssv:ParameterSet``) give parameter variables
  their ``value``; parameter sets inside a ``.ssp`` package are read too.

String, binary and clock connectors, arrays, signal dictionaries, parameter
mappings, mapping transformations, external references, geometry and
annotations are loss items. The structure carries no dynamics: the FMUs do.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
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
from gnn_connector.connectors.xmlsafe import child, children, local
from gnn_connector.core import units
from gnn_connector.core.diagnostics import Span, error, warning
from gnn_connector.core.loss import LossSeverity
from gnn_connector.core.results import OperationResult

ID = "ssp.system"
SSD = "http://ssp-standard.org/SSP1/SystemStructureDescription"
SSC = "http://ssp-standard.org/SSP1/SystemStructureCommon"
SSV = "http://ssp-standard.org/SSP1/SystemStructureParameterValues"
VERSIONS = ("1.0", "2.0")
FLOATS = ("Real", "Float64", "Float32")
INTEGERS = (
    "Integer", "Int8", "UInt8", "Int16", "UInt16", "Int32", "UInt32", "Int64", "UInt64",
)  # fmt: skip
NO_MODALITY = ("String", "Binary", "Clock")
PARAMETER_KINDS = ("parameter", "calculatedParameter", "structuralParameter", "constant")
BASE_UNITS = (
    ("kg", "mass"), ("m", "length"), ("s", "time"), ("A", "current"),
    ("K", "temperature"), ("mol", "amount"), ("cd", "luminosity"), ("rad", "angle"),
)  # fmt: skip
ROOT_DOCUMENT = "SystemStructure.ssd"


class SspError(ValueError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class UnitDef:
    name: str
    exponents: tuple[tuple[str, int], ...]
    factor: float
    offset: float

    def code(self) -> str | None:
        """A UCUM code with these base-unit exponents (factor 1 and offset 0 only)."""
        if self.factor != 1.0 or self.offset != 0.0:
            return None
        parts = [f"{symbol}{exp if exp != 1 else ''}" for symbol, exp in self.exponents if exp]
        return ".".join(parts) or "1"


def _ns(element: Element, *allowed: str) -> bool:
    return xmlsafe.namespace(element.tag) in allowed


class _Reader:
    def __init__(self, root: Element, origin: Origin, package: zipsafe.Package | None) -> None:
        self.root, self.package = root, package
        self.b = SchemaBuilder(origin)
        self.units: dict[str, UnitDef] = {}
        self.enums: dict[str, list[str]] = {}
        self.dropped: dict[str, list[str]] = {}
        self.connections = 0
        self.components: list[dict[str, Any]] = []
        self.unit_notes: set[str] = set()

    def drop(self, code: str, what: str) -> None:
        self.dropped.setdefault(code, []).append(what)

    # -- definitions -------------------------------------------------------------
    def definitions(self) -> None:
        units_el = child(self.root, "Units")
        for unit in children(units_el, "Unit") if units_el is not None else []:
            base = child(unit, "BaseUnit")
            exps: list[tuple[str, int]] = []
            factor, offset = 1.0, 0.0
            if base is not None:
                try:
                    exps = [(s, int(base.get(s, "0"))) for s, _ in BASE_UNITS]
                    factor = float(base.get("factor", "1"))
                    offset = float(base.get("offset", "0"))
                except ValueError:
                    raise SspError("GC-SSP-002", f"unit {unit.get('name')}: bad BaseUnit") from None
            name = str(unit.get("name"))
            self.units[name] = UnitDef(name, tuple(exps), factor, offset)
        enums_el = child(self.root, "Enumerations")
        for enum in children(enums_el, "Enumeration") if enums_el is not None else []:
            self.enums[str(enum.get("name"))] = [str(i.get("name")) for i in children(enum, "Item")]

    def unit(self, name: str, scope: str) -> dict[str, Any]:
        """``units`` for a connector's unit name (registry code or composed from BaseUnit)."""
        declared = self.units.get(name)
        try:
            known = units.resolve(name)
        except units.UnitError:
            known = None
        if known is not None:
            if declared is not None and declared.exponents:
                dims = dict(known.dims.exponents)
                expected = {
                    dim: exp
                    for (_, dim), (_, exp) in zip(BASE_UNITS, declared.exponents, strict=True)
                    if exp
                }
                if dims != expected or known.scale != Fraction(declared.factor).limit_denominator():
                    self.b.diagnostics.append(
                        warning(
                            "GC-SSP-004",
                            f"unit {name!r}: the declared BaseUnit differs from the UCUM code "
                            f"{name!r}; the UCUM reading is used",
                        )
                    )
            return {"units": name}
        if declared is not None:
            code = declared.code()
            if code is not None and declared.exponents:
                try:
                    units.resolve(code)
                    return {"units": code, "source_unit": name}
                except units.UnitError:
                    pass
        self.drop("LOSS-UNIT-UNMAPPED", f"{scope} ({name})")
        return {"source_unit": name}

    # -- connectors ----------------------------------------------------------------
    def domain(
        self, connector: Element, where: str
    ) -> tuple[dict[str, Any], dict[str, Any]] | None:
        typed = [c for c in connector if _ns(c, SSC)]
        type_el = next(
            (
                c
                for c in typed
                if local(c.tag) in (*FLOATS, *INTEGERS, "Boolean", "Enumeration", *NO_MODALITY)
            ),
            None,
        )
        dims = [c for c in connector if local(c.tag) == "Dimension"]
        if dims:
            self.drop("LOSS-SSP-ARRAY", where)
            return None
        if type_el is None:
            self.drop("LOSS-SSP-TYPE-UNSPECIFIED", where)
            return continuous(), {"ssp_type": "unspecified"}
        kind = local(type_el.tag)
        if kind in FLOATS:
            attrs: dict[str, Any] = {"ssp_type": kind}
            if type_el.get("unit"):
                attrs.update(self.unit(str(type_el.get("unit")), where))
            return continuous(), attrs
        if kind in INTEGERS:
            return continuous(), {"ssp_type": kind, "dtype": "integer"}
        if kind == "Boolean":
            return categorical(["false", "true"]), {"ssp_type": kind}
        if kind == "Enumeration":
            name = str(type_el.get("name"))
            if name not in self.enums:
                raise SspError("GC-SSP-003", f"{where}: unknown enumeration {name!r}")
            return categorical(self.enums[name]), {"ssp_type": kind, "ssp_enumeration": name}
        self.drop("LOSS-SSP-TYPE", f"{where} ({kind})")
        return None

    def role(self, kind: str, top: bool) -> Role:
        if kind in PARAMETER_KINDS:
            return Role.PARAMETER
        if top and kind == "input":
            return Role.ACTION
        if top and kind == "output":
            return Role.OBSERVATION
        return Role.HIDDEN_STATE

    def connectors(self, element: Element, agent: Node, top: bool) -> dict[str, str]:
        out: dict[str, str] = {}
        block = child(element, "Connectors")
        for connector in children(block, "Connector") if block is not None else []:
            name = connector.get("name")
            kind = str(connector.get("kind"))
            where = f"{agent.get('name')}.{name}"
            if not name or name in out:
                raise SspError("GC-SSP-002", f"connector {where} missing or repeated")
            found = self.domain(connector, where)
            if found is None:
                continue
            domain, attrs = found
            node = self.b.variable(
                f"{agent.get('name')}_{name}",
                self.role(kind, top),
                domain,
                {
                    "ssp_connector": name,
                    "ssp_kind": kind,
                    "ssp_element": agent.get("ssp_name"),
                    **attrs,
                },
            )
            self.b.contain(agent.id, node.id)
            out[name] = node.id
        return out

    # -- parameters ------------------------------------------------------------------
    def parameters(self, element: Element, connectors: dict[str, str], where: str) -> None:
        block = child(element, "ParameterBindings")
        for binding in children(block, "ParameterBinding") if block is not None else []:
            prefix = str(binding.get("prefix") or "")
            if child(binding, "ParameterMapping") is not None:
                self.drop("LOSS-SSP-PARAMETER-MAPPING", where)
            values = child(binding, "ParameterValues")
            sets: list[Element] = []
            if values is not None:
                sets = [c for c in values if local(c.tag) == "ParameterSet"]
            elif binding.get("source"):
                source = str(binding.get("source"))
                if self.package is not None and self.package.has(source):
                    sets = [xmlsafe.parse(self.package.read(source))]
                else:
                    self.drop("LOSS-SSP-EXTERNAL", f"{where}: parameter source {source}")
            for parameter_set in sets:
                params = child(parameter_set, "Parameters")
                for parameter in children(params, "Parameter") if params is not None else []:
                    name = str(parameter.get("name"))
                    target = name[len(prefix) :] if prefix and name.startswith(prefix) else name
                    value = next(iter(parameter), None)
                    if target not in connectors or value is None:
                        self.drop("LOSS-SSP-PARAMETER-UNBOUND", f"{where}.{name}")
                        continue
                    node = self.b.graph.nodes[connectors[target]]
                    raw = value.get("value")
                    kind = local(value.tag)
                    if kind in FLOATS:
                        try:
                            node.attrs["value"] = float(str(raw))
                        except ValueError:
                            raise SspError(
                                "GC-SSP-002", f"{where}.{name}: bad value {raw!r}"
                            ) from None
                    elif kind in INTEGERS:
                        node.attrs["value"] = int(str(raw))
                    elif kind == "Boolean":
                        node.attrs["value"] = str(raw).lower() in ("true", "1")
                    else:
                        node.attrs["value"] = raw
                    if value.get("unit"):
                        node.attrs["value_unit"] = value.get("unit")

    # -- systems -----------------------------------------------------------------------
    def system(self, element: Element, parent: Node | None) -> None:
        name = str(element.get("name") or "system")
        agent = self.b.agent(
            name if parent is None else f"{parent.get('name')}_{name}",
            "system" if parent is None else "subsystem",
            {
                "ssp_name": name,
                **(
                    {"description": element.get("description")}
                    if element.get("description")
                    else {}
                ),
            },
        )
        if parent is not None:
            self.b.contain(parent.id, agent.id)
        scope: dict[str | None, dict[str, str]] = {
            None: self.connectors(element, agent, parent is None)
        }
        self.parameters(element, scope[None], name)
        self.layout(element, name)
        elements = child(element, "Elements")
        for item in list(elements) if elements is not None else []:
            kind = local(item.tag)
            ename = item.get("name")
            if not ename or ename in scope:
                raise SspError("GC-SSP-002", f"{name}: element name {ename!r} missing or repeated")
            if kind == "Component":
                attrs: dict[str, Any] = {
                    "ssp_name": ename,
                    "component_type": item.get("type") or "application/x-fmu-sharedlibrary",
                    "implementation": item.get("implementation") or "any",
                }
                if item.get("source"):
                    attrs["source"] = item.get("source")
                    if self.package is not None:
                        attrs["source_present"] = self.package.has(str(item.get("source")))
                if attrs["component_type"] == "application/x-ssp-package":
                    self.drop("LOSS-SSP-EXTERNAL", f"{name}.{ename}: nested SSP not followed")
                component = self.b.agent(f"{agent.get('name')}_{ename}", "component", attrs)
                self.b.contain(agent.id, component.id)
                scope[ename] = self.connectors(item, component, False)
                self.parameters(item, scope[ename], f"{name}.{ename}")
                self.layout(item, f"{name}.{ename}")
                self.components.append(
                    {"name": ename, **{k: v for k, v in attrs.items() if k != "ssp_name"}}
                )
            elif kind == "System":
                self.system(item, agent)
                scope[ename] = self._subsystem_connectors(f"{agent.get('name')}_{ename}")
            elif kind == "SignalDictionaryReference":
                self.drop("LOSS-SSP-SIGNAL-DICTIONARY", f"{name}.{ename}")
                scope[ename] = {}
            else:
                self.drop("LOSS-SSP-UNMAPPED", f"{name}: {kind}")
        if child(element, "SignalDictionaries") is not None:
            self.drop("LOSS-SSP-SIGNAL-DICTIONARY", f"{name}: signal dictionaries")
        connections = child(element, "Connections")
        for connection in children(connections, "Connection") if connections is not None else []:
            self.connect(connection, scope, name)

    def _subsystem_connectors(self, agent_name: str) -> dict[str, str]:
        agent_id = f"agent:{agent_name}"
        return {
            str(self.b.graph.nodes[e.target].get("ssp_connector")): e.target
            for e in self.b.graph.edges
            if e.source == agent_id and self.b.graph.nodes[e.target].get("ssp_connector")
        }

    def connect(
        self, connection: Element, scope: dict[str | None, dict[str, str]], system: str
    ) -> None:
        ends = []
        for side in ("start", "end"):
            element = connection.get(f"{side}Element")
            connector = str(connection.get(f"{side}Connector"))
            if element not in scope:
                raise SspError(
                    "GC-SSP-003", f"{system}: connection names unknown element {element!r}"
                )
            node = scope[element].get(connector)
            if node is None:
                self.drop(
                    "LOSS-SSP-CONNECTION", f"{system}: {element or system}.{connector} (not mapped)"
                )
                return
            ends.append(node)
        attrs: dict[str, Any] = {"ssp_connection": True}
        transformation = next(
            (c for c in connection if local(c.tag).endswith("Transformation")), None
        )
        if transformation is not None:
            if local(transformation.tag) == "LinearTransformation":
                attrs["linear_transformation"] = {
                    "factor": float(transformation.get("factor", "1")),
                    "offset": float(transformation.get("offset", "0")),
                }
            else:
                attrs["transformation"] = local(transformation.tag)
                self.drop("LOSS-SSP-TRANSFORMATION", f"{system}: {local(transformation.tag)}")
        if connection.get("suppressUnitConversion") == "true":
            attrs["suppress_unit_conversion"] = True
        if child(connection, "ConnectionGeometry") is not None:
            self.drop("LOSS-LAYOUT", f"{system}: connection geometry")
        self.b.connect(ends[0], ends[1], attrs=attrs)
        self.connections += 1

    def layout(self, element: Element, where: str) -> None:
        for tag in ("ElementGeometry", "SystemGeometry", "GraphicalElements"):
            if child(element, tag) is not None:
                self.drop("LOSS-LAYOUT", f"{where}: {tag}")
        if child(element, "Annotations") is not None:
            self.drop("LOSS-SSP-ANNOTATION", where)

    def losses(self) -> None:
        warn = {
            "LOSS-SSP-SIGNAL-DICTIONARY",
            "LOSS-SSP-ARRAY",
            "LOSS-SSP-EXTERNAL",
            "LOSS-SSP-PARAMETER-MAPPING",
            "LOSS-UNIT-UNMAPPED",
        }
        details = {
            "LOSS-SSP-ARRAY": "array connector(s) (Dimension) not mapped",
            "LOSS-SSP-TYPE": "string, binary or clock connector(s) carry no modality",
            "LOSS-SSP-TYPE-UNSPECIFIED": "connector(s) without a type read as continuous",
            "LOSS-SSP-SIGNAL-DICTIONARY": "signal dictionaries and their references not read",
            "LOSS-SSP-EXTERNAL": "external reference(s) not followed",
            "LOSS-SSP-PARAMETER-MAPPING": "parameter mapping(s) not applied",
            "LOSS-SSP-PARAMETER-UNBOUND": "parameter value(s) naming no mapped connector",
            "LOSS-SSP-TRANSFORMATION": "mapping transformation(s) kept by name only",
            "LOSS-SSP-CONNECTION": "connection(s) touching an unmapped connector",
            "LOSS-SSP-ANNOTATION": "annotation(s) not read",
            "LOSS-SSP-UNMAPPED": "element(s) of unknown kind",
            "LOSS-LAYOUT": "geometry element(s) dropped",
            "LOSS-UNIT-UNMAPPED": "unit(s) neither UCUM codes nor composable from BaseUnit",
        }
        for code, items in sorted(self.dropped.items()):
            self.b.lose(
                code,
                LossSeverity.WARN if code in warn else LossSeverity.INFO,
                f"{len(items)} {details[code]}",
                sorted(items),
            )


def read_ssd(data: bytes, origin: Origin, package: zipsafe.Package | None = None) -> _Reader:
    root = xmlsafe.parse(data)
    if local(root.tag) != "SystemStructureDescription" or not _ns(root, SSD):
        raise xmlsafe.XmlError(f"root element is not {{{SSD}}}SystemStructureDescription")
    version = str(root.get("version"))
    if version not in VERSIONS:
        raise SspError("GC-SSP-002", f"SSD version {version!r} is not 1.0 or 2.0")
    system = child(root, "System")
    if system is None:
        raise SspError("GC-SSP-002", "no System element")
    reader = _Reader(root, origin, package)
    reader.definitions()
    reader.system(system, None)
    reader.losses()
    experiment = child(root, "DefaultExperiment")
    meta: dict[str, Any] = {
        "model_name": root.get("name") or "SSP system",
        "model_kind": "structural",
        "ssp": {
            "version": version,
            "name": root.get("name"),
            "components": reader.components,
            "connections": reader.connections,
        },
    }
    if experiment is not None:
        meta["ssp"]["default_experiment"] = {
            k: float(str(experiment.get(k))) for k in ("startTime", "stopTime") if experiment.get(k)
        }
    reader.b.finish(
        meta,
        ["dynamics: the components' behaviour (the FMUs, see fmi.fmu); SSP gives structure only"],
    )
    return reader


class SspSystemConnector(Connector):
    """Import of SSP system structures, ``.ssd`` or ``.ssp`` (``ssp.system.yaml``)."""

    def import_(self, src: Source, opts: Options | None = None) -> OperationResult:
        origin = Origin(self.id, src.hash)
        package = None
        data = src.data
        try:
            if zipsafe.is_zip(data):
                package = zipsafe.open_package(data)
                if not package.has(ROOT_DOCUMENT):
                    raise SspError("GC-SSP-002", f"the package has no {ROOT_DOCUMENT} at its root")
                data = package.read(ROOT_DOCUMENT)
            reader = read_ssd(data, origin, package)
        except zipsafe.ZipError as exc:
            return OperationResult.refused("import", self.id, [f"GC-SSP-001: {exc}"])
        except xmlsafe.XmlError as exc:
            return OperationResult.failed(
                "import", self.id, str(exc), [error("GC-SSP-001", str(exc), span=Span(src.name))]
            )
        except SspError as exc:
            return OperationResult.failed(
                "import", self.id, str(exc), [error(exc.code, str(exc), span=Span(src.name))]
            )
        graph = reader.b.graph
        return import_result(
            self.id,
            self.claimed_level("import"),
            src,
            reader.b,
            {
                "components": len(reader.components),
                "connectors": sum(1 for n in graph.nodes.values() if n.get("ssp_connector")),
                "connections": reader.connections,
                "package": package is not None,
            },
        )
