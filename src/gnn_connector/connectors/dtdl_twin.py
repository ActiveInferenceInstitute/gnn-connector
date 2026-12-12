"""``dtdl.twin``: DTDL v3 digital-twin interfaces as observation and action schemas (import).

DTDL v3 (``dtmi:dtdl:context;3``, JSON-LD) describes what a twin emits
(Telemetry), holds (Property), accepts (Command), relates to (Relationship)
and is made of (Component). This connector reads the verified subset:

* every *root* Interface (one that is neither another Interface's component
  schema nor an ``extends`` base) is an ``Agent`` (``variant: twin``); its
  Components are child agents (``contains``); ``extends`` contents are
  flattened into the extending Interface (in-document bases only);
* Telemetry -> observation modalities: ``boolean`` and ``Enum`` schemas are
  categorical (labels from the enum value names, wire values kept); numeric
  schemas (``double``, ``float``, ``integer``, ``long``) are continuous with
  their QuantitativeTypes ``unit`` mapped to UCUM, or categorical when
  ``options.discretize`` declares a :mod:`core.discretize` strategy for them;
  ``Object`` telemetry is flattened one level into its primitive fields;
* writable Properties -> action variables (set-points); read-only Properties
  -> parameters;
* the Commands of an Interface -> one categorical action variable whose values
  are the command names (request and response payloads are not modeled);
* Relationships -> ``communicates_with`` edges between root agents (when the
  target Interface is one of them); others are kept in metadata.

Strings, times, durations, arrays and maps carry no modality and are loss
items; so are extension co-types (historization, annotation, MQTT,
overriding). Nothing in the document is evaluated; ``@context`` must name
DTDL v3 (v2 documents are ``unsupported``: v2 was not audited).
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Any

from gnn_connector.cir.graph import EdgeKind, Node, Origin, Role
from gnn_connector.connectors.base import Connector, Options, Source
from gnn_connector.connectors.schemabuild import (
    SchemaBuilder,
    categorical,
    continuous,
    discretized,
    import_result,
)
from gnn_connector.core.diagnostics import Span, error
from gnn_connector.core.discretize import DiscretizationError
from gnn_connector.core.loss import LossSeverity
from gnn_connector.core.results import OperationResult

ID = "dtdl.twin"
CONTEXT_V3 = "dtmi:dtdl:context;3"
CONTEXT_V2 = "dtmi:dtdl:context;2"
QUANTITATIVE = "dtmi:dtdl:extension:quantitativeTypes;1"
MAX_BYTES = 8 * 1024 * 1024  # several 1 MiB Interfaces (the DTDL v3 per-Interface limit)
MAX_ELEMENTS = 100_000  # DTDL v3: elements per Interface hierarchy
MAX_DEPTH = 64
NUMERIC = ("double", "float", "integer", "long")
TEXTUAL = ("string", "date", "dateTime", "duration", "time")
CONTENT_TYPES = ("Telemetry", "Property", "Command", "Relationship", "Component")
SEMANTIC_TYPES = frozenset(
    {
        "Acceleration", "Angle", "AngularAcceleration", "AngularVelocity", "ApparentEnergy",
        "ApparentPower", "Area", "Capacitance", "Concentration", "Current", "DataRate", "DataSize",
        "Density", "Distance", "ElectricCharge", "Energy", "EnergyRate", "Force", "Frequency",
        "Humidity", "Illuminance", "Inductance", "IonizingRadiationDose", "Irradiance", "Latitude",
        "Length", "Longitude", "Luminance", "Luminosity", "LuminousFlux", "LuminousIntensity",
        "MagneticFlux", "MagneticInduction", "Mass", "MassFlowRate", "Power", "Pressure",
        "Radioactivity", "ReactiveEnergy", "ReactivePower", "RelativeDensity", "RelativeHumidity",
        "Resistance", "SoundPressure", "Temperature", "Thrust", "TimeSpan", "Torque", "Velocity",
        "Voltage", "Volume", "VolumeFlowRate",
    }
)  # QuantitativeTypes v1  # fmt: skip
_SEGMENT = r"[A-Za-z](?:[A-Za-z0-9_]*[A-Za-z0-9])?"
DTMI = re.compile(
    rf"^dtmi:{_SEGMENT}(?::{_SEGMENT})*(?:;[1-9][0-9]{{0,8}}(?:\.[1-9][0-9]{{0,5}})?)?$"
)
NAME = re.compile(rf"^{_SEGMENT}$")

# QuantitativeTypes v1 unit names -> UCUM (unambiguous ones only; the rest stay source_unit).
UNITS = {
    "ampere": "A", "ampereHour": "A.h", "bar": "bar", "becquerel": "Bq", "candela": "cd",
    "centimetre": "cm", "centimetrePerSecond": "cm/s", "coulomb": "C", "cubicCentimetre": "cm3",
    "cubicMetre": "m3", "cubicMetrePerHour": "m3/h", "cubicMetrePerMinute": "m3/min",
    "cubicMetrePerSecond": "m3/s", "day": "d", "degreeCelsius": "Cel",
    "degreeFahrenheit": "[degF]", "degreeOfArc": "deg", "degreePerSecond": "deg/s",
    "farad": "F", "foot": "[ft_i]", "gigahertz": "GHz", "gigajoule": "GJ", "gigawatt": "GW",
    "gigawattHour": "GW.h", "gram": "g", "gramPerCubicMetre": "g/m3", "gramPerHour": "g/h",
    "gramPerSecond": "g/s", "hectopascal": "hPa", "hertz": "Hz", "hour": "h", "inch": "[in_i]",
    "joule": "J", "kelvin": "K", "kiloampere": "kA", "kilogram": "kg",
    "kilogramPerCubicMetre": "kg/m3", "kilogramPerHour": "kg/h", "kilogramPerSecond": "kg/s",
    "kilohertz": "kHz", "kilojoule": "kJ", "kilometre": "km", "kilometrePerHour": "km/h",
    "kilometrePerSecond": "km/s", "kiloohm": "kOhm", "kilopascal": "kPa", "kilovolt": "kV",
    "kilowatt": "kW", "kilowattHour": "kW.h", "litre": "L", "litrePerHour": "L/h",
    "litrePerMinute": "L/min", "litrePerSecond": "L/s", "massPound": "[lb_av]",
    "megahertz": "MHz", "megajoule": "MJ", "megaohm": "MOhm", "megavolt": "MV",
    "megawatt": "MW", "megawattHour": "MW.h", "metre": "m", "metrePerHour": "m/h",
    "metrePerSecond": "m/s", "metrePerSecondSquared": "m/s2", "microampere": "uA",
    "microfarad": "uF", "microgram": "ug", "microgramPerCubicMetre": "ug/m3",
    "micrometre": "um", "microsecond": "us", "microvolt": "uV", "microwatt": "uW",
    "milliampere": "mA", "millibar": "mbar", "millifarad": "mF", "milligram": "mg",
    "milligramPerCubicMetre": "mg/m3", "millihertz": "mHz", "millilitre": "mL",
    "millilitrePerHour": "mL/h", "millilitrePerMinute": "mL/min", "millilitrePerSecond": "mL/s",
    "millimetre": "mm", "milliohm": "mOhm", "millisecond": "ms", "millivolt": "mV",
    "milliwatt": "mW", "milliwattHour": "mW.h", "minute": "min", "nanofarad": "nF",
    "nanometre": "nm", "nanosecond": "ns", "newton": "N", "newtonMetre": "N.m", "ohm": "Ohm",
    "partsPerBillion": "[ppb]", "partsPerMillion": "[ppm]", "pascal": "Pa", "percent": "%",
    "picofarad": "pF", "poundPerSquareInch": "[psi]", "radian": "rad",
    "radianPerSecond": "rad/s", "radianPerSecondSquared": "rad/s2",
    "revolutionPerMinute": "[rpm]", "second": "s", "squareCentimetre": "cm2",
    "squareKilometre": "km2", "squareMetre": "m2", "squareMillimetre": "mm2",
    "terawattHour": "TW.h", "tonne": "t", "unity": "1", "volt": "V", "watt": "W",
    "wattHour": "W.h", "wattPerSquareMetre": "W/m2",
}  # fmt: skip


class DtdlError(ValueError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def _types(element: Mapping[str, Any]) -> list[str]:
    raw = element.get("@type")
    return [raw] if isinstance(raw, str) else [str(t) for t in raw or []]


def _text(value: Any) -> str | None:
    """A localizable string: the string, or the ``en`` (else first) entry of a language map."""
    if isinstance(value, str):
        return value
    if isinstance(value, Mapping) and value:
        chosen = value.get("en", value[sorted(value)[0]])
        return str(chosen)
    return None


def _count(value: Any, depth: int = 0) -> int:
    if depth > MAX_DEPTH:
        raise DtdlError("GC-DTDL-001", f"nesting deeper than {MAX_DEPTH}")
    if isinstance(value, Mapping):
        return 1 + sum(_count(v, depth + 1) for v in value.values())
    if isinstance(value, list):
        return sum(_count(v, depth + 1) for v in value)
    return 0


class _Reader:
    def __init__(self, doc: Any, origin: Origin, params: Mapping[str, Any]) -> None:
        self.b = SchemaBuilder(origin, unit_aliases=UNITS)
        self.discretize: Mapping[str, Any] = params.get("discretize") or {}
        self.interfaces: dict[str, dict[str, Any]] = {}
        self.schemas: dict[str, Any] = {}
        self.components: set[str] = set()
        self.bases: set[str] = set()
        self.extensions: set[str] = set()
        self.dropped: dict[str, list[str]] = {}
        self.relationships: list[dict[str, Any]] = []
        self.agents: dict[str, str] = {}  # root interface id -> agent node id
        self.used_discretize: set[str] = set()
        documents = doc if isinstance(doc, list) else [doc]
        for item in documents:
            if not isinstance(item, Mapping):
                raise DtdlError("GC-DTDL-002", "a DTDL document is an Interface or a list of them")
            self.context(item)
            self.collect(item)
        if not self.interfaces:
            raise DtdlError("GC-DTDL-002", "no Interface in the document")

    def context(self, item: Mapping[str, Any]) -> None:
        raw = item.get("@context")
        contexts = [raw] if isinstance(raw, str) else list(raw or [])
        if not contexts:
            raise DtdlError("GC-DTDL-002", "an Interface without @context")
        if contexts[0] == CONTEXT_V2:
            raise DtdlError("UNSUPPORTED", "DTDL v2 documents are not supported (v3 only)")
        if contexts[0] != CONTEXT_V3:
            raise DtdlError("GC-DTDL-002", f"@context must start with {CONTEXT_V3!r}")
        for extra in contexts[1:]:
            if extra != QUANTITATIVE:
                self.extensions.add(str(extra))

    # -- collection of interfaces and reusable schemas -------------------------
    def collect(self, interface: Mapping[str, Any]) -> str:
        if "Interface" not in _types(interface):
            raise DtdlError("GC-DTDL-002", f"expected an Interface, got @type {_types(interface)}")
        ident = interface.get("@id")
        if not isinstance(ident, str) or not DTMI.match(ident) or len(ident) > 128:
            raise DtdlError("GC-DTDL-002", f"Interface @id {ident!r} is not a valid DTMI")
        if ident in self.interfaces:
            raise DtdlError("GC-DTDL-002", f"Interface {ident} defined twice")
        self.interfaces[ident] = dict(interface)
        for schema in interface.get("schemas") or []:
            if isinstance(schema, Mapping) and isinstance(schema.get("@id"), str):
                self.schemas[schema["@id"]] = schema
        for base in self._list(interface.get("extends")):
            self.bases.add(self.collect(base) if isinstance(base, Mapping) else str(base))
        for content in interface.get("contents") or []:
            if not isinstance(content, Mapping):
                raise DtdlError("GC-DTDL-002", f"{ident}: a content element is not an object")
            if "Component" in _types(content):
                schema = content.get("schema")
                target = self.collect(schema) if isinstance(schema, Mapping) else str(schema)
                self.components.add(target)
        return ident

    @staticmethod
    def _list(value: Any) -> list[Any]:
        return value if isinstance(value, list) else ([] if value is None else [value])

    def contents(self, ident: str, seen: tuple[str, ...] = ()) -> list[Mapping[str, Any]]:
        """Own and inherited contents (``extends`` resolved within the document)."""
        if ident in seen or len(seen) > 10:
            raise DtdlError("GC-DTDL-003", f"extends cycle or depth over 10 at {ident}")
        interface = self.interfaces[ident]
        out: list[Mapping[str, Any]] = []
        for base in self._list(interface.get("extends")):
            base_id = base.get("@id") if isinstance(base, Mapping) else str(base)
            if base_id in self.interfaces:
                out.extend(self.contents(str(base_id), (*seen, ident)))
            else:
                self.drop("LOSS-DTDL-UNRESOLVED", f"{ident} extends {base_id}")
        out.extend(c for c in interface.get("contents") or [] if isinstance(c, Mapping))
        names = [str(c.get("name")) for c in out]
        repeated = sorted({n for n in names if names.count(n) > 1})
        if repeated:
            raise DtdlError("GC-DTDL-003", f"{ident}: content names repeated {repeated}")
        return out

    def drop(self, code: str, what: str) -> None:
        self.dropped.setdefault(code, []).append(what)

    # -- schemas ---------------------------------------------------------------
    def resolve(self, schema: Any) -> Any:
        if isinstance(schema, str) and schema.startswith("dtmi:"):
            if schema not in self.schemas:
                raise DtdlError("GC-DTDL-003", f"schema {schema} is not defined in the document")
            return self.schemas[schema]
        return schema

    def domain(
        self, schema: Any, key: str, where: str
    ) -> tuple[dict[str, Any], dict[str, Any]] | None:
        """(domain, extra attrs) for a primitive or Enum schema; None when it has no modality."""
        schema = self.resolve(schema)
        if key in self.discretize:
            self.used_discretize.add(key)
            if schema not in NUMERIC:
                raise DtdlError("GC-DTDL-004", f"discretize {key}: {where} is not numeric")
            try:
                domain, record = discretized(self.discretize[key])
            except DiscretizationError as exc:
                raise DtdlError("GC-DTDL-004", f"discretize {key}: {exc}") from None
            return domain, {"dtdl_schema": schema, "discretization": record}
        if schema == "boolean":
            return categorical(["false", "true"]), {"dtdl_schema": "boolean"}
        if schema in NUMERIC:
            return continuous(), {"dtdl_schema": schema}
        if isinstance(schema, Mapping) and "Enum" in _types(schema):
            values = [v for v in schema.get("enumValues") or [] if isinstance(v, Mapping)]
            if not values:
                self.drop("LOSS-DTDL-SCHEMA", f"{where}: enum without values")
                return None
            return categorical([str(v.get("name")) for v in values]), {
                "dtdl_schema": "Enum",
                "dtdl_enum_values": [v.get("enumValue") for v in values],
            }
        kind = schema if isinstance(schema, str) else ",".join(_types(schema)) or "schema"
        code = "LOSS-DTDL-SCHEMA" if kind in TEXTUAL else "LOSS-DTDL-COMPLEX"
        self.drop(code, f"{where} ({kind})")
        return None

    # -- building --------------------------------------------------------------
    def build(self) -> None:
        roots = [i for i in self.interfaces if i not in self.components and i not in self.bases]
        if not roots:
            raise DtdlError("GC-DTDL-003", "every Interface is a component or a base: no root")
        for ident in roots:
            self.agents[ident] = self.agent(ident, None, ()).id
        for rel in self.relationships:
            target = rel.get("target")
            if target in self.agents:
                self.b.connect(
                    rel["agent"],
                    self.agents[target],
                    kind=EdgeKind.COMMUNICATES_WITH,
                    attrs={"relationship": rel["name"]},
                )
            else:
                self.drop("LOSS-DTDL-RELATIONSHIP", f"{rel['interface']}.{rel['name']} -> {target}")
        unknown = sorted(set(self.discretize) - self.used_discretize)
        if unknown:
            raise DtdlError("GC-DTDL-004", f"discretize names no numeric content: {unknown}")

    def agent(self, ident: str, parent: Node | None, path: tuple[str, ...]) -> Node:
        interface = self.interfaces[ident]
        label = path[-1] if path else ident.split(":")[-1].split(";")[0]
        attrs: dict[str, Any] = {"dtmi": ident}
        if parent is not None:
            attrs["component_of"] = parent.get("name")
        described = _text(interface.get("description")) or _text(interface.get("displayName"))
        if described:
            attrs["description"] = described
        name = "_".join((str(parent.get("name")), label)) if parent is not None else label
        agent = self.b.agent(name, "twin" if parent is None else "component", attrs)
        if parent is not None:
            self.b.contain(parent.id, agent.id)
        commands: list[Mapping[str, Any]] = []
        for content in self.contents(ident):
            types = _types(content)
            kind = next((t for t in types if t in CONTENT_TYPES), None)
            cname = content.get("name")
            if kind is None or not isinstance(cname, str) or not NAME.match(cname):
                raise DtdlError("GC-DTDL-002", f"{ident}: bad content {types} named {cname!r}")
            others = [t for t in types if t != kind]
            where = f"{ident}.{cname}"
            if "ValueAnnotation" in others:  # annotation extension: metadata about a content
                self.drop("LOSS-DTDL-EXTENSION", f"{where}: ValueAnnotation")
                continue
            if kind == "Telemetry":
                self.telemetry(agent, content, cname, others, where)
            elif kind == "Property":
                self.property(agent, content, cname, others, where)
            elif kind == "Command":
                commands.append(content)
            elif kind == "Relationship":
                self.relationships.append(
                    {
                        "agent": agent.id,
                        "interface": ident,
                        "name": cname,
                        "target": content.get("target"),
                    }
                )
                if content.get("properties"):
                    self.drop("LOSS-DTDL-RELATIONSHIP", f"{where}: relationship properties")
            else:
                schema = content.get("schema")
                target = schema.get("@id") if isinstance(schema, Mapping) else schema
                if target not in self.interfaces:
                    raise DtdlError("GC-DTDL-003", f"{where}: component schema {target} unknown")
                if len(path) >= 1:
                    raise DtdlError("GC-DTDL-003", f"{where}: nested components are not allowed")
                self.agent(str(target), agent, (*path, cname))
        if commands:
            self.commands(agent, commands, ident)
        return agent

    def variable(
        self,
        agent: Node,
        cname: str,
        role: Role,
        domain: dict[str, Any],
        attrs: dict[str, Any],
        content: Mapping[str, Any],
        others: list[str],
    ) -> None:
        described = _text(content.get("description")) or _text(content.get("displayName"))
        if described:
            attrs["description"] = described
        semantic = [t for t in others if t in SEMANTIC_TYPES]
        if semantic:
            attrs["semantic_type"] = semantic[0]
        for extension in sorted(set(others) - set(semantic)):
            self.drop("LOSS-DTDL-EXTENSION", f"{agent.get('name')}.{cname}: {extension}")
        unit = content.get("unit")
        if isinstance(unit, str) and domain["type"] == "categorical" and "discretization" in attrs:
            attrs["source_unit"] = unit  # bins are in the declared unit
            unit = None
        node = self.b.variable(
            f"{agent.get('name')}_{cname}",
            role,
            domain,
            {"dtdl_name": cname, **attrs},
            unit=unit if isinstance(unit, str) and domain["type"] == "continuous" else None,
        )
        self.b.contain(agent.id, node.id)

    def telemetry(
        self, agent: Node, content: Mapping[str, Any], cname: str, others: list[str], where: str
    ) -> None:
        schema = self.resolve(content.get("schema"))
        if isinstance(schema, Mapping) and "Object" in _types(schema):
            for field in schema.get("fields") or []:
                if not isinstance(field, Mapping) or not isinstance(field.get("name"), str):
                    continue
                key = f"{cname}.{field['name']}"
                found = self.domain(field.get("schema"), key, f"{where}.{field['name']}")
                if found is not None:
                    domain, attrs = found
                    self.variable(
                        agent,
                        f"{cname}_{field['name']}",
                        Role.OBSERVATION,
                        domain,
                        {**attrs, "dtdl_kind": "Telemetry", "dtdl_field_of": cname},
                        field,
                        [t for t in _types(field) if t != "Field"],
                    )
            return
        found = self.domain(schema, cname, where)
        if found is not None:
            domain, attrs = found
            self.variable(
                agent,
                cname,
                Role.OBSERVATION,
                domain,
                {**attrs, "dtdl_kind": "Telemetry"},
                content,
                others,
            )

    def property(
        self, agent: Node, content: Mapping[str, Any], cname: str, others: list[str], where: str
    ) -> None:
        found = self.domain(content.get("schema"), cname, where)
        if found is None:
            return
        domain, attrs = found
        writable = bool(content.get("writable", False))
        self.variable(
            agent,
            cname,
            Role.ACTION if writable else Role.PARAMETER,
            domain,
            {**attrs, "dtdl_kind": "Property", "writable": writable},
            content,
            others,
        )

    def commands(self, agent: Node, commands: list[Mapping[str, Any]], ident: str) -> None:
        names = [str(c.get("name")) for c in commands]
        payloads = {
            name: {
                k: (c[k].get("schema") if isinstance(c[k].get("schema"), str) else "complex")
                for k in ("request", "response")
                if isinstance(c.get(k), Mapping)
            }
            for name, c in zip(names, commands, strict=True)
        }
        payloads = {k: v for k, v in payloads.items() if v}
        node = self.b.variable(
            f"{agent.get('name')}_command",
            Role.ACTION,
            categorical(names),
            {
                "dtdl_kind": "Command",
                "description": f"commands of {ident}",
                **({"dtdl_payloads": payloads} if payloads else {}),
            },
        )
        self.b.contain(agent.id, node.id)
        for name in sorted(payloads):
            self.drop("LOSS-DTDL-COMMAND-PAYLOAD", f"{ident}.{name}")

    def losses(self) -> None:
        severity = {
            "LOSS-DTDL-UNRESOLVED": LossSeverity.WARN,
            "LOSS-DTDL-COMPLEX": LossSeverity.WARN,
            "LOSS-DTDL-SCHEMA": LossSeverity.INFO,
            "LOSS-DTDL-RELATIONSHIP": LossSeverity.INFO,
            "LOSS-DTDL-COMMAND-PAYLOAD": LossSeverity.INFO,
            "LOSS-DTDL-EXTENSION": LossSeverity.INFO,
        }
        details = {
            "LOSS-DTDL-UNRESOLVED": "extended Interface(s) not in the document: contents missing",
            "LOSS-DTDL-COMPLEX": "Array, Map or nested complex schema(s) carry no modality",
            "LOSS-DTDL-SCHEMA": "string, time or empty-enum schema(s) carry no modality",
            "LOSS-DTDL-RELATIONSHIP": "relationship(s) without an in-document root target, "
            "or relationship properties",
            "LOSS-DTDL-COMMAND-PAYLOAD": "command(s) with request/response payloads not "
            "modeled (schema names kept in dtdl_payloads)",
            "LOSS-DTDL-EXTENSION": "extension co-types not read",
        }
        if self.extensions:
            self.drop("LOSS-DTDL-EXTENSION", "contexts " + ", ".join(sorted(self.extensions)))
        for code, items in sorted(self.dropped.items()):
            self.b.lose(code, severity[code], f"{len(items)} {details[code]}", sorted(items))


def read_dtdl(data: bytes, origin: Origin, params: Mapping[str, Any]) -> _Reader:
    if len(data) > MAX_BYTES:
        raise DtdlError("GC-DTDL-001", f"document over {MAX_BYTES} bytes (GC-PRF-001)")
    try:
        doc = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError, RecursionError) as exc:
        raise DtdlError("GC-DTDL-001", f"not JSON: {exc}") from None
    if _count(doc) > MAX_ELEMENTS:
        raise DtdlError("GC-DTDL-001", f"more than {MAX_ELEMENTS} elements (GC-PRF-001)")
    reader = _Reader(doc, origin, params)
    reader.build()
    reader.losses()
    reader.b.finish(
        {
            "model_name": ", ".join(sorted(reader.agents)) or "DTDL interfaces",
            "model_kind": "structural",
            "dtdl": {
                "context": CONTEXT_V3,
                "interfaces": sorted(reader.interfaces),
                "roots": sorted(reader.agents),
                "relationships": [
                    {k: v for k, v in r.items() if k != "agent"} for r in reader.relationships
                ],
            },
        },
        [
            "dynamics: hidden states and their transitions "
            "(DTDL describes data points, not a generative model)",
            "likelihood: how each telemetry modality depends on the hidden states",
        ],
    )
    return reader


class DtdlTwinConnector(Connector):
    """Import of DTDL v3 Interfaces (``dtdl.twin.yaml``)."""

    def import_(self, src: Source, opts: Options | None = None) -> OperationResult:
        params = opts.params if opts else {}
        try:
            reader = read_dtdl(src.data, Origin(self.id, src.hash), params)
        except DtdlError as exc:
            if exc.code == "UNSUPPORTED":
                return OperationResult.unsupported("import", self.id, str(exc))
            return OperationResult.failed(
                "import", self.id, str(exc), [error(exc.code, str(exc), span=Span(src.name))]
            )
        graph = reader.b.graph
        roles = [n.get("role") for n in graph.nodes.values()]
        return import_result(
            self.id,
            self.claimed_level("import"),
            src,
            reader.b,
            {
                "interfaces": len(reader.interfaces),
                "agents": sum(1 for n in graph.nodes.values() if n.get("dtmi")),
                "observations": roles.count("observation"),
                "actions": roles.count("action"),
                "parameters": roles.count("parameter"),
            },
        )
