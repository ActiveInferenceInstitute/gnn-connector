"""``labop.protocol``: LabOP laboratory protocols and execution records (#82).

Audited against ``Bioprotocols/labop`` (MIT, release ``v1.0a2``, develop commit
``2e2bd88150c71a440771fd369f40295dfd622324``; ontology v0.3 in
``docs/audits/labop.protocol.md``).

* **Export** lowers a policy plan (``plan`` via ``BPLBinding`` or ``steps`` in
  the intent algebra :mod:`gnn_connector.core.intents`) through
  :class:`LabopAdapter` to sorted N-Triples (``labop:Protocol``,
  ``uml:InitialNode``, ``uml:FinalNode``, ``uml:CallBehaviorAction``,
  ``uml:ValuePin``, ``om:Measure``, ``uml:ControlFlow``, ``labop:SampleArray``).
* **Import** parses LabOP N-Triples or RDF/XML (via :mod:`..sysbio.rdf`,
  XML through ``defusedxml``) into a process CIR (actions as ``PROCESS`` nodes,
  containers as ``RESOURCE`` nodes, control/object flows as ``FLOWS_TO`` edges)
  and reconstructs intent-algebra steps for mapped primitives. Primitives
  outside the mapped subset become explicit ``LOSS-LABOP-UNKNOWN-PRIMITIVE``
  loss items.
* **Ingest** reads LabOP execution traces (``labop:ProtocolExecution`` /
  ``labop:BehaviorExecution`` + ``labop:SampleData`` or ``sbol:Implementation``
  + ``sbol:hasMeasure`` / ``om:Measure``) into normalized, schema-valid
  ``spec/observation.schema.json`` JSONL records with trust tiers and UCUM units.

Safety class **S0**: pure data, local files only, no code evaluation or network.
"""

from __future__ import annotations

import itertools
import json
import math
import re
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from gnn_connector.cir.graph import CIRGraph, Edge, EdgeKind, Node, NodeKind, Origin
from gnn_connector.connectors.base import Connector, Options, Source
from gnn_connector.connectors.eventstream import build_record, settings_or_failure
from gnn_connector.connectors.labplan import PlanError, plan_source, split_location
from gnn_connector.connectors.sysbio.rdf import (
    RDF_TYPE,
    XSD,
    RdfError,
    Term,
    Triple,
    parse_ntriples,
    parse_rdfxml,
    sniff,
    write_ntriples,
)
from gnn_connector.core import units
from gnn_connector.core.diagnostics import Diagnostic, Span, error, warning
from gnn_connector.core.discretize import DiscretizationError, from_declaration
from gnn_connector.core.fidelity import Level
from gnn_connector.core.hashing import canonical_json
from gnn_connector.core.intents import OPS, Adapter, Lowering, Step, check
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import Artifact, OperationResult
from gnn_connector.core.schemas import schema_errors
from gnn_connector.core.time import Instant, TimeError, normalize

LABOP = "http://bioprotocols.org/labop#"
UML = "http://bioprotocols.org/uml#"
SBOL = "http://sbols.org/v3#"
OM = "http://www.ontology-of-units-of-measure.org/resource/om-2/"
PROV = "http://www.w3.org/ns/prov#"
MEDIA_NT = "application/n-triples"
MEDIA_NDJSON = "application/x-ndjson"
DEFAULT_NAMESPACE = "https://example.org/labop/"

PRIM_TRANSFER = "https://bioprotocols.org/labop/primitives/liquid_handling/Transfer"
PRIM_MIX = "https://bioprotocols.org/labop/primitives/liquid_handling/PipetteMix"
PRIM_INCUBATE = "https://bioprotocols.org/labop/primitives/plate_handling/Incubate"
PRIM_MEASURE_ABS = "https://bioprotocols.org/labop/primitives/spectrophotometry/MeasureAbsorbance"
PRIM_MEASURE_FLUOR = (
    "https://bioprotocols.org/labop/primitives/spectrophotometry/MeasureFluorescence"
)

MAPPED_PRIMITIVES = {
    PRIM_TRANSFER: "transfer",
    PRIM_MIX: "mix",
    PRIM_INCUBATE: "incubate",
    PRIM_MEASURE_ABS: "measure:absorbance",
    PRIM_MEASURE_FLUOR: "measure:fluorescence",
}

# UCUM code <-> OM-2 unit local name (audited against LabOP testfiles & OM-2)
UCUM_TO_OM: dict[str, str] = {
    "L": "litre",
    "mL": "millilitre",
    "uL": "microlitre",
    "nL": "nanolitre",
    "d": "day",
    "h": "hour",
    "min": "minute-Time",
    "s": "second-Time",
    "ms": "millisecond-Time",
    "Cel": "degreeCelsius",
    "K": "kelvin",
    "m": "metre",
    "mm": "millimetre",
    "um": "micrometre",
    "nm": "nanometre",
    "1": "Number",
}
OM_TO_UCUM: dict[str, str] = {v: k for k, v in UCUM_TO_OM.items()}
OM_TO_UCUM.update(
    {
        "second": "s",
        "minute": "min",
        "microliter": "uL",
        "milliliter": "mL",
        "liter": "L",
        "nanometer": "nm",
        "one": "1",
    }
)
FALLBACK_UNIT = {"volume": "uL", "time": "s", "temperature": "Cel", "length": "nm"}

UNSUPPORTED = {
    "wait": (
        "LabOP primitive libraries have no standalone wait/delay primitive; "
        "durations belong to Incubate or Spin"
    ),
    "branch": (
        "LabOP lowering here emits straight-line CallBehaviorAction sequences; "
        "uml:DecisionNode guards are not lowered from free-text conditions"
    ),
    "loop": (
        "LabOP lowering here emits straight-line CallBehaviorAction sequences; "
        "cyclic ControlFlow loops are not lowered"
    ),
    "parallel": (
        "LabOP lowering here emits straight-line CallBehaviorAction sequences; "
        "ForkNode/JoinNode concurrency is not lowered"
    ),
}
NO_SETTINGS = (
    "spectrophotometry primitives require wavelengths the algebra does not carry "
    "(export param read_settings)"
)
_SAFE_ID = re.compile(r"[^A-Za-z0-9_]")


class _Fail(ValueError):
    pass


def _safe_id(text: str) -> str:
    cleaned = _SAFE_ID.sub("_", text.strip())
    if not cleaned or cleaned[0].isdigit():
        cleaned = f"n_{cleaned}"
    return cleaned


def _quantity_to_om(value: Any, dimension: str, where: str) -> dict[str, Any]:
    """``{value, unit}`` -> ``{value: float, ucum: str, om_unit: str}``."""
    if not isinstance(value, Mapping) or "value" not in value or "unit" not in value:
        raise _Fail(f"{where}: expected a quantity {{value, unit}}")
    unit = str(value["unit"])
    raw_num = value["value"]
    if isinstance(raw_num, bool) or not isinstance(raw_num, (int, float)):
        raise _Fail(f"{where}: {raw_num!r} is not a number")
    number = float(raw_num)
    if not math.isfinite(number):
        raise _Fail(f"{where}: quantity value must be finite")
    if unit not in UCUM_TO_OM:
        target = FALLBACK_UNIT[dimension]
        try:
            number = units.REGISTRY.convert(number, unit, target).value_out
        except units.UnitError as exc:
            raise _Fail(f"{where}: {exc}") from exc
        unit = target
    try:
        actual_dim = units.REGISTRY.dimension(unit).name
    except units.UnitError as exc:
        raise _Fail(f"{where}: {exc}") from exc
    if actual_dim != dimension:
        raise _Fail(f"{where}: {value['unit']} is not a {dimension}")
    return {"value": round(number, 9), "ucum": unit, "om_unit": OM + UCUM_TO_OM[unit]}


class LabopAdapter(Adapter):
    """Intent-algebra adapter lowering steps to LabOP CallBehaviorAction records."""

    target = "labop"

    def __init__(
        self, read_settings: Mapping[str, Any] | None = None, *, measure: bool = False
    ) -> None:
        self.read_settings = dict(read_settings or {})
        unsupported = dict(UNSUPPORTED)
        if not (self.read_settings or measure):
            unsupported["measure"] = NO_SETTINGS
        self.unsupported = unsupported
        self.supported = frozenset(op for op in OPS if op not in unsupported)
        self.containers: dict[str, set[str]] = {}

    def _use(self, location: Any, where: str) -> tuple[str, str | None]:
        container, well = split_location(location)
        if not container:
            raise _Fail(f"{where}: empty location")
        self.containers.setdefault(container, set()).add(where)
        return container, well

    def lower_step(self, step: Step, lowering: Lowering, where: str) -> None:
        try:
            for call in self._calls(step, where):
                lowering.statements.append(canonical_json(call).decode("utf-8"))
        except _Fail as exc:
            lowering.diagnostics.append(error("GC-INTENT-003", f"{where}: {exc}"))

    def _calls(self, step: Step, where: str) -> list[dict[str, Any]]:
        if step.native:
            target, intent = step.origin or ("unknown", "?")
            raise _Fail(f"a {target} native step ({intent}) has no LabOP primitive")
        get = step.get
        if step.op == "transfer":
            if step.variant is not None:
                raise _Fail(f"transfer variant {step.variant!r} is not lowered to LabOP Transfer")
            amount = _quantity_to_om(get("volume"), "volume", f"{where}.volume")
            src_c, src_w = self._use(get("source"), f"{where}.source")
            src_label = f"{src_c}:{src_w}" if src_w else src_c
            dests = get("destination")
            dest_list = dests if isinstance(dests, list) else [dests]
            out: list[dict[str, Any]] = []
            for dest in dest_list:
                dst_c, dst_w = self._use(dest, f"{where}.destination")
                dst_label = f"{dst_c}:{dst_w}" if dst_w else dst_c
                pins: dict[str, Any] = {
                    "source": {"kind": "ref", "container": src_c, "location": src_label},
                    "destination": {"kind": "ref", "container": dst_c, "location": dst_label},
                    "amount": {"kind": "measure", **amount},
                }
                if dst_w:
                    pins["coordinates"] = {"kind": "string", "value": dst_w}
                out.append({"primitive": PRIM_TRANSFER, "op": "transfer", "pins": pins})
            return out
        if step.op == "mix":
            target_c, target_w = self._use(get("target"), f"{where}.target")
            target_label = f"{target_c}:{target_w}" if target_w else target_c
            pins = {"samples": {"kind": "ref", "container": target_c, "location": target_label}}
            if get("volume") is not None:
                pins["amount"] = {
                    "kind": "measure",
                    **_quantity_to_om(get("volume"), "volume", f"{where}.volume"),
                }
            if get("cycles") is not None:
                pins["cycleCount"] = {"kind": "integer", "value": int(get("cycles"))}
            return [{"primitive": PRIM_MIX, "op": "mix", "pins": pins}]
        if step.op == "incubate":
            target_c, target_w = self._use(get("target"), f"{where}.target")
            target_label = f"{target_c}:{target_w}" if target_w else target_c
            if get("temperature") is None or get("duration") is None:
                raise _Fail("incubate needs temperature and duration in LabOP")
            pins = {
                "location": {"kind": "ref", "container": target_c, "location": target_label},
                "temperature": {
                    "kind": "measure",
                    **_quantity_to_om(get("temperature"), "temperature", f"{where}.temperature"),
                },
                "duration": {
                    "kind": "measure",
                    **_quantity_to_om(get("duration"), "time", f"{where}.duration"),
                },
            }
            return [{"primitive": PRIM_INCUBATE, "op": "incubate", "pins": pins}]
        if step.op == "measure":
            modality = str(get("modality"))
            if modality == "mass":
                raise _Fail(
                    "LabOP spectrophotometry library has no mass primitive "
                    "(unmapped in upstream autoprotocol_mappings.md)"
                )
            settings = self.read_settings.get(modality)
            if not isinstance(settings, Mapping):
                raise _Fail(f"no read_settings for {modality}")
            target_c, target_w = self._use(get("target"), f"{where}.target")
            target_label = f"{target_c}:{target_w}" if target_w else target_c
            pins = {"samples": {"kind": "ref", "container": target_c, "location": target_label}}
            if modality == "absorbance":
                pins["wavelength"] = {
                    "kind": "measure",
                    **_quantity_to_om(settings.get("wavelength"), "length", f"{where}.wavelength"),
                }
                return [{"primitive": PRIM_MEASURE_ABS, "op": "measure", "pins": pins}]
            if modality == "fluorescence":
                pins["excitationWavelength"] = {
                    "kind": "measure",
                    **_quantity_to_om(settings.get("excitation"), "length", f"{where}.excitation"),
                }
                if settings.get("emission") is not None:
                    pins["emissionWavelength"] = {
                        "kind": "measure",
                        **_quantity_to_om(settings.get("emission"), "length", f"{where}.emission"),
                    }
                return [{"primitive": PRIM_MEASURE_FLUOR, "op": "measure", "pins": pins}]
            raise _Fail(f"unsupported measure modality {modality!r}")  # pragma: no cover
        raise _Fail(f"{step.op} is not lowered to LabOP")  # pragma: no cover


def labop_adapter() -> LabopAdapter:
    return LabopAdapter()


# --------------------------------------------------------------- RDF helpers
@dataclass
class _RdfIndex:
    triples: list[Triple]
    props: dict[str, dict[str, list[Term]]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        idx: dict[str, dict[str, list[Term]]] = defaultdict(lambda: defaultdict(list))
        for s, p, o in self.triples:
            idx[s.value][p.value].append(o)
        self.props = {k: dict(v) for k, v in idx.items()}

    def all(self, subject: str, prop: str) -> list[Term]:
        return list(self.props.get(subject, {}).get(prop, []))

    def one(self, subject: str, prop: str) -> str | None:
        vals = self.all(subject, prop)
        return vals[0].value if vals else None

    def iris(self, subject: str, prop: str) -> list[str]:
        return sorted(t.value for t in self.all(subject, prop) if t.kind in ("iri", "bnode"))

    def types(self, subject: str) -> set[str]:
        return {t.value for t in self.all(subject, RDF_TYPE)}

    def of_type(self, rdf_class: str) -> list[str]:
        return sorted(s for s in self.props if rdf_class in self.types(s))


def _read_rdf(data: bytes, name: str) -> tuple[list[Triple], str]:
    fmt = sniff(data, name)
    if fmt == "rdfxml":
        return parse_rdfxml(data), fmt
    if fmt == "ntriples":
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise RdfError(f"N-Triples must be UTF-8: {exc}") from None
        return parse_ntriples(text), fmt
    raise RdfError(f"unsupported LabOP RDF format {fmt!r}; pass N-Triples (.nt) or RDF/XML (.xml)")


def _emit_triples(
    namespace: str,
    name: str,
    calls: list[dict[str, Any]],
    containers: set[str],
) -> tuple[list[Triple], str]:
    base = namespace.rstrip("/") + "/"
    proto_id = _safe_id(name)
    proto_iri = f"{base}{proto_id}"
    triples: list[Triple] = []

    def add(s: str, p: str, o: Term) -> None:
        triples.append((Term.iri(s), Term.iri(p), o))

    add(proto_iri, RDF_TYPE, Term.iri(LABOP + "Protocol"))
    add(proto_iri, RDF_TYPE, Term.iri(SBOL + "TopLevel"))
    add(proto_iri, SBOL + "displayId", Term.literal(proto_id))
    add(proto_iri, SBOL + "name", Term.literal(name))
    add(proto_iri, SBOL + "hasNamespace", Term.iri(base))

    # Containers as labop:SampleArray objects
    container_iris: dict[str, str] = {}
    for container in sorted(containers):
        cid = _safe_id(container)
        ciri = f"{base}{cid}"
        container_iris[container] = ciri
        add(ciri, RDF_TYPE, Term.iri(LABOP + "SampleArray"))
        add(ciri, RDF_TYPE, Term.iri(SBOL + "TopLevel"))
        add(ciri, SBOL + "displayId", Term.literal(cid))
        add(ciri, SBOL + "name", Term.literal(container))
        add(ciri, SBOL + "hasNamespace", Term.iri(base))

    init_iri = f"{proto_iri}/InitialNode1"
    final_iri = f"{proto_iri}/FinalNode1"
    for node_iri, cls, disp in (
        (init_iri, UML + "InitialNode", "InitialNode1"),
        (final_iri, UML + "FinalNode", "FinalNode1"),
    ):
        add(proto_iri, UML + "node", Term.iri(node_iri))
        add(node_iri, RDF_TYPE, Term.iri(cls))
        add(node_iri, RDF_TYPE, Term.iri(SBOL + "Identified"))
        add(node_iri, SBOL + "displayId", Term.literal(disp))

    chain = [init_iri]
    for idx, call in enumerate(calls, start=1):
        act_disp = f"CallBehaviorAction{idx}"
        act_iri = f"{proto_iri}/{act_disp}"
        chain.append(act_iri)
        add(proto_iri, UML + "node", Term.iri(act_iri))
        add(act_iri, RDF_TYPE, Term.iri(UML + "CallBehaviorAction"))
        add(act_iri, RDF_TYPE, Term.iri(SBOL + "Identified"))
        add(act_iri, SBOL + "displayId", Term.literal(act_disp))
        add(act_iri, UML + "behavior", Term.iri(str(call["primitive"])))

        for pin_idx, (pin_name, spec) in enumerate(sorted(call["pins"].items()), start=1):
            pin_disp = f"ValuePin{pin_idx}"
            pin_iri = f"{act_iri}/{pin_disp}"
            add(act_iri, UML + "input", Term.iri(pin_iri))
            add(pin_iri, RDF_TYPE, Term.iri(UML + "ValuePin"))
            add(pin_iri, RDF_TYPE, Term.iri(SBOL + "Identified"))
            add(pin_iri, SBOL + "displayId", Term.literal(pin_disp))
            add(pin_iri, SBOL + "name", Term.literal(pin_name))
            add(pin_iri, UML + "isOrdered", Term.literal("true", XSD + "boolean"))
            add(pin_iri, UML + "isUnique", Term.literal("true", XSD + "boolean"))

            kind = spec["kind"]
            if kind == "ref":
                ref_iri = f"{pin_iri}/LiteralReference1"
                add(pin_iri, UML + "value", Term.iri(ref_iri))
                add(ref_iri, RDF_TYPE, Term.iri(UML + "LiteralReference"))
                add(ref_iri, RDF_TYPE, Term.iri(SBOL + "Identified"))
                add(ref_iri, SBOL + "displayId", Term.literal("LiteralReference1"))
                add(ref_iri, UML + "referenceValue", Term.iri(container_iris[spec["container"]]))
                add(ref_iri, SBOL + "description", Term.literal(str(spec["location"])))
            elif kind == "string":
                lit_iri = f"{pin_iri}/LiteralString1"
                add(pin_iri, UML + "value", Term.iri(lit_iri))
                add(lit_iri, RDF_TYPE, Term.iri(UML + "LiteralString"))
                add(lit_iri, RDF_TYPE, Term.iri(SBOL + "Identified"))
                add(lit_iri, SBOL + "displayId", Term.literal("LiteralString1"))
                add(lit_iri, UML + "stringValue", Term.literal(str(spec["value"])))
            elif kind == "integer":
                lit_iri = f"{pin_iri}/LiteralInteger1"
                add(pin_iri, UML + "value", Term.iri(lit_iri))
                add(lit_iri, RDF_TYPE, Term.iri(UML + "LiteralInteger"))
                add(lit_iri, RDF_TYPE, Term.iri(SBOL + "Identified"))
                add(lit_iri, SBOL + "displayId", Term.literal("LiteralInteger1"))
                add(
                    lit_iri,
                    UML + "integerValue",
                    Term.literal(str(int(spec["value"])), XSD + "integer"),
                )
            elif kind == "measure":
                lid_iri = f"{pin_iri}/LiteralIdentified1"
                meas_iri = f"{lid_iri}/Measure1"
                add(pin_iri, UML + "value", Term.iri(lid_iri))
                add(lid_iri, RDF_TYPE, Term.iri(UML + "LiteralIdentified"))
                add(lid_iri, RDF_TYPE, Term.iri(SBOL + "Identified"))
                add(lid_iri, SBOL + "displayId", Term.literal("LiteralIdentified1"))
                add(lid_iri, UML + "identifiedValue", Term.iri(meas_iri))
                add(meas_iri, RDF_TYPE, Term.iri(OM + "Measure"))
                add(meas_iri, RDF_TYPE, Term.iri(SBOL + "Identified"))
                add(meas_iri, SBOL + "displayId", Term.literal("Measure1"))
                add(
                    meas_iri,
                    OM + "hasNumericalValue",
                    Term.literal(repr(float(spec["value"])), XSD + "double"),
                )
                add(meas_iri, OM + "hasUnit", Term.iri(str(spec["om_unit"])))

    chain.append(final_iri)
    for edge_idx, (src_node, dst_node) in enumerate(itertools.pairwise(chain), start=1):
        edge_disp = f"ControlFlow{edge_idx}"
        edge_iri = f"{proto_iri}/{edge_disp}"
        add(proto_iri, UML + "edge", Term.iri(edge_iri))
        add(edge_iri, RDF_TYPE, Term.iri(UML + "ControlFlow"))
        add(edge_iri, RDF_TYPE, Term.iri(SBOL + "Identified"))
        add(edge_iri, SBOL + "displayId", Term.literal(edge_disp))
        add(edge_iri, UML + "source", Term.iri(src_node))
        add(edge_iri, UML + "target", Term.iri(dst_node))

    return triples, proto_iri


def _decode_measure(idx: _RdfIndex, meas_iri: str) -> dict[str, Any] | None:
    num_raw = idx.one(meas_iri, OM + "hasNumericalValue")
    unit_iri = idx.one(meas_iri, OM + "hasUnit")
    if num_raw is None:
        return None
    try:
        value = float(num_raw)
    except ValueError:
        return None
    if not math.isfinite(value):
        return None
    unit_local = unit_iri.rsplit("/", 1)[-1].rsplit("#", 1)[-1] if unit_iri else "Number"
    ucum = OM_TO_UCUM.get(unit_local, unit_local)
    return {"value": value, "unit": ucum, "om_unit": unit_iri}


def _decode_pin_value(idx: _RdfIndex, val_iri: str) -> Any:
    types = idx.types(val_iri)
    if UML + "LiteralString" in types:
        return idx.one(val_iri, UML + "stringValue") or ""
    if UML + "LiteralInteger" in types:
        raw = idx.one(val_iri, UML + "integerValue")
        return int(raw) if raw is not None else 0
    if UML + "LiteralReal" in types:
        raw = idx.one(val_iri, UML + "realValue")
        return float(raw) if raw is not None else 0.0
    if UML + "LiteralReference" in types:
        desc = idx.one(val_iri, SBOL + "description")
        ref = idx.one(val_iri, UML + "referenceValue")
        if desc:
            return desc
        if ref:
            return idx.one(ref, SBOL + "name") or idx.one(ref, SBOL + "displayId") or ref
        return ""
    if UML + "LiteralIdentified" in types:
        ident = idx.one(val_iri, UML + "identifiedValue")
        if ident and OM + "Measure" in idx.types(ident):
            meas = _decode_measure(idx, ident)
            if meas is not None:
                return {"value": meas["value"], "unit": meas["unit"]}
        return ident
    return idx.one(val_iri, SBOL + "name") or val_iri


def _primitive_to_step(behavior: str, pins: Mapping[str, Any]) -> dict[str, Any] | None:
    if behavior == PRIM_TRANSFER:
        src = str(pins.get("source") or "")
        dst = str(pins.get("destination") or "")
        coords = pins.get("coordinates")
        if coords and ":" not in dst:
            dst = f"{dst}:{coords}"
        step: dict[str, Any] = {"op": "transfer", "source": src, "destination": dst}
        if isinstance(pins.get("amount"), dict):
            step["volume"] = pins["amount"]
        return step
    if behavior == PRIM_MIX:
        step = {"op": "mix", "target": str(pins.get("samples") or "")}
        if isinstance(pins.get("amount"), dict):
            step["volume"] = pins["amount"]
        if isinstance(pins.get("cycleCount"), int):
            step["cycles"] = pins["cycleCount"]
        return step
    if behavior == PRIM_INCUBATE:
        step = {"op": "incubate", "target": str(pins.get("location") or "")}
        if isinstance(pins.get("temperature"), dict):
            step["temperature"] = pins["temperature"]
        if isinstance(pins.get("duration"), dict):
            step["duration"] = pins["duration"]
        return step
    if behavior == PRIM_MEASURE_ABS:
        return {
            "op": "measure",
            "target": str(pins.get("samples") or ""),
            "modality": "absorbance",
        }
    if behavior == PRIM_MEASURE_FLUOR:
        return {
            "op": "measure",
            "target": str(pins.get("samples") or ""),
            "modality": "fluorescence",
        }
    return None


def _topo_actions(
    actions: list[str], edges: list[tuple[str, str]], initial: list[str]
) -> list[str]:
    """Order CallBehaviorAction IRIs along UML ControlFlow/ObjectFlow edges."""
    action_set = set(actions)
    adj: dict[str, list[str]] = defaultdict(list)
    for src, dst in edges:
        adj[src].append(dst)
    for k in adj:
        adj[k].sort()
    ordered: list[str] = []
    seen: set[str] = set()
    queue = sorted(initial) if initial else sorted(actions)
    while queue:
        cur = queue.pop(0)
        if cur in seen:
            continue
        seen.add(cur)
        if cur in action_set:
            ordered.append(cur)
        for nxt in adj.get(cur, []):
            if nxt not in seen:
                queue.append(nxt)
    for a in sorted(actions):
        if a not in seen:
            ordered.append(a)
    return ordered


class LabopProtocolConnector(Connector):
    """LabOP protocol export/import and execution-record ingest (S0)."""

    def export(self, cir: CIRGraph, opts: Options | None = None) -> OperationResult:
        params = dict(opts.params) if opts else {}
        try:
            source = plan_source(cir, params)
        except PlanError as exc:
            if exc.diagnostic.code == "GC-INTENT-004":
                return OperationResult.unsupported("export", self.id, exc.diagnostic.message)
            return self._failed("export", [exc.diagnostic])
        problems = [d for d in check(source.plan) if d.severity.value == "error"]
        if problems:
            return self._failed("export", problems)
        adapter = LabopAdapter(params.get("read_settings"), measure=True)
        lowering = adapter.lower(source.plan)
        loss = LossReport(self.id, "export", self.claimed_level("export"), list(lowering.loss))
        if not lowering.ok:
            result = self._failed("export", lowering.diagnostics)
            result.loss = loss
            if not result.reasons:
                result.reasons.append("the plan has steps LabOP cannot express")
            return result.settle()

        calls = [json.loads(s) for s in lowering.statements]
        name = str(params.get("name") or cir.metadata.get("model_name") or "protocol")
        namespace = str(params.get("namespace") or DEFAULT_NAMESPACE)
        try:
            triples, proto_iri = _emit_triples(namespace, name, calls, set(adapter.containers))
            nt_text = write_ntriples(triples)
        except RdfError as exc:
            return OperationResult.failed("export", self.id, str(exc))

        self._export_loss(loss, cir, source)
        stem = _safe_id(name)
        artifact = Artifact(f"{stem}.labop.nt", MEDIA_NT, nt_text)
        return OperationResult(
            "export",
            self.id,
            Outcome.OK,
            artifacts=[artifact],
            loss=loss,
            diagnostics=list(lowering.diagnostics),
            data={
                "protocol": proto_iri,
                "actions": len(calls),
                "containers": sorted(adapter.containers),
                "triples": len(triples),
                "adapter": adapter.declared(),
                "steps": source.plan.to_list(),
                **({"plan": source.actions} if source.actions is not None else {}),
            },
        ).settle()

    def import_(self, src: Source, opts: Options | None = None) -> OperationResult:
        try:
            triples, fmt = _read_rdf(src.data, src.name)
        except RdfError as exc:
            return OperationResult.failed(
                "import", self.id, str(exc), [error("GC-LABOP-001", str(exc), span=Span(src.name))]
            )
        idx = _RdfIndex(triples)
        protocols = idx.of_type(LABOP + "Protocol")
        if not protocols:
            return OperationResult.failed(
                "import",
                self.id,
                "no labop:Protocol found in RDF document",
                [error("GC-LABOP-002", "no labop:Protocol found", span=Span(src.name))],
            )
        proto_iri = protocols[0]
        proto_name = (
            idx.one(proto_iri, SBOL + "name")
            or idx.one(proto_iri, SBOL + "displayId")
            or proto_iri.rsplit("/", 1)[-1]
        )
        origin = Origin(self.id, src.hash)
        graph = CIRGraph()
        loss = LossReport(self.id, "import", self.claimed_level("import"))

        # Nodes and edges belonging to protocol
        proto_nodes = idx.iris(proto_iri, UML + "node")
        proto_edges = idx.iris(proto_iri, UML + "edge")
        actions: list[str] = []
        initials: list[str] = []
        other_control: list[str] = []
        for node_iri in proto_nodes:
            ntypes = idx.types(node_iri)
            if UML + "CallBehaviorAction" in ntypes:
                actions.append(node_iri)
            elif UML + "InitialNode" in ntypes:
                initials.append(node_iri)
            elif UML + "FinalNode" not in ntypes:
                other_control.append(node_iri)
        if other_control:
            loss.add(
                LossItem(
                    "LOSS-LABOP-CONTROL-NODE",
                    LossSeverity.INFO,
                    f"{len(other_control)} non-linear UML control/object node(s) kept as metadata",
                )
            )

        raw_edges: list[tuple[str, str]] = []
        for edge_iri in proto_edges:
            s_iri = idx.one(edge_iri, UML + "source")
            t_iri = idx.one(edge_iri, UML + "target")
            if s_iri and t_iri:
                raw_edges.append((s_iri, t_iri))

        ordered_actions = _topo_actions(actions, raw_edges, initials)

        # SampleArray resources
        containers: dict[str, str] = {}
        for sa_iri in idx.of_type(LABOP + "SampleArray"):
            label = (
                idx.one(sa_iri, SBOL + "name")
                or idx.one(sa_iri, SBOL + "displayId")
                or sa_iri.rsplit("/", 1)[-1]
            )
            nid = f"r:{_safe_id(label)}"
            if nid not in graph.nodes:
                graph.add_node(
                    Node(
                        nid,
                        NodeKind.RESOURCE,
                        origin,
                        {"name": label, "labop_class": "SampleArray", "iri": sa_iri},
                    )
                )
            containers[sa_iri] = nid

        steps: list[dict[str, Any]] = []
        action_node_ids: dict[str, str] = {}
        unknown_prims: list[str] = []
        for order_idx, act_iri in enumerate(ordered_actions, start=1):
            behavior = idx.one(act_iri, UML + "behavior") or ""
            disp = idx.one(act_iri, SBOL + "displayId") or f"CallBehaviorAction{order_idx}"
            pins: dict[str, Any] = {}
            pin_refs: list[str] = []
            for pin_iri in idx.iris(act_iri, UML + "input"):
                pname = idx.one(pin_iri, SBOL + "name") or idx.one(pin_iri, SBOL + "displayId")
                val_iri = idx.one(pin_iri, UML + "value")
                if pname and val_iri:
                    pins[pname] = _decode_pin_value(idx, val_iri)
                    ref = idx.one(val_iri, UML + "referenceValue")
                    if ref and ref in containers:
                        pin_refs.append(containers[ref])
            mapped = _primitive_to_step(behavior, pins)
            if mapped is not None:
                steps.append(mapped)
            else:
                unknown_prims.append(behavior or disp)
                loss.add(
                    LossItem(
                        "LOSS-LABOP-UNKNOWN-PRIMITIVE",
                        LossSeverity.WARN,
                        f"{disp}: LabOP primitive {behavior!r} has no intent-algebra mapping",
                        scope=disp,
                    )
                )
            nid = f"p:{_safe_id(disp)}"
            action_node_ids[act_iri] = nid
            graph.add_node(
                Node(
                    nid,
                    NodeKind.PROCESS,
                    origin,
                    {
                        "name": disp,
                        "order": order_idx,
                        "primitive": behavior,
                        "pins": pins,
                        **({"intent": mapped} if mapped is not None else {}),
                    },
                )
            )
            for res_nid in sorted(set(pin_refs)):
                graph.add_edge(
                    Edge(res_nid, nid, EdgeKind.FLOWS_TO, origin, {"flow_kind": "sample"})
                )

        # ControlFlow edges between action nodes
        for s_iri, t_iri in raw_edges:
            if s_iri in action_node_ids and t_iri in action_node_ids:
                graph.add_edge(
                    Edge(
                        action_node_ids[s_iri],
                        action_node_ids[t_iri],
                        EdgeKind.FLOWS_TO,
                        origin,
                        {"flow_kind": "control"},
                    )
                )

        graph.metadata.update(
            {
                "model_name": proto_name,
                "model_kind": "structural",
                "labop": {
                    "format": fmt,
                    "protocol": proto_iri,
                    "actions": len(ordered_actions),
                    "steps": steps,
                    "unknown_primitives": unknown_prims,
                    "triples": len(triples),
                },
            }
        )
        return OperationResult(
            "import",
            self.id,
            Outcome.OK,
            cir=graph,
            loss=loss,
            inputs=[src.ref()],
            data={
                "format": fmt,
                "protocol": proto_iri,
                "actions": len(ordered_actions),
                "steps": steps,
                "unknown_primitives": unknown_prims,
                "triples": len(triples),
            },
        ).settle()

    def ingest(self, src: Source, opts: Options | None = None) -> OperationResult:
        """Ingest LabOP execution records (ProtocolExecution/SampleData or SBOL Measures)."""
        params = dict(opts.params) if opts else {}
        settings = settings_or_failure(self.id, "GC-LABOP", params, profile="default")
        if isinstance(settings, OperationResult):
            return settings
        settings.mapping = str(params.get("trust_mapping", "bpl"))
        settings.native = str(params.get("native_trust", "Declared"))
        try:
            triples, fmt = _read_rdf(src.data, src.name)
            fallback_time = (
                normalize(str(params["scrape_time"]), settings.clock)
                if params.get("scrape_time")
                else None
            )
        except (RdfError, TimeError) as exc:
            return OperationResult.failed("ingest", self.id, str(exc))

        idx = _RdfIndex(triples)
        obs_map = dict(params.get("observation_map") or {})
        default_factor = str(params.get("default_factor") or "labop_reading")
        diagnostics: list[Diagnostic] = []
        loss = LossReport(self.id, "ingest", self.manifest.fidelity("ingest") or Level.L1)

        raw_readings = self._extract_readings(idx)
        if not raw_readings:
            return OperationResult.failed(
                "ingest",
                self.id,
                "no LabOP execution measurements found (SampleData or sbol:hasMeasure)",
                [error("GC-LABOP-003", "no execution measurements found", span=Span(src.name))],
            )

        records: list[dict[str, Any]] = []
        instants: list[Instant] = []
        unmapped_sources: set[str] = set()
        for reading in raw_readings:
            ts_text = reading.get("timestamp")
            try:
                instant = (
                    normalize(str(ts_text), settings.clock) if ts_text else fallback_time
                ) or normalize("1970-01-01T00:00:00Z", settings.clock)
            except TimeError as exc:
                diagnostics.append(
                    warning("GC-LABOP-004", f"{reading['source']}: {exc}", span=Span(src.name))
                )
                continue

            factor_name = default_factor
            spec = None
            for fname, fspec in obs_map.items():
                if not isinstance(fspec, Mapping):
                    continue
                target_src = fspec.get("source")
                if target_src is None or target_src == reading["source"]:
                    factor_name = str(fname)
                    spec = fspec
                    break

            mag = float(reading["value"])
            unit_code = str(reading.get("unit") or "1")
            if spec and spec.get("units") and spec["units"] != unit_code:
                try:
                    mag = units.REGISTRY.convert(mag, unit_code, str(spec["units"])).value_out
                    unit_code = str(spec["units"])
                except units.UnitError as exc:
                    diagnostics.append(
                        warning("GC-LABOP-005", f"{reading['source']}: {exc}", span=Span(src.name))
                    )
                    continue

            if spec and spec.get("discretize") is not None:
                try:
                    strat = from_declaration(spec["discretize"])
                    binned = strat.apply(mag)
                except DiscretizationError as exc:
                    diagnostics.append(
                        warning("GC-LABOP-005", f"{reading['source']}: {exc}", span=Span(src.name))
                    )
                    continue
                value_obj: dict[str, Any] = {"type": "categorical", "index": binned.index}
                if binned.probabilities is not None:
                    value_obj["probabilities"] = list(binned.probabilities)
            else:
                if obs_map:
                    unmapped_sources.add(str(reading["source"]))
                value_obj = {"type": "continuous", "vector": [mag]}

            raw_meta: dict[str, Any] = {
                "magnitude": mag,
                "units": unit_code,
                "sample": reading["source"],
                **({"execution": reading["execution"]} if reading.get("execution") else {}),
                **(
                    {"completed_normally": reading["completed_normally"]}
                    if reading.get("completed_normally") is not None
                    else {}
                ),
            }
            record = build_record(
                settings,
                factor=factor_name,
                value=value_obj,
                instant=instant,
                content=raw_meta,
                raw=raw_meta,
                source=str(reading["source"]),
                identity=f"labop:{reading['identity']}",
            )
            problems = schema_errors("observation", record)
            if problems:
                diagnostics.append(error("GC-OBS-002", "; ".join(problems), span=Span(src.name)))
                continue
            records.append(record)
            instants.append(instant)

        if unmapped_sources:
            loss.add(
                LossItem(
                    "LOSS-LABOP-UNMAPPED-OBSERVATION",
                    LossSeverity.INFO,
                    "readings outside observation_map kept continuous: "
                    + ", ".join(sorted(unmapped_sources)),
                )
            )
        written = (
            sum(1 for r in records if settings.stream.append(r))
            if settings.stream is not None
            else 0
        )
        body = b"".join(canonical_json(r) + b"\n" for r in records)
        return OperationResult(
            "ingest",
            self.id,
            Outcome.OK,
            diagnostics=diagnostics,
            inputs=[src.ref()],
            artifacts=[Artifact("observations.jsonl", MEDIA_NDJSON, body)],
            loss=loss,
            data={
                "format": fmt,
                "records": len(records),
                "written": written,
                **settings.attest(),
            },
        ).settle()

    @staticmethod
    def _extract_readings(idx: _RdfIndex) -> list[dict[str, Any]]:
        readings: list[dict[str, Any]] = []
        # 1. Execution timestamps / status lookup
        exec_time: str | None = None
        exec_iri: str | None = None
        completed: bool | None = None
        for ex in idx.of_type(LABOP + "ProtocolExecution") + idx.of_type(
            LABOP + "BehaviorExecution"
        ):
            ts = idx.one(ex, PROV + "endedAtTime") or idx.one(ex, PROV + "startedAtTime")
            if ts and exec_time is None:
                exec_time = ts
            if exec_iri is None:
                exec_iri = ex
            comp_raw = idx.one(ex, LABOP + "completedNormally")
            if comp_raw is not None and completed is None:
                completed = comp_raw.lower() == "true"

        # 2. labop:SampleData records
        for sd_iri in idx.of_type(LABOP + "SampleData"):
            raw_vals = idx.one(sd_iri, LABOP + "sampleDataValues")
            from_samples = idx.one(sd_iri, LABOP + "fromSamples") or sd_iri
            sample_label = (
                idx.one(from_samples, SBOL + "name")
                or idx.one(from_samples, SBOL + "displayId")
                or from_samples.rsplit("/", 1)[-1]
            )
            if not raw_vals:
                continue
            try:
                parsed = json.loads(raw_vals)
            except ValueError:
                continue
            if isinstance(parsed, dict):
                for key, val in sorted(parsed.items()):
                    if isinstance(val, (int, float)) and not isinstance(val, bool):
                        readings.append(
                            {
                                "source": f"{sample_label}:{key}",
                                "identity": f"{sd_iri}:{key}",
                                "value": float(val),
                                "unit": "1",
                                "timestamp": exec_time,
                                "execution": exec_iri,
                                "completed_normally": completed,
                            }
                        )
            elif isinstance(parsed, list):
                for i, val in enumerate(parsed):
                    if isinstance(val, (int, float)) and not isinstance(val, bool):
                        readings.append(
                            {
                                "source": f"{sample_label}[{i}]",
                                "identity": f"{sd_iri}:{i}",
                                "value": float(val),
                                "unit": "1",
                                "timestamp": exec_time,
                                "execution": exec_iri,
                                "completed_normally": completed,
                            }
                        )

        # 3. sbol:Implementation with sbol:hasMeasure -> om:Measure
        for impl_iri in idx.of_type(SBOL + "Implementation"):
            label = (
                idx.one(impl_iri, SBOL + "name")
                or idx.one(impl_iri, SBOL + "displayId")
                or impl_iri.rsplit("/", 1)[-1]
            )
            for meas_iri in idx.iris(impl_iri, SBOL + "hasMeasure"):
                meas = _decode_measure(idx, meas_iri)
                if meas is None:
                    continue
                readings.append(
                    {
                        "source": label,
                        "identity": meas_iri,
                        "value": meas["value"],
                        "unit": meas["unit"],
                        "timestamp": exec_time,
                        "execution": exec_iri,
                        "completed_normally": completed,
                    }
                )
        return readings

    def validate_target(self, artifact: Artifact) -> OperationResult:
        """Structural validation of a LabOP N-Triples or RDF/XML protocol document."""
        try:
            triples, fmt = _read_rdf(artifact.data, artifact.name)
        except RdfError as exc:
            return OperationResult.failed("validate_target", self.id, str(exc))
        idx = _RdfIndex(triples)
        problems: list[Diagnostic] = []
        protocols = idx.of_type(LABOP + "Protocol")
        if not protocols:
            problems.append(error("GC-LABOP-010", "missing labop:Protocol resource"))
        for proto in protocols:
            nodes = set(idx.iris(proto, UML + "node"))
            has_init = any(UML + "InitialNode" in idx.types(n) for n in nodes)
            has_final = any(UML + "FinalNode" in idx.types(n) for n in nodes)
            if not has_init:
                problems.append(error("GC-LABOP-011", f"{proto}: missing uml:InitialNode"))
            if not has_final:
                problems.append(error("GC-LABOP-011", f"{proto}: missing uml:FinalNode"))
            for edge_iri in idx.iris(proto, UML + "edge"):
                s = idx.one(edge_iri, UML + "source")
                t = idx.one(edge_iri, UML + "target")
                if not s or not t or s not in nodes or t not in nodes:
                    problems.append(
                        error(
                            "GC-LABOP-012",
                            f"{edge_iri}: edge endpoints must belong to protocol nodes",
                        )
                    )
            for node_iri in sorted(nodes):
                if UML + "CallBehaviorAction" in idx.types(node_iri) and not idx.one(
                    node_iri, UML + "behavior"
                ):
                    problems.append(error("GC-LABOP-013", f"{node_iri}: missing uml:behavior"))
        for meas_iri in idx.of_type(OM + "Measure"):
            if _decode_measure(idx, meas_iri) is None:
                problems.append(error("GC-LABOP-014", f"{meas_iri}: invalid om:Measure value"))
        return OperationResult(
            "validate_target",
            self.id,
            Outcome.OK,
            inputs=[artifact.ref()],
            diagnostics=problems,
            data={"format": fmt, "triples": len(triples), "valid": not problems},
        ).settle()

    def projection(self, cir: CIRGraph, level: Level) -> dict[str, Any]:
        labop_meta = cir.metadata.get("labop") or {}
        if level is Level.L0:
            return {"actions": len(labop_meta.get("steps") or [])}
        return {"steps": labop_meta.get("steps") or []}

    def _failed(self, op: str, diagnostics: list[Diagnostic]) -> OperationResult:
        return OperationResult(
            op,
            self.id,
            Outcome.FAILED,
            diagnostics=list(diagnostics),
            reasons=[d.message for d in diagnostics[:1]],
        )

    def _export_loss(self, loss: LossReport, cir: CIRGraph, source: Any) -> None:
        model = sorted(
            n.id for n in cir.nodes.values() if n.kind in (NodeKind.VARIABLE, NodeKind.DISTRIBUTION)
        )
        if model:
            loss.add(
                LossItem(
                    "LOSS-LABOP-GENERATIVE-MODEL",
                    LossSeverity.INFO,
                    f"{len(model)} variable and distribution node(s) stay GNN-side; LabOP "
                    "carries only the planned protocol activity graph",
                    recoverable_via="GNN source",
                )
            )
        if source.binding is not None:
            unwritten = sorted(
                k
                for k in (
                    "observation_trace_map",
                    "trust_policy",
                    "declarations",
                    "compliance_context",
                )
                if k in source.binding.data
            )
            if unwritten:
                loss.add(
                    LossItem(
                        "LOSS-LABOP-BINDING-METADATA",
                        LossSeverity.INFO,
                        "binding keys LabOP has no place for: " + ", ".join(unwritten),
                        recoverable_via="GNN source",
                    )
                )
