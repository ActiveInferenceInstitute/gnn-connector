"""``sosa.observations``: W3C/OGC SOSA observations in RDF as observation streams (SPEC 23.10).

Every ``sosa:Observation`` of an RDF document (Turtle or N-Triples read in this
process, RDF/XML through the pinned rdflib in a lease) whose
``sosa:observedProperty`` is declared in ``property_map`` becomes one
observation record: the property is the modality (``factor``), the result is
binned with a declared :mod:`core.discretize` strategy, the time goes through
the time service. Nothing is inferred: undeclared properties are counted and
reported.

* Result: ``sosa:hasSimpleResult`` (a number, a boolean or a text label), or
  ``sosa:hasResult`` pointing to a quantity value with ``numericValue`` and a
  unit in QUDT 1.1 (``qudt-1-1:numericValue``/``qudt-1-1:unit``, as the SOSA
  examples write it) or QUDT 2 (``qudt:numericValue``/``qudt:hasUnit``). A
  unit IRI declared in ``unit_map`` (IRI -> UCUM code) is converted to the
  factor's declared ``units``.
* Time: ``sosa:resultTime``; without it, ``sosa:phenomenonTime`` as a
  ``time:Instant`` (``time:inXSDDateTimeStamp``/``inXSDDateTime``) or the end
  of a ``time:Interval`` (``time_basis: phenomenon`` prefers it).
* Source: ``sosa:madeBySensor`` (else ``unknown-sensor``); feature of interest,
  procedure and the observation IRI are kept in ``raw``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from gnn_connector.connectors.base import Connector, Options, Source
from gnn_connector.connectors.eventstream import Settings, build_record, settings_or_failure
from gnn_connector.connectors.rdf import tool
from gnn_connector.connectors.rdf.terms import RDF_TYPE, Term, Triple, literal_value
from gnn_connector.core import units
from gnn_connector.core.admission import AdmissionRequest, AdmissionResult, evaluate
from gnn_connector.core.diagnostics import Diagnostic, Span, error, warning
from gnn_connector.core.discretize import DiscretizationError, Strategy, from_declaration
from gnn_connector.core.fidelity import Level
from gnn_connector.core.hashing import canonical_json
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import Artifact, OperationResult
from gnn_connector.core.schemas import schema_errors
from gnn_connector.core.time import Instant, TimeError, normalize

SOSA = "http://www.w3.org/ns/sosa/"
TIME = "http://www.w3.org/2006/time#"
QUDT11 = "http://qudt.org/1.1/schema/qudt#"
QUDT2 = "http://qudt.org/schema/qudt/"
NUMERIC = (QUDT11 + "numericValue", QUDT2 + "numericValue")
UNIT = (QUDT11 + "unit", QUDT2 + "hasUnit")
INSTANT = (TIME + "inXSDDateTimeStamp", TIME + "inXSDDateTime")
OTHER_ACTS = {SOSA + "Actuation": "actuations", SOSA + "Sampling": "samplings"}
READ = {
    SOSA + p
    for p in (
        "observedProperty",
        "hasSimpleResult",
        "hasResult",
        "resultTime",
        "phenomenonTime",
        "madeBySensor",
        "hasFeatureOfInterest",
        "usedProcedure",
    )
}
MAX_OBSERVATIONS = 1_000_000


@dataclass
class _Mapping:
    property: str
    factor: str
    strategy: Strategy
    units: str | None


@dataclass
class _Observation:
    iri: str
    property: str | None = None
    result: Any = None
    unit_iri: str | None = None
    time: str | None = None
    time_kind: str = "result"
    sensor: str | None = None
    feature: str | None = None
    procedure: str | None = None
    problems: list[str] = field(default_factory=list)


def _one(values: list[Term], what: str, problems: list[str]) -> Term | None:
    if len(values) > 1:
        problems.append(f"{len(values)} values of {what}")
        return None
    return values[0] if values else None


class SosaObservationsConnector(Connector):
    """Implements the directions declared in ``sosa.observations.yaml``."""

    def admit(self, request: AdmissionRequest) -> AdmissionResult:
        # Turtle needs no tool; RDF/XML reports `unavailable` itself without rdflib.
        return evaluate(self.manifest, request, missing_tools=[])

    def ingest(self, src: Source, opts: Options | None = None) -> OperationResult:
        params = dict(opts.params) if opts else {}
        settings = settings_or_failure(self.id, "GC-SOSA", params, profile="default")
        if isinstance(settings, OperationResult):
            return settings
        settings.mapping = str(params.get("trust_mapping", "generic"))
        settings.native = str(params.get("native_trust", "T0"))
        try:
            mappings = self._mappings(params.get("property_map") or {})
            unit_map = {str(k): str(v) for k, v in (params.get("unit_map") or {}).items()}
            for code in unit_map.values():
                units.resolve(code)
        except (DiscretizationError, ValueError, KeyError, TypeError) as exc:
            return OperationResult.failed("ingest", self.id, f"declaration: {exc}")
        parsed = tool.read(src.name, src.data, params.get("format"))
        if parsed.outcome is not Outcome.OK:
            result = OperationResult(
                "ingest", self.id, parsed.outcome, reasons=[str(parsed.reason)], tools=parsed.tools
            )
            if parsed.outcome is Outcome.FAILED:
                result.diagnostics.append(error("GC-SOSA-001", str(parsed.reason)))
            return result
        basis = str(params.get("time_basis", "result"))
        observations, others, used = self._observations(parsed.triples, basis)
        if len(observations) > MAX_OBSERVATIONS:
            return OperationResult.failed(
                "ingest", self.id, f"more than {MAX_OBSERVATIONS} observations (GC-PRF-001)"
            )
        diagnostics: list[Diagnostic] = []
        records: list[tuple[Instant, dict[str, Any]]] = []
        unmapped: dict[str, int] = {}
        phenomenon = 0
        complex_results = 0
        stats = {"clipped": 0}
        for obs in observations:
            span = Span(file=src.name, path=obs.iri)
            if obs.problems:
                diagnostics.append(error("GC-SOSA-002", "; ".join(obs.problems), span=span))
                continue
            if obs.property is None:
                diagnostics.append(error("GC-SOSA-002", "no sosa:observedProperty", span=span))
                continue
            mapping = mappings.get(obs.property)
            if mapping is None:
                unmapped[obs.property] = unmapped.get(obs.property, 0) + 1
                continue
            if obs.result is None:
                complex_results += 1
                diagnostics.append(warning("GC-SOSA-003", "no simple or numeric result", span=span))
                continue
            if obs.time is None:
                diagnostics.append(
                    error("GC-SOSA-004", "no resultTime or phenomenon instant", span=span)
                )
                continue
            phenomenon += obs.time_kind == "phenomenon"
            made = self._record(settings, mapping, obs, unit_map, diagnostics, span, stats)
            if made is not None:
                records.append(made)
        records.sort(key=lambda r: (r[0].seconds, r[1]["raw"]["observation"], r[1]["factor"]))
        out = [r for _, r in records]
        if settings.scheme is not None and out:
            try:
                steps = settings.scheme.steps([i for i, _ in records])
                for item, step in zip(out, steps, strict=True):
                    item["time_step"] = step
            except TimeError as exc:
                diagnostics.append(error("GC-SOSA-004", f"time steps: {exc}"))
        written = (
            sum(1 for r in out if settings.stream.append(r)) if settings.stream is not None else 0
        )
        if stats["clipped"]:
            diagnostics.append(
                warning("GC-OBS-003", f"{stats['clipped']} value(s) outside the bins; clipped")
            )
        body = b"".join(canonical_json(r) + b"\n" for r in out)
        result = OperationResult(
            "ingest",
            self.id,
            Outcome.OK,
            diagnostics=diagnostics,
            inputs=[src.ref()],
            artifacts=[Artifact("observations.jsonl", "application/x-ndjson", body)],
            loss=self._loss(unmapped, others, phenomenon, complex_results, parsed, used),
            tools=parsed.tools,
            data={
                "format": parsed.format,
                "observations": len(observations),
                "records": len(out),
                "written": written,
                "modalities": {m.factor: m.property for m in mappings.values()},
                "discretization": {m.factor: m.strategy.record() for m in mappings.values()},
                **({"unit_map": dict(sorted(unit_map.items()))} if unit_map else {}),
                **settings.attest(),
                **({"lease": parsed.lease} if parsed.lease else {}),
            },
        )
        return result.settle()

    @staticmethod
    def _mappings(declared: dict[str, Any]) -> dict[str, _Mapping]:
        out = {}
        for prop, spec in declared.items():
            if not isinstance(spec, dict) or "discretize" not in spec:
                raise ValueError(f"property_map.{prop}: declare factor and discretize")
            out[str(prop)] = _Mapping(
                str(prop),
                str(spec.get("factor", prop)),
                from_declaration(spec["discretize"]),
                str(spec["units"]) if spec.get("units") else None,
            )
        return out

    def _observations(
        self, triples: list[Triple], basis: str
    ) -> tuple[list[_Observation], dict[str, int], int]:
        by_subject: dict[Term, list[tuple[Term, Term]]] = {}
        for s, p, o in triples:
            by_subject.setdefault(s, []).append((p, o))
        observations: list[_Observation] = []
        others: dict[str, int] = {}
        used = 0
        for subject, pairs in sorted(by_subject.items()):
            types = {o.value for p, o in pairs if p.value == RDF_TYPE}
            for kind, name in OTHER_ACTS.items():
                if kind in types:
                    others[name] = others.get(name, 0) + 1
            if SOSA + "Observation" not in types:
                continue
            values: dict[str, list[Term]] = {}
            for p, o in pairs:
                values.setdefault(p.value, []).append(o)
                used += p.value in READ or p.value == RDF_TYPE
            obs = _Observation(subject.value if subject.is_iri else f"_:{subject.value}")
            problems = obs.problems
            prop = _one(values.get(SOSA + "observedProperty", []), "observedProperty", problems)
            obs.property = prop.value if prop is not None and prop.is_iri else None
            for name, attr in (
                ("madeBySensor", "sensor"),
                ("hasFeatureOfInterest", "feature"),
                ("usedProcedure", "procedure"),
            ):
                term = _one(values.get(SOSA + name, []), name, problems)
                if term is not None and term.is_iri:
                    setattr(obs, attr, term.value)
            simple = _one(values.get(SOSA + "hasSimpleResult", []), "hasSimpleResult", problems)
            if simple is not None and simple.is_literal:
                obs.result = literal_value(simple)
            else:
                node = _one(values.get(SOSA + "hasResult", []), "hasResult", problems)
                if node is not None:
                    obs.result, obs.unit_iri, extra = self._quantity(by_subject.get(node, []))
                    used += extra
            result_time = _one(values.get(SOSA + "resultTime", []), "resultTime", problems)
            phen_node = _one(values.get(SOSA + "phenomenonTime", []), "phenomenonTime", problems)
            phen, extra = self._instant(by_subject, phen_node)
            used += extra
            if basis == "phenomenon" and phen is not None:
                obs.time, obs.time_kind = phen, "phenomenon"
            elif result_time is not None and result_time.is_literal:
                obs.time = result_time.value
            elif phen is not None:
                obs.time, obs.time_kind = phen, "phenomenon"
            observations.append(obs)
        return observations, others, used

    @staticmethod
    def _quantity(pairs: list[tuple[Term, Term]]) -> tuple[Any, str | None, int]:
        value: Any = None
        unit: str | None = None
        used = 0
        for p, o in pairs:
            if p.value in NUMERIC and o.is_literal:
                number = literal_value(o)
                value = float(number) if isinstance(number, (int, float)) else None
                used += 1
            elif p.value in UNIT and o.is_iri:
                unit = o.value
                used += 1
            elif p.value == RDF_TYPE:
                used += 1
        return value, unit, used

    @staticmethod
    def _instant(
        by_subject: dict[Term, list[tuple[Term, Term]]], node: Term | None
    ) -> tuple[str | None, int]:
        """A phenomenon time instant: an Instant's stamp, or the end of an Interval."""
        if node is None:
            return None, 0
        pairs = by_subject.get(node, [])
        for p, o in pairs:
            if p.value in INSTANT and o.is_literal:
                return o.value, len(pairs)
        for p, o in pairs:
            if p.value == TIME + "hasEnd":
                inner = by_subject.get(o, [])
                for q, v in inner:
                    if q.value in INSTANT and v.is_literal:
                        return v.value, len(pairs) + len(inner)
        return None, 0

    def _record(
        self,
        settings: Settings,
        mapping: _Mapping,
        obs: _Observation,
        unit_map: dict[str, str],
        diagnostics: list[Diagnostic],
        span: Span,
        stats: dict[str, int],
    ) -> tuple[Instant, dict[str, Any]] | None:
        try:
            instant = normalize(str(obs.time), settings.clock)
        except TimeError as exc:
            diagnostics.append(error("GC-SOSA-004", str(exc), span=span))
            return None
        reading: Any = obs.result
        raw: dict[str, Any] = {
            "observation": obs.iri,
            "property": obs.property,
            **({"feature": obs.feature} if obs.feature else {}),
            **({"procedure": obs.procedure} if obs.procedure else {}),
            **({"unit_iri": obs.unit_iri} if obs.unit_iri else {}),
            **({"time_basis": obs.time_kind} if obs.time_kind != "result" else {}),
        }
        if isinstance(reading, bool):
            reading = "true" if reading else "false"
        if isinstance(reading, (int, float)):
            reading = float(reading)
            if not math.isfinite(reading):
                diagnostics.append(warning("GC-SOSA-005", "non-finite result", span=span))
                return None
            unit = unit_map.get(obs.unit_iri or "")
            if mapping.units and obs.unit_iri and unit is None:
                diagnostics.append(
                    warning("GC-SOSA-005", f"unit {obs.unit_iri} is not in unit_map", span=span)
                )
                return None
            if mapping.units and unit and unit != mapping.units:
                try:
                    conversion = units.convert(reading, unit, mapping.units)
                except ValueError as exc:
                    diagnostics.append(warning("GC-SOSA-005", str(exc), span=span))
                    return None
                raw["conversion"] = conversion.to_dict()
                reading = conversion.value_out
            raw["magnitude"] = reading
            if mapping.units or unit:
                raw["units"] = mapping.units or unit
        else:
            raw["label"] = str(reading)
        try:
            binned = mapping.strategy.apply(reading)
        except DiscretizationError as exc:
            diagnostics.append(warning("GC-SOSA-005", f"{obs.property}: {exc}", span=span))
            return None
        value: dict[str, Any] = {"type": "categorical", "index": binned.index}
        if binned.probabilities is not None:
            value["probabilities"] = list(binned.probabilities)
        stats["clipped"] += binned.clipped
        record = build_record(
            settings,
            factor=mapping.factor,
            value=value,
            instant=instant,
            content={**raw, "time": instant.utc, "sensor": obs.sensor},
            raw=raw,
            source=obs.sensor or "unknown-sensor",
            identity=f"sosa:{obs.iri}",
        )
        problems = schema_errors("observation", record)
        if problems:
            diagnostics.append(error("GC-OBS-002", "; ".join(problems), span=span))
            return None
        return instant, record

    def _loss(
        self,
        unmapped: dict[str, int],
        others: dict[str, int],
        phenomenon: int,
        complex_results: int,
        parsed: tool.Parsed,
        used: int,
    ) -> LossReport:
        loss = LossReport(self.id, "ingest", self.manifest.fidelity("ingest") or Level.L1)
        if unmapped:
            loss.add(
                LossItem(
                    "LOSS-SOSA-UNMAPPED",
                    LossSeverity.INFO,
                    f"{sum(unmapped.values())} observation(s) of properties not in property_map: "
                    + ", ".join(sorted(unmapped)[:10]),
                )
            )
        if others:
            loss.add(
                LossItem(
                    "LOSS-SOSA-NOT-OBSERVATION",
                    LossSeverity.INFO,
                    ", ".join(f"{n} {k}" for k, n in sorted(others.items())) + " not read",
                )
            )
        if phenomenon:
            loss.add(
                LossItem(
                    "LOSS-SOSA-PHENOMENON-TIME",
                    LossSeverity.INFO,
                    f"{phenomenon} record(s) timed by phenomenon time (instant or interval end)",
                )
            )
        if complex_results:
            loss.add(
                LossItem(
                    "LOSS-SOSA-COMPLEX-RESULT",
                    LossSeverity.WARN,
                    f"{complex_results} result(s) without a simple or QUDT numeric value",
                )
            )
        foreign = len(parsed.triples) - used
        if foreign > 0:
            loss.add(
                LossItem(
                    "LOSS-SOSA-OTHER-TRIPLES",
                    LossSeverity.INFO,
                    f"{foreign} triple(s) outside the observations read (sensors, platforms, "
                    "property descriptions, interval starts)",
                )
            )
        return loss
