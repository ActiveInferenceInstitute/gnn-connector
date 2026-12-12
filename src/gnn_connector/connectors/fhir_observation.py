"""``fhir.observation``: HL7 FHIR R4 Observation resources as observation records (W8).

Ingest from files only: a ``Bundle`` (any type), a single ``Observation``, or
NDJSON of resources (as a bulk export writes). Only ``Observation``
resources are read; other resources are counted and skipped unread.

Every observation (and every ``component``) whose ``code`` has a coding
declared in ``code_map`` (keys ``<system>|<code>``, FHIR's token syntax)
becomes one record of the declared factor:

* ``valueQuantity`` and ``valueInteger``: the number, converted to the
  factor's declared UCUM ``units`` (``core.units``) when the quantity carries
  a UCUM code, binned by the declared ``discretize`` strategy
  (``core.discretize``);
* ``valueCodeableConcept``, ``valueBoolean`` and ``valueString``: the index
  of the matching entry of ``categories`` (``<system>|<code>`` for codes,
  ``false``/``true`` for booleans, the text for strings);
* ``status`` gives the native trust (``final``, ``amended``, ``corrected``:
  ``system_of_record``; ``preliminary``, ``unknown``: ``declared``;
  ``status_trust`` overrides), which the trust profile turns into a tier;
  ``registered`` (no result yet), ``cancelled`` and ``entered-in-error``
  observations are excluded and reported;
* the time is ``effectiveDateTime``, ``effectiveInstant`` or the start of
  ``effectivePeriod``, else ``issued``, through the time service.

**Privacy.** The stream of a record is a pseudonym of the observation's
``subject`` reference (:mod:`gnn_connector.connectors.pseudonym`, salted by
``pseudonym_salt``). Resource ids, business identifiers, subject and
performer references, names, narrative text, notes and string values outside
``categories`` are never copied into records, summaries, loss reports or
attestations; the hashed ``raw`` content holds only codes, values, units,
status, time and the pseudonym.
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass
from typing import Any

from gnn_connector.connectors.base import Connector, Options, Source
from gnn_connector.connectors.eventstream import (
    Filtered,
    Settings,
    build_record,
    ingest_result,
    naive,
    settings_or_failure,
)
from gnn_connector.connectors.pseudonym import Pseudonyms
from gnn_connector.core import units
from gnn_connector.core.diagnostics import Diagnostic, Span, error, warning
from gnn_connector.core.discretize import DiscretizationError, Strategy, from_declaration
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.results import OperationResult
from gnn_connector.core.schemas import schema_errors
from gnn_connector.core.time import Instant, TimeError, normalize

MAX_RESOURCES = 1_000_000  # GC-PRF-001
UCUM = "http://unitsofmeasure.org"
# FHIR R4 ObservationStatus (required binding) and the native trust each status implies.
STATUSES = (
    "registered",
    "preliminary",
    "final",
    "amended",
    "corrected",
    "cancelled",
    "entered-in-error",
    "unknown",
)
NATIVE_TRUST = {
    "final": "system_of_record",
    "amended": "system_of_record",
    "corrected": "system_of_record",
    "preliminary": "declared",
    "unknown": "declared",
}
EXCLUDED = ("registered", "cancelled", "entered-in-error")
VALUE_KEYS = (
    "valueQuantity",
    "valueCodeableConcept",
    "valueString",
    "valueBoolean",
    "valueInteger",
    "valueRange",
    "valueRatio",
    "valueSampledData",
    "valueTime",
    "valueDateTime",
    "valuePeriod",
)


class FhirError(ValueError):
    pass


@dataclass
class _Mapping:
    factor: str
    strategy: Strategy | None
    categories: list[str] | None
    units: str | None

    @classmethod
    def of(cls, key: str, raw: Any) -> _Mapping:
        if not isinstance(raw, dict) or not isinstance(raw.get("factor"), str):
            raise FhirError(f"code_map[{key!r}] needs a factor name")
        if ("discretize" in raw) == ("categories" in raw):
            raise FhirError(f"code_map[{key!r}] needs exactly one of discretize, categories")
        unit = raw.get("units")
        if unit is not None and not units.is_known(str(unit)):
            raise FhirError(f"code_map[{key!r}]: unit {unit!r} is not in the registry")
        categories = raw.get("categories")
        if categories is not None and (
            not isinstance(categories, list)
            or not categories
            or len(set(categories)) != len(categories)
        ):
            raise FhirError(f"code_map[{key!r}]: categories must be a list of distinct labels")
        return cls(
            raw["factor"],
            from_declaration(raw["discretize"]) if "discretize" in raw else None,
            [str(c) for c in categories] if categories is not None else None,
            str(unit) if unit is not None else None,
        )


def resources(data: bytes) -> list[Any]:
    """Resources of a Bundle, a single resource, or NDJSON of resources."""
    text = data.decode("utf-8")
    try:
        documents = [json.loads(text)]
    except RecursionError:
        raise FhirError("JSON nested too deeply") from None
    except ValueError:
        documents = []
        for number, line in enumerate(text.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                documents.append(json.loads(line))
            except RecursionError:
                raise FhirError(f"line {number}: JSON nested too deeply") from None
            except ValueError as exc:
                raise FhirError(f"line {number}: malformed JSON: {str(exc)[:120]}") from None
    out: list[Any] = []
    for document in documents:
        if not isinstance(document, dict) or not isinstance(document.get("resourceType"), str):
            raise FhirError("not a FHIR resource (no resourceType)")
        if document["resourceType"] == "Bundle":
            for entry in document.get("entry") or []:
                if isinstance(entry, dict) and isinstance(entry.get("resource"), dict):
                    out.append(entry["resource"])
        else:
            out.append(document)
        if len(out) > MAX_RESOURCES:
            raise FhirError(f"more than {MAX_RESOURCES} resources (GC-PRF-001)")
    return out


def _codings(concept: Any) -> list[str]:
    if not isinstance(concept, dict):
        return []
    return [
        f"{c.get('system', '')}|{c['code']}"
        for c in concept.get("coding") or []
        if isinstance(c, dict) and isinstance(c.get("code"), str)
    ]


def _stamp(resource: dict[str, Any]) -> tuple[str | None, str]:
    for key in ("effectiveDateTime", "effectiveInstant"):
        if isinstance(resource.get(key), str):
            return resource[key], key
    period = resource.get("effectivePeriod")
    if isinstance(period, dict) and isinstance(period.get("start"), str):
        return period["start"], "effectivePeriod.start"
    if isinstance(resource.get("issued"), str):
        return resource["issued"], "issued"
    return None, "none"


class FhirObservationConnector(Connector):
    """Implements the directions declared in ``fhir.observation.yaml``."""

    def ingest(self, src: Source, opts: Options | None = None) -> OperationResult:
        params = dict(opts.params) if opts else {}
        settings = settings_or_failure(self.id, "GC-FHIR", params)
        if isinstance(settings, OperationResult):
            return settings
        try:
            mappings = {
                str(k): _Mapping.of(str(k), v) for k, v in (params.get("code_map") or {}).items()
            }
            trust = {**NATIVE_TRUST, **dict(params.get("status_trust") or {})}
            items = resources(src.data)
        except (FhirError, DiscretizationError, UnicodeDecodeError, TypeError) as exc:
            return OperationResult.failed("ingest", self.id, str(exc))
        if not mappings:
            return OperationResult.failed(
                "ingest", self.id, "needs code_map: which observation codes are which factors"
            )
        run = _Run(self.id, settings, mappings, trust, Pseudonyms(params.get("pseudonym_salt")))
        for index, resource in enumerate(items):
            run.resource(index, resource)
        filtered = run.finish(src.name)
        return ingest_result(
            settings,
            filtered,
            [src.ref()],
            {
                "resources": len(items),
                "observations": run.counts["observations"],
                "pseudonyms": run.pseudonyms.attest(),
                "discretization": {
                    m.factor: m.strategy.record() for m in mappings.values() if m.strategy
                },
            },
            run.loss(self.claimed_level("ingest")),
            summaries_name="subjects.json",
        )


class _Run:
    def __init__(
        self,
        connector: str,
        settings: Settings,
        mappings: dict[str, _Mapping],
        trust: dict[str, str],
        pseudonyms: Pseudonyms,
    ) -> None:
        self.connector = connector
        self.settings = settings
        self.mappings = mappings
        self.trust = trust
        self.pseudonyms = pseudonyms
        self.records: list[tuple[Instant, dict[str, Any]]] = []
        self.diagnostics: list[Diagnostic] = []
        self.streams: dict[str, dict[str, Any]] = {}
        self.unmapped: set[str] = set()
        self.counts = {
            "observations": 0,
            "other_resources": 0,
            "excluded": 0,
            "absent": 0,
            "unmapped": 0,
            "unsupported_values": 0,
            "no_time": 0,
            "timing": 0,
            "interpretation": 0,
            "reference_range": 0,
            "naive": 0,
        }

    def resource(self, index: int, resource: Any) -> None:
        if not isinstance(resource, dict) or resource.get("resourceType") != "Observation":
            self.counts["other_resources"] += 1
            return
        self.counts["observations"] += 1
        span = Span(path=f"resource/{index}")
        status = resource.get("status")
        if status not in STATUSES:
            self.diagnostics.append(
                error("GC-FHIR-001", f"status {status!r} is not an R4 ObservationStatus", span=span)
            )
            return
        if status in EXCLUDED:
            self.counts["excluded"] += 1
            return
        stamp, _ = _stamp(resource)
        if stamp is None:
            self.counts["no_time"] += 1
            self.diagnostics.append(warning("GC-FHIR-002", "observation without a time", span=span))
            return
        if resource.get("effectiveTiming") is not None:
            self.counts["timing"] += 1
        if resource.get("interpretation"):
            self.counts["interpretation"] += 1
        if resource.get("referenceRange"):
            self.counts["reference_range"] += 1
        subject = resource.get("subject")
        reference = subject.get("reference") if isinstance(subject, dict) else None
        stream = (
            self.pseudonyms.key("subject", str(reference))
            if isinstance(reference, str) and reference
            else "subject-none"
        )
        try:
            instant = normalize(stamp, self.settings.clock)
        except TimeError as exc:
            self.diagnostics.append(error("GC-FHIR-002", str(exc), span=span))
            return
        if self.settings.clock is None and naive(stamp):
            self.counts["naive"] += 1
        parts = [(resource, "")] + [
            (c, f"/component/{i}")
            for i, c in enumerate(resource.get("component") or [])
            if isinstance(c, dict)
        ]
        summary = self.streams.setdefault(
            stream, {"case": stream, "events": 0, "flagged": [], "unknown": [], "records": 0}
        )
        summary["events"] += 1
        native = self.trust.get(str(status), "declared")
        for part, where in parts:
            self._part(part, where, span, status, native, stream, instant, summary)

    def _part(
        self,
        part: dict[str, Any],
        where: str,
        span: Span,
        status: str,
        native: str,
        stream: str,
        instant: Instant,
        summary: dict[str, Any],
    ) -> None:
        codes = _codings(part.get("code"))
        matched = [c for c in codes if c in self.mappings]
        if not matched:
            if not (where == "" and part.get("component")):  # a panel is read by components
                self.counts["unmapped"] += 1
                self.unmapped.update(codes[:1])
            return
        key = matched[0]
        mapping = self.mappings[key]
        if part.get("dataAbsentReason") is not None:
            self.counts["absent"] += 1
            return
        present = [k for k in VALUE_KEYS if k in part]
        if not present:
            if where == "":
                return  # a panel whose values are in its components
            self.counts["absent"] += 1
            return
        reading = self._reading(part, present[0], mapping, span, key)
        if reading is None:
            return
        value, raw = reading
        settings = dataclasses.replace(self.settings, native=native)
        content = {"code": key, "status": status, "subject": stream, "time": instant.utc, **raw}
        record = build_record(
            settings,
            factor=mapping.factor,
            value=value,
            instant=instant,
            content=content,
            raw={"code": key, "status": status, **raw},
            source=stream,
            identity=f"fhir:{stream}",
        )
        problems = schema_errors("observation", record)
        if problems:
            self.diagnostics.append(error("GC-OBS-002", "; ".join(problems), span=span))
            return
        summary["records"] += 1
        self.records.append((instant, record))

    def _reading(
        self, part: dict[str, Any], kind: str, mapping: _Mapping, span: Span, key: str
    ) -> tuple[dict[str, Any], dict[str, Any]] | None:
        raw: dict[str, Any] = {}
        if mapping.strategy is not None:
            if kind == "valueQuantity" and isinstance(part[kind], dict):
                quantity = part[kind]
                magnitude = quantity.get("value")
                code = quantity.get("code")
                if quantity.get("comparator") is not None:
                    raw["comparator"] = str(quantity["comparator"])
                if mapping.units and quantity.get("system") == UCUM and isinstance(code, str):
                    try:
                        conversion = units.convert(float(magnitude), code, mapping.units)
                    except (units.UnitError, TypeError, ValueError) as exc:
                        self.diagnostics.append(error("GC-FHIR-004", f"{key}: {exc}", span=span))
                        return None
                    raw.update(magnitude=float(magnitude), units=code)
                    magnitude = conversion.value_out
                elif isinstance(code, str):
                    raw["units"] = code
            elif kind == "valueInteger":
                magnitude = part[kind]
            else:
                self.counts["unsupported_values"] += 1
                return None
            if isinstance(magnitude, bool) or not isinstance(magnitude, (int, float)):
                self.diagnostics.append(error("GC-FHIR-003", f"{key}: no numeric value", span=span))
                return None
            raw.setdefault("magnitude", float(magnitude))
            try:
                binned = mapping.strategy.apply(float(magnitude))
            except DiscretizationError as exc:
                self.diagnostics.append(warning("GC-FHIR-005", f"{key}: {exc}", span=span))
                return None
            if binned.clipped:
                self.diagnostics.append(
                    warning("GC-OBS-003", f"{mapping.factor}: {magnitude} outside bins; clipped")
                )
            value: dict[str, Any] = {"type": "categorical", "index": binned.index}
            if binned.probabilities is not None:
                value["probabilities"] = list(binned.probabilities)
            return value, raw
        categories = mapping.categories or []
        if kind == "valueCodeableConcept":
            labels = [c for c in _codings(part[kind]) if c in categories]
        elif kind == "valueBoolean" and isinstance(part[kind], bool):
            labels = [c for c in ("true" if part[kind] else "false",) if c in categories]
        elif kind == "valueString" and isinstance(part[kind], str):
            labels = [part[kind]] if part[kind] in categories else []
        else:
            self.counts["unsupported_values"] += 1
            return None
        if not labels:
            self.diagnostics.append(
                warning("GC-FHIR-003", f"{key}: value not among the declared categories", span=span)
            )
            return None
        return {"type": "categorical", "index": categories.index(labels[0])}, {"label": labels[0]}

    def finish(self, file: str) -> Filtered:
        self.records.sort(key=lambda item: (item[1]["source"], item[0].utc, item[1]["record_id"]))
        records = [r for _, r in self.records]
        if self.settings.scheme is not None and records:
            try:
                steps = self.settings.scheme.steps([i for i, _ in self.records])
            except TimeError as exc:
                self.diagnostics.append(error("GC-FHIR-002", f"time steps: {exc}"))
            else:
                for record, step in zip(records, steps, strict=True):
                    record["time_step"] = step
        if self.unmapped:
            self.diagnostics.append(
                warning(
                    "GC-FHIR-006",
                    f"{self.counts['unmapped']} observation(s) with codes not in code_map, e.g. "
                    + ", ".join(sorted(self.unmapped)[:5]),
                )
            )
        if self.counts["naive"]:
            self.diagnostics.append(
                warning(
                    "GC-FHIR-007",
                    "times without an offset were read as UTC; declare params.clock.zone",
                )
            )
        written = 0
        if self.settings.stream is not None:
            written = sum(1 for r in records if self.settings.stream.append(r))
        summaries = []
        for key in sorted(self.streams):
            summary = self.streams[key]
            summary["conforming"] = True
            summaries.append(summary)
        return Filtered(records, summaries, self.diagnostics, written)

    def loss(self, level: Any) -> LossReport:
        loss = LossReport(self.connector, "ingest", level)
        counts = self.counts

        def add(code: str, severity: LossSeverity, detail: str) -> None:
            loss.add(LossItem(f"LOSS-FHIR-{code}", severity, detail))

        add(
            "IDENTIFIERS",
            LossSeverity.INFO,
            "resource ids, identifiers, subject and performer references, narrative and notes are "
            "never copied; subjects are pseudonymous stream keys",
        )
        if not self.pseudonyms.salted and self.pseudonyms.count:
            add(
                "UNSALTED-PSEUDONYMS",
                LossSeverity.WARN,
                "subject pseudonyms are unsalted hashes of references; declare pseudonym_salt",
            )
        for key, code, what, severity in (
            ("other_resources", "OTHER-RESOURCES", "non-Observation resource(s) skipped unread",
             LossSeverity.INFO),
            ("excluded", "EXCLUDED-STATUS",
             "observation(s) registered, cancelled or entered in error", LossSeverity.INFO),
            ("absent", "ABSENT-VALUES", "value(s) absent (dataAbsentReason or none)",
             LossSeverity.INFO),
            ("unmapped", "UNMAPPED-CODES", "observation(s) with codes not in code_map",
             LossSeverity.WARN),
            ("unsupported_values", "VALUE-TYPES",
             "value(s) of a type the mapping cannot read (Range, Ratio, SampledData, ...)",
             LossSeverity.WARN),
            ("no_time", "NO-TIME", "observation(s) without a time", LossSeverity.WARN),
            ("timing", "TIMING", "effectiveTiming schedule(s) (issued used)", LossSeverity.INFO),
            ("interpretation", "INTERPRETATION", "interpretation code(s)", LossSeverity.INFO),
            ("reference_range", "REFERENCE-RANGE", "reference range(s)", LossSeverity.INFO),
        ):  # fmt: skip
            if counts[key]:
                add(code, severity, f"{counts[key]} {what}")
        return loss
