"""``opentelemetry.traces``: OTLP JSON trace files as observation streams (SPEC 23.10, W8).

Spans of one trace, ordered by start time (then end time, then span id), are
the events of one stream keyed by the trace id, as XES events are of a trace.
The activity of a span is its name, or the value of ``activity_attribute``
(spans without that attribute are then silent: a server span wrapping the
workflow, say). With a process model (``model_cir``), every trace is filtered
exactly as ``xes.log`` filters a trace (:mod:`gnn_connector.connectors.eventstream`):
per-span surprise and review flags, per-trace log-likelihood and conformance.

Further observations per span are declared, never inferred:

* ``status_factor``: the span status (``0`` unset, ``1`` ok, ``2`` error);
* ``duration``: ``{factor, discretize}``, the span duration in seconds (end
  minus start through the time service) binned with a :mod:`core.discretize`
  strategy;
* ``attribute_map``: ``{attribute key: {factor, discretize}}``, a span
  attribute binned (numbers) or mapped (``ordinal`` labels).

These carry the time and time step of the span's activity record.

OTLP/JSON (opentelemetry-proto): one ``TracesData`` / export request object
(``resourceSpans`` > ``scopeSpans`` > ``spans``) or JSON Lines of them, as a
file exporter writes; ``traceId``/``spanId`` are hex, enums integers,
``*UnixNano`` 64-bit integers as decimal strings or numbers, attribute values
``AnyValue`` objects. Times keep microseconds (nanoseconds stay in ``raw``).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

from gnn_connector.connectors.base import Connector, Options, Source
from gnn_connector.connectors.eventstream import (
    Event,
    Settings,
    Stream,
    build_record,
    filter_streams,
    ingest_result,
    model_track,
    settings_or_failure,
)
from gnn_connector.core.diagnostics import Diagnostic, Span, error, warning
from gnn_connector.core.discretize import DiscretizationError, Strategy, from_declaration
from gnn_connector.core.fidelity import Level
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.results import OperationResult
from gnn_connector.core.schemas import schema_errors
from gnn_connector.core.time import TimeError, normalize, utc_text

MAX_SPANS = 1_000_000  # GC-PRF-001
MAX_VALUE_DEPTH = 16
STATUS = ("unset", "ok", "error")
_TRACE = re.compile(r"^[0-9a-fA-F]{32}$")
_SPAN = re.compile(r"^[0-9a-fA-F]{16}$")
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


class OtlpError(ValueError):
    pass


def any_value(value: Any, depth: int = 0) -> Any:
    """An OTLP ``AnyValue`` object as a plain value."""
    if depth > MAX_VALUE_DEPTH:
        raise OtlpError(f"attribute values nested deeper than {MAX_VALUE_DEPTH}")
    if not isinstance(value, dict) or not value:
        return None
    if "stringValue" in value:
        return str(value["stringValue"])
    if "boolValue" in value:
        return bool(value["boolValue"])
    if "intValue" in value:
        return int(value["intValue"])
    if "doubleValue" in value:
        return float(value["doubleValue"])
    if "bytesValue" in value:
        return str(value["bytesValue"])
    if "arrayValue" in value:
        return [any_value(v, depth + 1) for v in (value["arrayValue"] or {}).get("values", [])]
    if "kvlistValue" in value:
        return attributes((value["kvlistValue"] or {}).get("values", []), depth + 1)
    return None


def attributes(items: Any, depth: int = 0) -> dict[str, Any]:
    if not isinstance(items, list):
        return {}
    return {
        str(kv.get("key")): any_value(kv.get("value"), depth)
        for kv in items
        if isinstance(kv, dict) and "key" in kv
    }


def unix_nano(value: Any) -> int:
    if isinstance(value, bool):
        raise OtlpError(f"{value!r} is not a time")
    try:
        nanos = int(value)
    except (TypeError, ValueError):
        raise OtlpError(f"{value!r} is not a *UnixNano time") from None
    if not 0 < nanos < 253_402_300_800 * 1_000_000_000:
        raise OtlpError(f"{value!r} is not a *UnixNano time between 1970 and 9999")
    return nanos


def nano_text(nanos: int) -> str:
    seconds, rest = divmod(nanos, 1_000_000_000)
    return utc_text(_EPOCH + timedelta(seconds=seconds, microseconds=rest // 1000))


@dataclass
class OtlpSpan:
    trace: str
    span: str
    parent: str
    name: str
    kind: int
    start: int
    end: int
    status: int
    attributes: dict[str, Any]
    events: int
    links: int
    resource: dict[str, Any] = field(default_factory=dict)
    scope: dict[str, Any] = field(default_factory=dict)


def read_otlp(data: bytes) -> tuple[list[OtlpSpan], list[Diagnostic]]:
    """Spans of one TracesData object or of JSON Lines of them; bad spans are diagnostics."""
    text = data.decode("utf-8")
    try:
        documents = [json.loads(text)]
    except ValueError:
        documents = []
        for number, line in enumerate(text.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                documents.append(json.loads(line))
            except ValueError as exc:
                raise OtlpError(f"line {number}: malformed JSON: {str(exc)[:120]}") from None
    except RecursionError:
        raise OtlpError("JSON nested too deeply") from None
    spans: list[OtlpSpan] = []
    diagnostics: list[Diagnostic] = []
    for document in documents:
        if not isinstance(document, dict) or not isinstance(document.get("resourceSpans"), list):
            raise OtlpError("not OTLP JSON traces (no resourceSpans list)")
        for resource_spans in document["resourceSpans"]:
            resource = attributes(((resource_spans or {}).get("resource") or {}).get("attributes"))
            for scope_spans in (resource_spans or {}).get("scopeSpans") or []:
                scope = (scope_spans or {}).get("scope") or {}
                for raw in (scope_spans or {}).get("spans") or []:
                    if len(spans) >= MAX_SPANS:
                        raise OtlpError(f"more than {MAX_SPANS} spans (GC-PRF-001)")
                    try:
                        spans.append(_span(raw, resource, scope))
                    except (OtlpError, TypeError, ValueError, AttributeError) as exc:
                        diagnostics.append(error("GC-OTEL-001", f"span rejected: {exc}"))
    return spans, diagnostics


def _span(raw: Any, resource: dict[str, Any], scope: dict[str, Any]) -> OtlpSpan:
    if not isinstance(raw, dict):
        raise OtlpError("a span is not an object")
    trace, span = str(raw.get("traceId", "")), str(raw.get("spanId", ""))
    if not _TRACE.match(trace) or set(trace) == {"0"}:
        raise OtlpError(f"traceId {trace!r} is not 32 hex digits (non-zero)")
    if not _SPAN.match(span) or set(span) == {"0"}:
        raise OtlpError(f"spanId {span!r} is not 16 hex digits (non-zero)")
    name = raw.get("name")
    if not isinstance(name, str):
        raise OtlpError(f"span {span}: name is not a string")
    start, end = unix_nano(raw.get("startTimeUnixNano")), unix_nano(raw.get("endTimeUnixNano"))
    status = int(((raw.get("status") or {}).get("code")) or 0)
    if status not in (0, 1, 2):
        raise OtlpError(f"span {span}: status code {status} is not 0, 1 or 2")
    return OtlpSpan(
        trace=trace.lower(),
        span=span.lower(),
        parent=str(raw.get("parentSpanId") or "").lower(),
        name=name,
        kind=int(raw.get("kind") or 0),
        start=start,
        end=end,
        status=status,
        attributes=attributes(raw.get("attributes")),
        events=len(raw.get("events") or []),
        links=len(raw.get("links") or []),
        resource=resource,
        scope={k: scope.get(k) for k in ("name", "version") if scope.get(k)},
    )


@dataclass
class _Extra:
    factor: str
    strategy: Strategy
    key: str  # "duration" or an attribute key


class OpentelemetryTracesConnector(Connector):
    """Implements the directions declared in ``opentelemetry.traces.yaml``."""

    def ingest(self, src: Source, opts: Options | None = None) -> OperationResult:
        params = dict(opts.params) if opts else {}
        settings = settings_or_failure(self.id, "GC-OTEL", params)
        if isinstance(settings, OperationResult):
            return settings
        try:
            spans, problems = read_otlp(src.data)
            extras = self._extras(params)
        except (OtlpError, UnicodeDecodeError, DiscretizationError) as exc:
            return OperationResult.failed("ingest", self.id, str(exc))
        chosen = model_track(self.id, params, "activity")
        if isinstance(chosen, OperationResult):
            return chosen
        key = params.get("activity_attribute")
        traces: dict[str, list[OtlpSpan]] = {}
        silent = 0
        for span in spans:
            if key is not None and span.attributes.get(key) is None:
                silent += 1
                continue
            traces.setdefault(span.trace, []).append(span)
        streams = []
        for trace, members in sorted(traces.items()):
            ordered = sorted(members, key=lambda s: (s.start, s.end, s.span))
            events = [self._event(s, key) for s in ordered]
            streams.append(Stream(trace, events, chosen, f"otel:{trace}", {"spans": len(members)}))
        filtered = filter_streams(settings, streams, src.name)
        filtered.diagnostics[:0] = problems
        if extras or params.get("status_factor"):
            self._extra_records(settings, traces, filtered.records, extras, params, filtered)
        nanos = any(s.start % 1000 or s.end % 1000 for s in spans)
        return ingest_result(
            settings,
            filtered,
            [src.ref()],
            {
                "spans": len(spans),
                "silent": silent,
                **(
                    {"discretization": {e.factor: e.strategy.record() for e in extras}}
                    if extras
                    else {}
                ),
            },
            self._loss(spans, silent, nanos),
        )

    @staticmethod
    def _extras(params: dict[str, Any]) -> list[_Extra]:
        out = []
        duration = params.get("duration")
        if duration:
            out.append(
                _Extra(
                    str(duration["factor"]), from_declaration(duration["discretize"]), "duration"
                )
            )
        for attribute, spec in sorted((params.get("attribute_map") or {}).items()):
            out.append(_Extra(str(spec["factor"]), from_declaration(spec["discretize"]), attribute))
        return out

    @staticmethod
    def _event(span: OtlpSpan, key: str | None) -> Event:
        content = {
            "trace": span.trace,
            "span": span.span,
            "parent": span.parent,
            "name": span.name,
            "kind": span.kind,
            "start": str(span.start),
            "end": str(span.end),
            "status": span.status,
            "attributes": span.attributes,
            "events": span.events,
            "links": span.links,
            "resource": span.resource,
            "scope": span.scope,
        }
        raw = {
            "span": span.span,
            "start_unix_nano": str(span.start),
            "duration_s": (span.end - span.start) / 1e9,
            "status": STATUS[span.status],
        }
        activity = str(span.attributes[key]) if key is not None else span.name
        return Event(activity, nano_text(span.start), content, raw)

    def _extra_records(
        self,
        settings: Settings,
        traces: dict[str, list[OtlpSpan]],
        records: list[dict[str, Any]],
        extras: list[_Extra],
        params: dict[str, Any],
        filtered: Any,
    ) -> None:
        steps = {(r["source"], r["raw"]["span"]): r.get("time_step") for r in records}
        added: list[dict[str, Any]] = []
        status_factor = params.get("status_factor")
        for trace, members in sorted(traces.items()):
            for span in sorted(members, key=lambda s: (s.start, s.end, s.span)):
                try:
                    instant = normalize(nano_text(span.start), settings.clock)
                except TimeError as exc:
                    filtered.diagnostics.append(error("GC-OTEL-002", str(exc)))
                    continue
                values: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
                if status_factor:
                    values.append(
                        (str(status_factor), {"type": "categorical", "index": span.status}, {})
                    )
                for extra in extras:
                    reading: Any
                    if extra.key == "duration":
                        end = normalize(nano_text(span.end), settings.clock)
                        reading = end.seconds - instant.seconds
                    elif extra.key in span.attributes:
                        reading = span.attributes[extra.key]
                    else:
                        continue
                    try:
                        binned = extra.strategy.apply(reading)
                    except DiscretizationError as exc:
                        filtered.diagnostics.append(
                            warning(
                                "GC-OTEL-005",
                                f"{trace}/{span.span}: {extra.key}: {exc}",
                                span=Span(path=f"{trace}/{span.span}"),
                            )
                        )
                        continue
                    if binned.clipped:
                        filtered.diagnostics.append(
                            warning(
                                "GC-OBS-003", f"{extra.factor}: {reading} outside bins; clipped"
                            )
                        )
                    value: dict[str, Any] = {"type": "categorical", "index": binned.index}
                    if binned.probabilities is not None:
                        value["probabilities"] = list(binned.probabilities)
                    values.append((extra.factor, value, {"reading": reading}))
                for factor, value, raw in values:
                    record = build_record(
                        settings,
                        factor=factor,
                        value=value,
                        instant=instant,
                        content={"trace": trace, "span": span.span, "factor": factor, **raw},
                        raw={"span": span.span, **raw},
                        source=trace,
                        identity=f"otel:{trace}",
                    )
                    step = steps.get((trace, span.span))
                    if step is not None:
                        record["time_step"] = step
                    problems = schema_errors("observation", record)
                    if problems:
                        filtered.diagnostics.append(error("GC-OBS-002", "; ".join(problems)))
                        continue
                    added.append(record)
        if settings.stream is not None:
            filtered.written += sum(1 for r in added if settings.stream.append(r))
        records.extend(added)

    def _loss(self, spans: list[OtlpSpan], silent: int, nanos: bool) -> LossReport:
        loss = LossReport(self.id, "ingest", self.manifest.fidelity("ingest") or Level.L1)
        loss.add(
            LossItem(
                "LOSS-OTEL-HIERARCHY",
                LossSeverity.INFO,
                "parent-child structure read as start-time order within each trace",
            )
        )
        loss.add(
            LossItem(
                "LOSS-OTEL-ATTRIBUTES",
                LossSeverity.INFO,
                "span, resource and scope attributes are hashed into the raw records unless "
                "declared in attribute_map",
            )
        )
        events = sum(s.events for s in spans)
        links = sum(s.links for s in spans)
        if events:
            loss.add(
                LossItem("LOSS-OTEL-SPAN-EVENTS", LossSeverity.INFO, f"{events} span event(s)")
            )
        if links:
            loss.add(LossItem("LOSS-OTEL-LINKS", LossSeverity.INFO, f"{links} span link(s)"))
        if silent:
            loss.add(
                LossItem(
                    "LOSS-OTEL-SILENT",
                    LossSeverity.INFO,
                    f"{silent} span(s) without the activity attribute",
                )
            )
        if nanos:
            loss.add(
                LossItem(
                    "LOSS-OTEL-NANOSECONDS",
                    LossSeverity.INFO,
                    "record times keep microseconds; nanoseconds stay in raw.start_unix_nano",
                )
            )
        return loss
