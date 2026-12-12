"""``ocel.log``: OCEL 2.0 object-centric event logs as per-object observation streams.

An OCEL event relates to several objects (an order, its items, a package).
Instead of flattening the log onto one case notion, every object of a
selected type is a stream: the events related to it, in time order (ties by
event id). Each (event, object) pair becomes one observation record whose
value is the event type's index among the observation labels of the
object's model, keyed by the object (``source``) and carrying the event id,
object type and qualifiers in ``raw``.

With a model, every object is filtered exactly against it, as ``xes.log``
filters a trace (:mod:`gnn_connector.connectors.eventstream`): one model for
all selected object types (``model_cir``, CLI ``--model``), or one per type
(``object_models``). ``objects.json`` reports per object its log-likelihood,
flagged events, unknown event types and a conformance verdict.

Attribute values (event and object) are canonicalized by their declared type
and hashed into the raw record, not modeled; object attribute changes over
time and object-to-object relations are reported as loss.
"""

from __future__ import annotations

from typing import Any

from gnn_connector.cir.graph import CIRGraph
from gnn_connector.connectors.base import Connector, Options, Source
from gnn_connector.connectors.eventstream import (
    Event,
    Settings,
    Stream,
    Track,
    filter_streams,
    ingest_result,
    model_track,
    settings_or_failure,
    track,
)
from gnn_connector.connectors.ocel.parse import (
    EPOCH,
    OcelError,
    OcelEvent,
    OcelLog,
    canonical,
    parse_ocel,
)
from gnn_connector.core.diagnostics import Diagnostic, warning
from gnn_connector.core.fidelity import Level
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.results import OperationResult
from gnn_connector.core.time import TimeError, normalize, to_utc_text
from gnn_connector.trust.filter import FilterError


def _seconds(event: OcelEvent, settings: Settings) -> float:
    try:
        return normalize(event.time, settings.clock).seconds
    except (TimeError, TypeError):
        return float("inf")


def _time_text(value: Any) -> Any:
    try:
        return to_utc_text(str(value).strip())
    except TimeError:
        return value


class OcelLogConnector(Connector):
    def ingest(self, src: Source, opts: Options | None = None) -> OperationResult:
        params = dict(opts.params) if opts else {}
        settings = settings_or_failure(self.id, "GC-OCEL", params)
        if isinstance(settings, OperationResult):
            return settings
        try:
            log = parse_ocel(src.data, params.get("format"))
        except OcelError as exc:
            return OperationResult.failed("ingest", self.id, str(exc))
        tracks = self._tracks(log, params)
        if isinstance(tracks, OperationResult):
            return tracks
        diagnostics: list[Diagnostic] = []
        streams = self._streams(log, tracks, settings, diagnostics)
        filtered = filter_streams(settings, streams, src.name)
        filtered.diagnostics[:0] = diagnostics
        loss = self._loss(log, tracks)
        models = {k: t.model.model_hash for k, t in tracks.items() if t.model is not None}
        per_type = {
            kind: {
                "objects": sum(1 for o in log.objects.values() if o.type == kind),
                "streamed": kind in tracks,
                **({"model_hash": models[kind]} if kind in models else {}),
            }
            for kind in sorted({o.type for o in log.objects.values()} | set(log.object_types))
        }
        return ingest_result(
            settings,
            filtered,
            [src.ref()],
            {
                "format": log.format,
                "events": len(log.events),
                "objects": len(log.objects),
                "object_types": per_type,
            },
            loss,
            summaries_name="objects.json",
        )

    def _tracks(self, log: OcelLog, params: dict[str, Any]) -> dict[str, Track] | OperationResult:
        kinds = sorted({o.type for o in log.objects.values()} | set(log.object_types))
        selected = list(params.get("object_types") or kinds)
        unknown = sorted(set(selected) - set(kinds))
        if unknown:
            return OperationResult.failed(
                "ingest", self.id, f"object type(s) {', '.join(unknown)} are not in the log"
            )
        models: list[CIRGraph] = list(params.get("object_models") or [])
        if len(models) > len(selected) or (models and not params.get("object_types")):
            return OperationResult.failed(
                "ingest", self.id, "object_models pair with object_types by position"
            )
        per_type = dict(zip(selected, models, strict=False))
        tracks: dict[str, Track] = {}
        shared: Track | OperationResult | None = None
        for kind in selected:
            if kind in per_type:
                try:
                    tracks[kind] = track(per_type[kind], None, None, "activity")
                except FilterError as exc:
                    return OperationResult.unsupported("ingest", self.id, f"model of {kind}: {exc}")
                continue
            if shared is None:
                shared = model_track(self.id, params, "activity")
            if isinstance(shared, OperationResult):
                return shared
            tracks[kind] = shared
        return tracks

    def _streams(
        self,
        log: OcelLog,
        tracks: dict[str, Track],
        settings: Settings,
        diagnostics: list[Diagnostic],
    ) -> list[Stream]:
        related: dict[str, list[tuple[float, str, OcelEvent, list[str]]]] = {}
        for event in log.events:
            if event.type not in log.event_types and log.event_types:
                diagnostics.append(
                    warning("GC-OCEL-005", f"event {event.id}: type {event.type!r} undeclared")
                )
            qualifiers: dict[str, list[str]] = {}
            for oid, qualifier in event.relationships:
                if oid not in log.objects:
                    diagnostics.append(
                        warning("GC-OCEL-006", f"event {event.id}: unknown object {oid!r}")
                    )
                    continue
                qualifiers.setdefault(oid, [])
                if qualifier is not None and qualifier not in qualifiers[oid]:
                    qualifiers[oid].append(qualifier)
            seconds = _seconds(event, settings)
            for oid, quals in qualifiers.items():
                related.setdefault(oid, []).append((seconds, event.id, event, sorted(quals)))
        streams = []
        for oid in sorted(log.objects):
            obj = log.objects[oid]
            if obj.type not in tracks:
                continue
            events = []
            for _, _, event, quals in sorted(related.get(oid, []), key=lambda r: (r[0], r[1])):
                declared = log.event_types.get(event.type, {})
                content = {
                    "event": event.id,
                    "type": event.type,
                    "time": _time_text(event.time),
                    "attributes": {
                        k: canonical(v, declared.get(k))
                        for k, v in sorted(event.attributes.items())
                    },
                    "object": oid,
                    "qualifiers": quals,
                }
                raw: dict[str, Any] = {"event": event.id, "object_type": obj.type}
                if quals:
                    raw["qualifiers"] = quals
                events.append(Event(event.type, event.time, content, raw))
            streams.append(
                Stream(oid, events, tracks[obj.type], f"ocel:{oid}", {"object_type": obj.type})
            )
        return streams

    def _loss(self, log: OcelLog, tracks: dict[str, Track]) -> LossReport:
        loss = LossReport(self.id, "ingest", self.manifest.fidelity("ingest") or Level.L1)
        attributes = sum(len(e.attributes) for e in log.events) + sum(
            len(o.attributes) for o in log.objects.values()
        )
        if attributes:
            loss.add(
                LossItem(
                    "LOSS-OCEL-ATTRIBUTES",
                    LossSeverity.INFO,
                    f"{attributes} attribute value(s) hashed into the raw records, not modeled",
                )
            )
        changes = sum(
            1
            for o in log.objects.values()
            for _, time, _ in o.attributes
            if time not in (None, "", 0, "0") and _time_text(time) != EPOCH
        )
        if changes:
            loss.add(
                LossItem(
                    "LOSS-OCEL-ATTRIBUTE-CHANGES",
                    LossSeverity.WARN,
                    f"{changes} object attribute change(s) over time are not observations in v1",
                )
            )
        o2o = sum(len(o.relationships) for o in log.objects.values())
        if o2o:
            loss.add(
                LossItem(
                    "LOSS-OCEL-O2O",
                    LossSeverity.INFO,
                    f"{o2o} object-to-object relationship(s) not modeled",
                )
            )
        streamed = {oid for oid, o in log.objects.items() if o.type in tracks}
        alone = [e.id for e in log.events if not any(o in streamed for o, _ in e.relationships)]
        if alone:
            loss.add(
                LossItem(
                    "LOSS-OCEL-UNSTREAMED",
                    LossSeverity.INFO,
                    f"{len(alone)} event(s) relate to no object of a selected type",
                    scope=",".join(alone[:20]),
                )
            )
        skipped = sorted({o.type for o in log.objects.values()} - set(tracks))
        if skipped:
            loss.add(
                LossItem(
                    "LOSS-OCEL-OBJECT-TYPES",
                    LossSeverity.INFO,
                    f"object type(s) not streamed: {', '.join(skipped)}",
                )
            )
        return loss
