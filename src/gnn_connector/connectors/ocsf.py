"""``ocsf.events``: OCSF security events as observation streams (SPEC 23.7, W5).

The Open Cybersecurity Schema Framework normalizes security events into
classes (``class_uid``) with activities (``activity_id``) and typed
attributes. Every event is checked against the pinned OCSF release
(``data/catalogs/ocsf-<version>.json``, derived from ``ocsf-schema`` by
``scripts/gen_ocsf_catalog.py``): a known class, its category, an activity of
the class, ``type_uid = class_uid * 100 + activity_id``, the class's required
attributes, enumerated ``severity_id``/``status_id``/``confidence_id``, and
attribute names the class defines. Events that fail are diagnostics, not
records.

Valid events become events of :mod:`connectors.eventstream` (filtered exactly
as ``xes.log`` filters traces, against a model or ``observation_labels``),
labelled by class and activity (``Authentication: Logon``; ``label_by:
activity_status`` appends the status, ``type_uid`` uses the number), one
stream per value of ``stream_by`` (a dotted attribute path such as
``user.name``). Times are epoch milliseconds (OCSF ``timestamp_t``) through the
time service. Confidence is each record's native trust: ``confidence_score``
(0-100) through the profile's ``stix_confidence`` table, else the
``confidence_id`` caption (``Low``/``Medium``/``High``) through
``trust_mapping``. Severity is an observation, not a trust signal
(``severity_factor``). Declared attributes (``attribute_map``) are binned with
:mod:`core.discretize`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from functools import cache
from pathlib import Path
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

CODE = "GC-OCSF"
CATALOG = Path(__file__).resolve().parents[1] / "data" / "catalogs" / "ocsf-1.10.0.json"
MAX_EVENTS = 1_000_000  # GC-PRF-001
MAX_DEPTH = 32
SEVERITY_ORDER = ("0", "1", "2", "3", "4", "5", "6", "99")
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


@cache
def catalog() -> dict[str, Any]:
    data: dict[str, Any] = json.loads(CATALOG.read_text(encoding="utf-8"))
    return data


class OcsfError(ValueError):
    pass


def read_events(data: bytes) -> list[Any]:
    """A JSON array of events, one event object, or JSON Lines of events."""
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise OcsfError(f"not UTF-8: {exc}") from None
    try:
        document = json.loads(text)
        events = document if isinstance(document, list) else [document]
    except ValueError:
        events = []
        for number, line in enumerate(text.splitlines(), start=1):
            if line.strip():
                try:
                    events.append(json.loads(line))
                except ValueError as exc:
                    raise OcsfError(f"line {number}: malformed JSON: {str(exc)[:120]}") from None
    except RecursionError:
        raise OcsfError("JSON nested too deeply") from None
    if len(events) > MAX_EVENTS:
        raise OcsfError(f"more than {MAX_EVENTS} events (GC-PRF-001)")
    return events


def _depth(value: Any, limit: int = MAX_DEPTH) -> bool:
    stack = [(value, 0)]
    while stack:
        item, depth = stack.pop()
        if depth > limit:
            return False
        if isinstance(item, dict):
            stack.extend((v, depth + 1) for v in item.values())
        elif isinstance(item, list):
            stack.extend((v, depth + 1) for v in item)
    return True


def lookup(event: dict[str, Any], path: str) -> Any:
    value: Any = event
    for part in path.split("."):
        if not isinstance(value, dict):
            return None
        value = value.get(part)
    return value


def check_event(event: Any) -> tuple[dict[str, Any] | None, list[str], list[str]]:
    """(class entry, problems, unknown attribute names) of one event against the catalog."""
    if not isinstance(event, dict):
        return None, ["an event is a JSON object"], []
    if not _depth(event):
        return None, [f"nested deeper than {MAX_DEPTH}"], []
    cat = catalog()
    problems: list[str] = []
    uid = event.get("class_uid")
    entry = cat["classes"].get(str(uid)) if isinstance(uid, int) else None
    if entry is None:
        return None, [f"class_uid {uid!r} is not an OCSF {cat['ocsf_version']} event class"], []
    missing = [k for k in entry["required"] if k not in event]
    if missing:
        problems.append(f"{entry['caption']}: missing required {', '.join(missing)}")
    if event.get("category_uid", entry["category_uid"]) != entry["category_uid"]:
        problems.append(f"category_uid {event.get('category_uid')} is not {entry['category_uid']}")
    activity = event.get("activity_id")
    valid = isinstance(activity, int) and not isinstance(activity, bool)
    if not valid or str(activity) not in entry["activities"]:
        problems.append(f"activity_id {activity!r} is not an activity of {entry['caption']}")
    elif "type_uid" in event and event["type_uid"] != int(str(uid)) * 100 + int(str(activity)):
        problems.append(f"type_uid {event['type_uid']} is not class_uid * 100 + activity_id")
    for key in ("severity_id", "status_id", "confidence_id"):
        if key in event and str(event[key]) not in cat["enums"][key]:
            problems.append(f"{key} {event[key]!r} is not in the OCSF enumeration")
    score = event.get("confidence_score")
    if score is not None and (not isinstance(score, int) or not 0 <= score <= 100):
        problems.append(f"confidence_score {score!r} is not an integer 0-100")
    stamp = event.get("time")
    if "time" in event and (isinstance(stamp, bool) or not isinstance(stamp, int)):
        problems.append(f"time {stamp!r} is not epoch milliseconds")
    unknown = sorted(set(event) - set(entry["attributes"]))
    return entry, problems, unknown


def ms_text(ms: int) -> str:
    return utc_text(_EPOCH + timedelta(milliseconds=ms))


@dataclass
class _Extra:
    path: str
    factor: str
    strategy: Strategy


class OcsfEventsConnector(Connector):
    """Implements the directions declared in ``ocsf.events.yaml``."""

    def ingest(self, src: Source, opts: Options | None = None) -> OperationResult:
        params = dict(opts.params) if opts else {}
        settings = settings_or_failure(self.id, CODE, params, profile="default")
        if isinstance(settings, OperationResult):
            return settings
        settings.mapping = str(params.get("trust_mapping", "stix_confidence"))
        settings.native = str(params.get("native_trust", "unknown"))
        try:
            events = read_events(src.data)
            extras = [
                _Extra(str(path), str(spec["factor"]), from_declaration(spec["discretize"]))
                for path, spec in sorted((params.get("attribute_map") or {}).items())
            ]
        except OcsfError as exc:
            return OperationResult.failed(
                "ingest", self.id, str(exc), [error(f"{CODE}-001", str(exc))]
            )
        except (DiscretizationError, KeyError, TypeError) as exc:
            return OperationResult.failed("ingest", self.id, f"declaration: {exc}")
        chosen = model_track(self.id, params, "ocsf")
        if isinstance(chosen, OperationResult):
            return chosen
        wanted = {str(c) for c in params.get("classes") or []}
        label_by = str(params.get("label_by", "activity"))
        stream_by = params.get("stream_by")
        diagnostics: list[Diagnostic] = []
        grouped: dict[str, list[tuple[int, int, Event, dict[str, Any]]]] = {}
        unknown_attrs: set[str] = set()
        skipped_classes = 0
        for index, raw in enumerate(events):
            span = Span(file=src.name, path=f"events[{index}]")
            entry, problems, unknown = check_event(raw)
            if problems or entry is None:
                diagnostics.append(error(f"{CODE}-002", "; ".join(problems), span=span))
                continue
            if wanted and str(raw["class_uid"]) not in wanted and entry["name"] not in wanted:
                skipped_classes += 1
                continue
            if unknown:
                unknown_attrs.update(unknown)
                diagnostics.append(
                    warning(
                        f"{CODE}-004",
                        f"not attributes of {entry['caption']}: {', '.join(unknown[:10])}",
                        span=span,
                    )
                )
            if "time" not in raw:
                diagnostics.append(error(f"{CODE}-002", "no time", span=span))
                continue
            activity = entry["activities"][str(raw["activity_id"])]
            label = f"{entry['caption']}: {activity}"
            if label_by == "activity_status":
                status = catalog()["enums"]["status_id"].get(str(raw.get("status_id", 0)))
                label = f"{label}: {status}"
            elif label_by == "type_uid":
                label = str(int(raw["class_uid"]) * 100 + int(raw["activity_id"]))
            key = str(lookup(raw, str(stream_by))) if stream_by else "events"
            native = self._native(raw)
            event = Event(
                label,
                ms_text(int(raw["time"])),
                raw,
                {
                    "event": index,
                    "class_uid": raw["class_uid"],
                    "activity_id": raw["activity_id"],
                    **{k: raw[k] for k in ("severity_id", "status_id") if k in raw},
                },
                native,
            )
            grouped.setdefault(key, []).append((int(raw["time"]), index, event, raw))
        streams = []
        for key, items in sorted(grouped.items()):
            items.sort(key=lambda i: (i[0], i[1]))
            streams.append(
                Stream(key, [e for _, _, e, _ in items], chosen, f"ocsf:{src.hash}:{key}", {})
            )
        filtered = filter_streams(settings, streams, src.name)
        filtered.diagnostics[:0] = diagnostics
        severity_factor = params.get("severity_factor")
        if extras or severity_factor:
            self._extra_records(settings, grouped, extras, severity_factor, filtered)
        data = {
            "ocsf_version": catalog()["ocsf_version"],
            "events": len(events),
            "label_by": label_by,
            **(
                {"discretization": {e.factor: e.strategy.record() for e in extras}}
                if extras
                else {}
            ),
        }
        return ingest_result(
            settings,
            filtered,
            [src.ref()],
            data,
            self._loss(unknown_attrs, skipped_classes, extras),
            summaries_name="streams.json",
        )

    @staticmethod
    def _native(event: dict[str, Any]) -> str | int | None:
        if isinstance(event.get("confidence_score"), int):
            return int(event["confidence_score"])
        if "confidence_id" in event:
            caption = catalog()["enums"]["confidence_id"].get(str(event["confidence_id"]))
            return str(caption) if caption is not None else None
        return None

    def _extra_records(
        self,
        settings: Settings,
        grouped: dict[str, list[tuple[int, int, Event, dict[str, Any]]]],
        extras: list[_Extra],
        severity_factor: Any,
        filtered: Any,
    ) -> None:
        steps = {(r["source"], r["raw"]["event"]): r.get("time_step") for r in filtered.records}
        added = []
        for key, items in sorted(grouped.items()):
            for _, index, event, raw in items:
                values: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
                if severity_factor and "severity_id" in raw:
                    position = SEVERITY_ORDER.index(str(raw["severity_id"]))
                    values.append(
                        (str(severity_factor), {"type": "categorical", "index": position}, {})
                    )
                for extra in extras:
                    reading = lookup(raw, extra.path)
                    if reading is None:
                        continue
                    if isinstance(reading, bool):
                        reading = "true" if reading else "false"
                    try:
                        binned = extra.strategy.apply(reading)
                    except DiscretizationError as exc:
                        filtered.diagnostics.append(
                            warning(f"{CODE}-005", f"events[{index}] {extra.path}: {exc}")
                        )
                        continue
                    value: dict[str, Any] = {"type": "categorical", "index": binned.index}
                    if binned.probabilities is not None:
                        value["probabilities"] = list(binned.probabilities)
                    values.append(
                        (extra.factor, value, {"attribute": extra.path, "reading": reading})
                    )
                if not values:
                    continue
                try:
                    instant = normalize(str(event.stamp), settings.clock)
                except TimeError as exc:
                    filtered.diagnostics.append(error(f"{CODE}-003", str(exc)))
                    continue
                for factor, value, extra_raw in values:
                    record = build_record(
                        settings,
                        factor=factor,
                        value=value,
                        instant=instant,
                        content={"event": index, "factor": factor, **extra_raw},
                        raw={"event": index, **extra_raw},
                        source=key,
                        identity=f"ocsf:{key}",
                        native=event.native,
                    )
                    step = steps.get((key, index))
                    if step is not None:
                        record["time_step"] = step
                    problems = schema_errors("observation", record)
                    if problems:
                        filtered.diagnostics.append(error("GC-OBS-002", "; ".join(problems)))
                        continue
                    added.append(record)
        if settings.stream is not None:
            filtered.written += sum(1 for r in added if settings.stream.append(r))
        filtered.records.extend(added)

    def _loss(self, unknown: set[str], skipped: int, extras: list[_Extra]) -> LossReport:
        loss = LossReport(self.id, "ingest", self.manifest.fidelity("ingest") or Level.L1)
        loss.add(
            LossItem(
                "LOSS-OCSF-ATTRIBUTES",
                LossSeverity.INFO,
                "event attributes are hashed into the raw records unless declared in attribute_map",
            )
        )
        if unknown:
            loss.add(
                LossItem(
                    "LOSS-OCSF-UNKNOWN-ATTRIBUTES",
                    LossSeverity.WARN,
                    "attributes outside their class: " + ", ".join(sorted(unknown)[:20]),
                )
            )
        if skipped:
            loss.add(
                LossItem(
                    "LOSS-OCSF-CLASSES",
                    LossSeverity.INFO,
                    f"{skipped} event(s) of classes not selected",
                )
            )
        return loss
