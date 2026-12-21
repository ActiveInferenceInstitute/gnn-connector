"""``xes.log``: IEEE 1849 XES event logs as observation streams (SPEC 23.4, milestone N2).

Each ``<event>`` with lifecycle ``complete`` (or none) becomes an observation
record whose value is the index of its ``concept:name`` in the model's
observation labels. With a model (``Options.params["model_cir"]``, e.g. a
``bpmn.process`` import under ``bpmn.reactive``), every trace is filtered
exactly (:mod:`gnn_connector.trust.filter`): each event gets a surprise and a
review flag, each trace a log-likelihood and a conformance verdict. That is
deviation detection by surprise, the SPEC's baseline defence and the N2
acceptance case.

XML is parsed with DTDs and entities forbidden (GC-SAF-010). Timestamps are
normalized to UTC (SPEC 24.4).
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from xml.etree.ElementTree import Element, ParseError

from defusedxml import DefusedXmlException
from defusedxml.ElementTree import fromstring

from gnn_connector.cir.graph import CIRGraph
from gnn_connector.connectors.base import Connector, Options, Source
from gnn_connector.core.diagnostics import Diagnostic, Span, error, has_errors, warning
from gnn_connector.core.fidelity import Level
from gnn_connector.core.hashing import canonical_json, pretty_json, sha256_bytes
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import Artifact, OperationResult
from gnn_connector.core.schemas import schema_errors
from gnn_connector.runtime.streams import ObservationStream, record_id
from gnn_connector.trust.filter import CategoricalFilter, FilterError, SingleFactorModel
from gnn_connector.trust.tiers import TrustError, assign_tier, load_profile

MAX_EVENTS = 1_000_000


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _attrs(element: Element) -> dict[str, str]:
    return {
        str(child.get("key")): str(child.get("value"))
        for child in element
        if _local(child.tag) in ("string", "date", "int", "float", "boolean", "id")
        and child.get("key") is not None
    }


def utc(text: str) -> str:
    """ISO-8601 with any offset -> UTC ``...Z`` (seconds precision kept as given)."""
    moment = datetime.fromisoformat(text.replace("Z", "+00:00"))
    if moment.tzinfo is None:
        raise ValueError(f"timestamp {text!r} has no offset; cannot place it in UTC")
    return moment.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ").replace(".000000Z", "Z")


def parse_xes(data: bytes) -> list[tuple[str, list[dict[str, str]]]]:
    """[(case id, [event attributes...])]; raises ValueError on unsafe or malformed XML."""
    return _parse_xes(data)[0]


def _parse_xes(data: bytes) -> tuple[list[tuple[str, list[dict[str, str]]]], int, int]:
    """Return traces, the pre-filter event count and the count of traces with extra fields."""
    try:
        root = fromstring(data, forbid_dtd=True, forbid_entities=True, forbid_external=True)
    except DefusedXmlException as exc:
        raise ValueError(f"unsafe XML refused (GC-SAF-010): {type(exc).__name__}") from exc
    except ParseError as exc:
        raise ValueError(f"malformed XML: {exc}") from exc
    if _local(root.tag) != "log":
        raise ValueError("root element is not an XES <log>")
    traces = []
    count = extra_traces = 0
    for index, trace in enumerate(t for t in root if _local(t.tag) == "trace"):
        fields = _attrs(trace)
        case = fields.get("concept:name", f"trace_{index}")
        extra_traces += bool(fields.keys() - {"concept:name"})
        events = []
        for event in (e for e in trace if _local(e.tag) == "event"):
            count += 1
            if count > MAX_EVENTS:
                raise ValueError(f"more than {MAX_EVENTS} events (GC-PRF-001)")
            attrs = _attrs(event)
            if attrs.get("lifecycle:transition", "complete").lower() == "complete":
                events.append(attrs)
        traces.append((case, events))
    return traces, count, extra_traces


class XesLogConnector(Connector):
    def ingest(self, src: Source, opts: Options | None = None) -> OperationResult:
        params = dict(opts.params) if opts else {}
        try:
            profile = load_profile(params.get("trust_profile", "event_log"))
            traces, total, extra_traces = _parse_xes(src.data)
        except (TrustError, OSError, ValueError) as exc:
            return OperationResult.failed("ingest", self.id, str(exc))
        model_cir: CIRGraph | None = params.get("model_cir")
        model = None
        if model_cir is not None:
            try:
                model = SingleFactorModel.from_cir(model_cir, params.get("factor"))
            except FilterError as exc:
                return OperationResult.unsupported("ingest", self.id, f"model: {exc}")
        labels = model.observation_labels if model else list(params.get("observation_labels", []))
        if not labels:
            return OperationResult.failed(
                "ingest", self.id, "needs a model (--model) or observation_labels to index events"
            )
        factor = model.observation_factor if model else str(params.get("factor_name", "activity"))
        native = str(params.get("native_trust", "system_of_record"))
        signed = bool(params.get("signed", False))
        stream = ObservationStream(Path(params["stream"])) if params.get("stream") else None
        diagnostics: list[Diagnostic] = []
        records: list[dict[str, Any]] = []
        summaries: list[dict[str, Any]] = []
        written = 0
        complete = attributes = fallback = unknown = 0
        for case, events in traces:
            complete += len(events)
            filt = CategoricalFilter(model, profile.surprise_threshold_nats) if model else None
            summary: dict[str, Any] = {
                "case": case,
                "events": len(events),
                "flagged": [],
                "unknown": [],
                "log_likelihood": 0.0,
            }
            for position, attrs in enumerate(events):
                name = str(attrs.get("concept:name"))
                span = Span(file=src.name, path=f"{case}/{position}")
                if name not in labels:
                    unknown += 1
                    summary["unknown"].append(name)
                    diagnostics.append(
                        warning(
                            "GC-XES-003",
                            f"{case}: activity {name!r} is not an observation of the model",
                            span=span,
                        )
                    )
                    continue
                stamp = attrs.get("time:timestamp")
                try:
                    time = utc(stamp) if stamp else f"1970-01-01T00:00:{position:02d}Z"
                except ValueError as exc:
                    diagnostics.append(error("GC-XES-002", str(exc), span=span))
                    continue
                raw_hash = sha256_bytes(
                    canonical_json({"case": case, "position": position, **attrs})
                )
                assignment = assign_tier(native, "xes", profile, signed=signed)
                record: dict[str, Any] = {
                    "obs_version": "0.1",
                    "record_id": record_id(raw_hash, time, f"{src.hash}:{case}"),
                    "time": time,
                    "time_source": "declared",
                    "factor": factor,
                    "value": {"type": "categorical", "index": labels.index(name)},
                    "raw": {"hash": raw_hash},
                    "trust": {
                        "tier": assignment.tier.value,
                        "signed": signed,
                        "basis": [],
                        **(
                            {"capped_from": assignment.capped_from.value}
                            if assignment.capped_from
                            else {}
                        ),
                    },
                    "source": case,
                    "provenance_ref": f"gc:entity:{raw_hash.split(':', 1)[1]}",
                    "connector": self.id,
                }
                if filt is not None:
                    step = filt.step(labels.index(name), z=profile.z[assignment.tier])
                    record["surprise_nats"] = min(step.surprise_nats, 1e308)
                    record["review_flag"] = step.review_flag
                    if step.review_flag:
                        summary["flagged"].append(
                            {
                                "position": position,
                                "activity": name,
                                "surprise_nats": round(min(step.surprise_nats, 1e308), 6),
                            }
                        )
                problems = schema_errors("observation", record)
                if problems:
                    diagnostics.append(error("GC-OBS-002", "; ".join(problems), span=span))
                    continue
                records.append(record)
                attributes += bool(attrs.keys() - {"concept:name", "time:timestamp"})
                fallback += not stamp
                if stream is not None and stream.append(record):
                    written += 1
            if filt is not None:
                summary["log_likelihood"] = round(filt.state.log_evidence, 9)
            summary["conforming"] = not summary["flagged"] and not summary["unknown"]
            summaries.append(summary)
            if not summary["conforming"]:
                diagnostics.append(warning("GC-XES-010", f"trace {case} deviates from the model"))
        body = b"".join(canonical_json(r) + b"\n" for r in records)
        loss = LossReport(self.id, "ingest", self.claimed_level("ingest"))
        if extra_traces:
            loss.add(
                LossItem(
                    "LOSS-XES-TRACE-ATTRIBUTES",
                    LossSeverity.INFO,
                    "Trace attributes other than the case name were omitted.",
                    scope=f"{extra_traces}/{len(traces)} traces",
                )
            )
        if total > complete:
            loss.add(
                LossItem(
                    "LOSS-XES-LIFECYCLE",
                    LossSeverity.INFO,
                    "Events with a non-complete lifecycle transition were excluded.",
                    scope=f"{total - complete}/{total} events",
                )
            )
        if attributes:
            loss.add(
                LossItem(
                    "LOSS-XES-ATTRIBUTES",
                    LossSeverity.INFO,
                    "Additional event attributes contribute only to the raw hash.",
                    scope=f"{attributes}/{len(records)} observations",
                )
            )
        if fallback:
            loss.add(
                LossItem(
                    "LOSS-XES-TIME",
                    LossSeverity.INFO,
                    "Event position supplied a placeholder time where no timestamp was given.",
                    scope=f"{fallback}/{len(records)} observations",
                )
            )
        if unknown:
            # The trace summary lists unknown names but cannot restore their positions.
            loss.achieved_level = Level.L0
            loss.add(
                LossItem(
                    "LOSS-XES-UNKNOWN",
                    LossSeverity.WARN,
                    "Activities missing from the labels were omitted from the sequence.",
                    scope=f"{unknown}/{complete} complete events",
                )
            )
        result = OperationResult(
            "ingest",
            self.id,
            Outcome.OK,
            diagnostics=diagnostics,
            loss=None if has_errors(diagnostics) else loss,
            inputs=[src.ref()],
            artifacts=[
                Artifact("observations.jsonl", "application/x-ndjson", body),
                Artifact("traces.json", "application/json", pretty_json(summaries)),
            ],
            data={
                "records": len(records),
                "written": written,
                "traces": len(summaries),
                "conforming": sum(1 for s in summaries if s["conforming"]),
                "trust_profile": profile.name,
                "trust_profile_hash": profile.hash,
                **({"model_hash": model.model_hash} if model else {}),
            },
        )
        return result.settle()


def trace_report(result: OperationResult) -> list[dict[str, Any]]:
    data: list[dict[str, Any]] = json.loads(result.artifact("traces.json").data)
    return data
