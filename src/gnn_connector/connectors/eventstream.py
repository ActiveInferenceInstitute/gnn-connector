"""Event streams to observation records, filtered exactly per stream as ``xes.log`` does.

Event-log connectors (OCEL objects, process-engine instances, OpenTelemetry
traces) differ in how they read their files and in what a stream is keyed by;
from there on they share this path, which reproduces ``xes.log`` exactly:

* every event whose activity is an observation label of the stream's model
  (or of ``observation_labels``) becomes an observation record; others are
  reported as unknown (``<code>-003``) and make the stream non-conforming;
* with a model (a single-factor CIR, :class:`trust.filter.SingleFactorModel`),
  each stream gets its own :class:`trust.filter.CategoricalFilter` with the
  trust profile's surprise threshold, every record a surprise and a review
  flag, every stream a log-likelihood and a conformance verdict;
* trust tiers come from the profile's event-log mapping (``xes``: declared,
  system_of_record, signed_export) and the signature cap.

Unlike ``xes.log``, times go through the time service (:mod:`core.time`):
``params.clock`` declares the zone of stamps without an offset (a naive stamp
without a declared clock is read as UTC and reported), numeric stamps of a
simulation clock and drift; ``params.time_steps`` adds ``time_step`` to every
record. Both are attested in ``data`` by declaration and hash.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from gnn_connector.cir.graph import CIRGraph
from gnn_connector.core.diagnostics import Diagnostic, Span, error, warning
from gnn_connector.core.hashing import canonical_json, pretty_json, sha256_bytes
from gnn_connector.core.loss import LossReport
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import Artifact, OperationResult
from gnn_connector.core.schemas import schema_errors
from gnn_connector.core.time import (
    Clock,
    Instant,
    TimeError,
    TimeScheme,
    normalize,
    scheme_from_dict,
    scheme_hash,
)
from gnn_connector.runtime.streams import ObservationStream, record_id
from gnn_connector.trust.filter import CategoricalFilter, FilterError, SingleFactorModel
from gnn_connector.trust.tiers import Tier, TrustError, TrustProfile, assign_tier, load_profile


@dataclass(frozen=True)
class Event:
    activity: str
    stamp: str | float | int | None
    content: Mapping[str, Any]  # what the record's raw hash covers
    raw: Mapping[str, Any] = field(default_factory=dict)  # kept in the record's raw block
    native: str | float | int | None = None  # per-event native trust (default: the settings')


@dataclass(frozen=True)
class Track:
    """What a stream is filtered against: a model, or bare labels."""

    model: SingleFactorModel | None
    labels: tuple[str, ...]
    factor: str


@dataclass
class Stream:
    key: str  # the case: an object, a process instance, a trace
    events: list[Event]
    track: Track
    identity: str  # the record-id source
    info: dict[str, Any] = field(default_factory=dict)  # extra summary fields


@dataclass
class Settings:
    connector: str
    code: str  # diagnostic prefix, e.g. GC-OCEL
    profile: TrustProfile
    native: str
    signed: bool
    clock: Clock | None
    scheme: TimeScheme | None
    stream: ObservationStream | None
    mapping: str = "xes"

    @classmethod
    def from_params(
        cls, connector: str, code: str, params: Mapping[str, Any], profile: str = "event_log"
    ) -> Settings:
        """Raises TrustError, TimeError, OSError or ValueError on a bad declaration."""
        return cls(
            connector=connector,
            code=code,
            profile=load_profile(params.get("trust_profile", profile)),
            native=str(params.get("native_trust", "system_of_record")),
            signed=bool(params.get("signed", False)),
            clock=Clock.from_dict(params["clock"]) if params.get("clock") else None,
            scheme=scheme_from_dict(params["time_steps"]) if params.get("time_steps") else None,
            stream=ObservationStream(Path(params["stream"])) if params.get("stream") else None,
        )

    def attest(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "trust_profile": self.profile.name,
            "trust_profile_hash": self.profile.hash,
        }
        if self.clock is not None:
            out["clock"] = {"declaration": self.clock.declaration(), "hash": self.clock.hash}
        if self.scheme is not None:
            out["time_steps"] = {
                "declaration": self.scheme.declaration(),
                "hash": scheme_hash(self.scheme),
            }
        return out


def track(
    model_cir: CIRGraph | None,
    factor: str | None,
    labels: list[str] | None,
    factor_name: str,
) -> Track:
    """A model's track (raises FilterError), else labels under ``factor_name``."""
    if model_cir is not None:
        model = SingleFactorModel.from_cir(model_cir, factor)
        return Track(model, tuple(model.observation_labels), model.observation_factor)
    return Track(None, tuple(labels or ()), factor_name)


def naive(stamp: str | float | int) -> bool:
    if not isinstance(stamp, str):
        return False
    try:
        return datetime.fromisoformat(stamp).tzinfo is None
    except ValueError:
        return False


@dataclass
class Filtered:
    records: list[dict[str, Any]]
    summaries: list[dict[str, Any]]
    diagnostics: list[Diagnostic]
    written: int
    models: list[str] = field(default_factory=list)


def _instant(stamp: str | float | int | None, settings: Settings) -> Instant:
    if stamp is None:
        raise TimeError("the event has no time")
    return normalize(stamp, settings.clock)


def build_record(
    settings: Settings,
    *,
    factor: str,
    value: dict[str, Any],
    instant: Instant,
    content: Mapping[str, Any],
    raw: Mapping[str, Any],
    source: str,
    identity: str,
    native: str | float | int | None = None,
) -> dict[str, Any]:
    """One observation record as ``xes.log`` writes it (raw hash, record id, trust tier).

    ``native`` overrides the settings' native trust for this record (a STIX
    confidence, an OCSF severity), mapped through the same table."""
    raw_hash = sha256_bytes(canonical_json(dict(content)))
    assignment = assign_tier(
        settings.native if native is None else native,
        settings.mapping,
        settings.profile,
        signed=settings.signed,
    )
    block: dict[str, Any] = {"hash": raw_hash, **raw}
    if instant.correction_s:
        block["clock_correction_s"] = instant.correction_s
    return {
        "obs_version": "0.1",
        "record_id": record_id(raw_hash, instant.utc, identity),
        "time": instant.utc,
        "time_source": instant.source,
        "factor": factor,
        "value": value,
        "raw": block,
        "trust": {
            "tier": assignment.tier.value,
            "signed": settings.signed,
            "basis": [],
            **({"capped_from": assignment.capped_from.value} if assignment.capped_from else {}),
        },
        "source": source,
        "provenance_ref": f"gc:entity:{raw_hash.split(':', 1)[1]}",
        "connector": settings.connector,
    }


def filter_streams(settings: Settings, streams: list[Stream], file: str) -> Filtered:
    """Records and per-stream summaries, exactly as ``xes.log`` computes them per trace."""
    diagnostics: list[Diagnostic] = []
    records: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    naive_seen = False
    instants: dict[int, Instant] = {}
    written = 0
    models: set[str] = set()
    for stream in streams:
        model, labels = stream.track.model, list(stream.track.labels)
        if model is not None:
            models.add(model.model_hash)
        filt = CategoricalFilter(model, settings.profile.surprise_threshold_nats) if model else None
        summary: dict[str, Any] = {
            "case": stream.key,
            **stream.info,
            "events": len(stream.events),
            "flagged": [],
            "unknown": [],
            "log_likelihood": 0.0,
        }
        for position, event in enumerate(stream.events):
            name = event.activity
            span = Span(file=file, path=f"{stream.key}/{position}")
            if name not in labels:
                summary["unknown"].append(name)
                diagnostics.append(
                    warning(
                        f"{settings.code}-003",
                        f"{stream.key}: activity {name!r} is not an observation of the model",
                        span=span,
                    )
                )
                continue
            try:
                instant = _instant(event.stamp, settings)
            except TimeError as exc:
                diagnostics.append(error(f"{settings.code}-002", str(exc), span=span))
                continue
            if settings.clock is None and event.stamp is not None and naive(event.stamp):
                naive_seen = True
            record = build_record(
                settings,
                factor=stream.track.factor,
                value={"type": "categorical", "index": labels.index(name)},
                instant=instant,
                content=event.content,
                raw=event.raw,
                source=stream.key,
                identity=stream.identity,
                native=event.native,
            )
            tier = Tier(record["trust"]["tier"])
            if filt is not None:
                step = filt.step(labels.index(name), z=settings.profile.z[tier])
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
            instants[len(records)] = instant
            records.append(record)
        if filt is not None:
            summary["log_likelihood"] = round(filt.state.log_evidence, 9)
        summary["conforming"] = not summary["flagged"] and not summary["unknown"]
        summaries.append(summary)
        if not summary["conforming"]:
            diagnostics.append(
                warning(f"{settings.code}-010", f"{stream.key} deviates from the model")
            )
    if settings.scheme is not None and records:
        try:
            steps = settings.scheme.steps([instants[i] for i in range(len(records))])
        except TimeError as exc:
            diagnostics.append(error(f"{settings.code}-002", f"time steps: {exc}"))
        else:
            for record, step_index in zip(records, steps, strict=True):
                record["time_step"] = step_index
    if naive_seen:
        diagnostics.append(
            warning(
                f"{settings.code}-004",
                "times without an offset were read as UTC; declare params.clock.zone",
            )
        )
    if settings.stream is not None:
        written = sum(1 for record in records if settings.stream.append(record))
    return Filtered(records, summaries, diagnostics, written, sorted(models))


def ingest_result(
    settings: Settings,
    filtered: Filtered,
    inputs: list[dict[str, str]],
    data: dict[str, Any],
    loss: LossReport | None = None,
    summaries_name: str = "traces.json",
) -> OperationResult:
    """The ``xes.log``-shaped result: observations.jsonl, the per-stream report, counts."""
    body = b"".join(canonical_json(r) + b"\n" for r in filtered.records)
    models = filtered.models
    result = OperationResult(
        "ingest",
        settings.connector,
        Outcome.OK,
        diagnostics=list(filtered.diagnostics),
        inputs=inputs,
        artifacts=[
            Artifact("observations.jsonl", "application/x-ndjson", body),
            Artifact(summaries_name, "application/json", pretty_json(filtered.summaries)),
        ],
        loss=loss,
        data={
            "records": len(filtered.records),
            "written": filtered.written,
            "traces": len(filtered.summaries),
            "conforming": sum(1 for s in filtered.summaries if s["conforming"]),
            **settings.attest(),
            **({"model_hash": models[0]} if len(models) == 1 else {}),
            **({"model_hashes": models} if len(models) > 1 else {}),
            **data,
        },
    )
    return result.settle()


def settings_or_failure(
    connector: str, code: str, params: Mapping[str, Any], profile: str = "event_log"
) -> Settings | OperationResult:
    try:
        return Settings.from_params(connector, code, params, profile)
    except (TrustError, TimeError, OSError, ValueError, KeyError, TypeError) as exc:
        return OperationResult.failed("ingest", connector, f"declaration: {exc}")


def model_track(
    connector: str, params: Mapping[str, Any], default_factor: str
) -> Track | OperationResult:
    """``model_cir`` (with ``factor``) or ``observation_labels`` (with ``factor_name``)."""
    try:
        chosen = track(
            params.get("model_cir"),
            params.get("factor"),
            list(params.get("observation_labels", [])),
            str(params.get("factor_name", default_factor)),
        )
    except FilterError as exc:
        return OperationResult.unsupported("ingest", connector, f"model: {exc}")
    if not chosen.labels:
        return OperationResult.failed(
            "ingest", connector, "needs a model (--model) or observation_labels to index events"
        )
    return chosen
