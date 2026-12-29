"""``observation.jsonl``: generic P2 ingest with trust tiers (SPEC 5.6, 10).

Each input line is a raw reading::

    {"time": "2026-11-26T20:15:00Z", "source": "plate_reader_01", "factor": "o_fluor",
     "magnitude": 4312.0, "units": "RFU", "native_trust": "Calibrated", "signed": true}

``Options.params``:

* ``observation_map``: per factor, ``discretize`` (bin edges, or a
  :mod:`gnn_connector.core.discretize` strategy: ``fixed``, ``quantile`` fitted
  on a declared window, ``ordinal``, ``soft``, ``spatial``), ``units`` and
  ``trust_mapping`` (categorical ``index`` = bin of ``magnitude``, or of a
  reading's ``label`` or ``position``); a reading may instead carry ``index``
  or ``vector``;
* ``clock``: a :class:`gnn_connector.core.time.Clock` declaration; times are
  normalized to UTC with the drift correction recorded;
* ``time_steps``: a fixed-step or event-driven time discretization
  (``time_step`` on each record);
* ``trust_profile``: profile name or path (default ``default``);
* ``stream``: path of the append-only observation stream (optional);
* ``predictive``: ``{factor: [p(o)...]}`` for the surprise review flag (GC-OBS-013);
* ``model_cir``: a single-factor model; readings of its observation factor are
  filtered exactly (:mod:`gnn_connector.trust.filter`) and get surprise flags;
* ``session``: path of a resumable session (GC-IFC-002) holding the filter
  belief and the input cursor; resuming with a different model or trust
  profile is refused (GC-OBS-011).

Records validate against ``spec/observation.schema.json``; ingest is idempotent
(GC-OBS-014); unit conversions are explicit and recorded; strategies, clock and
time steps are reported by declaration and hash (``data``) for attestation.
"""

from __future__ import annotations

import json
import re
from datetime import timedelta
from pathlib import Path
from typing import Any

from gnn_connector.connectors.base import Connector, Options, Source
from gnn_connector.core import units
from gnn_connector.core.diagnostics import Diagnostic, Span, error, has_errors, warning
from gnn_connector.core.discretize import Binned, Strategy, bin_index, from_declaration
from gnn_connector.core.hashing import canonical_json, content_hash, sha256_bytes
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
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
from gnn_connector.runtime.sessions import SessionError, SessionRecord, resume_session, save_session
from gnn_connector.runtime.streams import ObservationStream, record_id
from gnn_connector.trust.filter import (
    CategoricalFilter,
    FilterError,
    FilterState,
    SingleFactorModel,
)
from gnn_connector.trust.precision import categorical_surprise
from gnn_connector.trust.tiers import Tier, TrustError, assign_tier, load_profile


def discretize(value: float, edges: list[float]) -> tuple[int, bool]:
    """Bin index for ``value`` over increasing ``edges``; clipped=True when outside."""
    return bin_index(value, edges)


def _magnitude(raw: dict[str, Any], spec: dict[str, Any]) -> tuple[float, Any]:
    """The reading's magnitude in the factor's declared units, with the conversion record."""
    try:
        magnitude = float(raw["magnitude"])
    except OverflowError as exc:
        raise ValueError("magnitude is outside the floating-point range") from exc
    unit, target = raw.get("units"), spec.get("units")
    if unit and target and unit != target:
        conversion = units.convert(magnitude, unit, target)
        return conversion.value_out, conversion
    return magnitude, None


def _same_value(before: Any, after: Any) -> bool:
    """Allow equivalent JSON numbers, keeping booleans distinct even inside vectors."""
    if before is after:
        return True
    if isinstance(before, list) and isinstance(after, list):
        return len(before) == len(after) and all(
            _same_value(a, b) for a, b in zip(before, after, strict=True)
        )
    return isinstance(before, bool) == isinstance(after, bool) and bool(before == after)


def _lost_precision(stamp: str | float) -> bool:
    """A normalized ISO stamp or simulation offset has microsecond resolution."""
    if isinstance(stamp, str):
        return re.search(r"[.,][0-9]{6}0*[1-9]", stamp) is not None
    return timedelta(seconds=stamp).total_seconds() != stamp


def _omitted_fields(raw: dict[str, Any], record: dict[str, Any]) -> bool:
    """Compare source values after selecting a value path, allowing clock normalization."""
    trust = record["trust"]
    retained = {key: record[key] for key in ("time_source", "source", "factor")}
    retained.update(signed=trust["signed"], basis=trust["basis"])
    retained["native_trust"] = trust.get("capped_from", trust["tier"])
    for block, keys in (
        (record["raw"], ("magnitude", "units", "label", "position")),
        (record["value"], ("index", "vector")),
    ):
        retained.update({key: block[key] for key in keys if key in block})
    return any(
        key not in retained or not _same_value(value, retained[key])
        for key, value in raw.items()
        if key != "time"
    )


class _Values:
    """Value strategies (core.discretize), the clock and time steps (core.time) of one ingest."""

    def __init__(
        self,
        obs_map: dict[str, Any],
        clock: Clock | None,
        scheme: TimeScheme | None,
        lines: list[str],
    ) -> None:
        self.obs_map, self.clock, self.scheme = obs_map, clock, scheme
        self.used: dict[str, Strategy] = {}
        self.steps: dict[int, int] = {}
        self._strategies: dict[str, Strategy] = {}
        windows = {
            factor: spec["discretize"]["window"]
            for factor, spec in obs_map.items()
            if isinstance(spec.get("discretize"), dict)
            and spec["discretize"].get("strategy") == "quantile"
            and isinstance(spec["discretize"].get("window"), dict)
            and "values" not in spec["discretize"]["window"]
        }
        self._fit: dict[str, list[float]] = {factor: [] for factor in windows}
        if not windows and scheme is None:
            return
        bounds = {
            factor: (
                normalize(str(w.get("from", "0001-01-01T00:00:00Z"))).seconds,
                normalize(str(w.get("to", "9999-12-31T23:59:59Z"))).seconds,
            )
            for factor, w in windows.items()
        }
        instants: dict[int, Instant] = {}
        for number, line in enumerate(lines, start=1):
            try:
                raw = json.loads(line) if line.strip() else None
                if not isinstance(raw, dict):
                    continue
                instant = normalize(raw["time"], clock)
            except (ValueError, KeyError, TypeError):
                continue
            instants[number] = instant
            factor = str(raw.get("factor"))
            if factor in bounds and "magnitude" in raw:
                low, high = bounds[factor]
                if low <= instant.seconds < high:
                    try:
                        self._fit[factor].append(_magnitude(raw, obs_map[factor])[0])
                    except (ValueError, KeyError, TypeError, units.UnitError):
                        continue
        if scheme is not None:
            self.steps = dict(zip(instants, scheme.steps(list(instants.values())), strict=True))

    def strategy(self, factor: str) -> Strategy:
        if factor not in self._strategies:
            declared = self.obs_map.get(factor, {}).get("discretize")
            if not declared:
                raise ValueError(f"factor {factor}: no discretize edges in observation_map")
            self._strategies[factor] = from_declaration(declared, self._fit.get(factor))
        self.used[factor] = self._strategies[factor]
        return self._strategies[factor]

    def summary(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        if self.used:
            out["discretization"] = {f: s.record() for f, s in sorted(self.used.items())}
        if self.clock is not None:
            out["clock"] = {"declaration": self.clock.declaration(), "hash": self.clock.hash}
        if self.scheme is not None:
            out["time_steps"] = {
                "declaration": self.scheme.declaration(),
                "hash": scheme_hash(self.scheme),
            }
        return out


class ObservationJsonlConnector(Connector):
    def ingest(self, src: Source, opts: Options | None = None) -> OperationResult:
        params = dict(opts.params) if opts else {}
        try:
            profile = load_profile(params.get("trust_profile", "default"))
        except (TrustError, OSError) as exc:
            return OperationResult.failed("ingest", self.id, f"trust profile: {exc}")
        obs_map: dict[str, Any] = params.get("observation_map", {})
        predictive: dict[str, list[float]] = params.get("predictive", {})
        stream = ObservationStream(Path(params["stream"])) if params.get("stream") else None
        lines = src.text().splitlines()
        try:
            clock = Clock.from_dict(params["clock"]) if params.get("clock") else None
            scheme = scheme_from_dict(params["time_steps"]) if params.get("time_steps") else None
            values = _Values(obs_map, clock, scheme, lines)
        except (TimeError, KeyError, TypeError, ValueError) as exc:
            return OperationResult.failed("ingest", self.id, f"time declaration: {exc}")
        try:
            tracker = _Tracker.open(params, profile, self.id, self.manifest.version)
        except (FilterError, SessionError) as exc:
            return OperationResult.refused("ingest", self.id, [str(exc)])
        diagnostics: list[Diagnostic] = []
        records: list[dict[str, Any]] = []
        written = duplicates = 0
        # A caller reusing the converter owns the fidelity of its own source format.
        reporting = self.id == "observation.jsonl"
        omitted = clipped = precision = 0
        last = tracker.cursor if tracker else 0
        for number, line in enumerate(lines, start=1):
            if not line.strip() or number <= last:
                continue
            span = Span(file=src.name, line=number)
            try:
                raw = json.loads(line)
                record, notes, was_clipped = self._record(raw, values, profile, predictive, number)
                # Reject malformed readings before the filter commits a posterior.
                problems = schema_errors("observation", record)
                if problems:
                    diagnostics.append(error("GC-OBS-002", "; ".join(problems), span=span))
                    continue
                if tracker is not None:
                    notes.extend(tracker.observe(record, profile))
            except (
                ValueError,
                KeyError,
                TypeError,
                TrustError,
                units.UnitError,
                FilterError,
            ) as exc:
                diagnostics.append(error("GC-OBS-001", f"reading rejected: {exc}", span=span))
                continue
            if tracker is not None:
                tracker.cursor = number
            diagnostics.extend(Diagnostic(d.code, d.severity, d.message, span) for d in notes)
            records.append(record)
            if reporting:
                omitted += _omitted_fields(raw, record)
                clipped += was_clipped
                precision += clock is not None and _lost_precision(raw["time"])
            if stream is not None:
                if stream.append(record):
                    written += 1
                else:
                    duplicates += 1
        body = b"".join(canonical_json(r) + b"\n" for r in records)
        conversions = [r["raw"]["conversion"] for r in records if "conversion" in r["raw"]]
        loss = None
        if reporting and not has_errors(diagnostics):
            loss = LossReport(self.id, "ingest", self.claimed_level("ingest"))
        if loss is not None and omitted:
            loss.add(
                LossItem(
                    "LOSS-OBS-FIELDS",
                    LossSeverity.INFO,
                    "Some source values contribute to the raw hash but are absent from the record.",
                    scope=f"{omitted}/{len(records)} readings",
                )
            )
        if loss is not None and clipped:
            # Only the magnitude path has an existing clipping warning.
            warned = any(d.code == "GC-OBS-003" for d in diagnostics)
            loss.add(
                LossItem(
                    "LOSS-OBS-CLIPPED",
                    LossSeverity.WARN if warned else LossSeverity.INFO,
                    "Out-of-range readings were clipped to the end bins.",
                    scope=f"{clipped}/{len(records)} readings",
                )
            )
        if loss is not None and precision:
            loss.add(
                LossItem(
                    "LOSS-OBS-TIME-PRECISION",
                    LossSeverity.INFO,
                    "Clock normalization reduced sub-microsecond timestamp precision.",
                    scope=f"{precision}/{len(records)} readings",
                )
            )
        outcome = Outcome.OK if records or not diagnostics else Outcome.FAILED
        result = OperationResult(
            "ingest",
            self.id,
            outcome,
            diagnostics=diagnostics,
            loss=loss,
            inputs=[src.ref()],
            artifacts=[Artifact("observations.jsonl", "application/x-ndjson", body)],
            data={
                "records": len(records),
                "written": written,
                "duplicates": duplicates,
                "review_flags": sum(1 for r in records if r.get("review_flag")),
                "trust_profile": profile.name,
                "trust_profile_hash": profile.hash,
                **({"conversions": conversions} if conversions else {}),
                **values.summary(),
                **(tracker.close() if tracker else {}),
            },
        )
        return result.settle()

    def _record(
        self,
        raw: dict[str, Any],
        values: _Values,
        profile: Any,
        predictive: dict[str, list[float]],
        number: int,
    ) -> tuple[dict[str, Any], list[Diagnostic], bool]:
        notes: list[Diagnostic] = []
        clipped = False
        factor = str(raw["factor"])
        spec = values.obs_map.get(factor, {})
        raw_hash = sha256_bytes(canonical_json(raw))
        raw_block: dict[str, Any] = {"hash": raw_hash}
        if "index" in raw:
            value: dict[str, Any] = {"type": "categorical", "index": int(raw["index"])}
        elif "vector" in raw:
            value = {"type": "continuous", "vector": [float(x) for x in raw["vector"]]}
        elif "magnitude" not in raw and ("position" in raw or "label" in raw):
            key = "position" if "position" in raw else "label"  # spatial or ordinal readings
            raw_block[key] = raw[key]
            binned = values.strategy(factor).apply(raw[key])
            clipped = binned.clipped
            value = _categorical(binned)
        else:
            magnitude, conversion = _magnitude(raw, spec)
            unit = raw.get("units")
            raw_block.update(magnitude=float(raw["magnitude"]), **({"units": unit} if unit else {}))
            if conversion is not None:
                raw_block["conversion"] = conversion.to_dict()
            binned = values.strategy(factor).apply(magnitude, raw.get("uncertainty"))
            clipped = binned.clipped
            if binned.clipped:
                notes.append(warning("GC-OBS-003", f"{factor}: {magnitude} outside bins; clipped"))
            value = _categorical(binned)
        signed = bool(raw.get("signed", False))
        assignment = assign_tier(
            raw.get("native_trust", "T0"),
            spec.get("trust_mapping", "generic"),
            profile,
            signed=signed,
            basis=tuple(raw.get("basis", [])),
        )
        trust: dict[str, Any] = {
            "tier": assignment.tier.value,
            "signed": signed,
            "basis": list(assignment.basis),
        }
        if assignment.capped_from is not None:
            trust["capped_from"] = assignment.capped_from.value
        time, time_source = str(raw["time"]), raw.get("time_source", "declared")
        if values.clock is not None:
            instant = normalize(raw["time"], values.clock)
            time, time_source = instant.utc, raw.get("time_source", instant.source)
            if instant.correction_s:
                raw_block["clock_correction_s"] = instant.correction_s
        source = str(raw.get("source", "unknown"))
        record: dict[str, Any] = {
            "obs_version": "0.1",
            "record_id": record_id(raw_hash, time, source),
            "time": time,
            "time_source": time_source,
            "factor": factor,
            "value": value,
            "raw": raw_block,
            "trust": trust,
            "source": source,
            "provenance_ref": f"gc:entity:{raw_hash.split(':', 1)[1]}",
            "connector": self.id,
        }
        if values.scheme is not None:
            if number not in values.steps:
                raise ValueError(f"time {raw['time']!r}: no time step")
            record["time_step"] = values.steps[number]
        probs = predictive.get(factor)
        if probs is not None and value["type"] == "categorical":
            surprise = categorical_surprise(probs, value["index"], profile.surprise_threshold_nats)
            record["surprise_nats"] = min(surprise.nats, 1e308)
            record["review_flag"] = surprise.review_flag
            if surprise.review_flag:
                notes.append(
                    warning(
                        "GC-OBS-013",
                        f"{factor}: surprise {surprise.nats:.2f} nats "
                        "exceeds the review threshold; not silently absorbed",
                    )
                )
        return record, notes, clipped


def _categorical(binned: Binned) -> dict[str, Any]:
    value: dict[str, Any] = {"type": "categorical", "index": binned.index}
    if binned.probabilities is not None:
        value["probabilities"] = list(binned.probabilities)
    return value


class _Tracker:
    """Exact filtering of one factor's readings, optionally resumed from a session."""

    def __init__(
        self,
        model: SingleFactorModel,
        filt: CategoricalFilter,
        session_path: Path | None,
        session: SessionRecord,
        cursor: int,
    ) -> None:
        self.model, self.filt, self.path, self.session, self.cursor = (
            model,
            filt,
            session_path,
            session,
            cursor,
        )

    @classmethod
    def open(
        cls, params: dict[str, Any], profile: Any, connector: str, version: str
    ) -> _Tracker | None:
        graph = params.get("model_cir")
        if graph is None:
            if params.get("session"):
                raise SessionError("a session needs a model (--model)")
            return None
        model = SingleFactorModel.from_cir(graph, params.get("factor"))
        path = Path(params["session"]) if params.get("session") else None
        state, cursor = FilterState(), 0
        session = SessionRecord(
            session_id=content_hash({"model": model.model_hash, "profile": profile.hash}),
            model_hash=model.model_hash,
            trust_profile_hash=profile.hash,
            connector_versions={connector: version},
        )
        if path is not None and path.exists():
            session = resume_session(path)
            if session.model_hash != model.model_hash:
                raise SessionError("the model changed since this session started (GC-OBS-011)")
            if session.trust_profile_hash != profile.hash:
                raise SessionError("the trust profile changed since this session started")
            state = FilterState.from_dict(session.beliefs.get("filter", {}))
            cursor = int(session.stream_cursor.get("input", 0))
        return cls(
            model,
            CategoricalFilter(model, profile.surprise_threshold_nats, state),
            path,
            session,
            cursor,
        )

    def observe(self, record: dict[str, Any], profile: Any) -> list[Diagnostic]:
        value = record["value"]
        if record["factor"] != self.model.observation_factor or value["type"] != "categorical":
            return []
        step = self.filt.step(int(value["index"]), z=profile.z[Tier(record["trust"]["tier"])])
        record["surprise_nats"] = min(step.surprise_nats, 1e308)
        record["review_flag"] = step.review_flag
        if step.review_flag:
            return [
                warning(
                    "GC-OBS-013",
                    f"{record['factor']}: surprise "
                    f"{step.surprise_nats:.2f} nats exceeds the review threshold",
                )
            ]
        return []

    def close(self) -> dict[str, Any]:
        state = self.filt.state
        summary: dict[str, Any] = {
            "filter": {
                "t": state.t,
                "log_evidence": state.log_evidence,
                "model_hash": self.model.model_hash,
            }
        }
        if self.path is not None:
            self.session.beliefs = {"filter": state.to_dict()}
            self.session.stream_cursor = {"input": self.cursor}
            self.session.step = state.t
            summary["session"] = {
                "path": str(self.path),
                "cursor": self.cursor,
                "hash": save_session(self.session, self.path),
            }
        return summary
