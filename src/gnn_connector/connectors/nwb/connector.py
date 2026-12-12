"""``nwb.ingest``: NWB trials and behavioural time series as observations (SPEC 23.10, #89).

NWB 2 files are HDF5: they are read only by PyNWB 4.2.0 in the pinned ``nwb``
tool environment, in a lease (:mod:`.child`, ``runtime/tools.py``); the parent
never imports h5py or pynwb. The child returns the trials table, the requested
one-dimensional time series (at most ``max_samples`` values each) and an
inventory of everything else; files with HDF5 external links are refused.

* Trials: the trial mapping of ``bids.events`` (:mod:`gnn_connector.connectors.trials`,
  ``observation_map``) turns columns into observation and action records, one
  time step per trial, times from ``start_time`` after ``session_start_time``;
  with a model the session is filtered exactly (log-likelihood per session).
* Time series (``timeseries``: ``{path: {factor, discretize, units}}``): each
  sample (``data * conversion + offset``, in the series' unit) is binned by a
  :mod:`gnn_connector.core.discretize` declaration and timed from the
  session start; ``time_steps`` (a :mod:`gnn_connector.core.time` scheme)
  numbers the steps.

Raw signals beyond the selection are never read.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from gnn_connector.connectors.base import Connector, Options, Source
from gnn_connector.connectors.trials import (
    Context,
    MappingError,
    Row,
    build_mapping,
    ingest_stream,
    model_for,
    model_labels,
)
from gnn_connector.core import units
from gnn_connector.core.diagnostics import Span, error, warning
from gnn_connector.core.discretize import DiscretizationError, Strategy, from_declaration
from gnn_connector.core.hashing import canonical_json, pretty_json, sha256_bytes
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import Artifact, OperationResult
from gnn_connector.core.schemas import schema_errors
from gnn_connector.core.time import Clock, TimeError, normalize, scheme_from_dict, scheme_hash
from gnn_connector.runtime import tools
from gnn_connector.runtime.streams import ObservationStream, record_id
from gnn_connector.trust.filter import FilterError
from gnn_connector.trust.tiers import TrustError, assign_tier, load_profile

SCHEMA = "gnn-connector/nwb-tool/v1"
CHILD = Path(__file__).with_name("child.py")
DATA_NAME = "data.nwb"
DEFAULT_MAX_SAMPLES = 100_000
CODE = "GC-NWB"
# NWB writes SI unit names in TimeSeries.unit; the ones the registry knows by another code
UNIT_ALIASES = {"meters": "m", "seconds": "s", "volts": "V", "degrees": "deg"}
REGISTRY = units.REGISTRY.with_aliases("nwb", UNIT_ALIASES)


def run_child(
    request: Mapping[str, Any], data: bytes
) -> tuple[Outcome, dict[str, Any] | None, str, dict[str, Any] | None]:
    """(outcome, document, problem, tool record) of one child run."""
    inputs = {
        "child.py": CHILD.read_bytes(),
        DATA_NAME: data,
        "request.json": canonical_json(request),
    }
    run = tools.run("nwb", ["-I", "child.py", "request.json"], inputs=inputs)
    if run.outcome is Outcome.UNAVAILABLE:
        return Outcome.UNAVAILABLE, None, run.problem() or "nwb tool unavailable", None
    record = tools.tool_record("nwb", run.location) if run.location is not None else None
    if not run.ran or run.exit_code != 0:
        tail = " ".join(run.stderr.strip().splitlines()[-3:])
        problem = run.problem() or f"nwb reader exited {run.exit_code}: {tail}"
        return Outcome.FAILED, None, problem, record
    try:
        document = json.loads(run.stdout)
    except ValueError:
        document = None
    if not isinstance(document, dict) or document.get("schema") != SCHEMA:
        return Outcome.FAILED, None, f"the nwb reader printed no {SCHEMA} document", record
    return Outcome.OK, document, "", record


class _Series:
    def __init__(self, path: str, spec: Mapping[str, Any]) -> None:
        self.path = path
        if not isinstance(spec, Mapping) or not isinstance(spec.get("factor"), str):
            raise MappingError(f"timeseries.{path}: needs a factor")
        self.factor = str(spec["factor"])
        if spec.get("discretize") is None:
            raise MappingError(f"timeseries.{path}: discretize is required")
        try:
            self.strategy: Strategy = from_declaration(spec["discretize"])
        except DiscretizationError as exc:
            raise MappingError(f"timeseries.{path}: {exc}") from exc
        self.units = spec.get("units")


class NwbIngestConnector(Connector):
    def ingest(self, src: Source, opts: Options | None = None) -> OperationResult:
        params = dict(opts.params) if opts else {}
        try:
            profile = load_profile(params.get("trust_profile", "task_events"))
        except (TrustError, OSError) as exc:
            return OperationResult.failed("ingest", self.id, f"trust profile: {exc}")
        try:
            series_specs = [_Series(str(p), s) for p, s in (params.get("timeseries") or {}).items()]
            scheme = scheme_from_dict(params["time_steps"]) if params.get("time_steps") else None
        except (MappingError, TimeError, KeyError, TypeError, ValueError) as exc:
            return self._fail(src, str(exc), "GC-NWB-003")
        if params.get("observation_map") is None and not series_specs:
            return self._fail(src, "needs observation_map (trials) or timeseries", "GC-NWB-003")
        request = {
            "file": DATA_NAME,
            "series": sorted(s.path for s in series_specs),
            "max_samples": int(params.get("max_samples", DEFAULT_MAX_SAMPLES)),
        }
        status, document, problem, record = run_child(request, src.data)
        if status is Outcome.UNAVAILABLE:
            return OperationResult.unavailable("ingest", self.id, problem)
        if document is None or document.get("read_error"):
            reason = problem or f"pynwb could not read the file: {(document or {})['read_error']}"
            result = self._fail(src, reason)
            result.tools.extend([record] if record else [])
            return result
        info = document.get("file") or {}
        try:
            epoch = normalize(str(info["session_start_time"])).utc
        except (KeyError, TimeError) as exc:
            return self._fail(src, f"session_start_time: {exc}")
        clock = Clock(kind="simulation", epoch=epoch, source="instrument")
        stream = f"sub-{info.get('subject_id') or 'unknown'}/{info.get('identifier')}"
        loss = LossReport(self.id, "ingest", self.claimed_level("ingest"))
        diagnostics = []
        records: list[dict[str, Any]] = []
        summaries: list[dict[str, Any]] = []
        data: dict[str, Any] = {
            "nwb": {k: info.get(k) for k in ("nwb_version", "identifier", "subject_id")},
            "session_start_time": epoch,
            "trust_profile": profile.name,
            "trust_profile_hash": profile.hash,
        }
        if params.get("observation_map") is not None:
            trials = document.get("trials")
            if trials is None:
                return self._fail(src, "the file has no trials table", "GC-NWB-003")
            try:
                outcome = self._trials(trials, params, profile, clock, stream, src, loss)
            except MappingError as exc:
                return self._fail(src, str(exc), "GC-NWB-003")
            except FilterError as exc:
                return OperationResult.unsupported("ingest", self.id, f"model: {exc}")
            except TrustError as exc:
                return self._fail(src, f"trust: {exc}", "GC-NWB-003")
            records.extend(outcome.records)
            diagnostics.extend(outcome.diagnostics)
            summaries.append(outcome.summary)
            if outcome.used:
                data["discretization"] = {f: s.record() for f, s in sorted(outcome.used.items())}
            if "log_likelihood" in outcome.summary:
                data["log_likelihood"] = outcome.summary["log_likelihood"]
        try:
            series_records, notes = self._series(
                document.get("series") or {},
                series_specs,
                clock,
                scheme,
                stream,
                params,
                profile,
                loss,
            )
        except (units.UnitError, TimeError, TrustError, DiscretizationError) as exc:
            return self._fail(src, str(exc), "GC-NWB-003")
        records.extend(series_records)
        diagnostics.extend(notes)
        inventory = document.get("inventory") or {}
        if inventory:
            loss.add(
                LossItem(
                    "LOSS-NWB-NOT-SELECTED",
                    LossSeverity.INFO,
                    f"{len(inventory)} NWB object(s) not selected are not read",
                    scope=",".join(sorted(inventory)),
                )
            )
        if scheme is not None:
            data["time_steps"] = {"declaration": scheme.declaration(), "hash": scheme_hash(scheme)}
        written = 0
        if params.get("stream"):
            sink = ObservationStream(Path(params["stream"]))
            written = sum(1 for r in records if sink.append(r))
        body = b"".join(canonical_json(r) + b"\n" for r in records)
        return OperationResult(
            "ingest",
            self.id,
            Outcome.OK,
            diagnostics=diagnostics,
            loss=loss,
            inputs=[src.ref()],
            tools=[record] if record else [],
            artifacts=[
                Artifact("observations.jsonl", "application/x-ndjson", body),
                Artifact("streams.json", "application/json", pretty_json(summaries)),
            ],
            data={**data, "records": len(records), "written": written},
        ).settle()

    def _fail(self, src: Source, reason: str, code: str = "GC-NWB-001") -> OperationResult:
        return OperationResult.failed(
            "ingest", self.id, reason, [error(code, reason, span=Span(src.name))]
        )

    def _trials(
        self,
        trials: Mapping[str, Any],
        params: Mapping[str, Any],
        profile: Any,
        clock: Clock,
        stream: str,
        src: Source,
        loss: LossReport,
    ) -> Any:
        columns = [str(c) for c in trials.get("columns") or []]
        graph = params.get("model_cir")
        mapping = build_mapping(params["observation_map"], columns, labels=model_labels(graph))
        model, action = model_for(graph, params.get("factor"), [c.factor for c in mapping.columns])
        rows = []
        for number, values in enumerate(trials.get("rows") or []):
            row = dict(zip(columns, values, strict=False))
            start = row.get("start_time")
            if not isinstance(start, (int, float)) or isinstance(start, bool):
                raise MappingError(f"trial {number}: start_time is not a number")
            rows.append(Row(number, normalize(float(start), clock), row))
        ctx = Context(
            connector=self.id,
            code=CODE,
            profile=profile,
            mapping_table=str(params.get("trust_mapping", "task_events")),
            native_trust=str(params.get("native_trust", "task_software")),
            signed=bool(params.get("signed", False)),
            model=model,
            action_factor=action,
        )
        outcome = ingest_stream(rows, stream, src.name, mapping, ctx)
        used = {c.column for c in mapping.columns} | {"start_time"}
        if mapping.selector is not None:
            used.add(mapping.selector[0])
        unmapped = sorted(c for c in columns if c not in used)
        if unmapped:
            loss.add(
                LossItem(
                    "LOSS-NWB-TRIAL-COLUMN-UNMAPPED",
                    LossSeverity.INFO,
                    f"{len(unmapped)} trial column(s) not in the mapping",
                    scope=",".join(unmapped),
                )
            )
        if outcome.skipped:
            loss.add(
                LossItem(
                    "LOSS-NWB-ROWS-NOT-TRIALS",
                    LossSeverity.INFO,
                    f"{outcome.skipped} trial(s) not selected by observation_map.trials",
                )
            )
        if outcome.missing:
            loss.add(
                LossItem(
                    "LOSS-NWB-MISSING-VALUE",
                    LossSeverity.INFO,
                    "empty cells in mapped columns give no record",
                    scope=",".join(sorted(outcome.missing)),
                )
            )
        if any(d.code == "GC-NWB-005" for d in outcome.diagnostics):
            loss.add(
                LossItem(
                    "LOSS-NWB-UNKNOWN-VALUE",
                    LossSeverity.WARN,
                    "cells outside the mapped levels give no record",
                )
            )
        return outcome

    def _series(
        self,
        found: Mapping[str, Any],
        specs: list[_Series],
        clock: Clock,
        scheme: Any,
        stream: str,
        params: Mapping[str, Any],
        profile: Any,
        loss: LossReport,
    ) -> tuple[list[dict[str, Any]], list[Any]]:
        records: list[dict[str, Any]] = []
        notes = []
        signed = bool(params.get("signed", False))
        assignment = assign_tier(
            str(params.get("native_trust", "task_software")),
            str(params.get("trust_mapping", "task_events")),
            profile,
            signed=signed,
        )
        trust: dict[str, Any] = {"tier": assignment.tier.value, "signed": signed, "basis": []}
        if assignment.capped_from is not None:
            trust["capped_from"] = assignment.capped_from.value
        for spec in specs:
            entry = found.get(spec.path) or {"error": "not returned"}
            if "error" in entry:
                code = "LOSS-NWB-MULTIDIMENSIONAL" if "dimensional" in entry["error"] else None
                if code:
                    loss.add(LossItem(code, LossSeverity.WARN, entry["error"], scope=spec.path))
                notes.append(warning("GC-NWB-004", f"{spec.path}: {entry['error']}"))
                continue
            values = entry.get("data") or []
            if int(entry.get("samples", 0)) > len(values):
                loss.add(
                    LossItem(
                        "LOSS-NWB-SAMPLES-CAPPED",
                        LossSeverity.WARN,
                        f"{spec.path}: {entry['samples'] - len(values)} sample(s) past "
                        "max_samples not read",
                        scope=spec.path,
                    )
                )
            times = entry.get("timestamps") or [
                float(entry.get("starting_time", 0.0)) + k / float(entry["rate"])
                for k in range(len(values))
            ]
            instants = [normalize(float(t), clock) for t in times]
            steps = scheme.steps(instants) if scheme is not None else None
            unit = str(entry.get("unit") or "")
            for k, (value, instant) in enumerate(zip(values, instants, strict=False)):
                if value is None:
                    continue
                magnitude = float(value) * float(entry.get("conversion", 1.0)) + float(
                    entry.get("offset", 0.0)
                )
                raw: dict[str, Any] = {"magnitude": magnitude, "units": unit, "series": spec.path}
                binned_value = magnitude
                if spec.units and unit != spec.units:
                    conversion = REGISTRY.convert(magnitude, unit, str(spec.units))
                    raw["conversion"] = conversion.to_dict()
                    binned_value = conversion.value_out
                binned = spec.strategy.apply(binned_value)
                raw_hash = sha256_bytes(canonical_json({"series": spec.path, "k": k, "v": value}))
                raw["hash"] = raw_hash
                record: dict[str, Any] = {
                    "obs_version": "0.1",
                    "record_id": record_id(raw_hash, instant.utc, stream),
                    "time": instant.utc,
                    "time_source": "instrument",
                    "factor": spec.factor,
                    "value": {"type": "categorical", "index": binned.index},
                    "raw": raw,
                    "trust": dict(trust),
                    "source": stream,
                    "provenance_ref": f"gc:entity:{raw_hash.split(':', 1)[1]}",
                    "connector": self.id,
                }
                if binned.probabilities is not None:
                    record["value"]["probabilities"] = list(binned.probabilities)
                if steps is not None:
                    record["time_step"] = steps[k]
                problems = schema_errors("observation", record)
                if problems:
                    raise TimeError("; ".join(problems))  # a bug, not an input problem
                records.append(record)
            loss.add(
                LossItem(
                    "LOSS-NWB-DISCRETIZED",
                    LossSeverity.INFO,
                    "time-series samples binned; magnitudes stay on each record's raw block",
                    scope=spec.path,
                )
            )
        return records, notes
