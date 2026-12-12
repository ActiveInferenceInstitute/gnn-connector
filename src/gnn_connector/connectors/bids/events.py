"""``bids.events``: BIDS task events (``*_events.tsv``) as observation streams (SPEC 23.10, #88).

Input is one events table (``sub-01_task-bandit_events.tsv``) or a raw BIDS
dataset: its ``dataset_description.json`` with ``Options.params["dataset"]``
naming the dataset root. Files and columns are checked against the audited
BIDS 1.11.2 rules (:mod:`.layout`); sidecars are merged by the inheritance
principle; onsets (seconds from the start of the run) become UTC times from
the run's ``acq_time`` in ``*_scans.tsv``, else the declared ``epoch``.

The trial mapping (:mod:`gnn_connector.connectors.trials`, ``--map``) turns
columns into observation and action records, one time step per selected row.
Participants, sessions, tasks and runs are stream keys
(``sub-01/ses-1/task-bandit/run-1``). With a model, every run is filtered
exactly and ``streams.json`` gives its log-likelihood; ``data.subjects`` sums
them per participant. Columns, rows and annotations not mapped are loss.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from gnn_connector.connectors.base import Connector, Options, Source
from gnn_connector.connectors.bids import layout
from gnn_connector.connectors.bids.layout import BidsError, Entities, EventsFile
from gnn_connector.connectors.trials import (
    Context,
    MappingError,
    Row,
    StreamResult,
    build_mapping,
    ingest_stream,
    model_for,
    model_labels,
)
from gnn_connector.core.diagnostics import Diagnostic, Span, error, warning
from gnn_connector.core.hashing import canonical_json, pretty_json
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import Artifact, OperationResult
from gnn_connector.core.time import Clock, TimeError, normalize
from gnn_connector.runtime.streams import ObservationStream
from gnn_connector.trust.filter import FilterError
from gnn_connector.trust.tiers import TrustError, load_profile

DEFAULT_EPOCH = "1970-01-01T00:00:00Z"
CODE = "GC-BIDS"


def _fail(reason: str, file: str | None = None, code: str = "GC-BIDS-001") -> OperationResult:
    return OperationResult.failed(
        "ingest", "bids.events", reason, [error(code, reason, span=Span(file=file))]
    )


def _inputs(src: Source, params: Mapping[str, Any]) -> tuple[list[EventsFile], dict[str, Any]]:
    """The events files to read and the dataset description (``{}`` for a single file)."""
    if src.name == "dataset_description.json":
        root = params.get("dataset")
        if root is None:
            raise BidsError("a dataset_description.json needs the dataset root (param dataset)")
        dataset = layout.scan(Path(root))
        if canonical_json(dataset.description) != canonical_json(
            layout.dataset_description(src.data)
        ):
            raise BidsError("the dataset_description.json given is not the dataset's own")
        return dataset.files, {
            "description": dataset.description,
            "ignored": dataset.ignored,
        }
    entities = layout.parse_name(src.name, extension=".tsv")
    sidecar = params.get("sidecar") or {}
    if not isinstance(sidecar, Mapping):
        raise BidsError("sidecar: the events.json object")
    return [EventsFile(src.name, entities, src.data, dict(sidecar))], {}


def _declared(sidecar: Mapping[str, Any]) -> tuple[dict[str, list[str]], dict[str, str]]:
    """Column -> ``Levels`` keys (in order) and column -> ``Units`` from a merged sidecar."""
    levels: dict[str, list[str]] = {}
    units: dict[str, str] = {}
    for column, spec in sidecar.items():
        if not isinstance(spec, Mapping):
            continue
        if isinstance(spec.get("Levels"), Mapping) and spec["Levels"]:
            levels[str(column)] = [str(k) for k in spec["Levels"]]
        if isinstance(spec.get("Units"), str):
            units[str(column)] = str(spec["Units"])
    return levels, units


def _has_hed(events: EventsFile, columns: list[str]) -> bool:
    return "HED" in columns or any(
        isinstance(spec, Mapping) and "HED" in spec for spec in events.sidecar.values()
    )


class BidsEventsConnector(Connector):
    def ingest(self, src: Source, opts: Options | None = None) -> OperationResult:
        params = dict(opts.params) if opts else {}
        try:
            profile = load_profile(params.get("trust_profile", "task_events"))
        except (TrustError, OSError) as exc:
            return OperationResult.failed("ingest", self.id, f"trust profile: {exc}")
        try:
            files, dataset = _inputs(src, params)
        except BidsError as exc:
            return _fail(str(exc), src.name)
        if params.get("observation_map") is None:
            return _fail("needs a trial mapping (observation_map, CLI --map)", code="GC-BIDS-003")
        graph = params.get("model_cir")
        labels = model_labels(graph)
        loss = LossReport(self.id, "ingest", self.claimed_level("ingest"))
        diagnostics: list[Diagnostic] = []
        results: list[StreamResult] = []
        unmapped: set[str] = set()
        hed: list[str] = []
        onset_missing = 0
        mapping_hashes: dict[str, str] = {}
        model = None
        action: str | None = None
        for events in files:
            try:
                table = layout.read_tsv(events.data, events.path)
                declared_levels, column_units = _declared(events.sidecar)
                mapping = build_mapping(
                    params["observation_map"],
                    table.columns,
                    labels=labels,
                    declared_levels=declared_levels,
                )
            except BidsError as exc:
                return _fail(str(exc), events.path)
            except MappingError as exc:
                return _fail(str(exc), events.path, "GC-BIDS-003")
            if model is None and graph is not None:
                try:  # the mapping names the same factors for every file
                    model, action = model_for(
                        graph, params.get("factor"), [c.factor for c in mapping.columns]
                    )
                except FilterError as exc:
                    return OperationResult.unsupported("ingest", self.id, f"model: {exc}")
            mapping_hashes[events.path] = mapping.hash
            try:
                clock = _clock(events, params)
            except TimeError as exc:
                return _fail(f"{events.path}: time: {exc}", events.path)
            rows: list[Row] = []
            for number, record in enumerate(table.records(), start=2):
                onset = layout.number(record.get("onset"), f"{events.path}:{number}: onset")
                if onset is None:
                    onset_missing += 1
                    diagnostics.append(
                        warning(
                            "GC-BIDS-004",
                            f"{events.path}:{number}: onset is n/a; the row has no time",
                            span=Span(file=events.path, line=number),
                        )
                    )
                    continue
                rows.append(Row(number, normalize(onset, clock), record))
            ctx = Context(
                connector=self.id,
                code=CODE,
                profile=profile,
                mapping_table=str(params.get("trust_mapping", "task_events")),
                native_trust=str(params.get("native_trust", "task_software")),
                signed=bool(params.get("signed", False)),
                model=model,
                action_factor=action,
                column_units=column_units,
            )
            try:
                stream = ingest_stream(rows, events.entities.stream, events.path, mapping, ctx)
            except TrustError as exc:
                return OperationResult.failed("ingest", self.id, f"trust: {exc}")
            stream.summary.update(
                subject=events.entities.subject,
                epoch=clock.epoch,
                **({"sidecars": events.sidecars} if events.sidecars else {}),
            )
            results.append(stream)
            diagnostics.extend(stream.diagnostics)
            used = {c.column for c in mapping.columns} | {"onset"}
            if mapping.selector is not None:
                used.add(mapping.selector[0])
            unmapped.update(c for c in table.columns if c not in used and c != "HED")
            if _has_hed(events, table.columns):
                hed.append(events.path)
        self._loss(loss, results, unmapped, hed, onset_missing, dataset)
        records = [r for s in results for r in s.records]
        written = 0
        if params.get("stream"):
            sink = ObservationStream(Path(params["stream"]))
            written = sum(1 for r in records if sink.append(r))
        summaries = [s.summary for s in results]
        for summary in summaries:
            if summary.get("conforming") is False:
                diagnostics.append(
                    warning("GC-BIDS-010", f"run {summary['stream']} deviates from the model")
                )
        data: dict[str, Any] = {
            "records": len(records),
            "written": written,
            "streams": len(summaries),
            "bids_schema": {"bids_version": layout.BIDS_VERSION, "schema": layout.SCHEMA_VERSION},
            "mapping_hash": sorted(set(mapping_hashes.values())),
            "trust_profile": profile.name,
            "trust_profile_hash": profile.hash,
        }
        if dataset:
            data["dataset"] = {
                "name": dataset["description"]["Name"],
                "bids_version": dataset["description"]["BIDSVersion"],
                "events_files": len(files),
            }
        strategies = {f: s.record() for r in results for f, s in r.used.items()}
        if strategies:
            data["discretization"] = dict(sorted(strategies.items()))
        conversions = [c for r in results for c in r.conversions]
        if conversions:
            data["conversions"] = conversions
        if model is not None:
            data["model_hash"] = model.model_hash
            data["subjects"] = _subjects(summaries)
        body = b"".join(canonical_json(r) + b"\n" for r in records)
        return OperationResult(
            "ingest",
            self.id,
            Outcome.OK,
            diagnostics=diagnostics,
            inputs=[src.ref()],
            loss=loss,
            artifacts=[
                Artifact("observations.jsonl", "application/x-ndjson", body),
                Artifact("streams.json", "application/json", pretty_json(summaries)),
            ],
            data=data,
        ).settle()

    def _loss(
        self,
        loss: LossReport,
        results: list[StreamResult],
        unmapped: set[str],
        hed: list[str],
        onset_missing: int,
        dataset: dict[str, Any],
    ) -> None:
        if unmapped:
            loss.add(
                LossItem(
                    "LOSS-BIDS-COLUMN-UNMAPPED",
                    LossSeverity.INFO,
                    f"{len(unmapped)} column(s) not in the trial mapping",
                    scope=",".join(sorted(unmapped)),
                )
            )
        skipped = sum(r.skipped for r in results)
        if skipped:
            loss.add(
                LossItem(
                    "LOSS-BIDS-ROWS-NOT-TRIALS",
                    LossSeverity.INFO,
                    f"{skipped} row(s) not selected as trials by observation_map.trials",
                )
            )
        if onset_missing:
            loss.add(
                LossItem(
                    "LOSS-BIDS-ONSET-MISSING",
                    LossSeverity.WARN,
                    f"{onset_missing} row(s) with an n/a onset have no time and were skipped",
                )
            )
        missing: dict[str, int] = {}
        for result in results:
            for column, count in result.missing.items():
                missing[column] = missing.get(column, 0) + count
        if missing:
            loss.add(
                LossItem(
                    "LOSS-BIDS-MISSING-VALUE",
                    LossSeverity.INFO,
                    f"{sum(missing.values())} n/a cell(s) in mapped columns give no record",
                    scope=",".join(sorted(missing)),
                )
            )
        unknown = sum(len(r.summary.get("unknown", [])) for r in results) or sum(
            1 for r in results for d in r.diagnostics if d.code == "GC-BIDS-005"
        )
        if unknown:
            loss.add(
                LossItem(
                    "LOSS-BIDS-UNKNOWN-VALUE",
                    LossSeverity.WARN,
                    f"{unknown} cell(s) outside the mapped levels give no record",
                )
            )
        binned = sorted({f for r in results for f in r.used})
        if binned:
            loss.add(
                LossItem(
                    "LOSS-BIDS-DISCRETIZED",
                    LossSeverity.INFO,
                    "numeric columns binned; magnitudes stay on each record's raw block",
                    scope=",".join(binned),
                )
            )
        if hed:
            loss.add(
                LossItem(
                    "LOSS-BIDS-HED",
                    LossSeverity.INFO,
                    "HED annotations are not read by bids.events",
                    scope=",".join(sorted(hed)),
                    recoverable_via="hed.tags",
                )
            )
        if dataset.get("ignored"):
            loss.add(
                LossItem(
                    "LOSS-BIDS-OTHER-FILES",
                    LossSeverity.INFO,
                    f"{len(dataset['ignored'])} dataset file(s) other than events tables not read",
                )
            )


def _clock(events: EventsFile, params: Mapping[str, Any]) -> Clock:
    if events.acq_time is not None:
        return Clock(kind="simulation", epoch=normalize(events.acq_time).utc, source="instrument")
    return Clock(kind="simulation", epoch=str(params.get("epoch", DEFAULT_EPOCH)))


def _subjects(summaries: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for summary in summaries:
        entry = out.setdefault(
            summary["subject"], {"log_likelihood": 0.0, "runs": 0, "trials": 0, "flagged": 0}
        )
        entry["log_likelihood"] += summary["log_likelihood"]
        entry["runs"] += 1
        entry["trials"] += summary["trials"]
        entry["flagged"] += len(summary["flagged"])
    for entry in out.values():
        entry["log_likelihood"] = round(entry["log_likelihood"], 9)
    return dict(sorted(out.items()))


__all__ = ["BidsEventsConnector", "Entities"]
