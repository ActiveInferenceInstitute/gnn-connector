"""``bpmn.engine.history``: exported process-engine history as observation streams (SPEC 22.7).

A process engine records every activity instance it ran. Exported to a file,
that history is an event log keyed by process instance; this connector reads
it and filters every instance against the process's model exactly as
``xes.log`` filters a trace (:mod:`gnn_connector.connectors.eventstream`).

Files (live API reads are out of scope: they would be an S1 connector):

* Camunda 7 REST ``GET /history/activity-instance``: a JSON array of
  ``HistoricActivityInstanceDto`` (``activityId``, ``activityName``,
  ``activityType``, ``processInstanceId``, ``startTime``, ``endTime``,
  ``durationInMillis``, ``canceled``, ...), dates as
  ``yyyy-MM-dd'T'HH:mm:ss.SSSZ`` (``+0100``);
* Flowable REST ``GET /history/historic-activity-instances``: ``{"data":
  [...], "total": ...}`` of ``HistoricActivityInstanceResponse`` (the same
  field names without ``canceled``), dates as ISO instants;
* CSV with a header row: the REST field names, or the columns of the
  ``ACT_HI_ACTINST`` table (``ID_``, ``PROC_INST_ID_``, ``ACT_ID_``,
  ``ACT_NAME_``, ``ACT_TYPE_``, ``START_TIME_``, ``END_TIME_``, ``DURATION_``,
  ``ACT_INST_STATE_``, ``SEQUENCE_COUNTER_``), as a database export writes it.

Only completed activity instances are observations (an ``endTime``, not
canceled), at their end time and in end-time order. With a model from
``bpmn.process``, the BPMN element ids match its CIR (``bpmn:<id>`` nodes):
an element the model observes gives the observation, an element it treats as
silent (events, gateways) is skipped, an element it does not know is
unknown. Without a model, ``observation_labels`` match the activity names and
gateways and start, intermediate and end events are silent.
"""

from __future__ import annotations

import csv
import io
import json
from dataclasses import dataclass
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
)
from gnn_connector.core.fidelity import Level
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.results import OperationResult
from gnn_connector.core.time import TimeError, normalize

MAX_RECORDS = 1_000_000  # GC-PRF-001
COLUMNS = {  # ACT_HI_ACTINST -> REST field names
    "ID_": "id",
    "PARENT_ACT_INST_ID_": "parentActivityInstanceId",
    "PROC_DEF_KEY_": "processDefinitionKey",
    "PROC_DEF_ID_": "processDefinitionId",
    "ROOT_PROC_INST_ID_": "rootProcessInstanceId",
    "PROC_INST_ID_": "processInstanceId",
    "EXECUTION_ID_": "executionId",
    "ACT_ID_": "activityId",
    "TASK_ID_": "taskId",
    "CALL_PROC_INST_ID_": "calledProcessInstanceId",
    "CALL_CASE_INST_ID_": "calledCaseInstanceId",
    "ACT_NAME_": "activityName",
    "ACT_TYPE_": "activityType",
    "ASSIGNEE_": "assignee",
    "START_TIME_": "startTime",
    "END_TIME_": "endTime",
    "DURATION_": "durationInMillis",
    "ACT_INST_STATE_": "activityInstanceState",
    "SEQUENCE_COUNTER_": "sequenceCounter",
    "TENANT_ID_": "tenantId",
    "REMOVAL_TIME_": "removalTime",
}
CANCELED_STATE = "2"  # Camunda ActivityInstanceState.CANCELED
REQUIRED = ("activityId", "processInstanceId", "startTime")
KEPT = ("id", "activityId", "activityType", "processDefinitionId")


class HistoryError(ValueError):
    pass


def silent_type(kind: str) -> bool:
    """Gateways, start, intermediate, boundary and end events (Camunda ``ActivityTypes``)."""
    lowered = kind.lower()
    return (
        lowered.endswith("gateway")
        or "startevent" in lowered
        or "endevent" in lowered
        or lowered.startswith(("intermediate", "boundary"))
        or lowered in ("multiinstancebody", "compensationboundarycatch", "cancelboundarycatch")
    )


def read_history(data: bytes, form: str | None) -> tuple[str, list[dict[str, Any]]]:
    """(format, records with REST field names); raises HistoryError."""
    text = data.decode("utf-8-sig", errors="strict") if data else ""
    stripped = text.lstrip()
    form = form or ("json" if stripped[:1] in ("[", "{") else "csv")
    if form == "json":
        try:
            doc = json.loads(text)
        except ValueError as exc:
            raise HistoryError(f"malformed JSON: {str(exc)[:200]}") from None
        if isinstance(doc, dict) and isinstance(doc.get("data"), list):
            records, form = doc["data"], "flowable-json"
        elif isinstance(doc, list):
            records, form = doc, "camunda-json"
        else:
            raise HistoryError("JSON history is a list of activity instances or {data: [...]}")
    elif form == "csv":
        reader = csv.DictReader(io.StringIO(text, newline=""))
        records = []
        try:
            if not reader.fieldnames:
                raise HistoryError("empty CSV")
            for row in reader:
                if len(records) >= MAX_RECORDS:
                    break
                records.append(
                    {COLUMNS.get(str(k), str(k)): (v if v != "" else None) for k, v in row.items()}
                )
        except csv.Error as exc:
            raise HistoryError(f"malformed CSV: {exc}") from None
    else:
        raise HistoryError(f"unknown history format {form!r} (json, csv)")
    if len(records) >= MAX_RECORDS:
        raise HistoryError(f"{MAX_RECORDS} or more activity instances (GC-PRF-001)")
    for number, record in enumerate(records):
        if not isinstance(record, dict):
            raise HistoryError(f"record {number} is not an object")
        missing = [k for k in REQUIRED if not record.get(k)]
        if missing:
            raise HistoryError(f"record {number} lacks {', '.join(missing)}")
    return form, records


@dataclass
class _Entry:
    record: dict[str, Any]
    order: tuple[float, float, int, int]


class BpmnEngineHistoryConnector(Connector):
    """Implements the directions declared in ``bpmn.engine.history.yaml``."""

    def ingest(self, src: Source, opts: Options | None = None) -> OperationResult:
        params = dict(opts.params) if opts else {}
        settings = settings_or_failure(self.id, "GC-ENGINE", params)
        if isinstance(settings, OperationResult):
            return settings
        try:
            form, records = read_history(src.data, params.get("format"))
        except (HistoryError, UnicodeDecodeError) as exc:
            return OperationResult.failed("ingest", self.id, str(exc))
        chosen = model_track(self.id, params, "activity")
        if isinstance(chosen, OperationResult):
            return chosen
        names = self._element_names(params.get("model_cir"))
        counts = {"unfinished": 0, "canceled": 0, "silent": 0}
        instances: dict[str, list[_Entry]] = {}
        for number, record in enumerate(records):
            if not record.get("endTime"):
                counts["unfinished"] += 1
                continue
            canceled = (
                record.get("canceled") in (True, "true")
                or str(record.get("activityInstanceState", "")) == CANCELED_STATE
            )
            if canceled:
                counts["canceled"] += 1
                continue
            if self._silent(record, chosen, names):
                counts["silent"] += 1
                continue
            order = (
                self._seconds(record.get("endTime"), settings),
                self._seconds(record.get("startTime"), settings),
                int(record.get("sequenceCounter") or 0),
                number,
            )
            instances.setdefault(str(record["processInstanceId"]), []).append(_Entry(record, order))
        streams = [
            Stream(
                instance,
                [
                    self._event(e.record, chosen, names, settings)
                    for e in sorted(entries, key=lambda e: e.order)
                ],
                chosen,
                f"engine:{instance}",
                {"process_definition": entries[0].record.get("processDefinitionId")},
            )
            for instance, entries in sorted(instances.items())
        ]
        filtered = filter_streams(settings, streams, src.name)
        return ingest_result(
            settings,
            filtered,
            [src.ref()],
            {"format": form, "activity_instances": len(records), **counts},
            self._loss(counts),
        )

    @staticmethod
    def _element_names(model: CIRGraph | None) -> dict[str, str | None]:
        """BPMN element id -> name, from a ``bpmn.process`` CIR (``bpmn:<id>`` nodes)."""
        if model is None:
            return {}
        return {
            str(n.get("bpmn_id")): n.get("name")
            for n in model.nodes.values()
            if n.get("bpmn_id") is not None
        }

    @staticmethod
    def _activity(record: dict[str, Any], names: dict[str, str | None]) -> str:
        element = str(record["activityId"])
        if names.get(element):
            return str(names[element])
        return str(record.get("activityName") or element)

    def _silent(self, record: dict[str, Any], track: Track, names: dict[str, str | None]) -> bool:
        activity = self._activity(record, names)
        if activity in track.labels:
            return False
        if names:  # the model knows the element but does not observe it
            return str(record["activityId"]) in names
        return silent_type(str(record.get("activityType") or ""))

    @staticmethod
    def _seconds(stamp: Any, settings: Settings) -> float:
        try:
            return normalize(str(stamp), settings.clock).seconds if stamp else float("inf")
        except TimeError:
            return float("inf")

    def _event(
        self,
        record: dict[str, Any],
        track: Track,
        names: dict[str, str | None],
        settings: Settings,
    ) -> Event:
        content = {k: record.get(k) for k in sorted(record) if record.get(k) is not None}
        raw: dict[str, Any] = {k: record[k] for k in KEPT if record.get(k) is not None}
        try:
            start = normalize(str(record["startTime"]), settings.clock).seconds
            end = normalize(str(record["endTime"]), settings.clock).seconds
            raw["duration_s"] = round(end - start, 6)
        except TimeError:
            pass
        return Event(self._activity(record, names), str(record["endTime"]), content, raw)

    def _loss(self, counts: dict[str, int]) -> LossReport:
        loss = LossReport(self.id, "ingest", self.manifest.fidelity("ingest") or Level.L1)
        loss.add(
            LossItem(
                "LOSS-ENGINE-ATTRIBUTES",
                LossSeverity.INFO,
                "assignees, task, execution and tenant ids and durations are kept in the raw "
                "records, not modeled",
            )
        )
        if counts["silent"]:
            loss.add(
                LossItem(
                    "LOSS-ENGINE-SILENT",
                    LossSeverity.INFO,
                    f"{counts['silent']} activity instance(s) of elements the model does not "
                    "observe (events, gateways)",
                )
            )
        if counts["unfinished"]:
            loss.add(
                LossItem(
                    "LOSS-ENGINE-UNFINISHED",
                    LossSeverity.INFO,
                    f"{counts['unfinished']} running activity instance(s) (no endTime) skipped",
                )
            )
        if counts["canceled"]:
            loss.add(
                LossItem(
                    "LOSS-ENGINE-CANCELED",
                    LossSeverity.WARN,
                    f"{counts['canceled']} canceled activity instance(s) are not observations",
                )
            )
        return loss
