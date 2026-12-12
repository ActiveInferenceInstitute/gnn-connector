"""``bpl.trace``: ingest ``bplc simulate`` traces as observations (SPEC 21.4 ingest, B2 start).

A trace (``bplc simulate --trace``; shape in the catalog's ``trace`` block) has
one entry per executed primitive with a ``details`` mapping such as
``{"destination": "plate_1/B1", "volume_dispensed": 20.0}``. Each
``observation_trace_map`` entry of the ``BPLBinding`` names a ``factor``, a
details ``field``, optionally a ``container`` (``plate:well``), the
``discretize`` edges and ``units``; matching step values become readings that
the generic observation pipeline (``observation.jsonl``) turns into records
with trust tiers, streams, sessions and surprise flags.

Trust. BPL traces carry no trust tier (audit): simulator state is compiler
declared, so every reading is ``Declared`` (BPL ``TrustSource.COMPILER``) and the
profile's ``bpl`` mapping assigns its tier. BPL's own context rule (catalog
``trust.minimum_by_context``) is applied first: a reading of a property for
which the binding's compliance context requires more than ``Declared`` (GLP:
volume, concentration, cell count; GMP: everything) is refused.

``Options.params``: ``binding`` (section text or mapping) or ``model_cir`` with
a ``BPLBinding`` section, or ``observation_trace_map`` directly;
``trace_timezone`` (``UTC`` default, as ``bpl.protocol`` runs ``bplc`` with
``TZ=UTC``; or ``+HH:MM``); and the ``observation.jsonl`` parameters
``trust_profile``, ``stream``, ``session``, ``predictive``.
"""

from __future__ import annotations

import json
import re
from datetime import timezone
from typing import Any

from gnn_connector.cir.graph import CIRGraph
from gnn_connector.connectors.base import Connector, InputError, Options, Source
from gnn_connector.connectors.bpl.binding import SECTION, parse_binding
from gnn_connector.connectors.bpl.catalog import load_catalog
from gnn_connector.connectors.observation import ObservationJsonlConnector
from gnn_connector.core.admission import Compliance
from gnn_connector.core.diagnostics import Diagnostic, error, warning
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import OperationResult
from gnn_connector.core.time import TimeError, parse_zone, to_utc_text

FIELD_UNITS = {
    "volume_aspirated": "uL",
    "volume_dispensed": "uL",
    "duration_s": "s",
    "temperature_c": "Cel",
    "cycles": "{count}",
}
FIELD_PROPERTY = {
    "volume_aspirated": "VOLUME",
    "volume_dispensed": "VOLUME",
    "temperature_c": "TEMPERATURE",
}
LOCATION_KEYS = ("destination", "source", "location")
PROFILE_PATH = re.compile(r"^(?:.*/)?profiles/(?P<name>[A-Za-z0-9_-]+)\.yaml$")


def trace_zone(text: str) -> timezone:
    """``UTC`` or a fixed ``+HH:MM`` offset (core.time)."""
    try:
        return parse_zone(text)
    except TimeError:
        raise ValueError(f"trace_timezone {text!r} is not UTC or +HH:MM") from None


def utc_text(stamp: str, zone: timezone) -> str:
    """A trace stamp in UTC; stamps without an offset are in ``zone`` (core.time)."""
    return to_utc_text(stamp, zone)


def _location(text: str) -> str:
    return text.replace(":", "/", 1)


class BplTraceConnector(Connector):
    def ingest(self, src: Source, opts: Options | None = None) -> OperationResult:
        params = dict(opts.params) if opts else {}
        try:
            trace = json.loads(src.text())
        except (InputError, ValueError) as exc:
            return OperationResult.failed("ingest", self.id, f"not a bplc trace: {exc}")
        if not isinstance(trace, dict) or not isinstance(trace.get("step_traces"), list):
            return OperationResult.failed(
                "ingest", self.id, "not a bplc simulate trace: no step_traces list"
            )
        try:
            entries, compliance, profile = self._mapping(params)
            zone = trace_zone(str(params.get("trace_timezone", "UTC")))
        except (KeyError, TypeError, ValueError) as exc:
            return OperationResult.failed("ingest", self.id, f"trace mapping: {exc}")
        readings, diagnostics = self._readings(trace, entries, compliance, zone)
        refused = [d for d in diagnostics if d.code == "GC-BPL-031"]
        if refused:
            return OperationResult(
                "ingest",
                self.id,
                Outcome.REFUSED,
                diagnostics=diagnostics,
                inputs=[src.ref()],
                reasons=[refused[0].message],
            )
        observation_map = {
            str(e["factor"]): {
                "discretize": e.get("discretize"),
                "units": e.get("units") or FIELD_UNITS.get(str(e.get("field"))),
                "trust_mapping": "bpl",
            }
            for e in entries
        }
        delegated: dict[str, Any] = {
            k: params[k] for k in ("stream", "session", "predictive", "model_cir") if k in params
        }
        body = "".join(json.dumps(r, sort_keys=True) + "\n" for r in readings)
        result = ObservationJsonlConnector(self.manifest).ingest(
            Source.from_text(src.name + ".readings.jsonl", body),
            Options(
                params={
                    **delegated,
                    "observation_map": observation_map,
                    "trust_profile": params.get("trust_profile", profile),
                }
            ),
        )
        result.inputs = [src.ref()]
        result.diagnostics = [*diagnostics, *result.diagnostics]
        result.data.update(
            {
                "readings": len(readings),
                "trace_plan_id": trace.get("plan_id"),
                "trace_status": trace.get("status"),
                "trace_timezone": str(params.get("trace_timezone", "UTC")),
                "compliance_context": compliance.name,
            }
        )
        if not readings and result.outcome is Outcome.OK:
            result.outcome = Outcome.OK_WITH_WARNINGS
        return result.settle()

    def _mapping(self, params: dict[str, Any]) -> tuple[list[dict[str, Any]], Compliance, str]:
        if "observation_trace_map" in params:
            compliance = Compliance.parse(str(params.get("compliance", "Research")))
            profile = str(params.get("trust_profile", "default"))
            return _entries(params["observation_trace_map"]), compliance, profile
        binding_text = params.get("binding")
        model = params.get("model_cir")
        if binding_text is None and isinstance(model, CIRGraph):
            binding_text = (model.metadata.get("sections") or {}).get(SECTION)
        if binding_text is None:
            raise ValueError(
                "bpl.trace needs observation_trace_map, a binding, or model_cir with a BPLBinding"
            )
        if isinstance(binding_text, dict):
            binding_text = "\n".join(f"- {k}: {json.dumps(v)}" for k, v in binding_text.items())
        binding = parse_binding(str(binding_text))
        problems = [d.message for d in binding.diagnostics if d.severity.value == "error"]
        if problems:
            raise ValueError(f"{SECTION} is invalid: {problems[0]}")
        match = PROFILE_PATH.match(str(binding.data.get("trust_policy") or ""))
        profile = match["name"] if match else "default"
        entries = _entries(binding.data.get("observation_trace_map") or [])
        return entries, Compliance.parse(binding.compliance), profile

    def _readings(
        self,
        trace: dict[str, Any],
        entries: list[dict[str, Any]],
        compliance: Compliance,
        zone: timezone,
    ) -> tuple[list[dict[str, Any]], list[Diagnostic]]:
        rules = (load_catalog().data.get("trust") or {}).get("minimum_by_context") or {}
        context_rules = rules.get(compliance.name) or {}
        readings: list[dict[str, Any]] = []
        diagnostics: list[Diagnostic] = []
        for entry in entries:
            field = str(entry["field"])
            container = entry.get("container")
            prop = FIELD_PROPERTY.get(field)
            required = (context_rules.get("by_property") or {}).get(prop) if prop else None
            required = required or context_rules.get("default") or "Declared"
            matched = 0
            for step in trace["step_traces"]:
                details = step.get("details") or {}
                if not isinstance(details.get(field), (int, float)):
                    continue
                if container is not None and _location(str(container)) not in {
                    str(details.get(k)) for k in LOCATION_KEYS
                }:
                    continue
                matched += 1
                if required != "Declared":
                    diagnostics.append(
                        error(
                            "GC-BPL-031",
                            f"{entry['factor']}: {field} of step {step.get('step_id')} is "
                            f"Declared (simulated); BPL's {compliance.name} context requires "
                            f"{required} for {prop or 'every value'}",
                            repair_hint="ingest calibrated instrument data, or use Research",
                        )
                    )
                    continue
                readings.append(
                    {
                        "time": utc_text(str(step["timestamp"]), zone),
                        "time_source": "simulation",
                        "source": str(entry.get("trust_source") or "bplc-simulate"),
                        "factor": str(entry["factor"]),
                        "magnitude": float(details[field]),
                        "units": entry.get("units") or FIELD_UNITS.get(field),
                        "native_trust": "Declared",
                        "signed": False,
                        "bpl_step": step.get("step_id"),
                    }
                )
            if not matched:
                diagnostics.append(
                    warning(
                        "GC-BPL-032",
                        f"{entry['factor']}: no step has a numeric {field!r}"
                        + (f" at {container}" if container else "")
                        + "; bplc traces carry "
                        + ", ".join(sorted(FIELD_UNITS)),
                    )
                )
        return readings, diagnostics


def _entries(raw: Any) -> list[dict[str, Any]]:
    if not isinstance(raw, list) or not all(
        isinstance(e, dict) and e.get("factor") and e.get("field") for e in raw
    ):
        raise TypeError("observation_trace_map is a list of {factor, field, ...} entries")
    return list(raw)
