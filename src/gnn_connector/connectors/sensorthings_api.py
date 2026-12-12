"""``sensorthings.api``: recorded OGC SensorThings API responses as trust-tiered observations.

The SensorThings API (OGC, data model of version 1.0 as tested by the OGC
executable test suite ``ets-sta10``) serves Things, Datastreams, Sensors,
ObservedProperties and Observations as JSON. This connector ingests *recorded*
responses (files: S0); it never contacts a server. Accepted documents:

* a Datastream with expanded ``Observations`` (and optionally
  ``ObservedProperty``, ``Sensor``, ``Thing``);
* a Thing with expanded ``Datastreams``;
* a collection response ``{"value": [...]}`` of Things or Datastreams, or of
  Observations with an expanded ``Datastream`` each.

Every Datastream is a modality (factor ``options.factors[name]`` or its
name as an identifier); each Observation becomes a raw reading for the
``observation.jsonl`` record pipeline, so values, units, clocks, time steps,
trust tiers, streams and the record schema are shared with it:

* ``phenomenonTime`` (an instant, or the end of an ``a/b`` interval) ->
  ``time`` through the time service (UTC);
* numeric ``result`` -> a magnitude in the Datastream's ``unitOfMeasurement``
  (``symbol`` through the unit registry) when ``observation_map`` declares a
  discretization for the factor; otherwise a continuous value converted to the
  factor's declared units; booleans -> categorical index; strings -> labels
  for an ``ordinal`` strategy;
* ``resultQuality`` -> the native trust level, through the trust profile's
  mapping table ``options.trust_mapping``.

Results of other shapes, non-scalar result qualities, unmapped units,
locations, features of interest and pagination links that were not followed
are loss items.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from gnn_connector.connectors.base import Options, Source
from gnn_connector.connectors.observation import ObservationJsonlConnector
from gnn_connector.connectors.schemabuild import identifier
from gnn_connector.core import units
from gnn_connector.core.diagnostics import Diagnostic, Span, error
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import OperationResult
from gnn_connector.core.time import TimeError, normalize
from gnn_connector.trust.tiers import TrustError, load_profile

ID = "sensorthings.api"
MAX_BYTES = 64 * 1024 * 1024
MAX_DEPTH = 64
MAX_OBSERVATIONS = 1_000_000
OM = "http://www.opengis.net/def/observationType/OGC-OM/2.0/"
UNIT_ALIASES = {"°C": "Cel", "degC": "Cel", "°F": "[degF]", "ppm": "[ppm]", "ppb": "[ppb]",
                "µg/m³": "ug/m3", "ug/m^3": "ug/m3", "m³": "m3", "l": "L", "rpm": "[rpm]",
                "1/min": "/min", "°": "deg"}  # fmt: skip


class StaError(ValueError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def _depth(value: Any, depth: int = 0) -> None:
    if depth > MAX_DEPTH:
        raise StaError("GC-STA-001", f"nesting deeper than {MAX_DEPTH}")
    if isinstance(value, Mapping):
        for v in value.values():
            _depth(v, depth + 1)
    elif isinstance(value, list):
        for v in value:
            _depth(v, depth + 1)


def _object(item: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    value = item.get(key)
    return value if isinstance(value, Mapping) else {}


def ucum(symbol: Any) -> str | None:
    """A unit registry code for a ``unitOfMeasurement.symbol`` (None when unknown)."""
    if not isinstance(symbol, str) or not symbol:
        return None
    code = UNIT_ALIASES.get(symbol, symbol)
    return code if units.is_known(code) else None


class _Collector:
    """Datastreams with their Observations, from any accepted document shape."""

    def __init__(self) -> None:
        self.streams: dict[str, dict[str, Any]] = {}
        self.observations: dict[str, list[Mapping[str, Any]]] = {}
        self.links: list[str] = []
        self.dropped: dict[str, list[str]] = {}

    def key(self, stream: Mapping[str, Any]) -> str:
        ident = stream.get("@iot.id")
        return f"id:{ident}" if ident is not None else f"name:{stream.get('name')}"

    def datastream(self, stream: Any, thing: Mapping[str, Any] | None = None) -> str:
        if not isinstance(stream, Mapping) or not isinstance(stream.get("name"), str):
            raise StaError("GC-STA-002", "a Datastream needs a name")
        key = self.key(stream)
        known = self.streams.setdefault(key, dict(stream))
        if thing is not None and "Thing" not in known:
            known["Thing"] = thing
        observations = stream.get("Observations")
        if observations is not None:
            if not isinstance(observations, list):
                raise StaError("GC-STA-002", f"{stream['name']}: Observations is not a list")
            self.observations.setdefault(key, []).extend(observations)
        for link in ("Observations@iot.nextLink",):
            if isinstance(stream.get(link), str):
                self.links.append(f"{stream['name']}: {link}")
        if stream.get("MultiDatastream") or "multiObservationDataTypes" in stream:
            self.drop("LOSS-STA-UNMAPPED", f"{stream['name']}: MultiDatastream")
        return key

    def thing(self, thing: Mapping[str, Any]) -> None:
        streams = thing.get("Datastreams")
        if not isinstance(streams, list):
            raise StaError("GC-STA-002", "a Thing needs expanded Datastreams")
        for stream in streams:
            self.datastream(stream, {k: v for k, v in thing.items() if k != "Datastreams"})
        for what in ("Locations", "HistoricalLocations"):
            if thing.get(what):
                self.drop("LOSS-STA-LOCATION", f"{thing.get('name')}: {what}")
        if isinstance(thing.get("Datastreams@iot.nextLink"), str):
            self.links.append(f"{thing.get('name')}: Datastreams@iot.nextLink")

    def observation(self, obs: Mapping[str, Any]) -> None:
        stream = obs.get("Datastream")
        if not isinstance(stream, Mapping):
            raise StaError(
                "GC-STA-002", "an Observation in a collection needs its expanded Datastream"
            )
        key = self.datastream({k: v for k, v in stream.items() if k != "Observations"})
        self.observations.setdefault(key, []).append(
            {k: v for k, v in obs.items() if k != "Datastream"}
        )

    def read(self, doc: Any) -> None:
        if not isinstance(doc, Mapping):
            raise StaError("GC-STA-002", "a SensorThings response is a JSON object")
        if isinstance(doc.get("@iot.nextLink"), str):
            self.links.append("@iot.nextLink")
        listed = doc.get("value")
        items: list[Any] = listed if isinstance(listed, list) else [doc]
        for item in items:
            if not isinstance(item, Mapping):
                raise StaError("GC-STA-002", "a collection item is not an object")
            if "Datastreams" in item:
                self.thing(item)
            elif "unitOfMeasurement" in item or "Observations" in item:
                self.datastream(item)
            elif "result" in item or "phenomenonTime" in item:
                self.observation(item)
            else:
                raise StaError("GC-STA-002", "not a Thing, Datastream or Observation")
        if not self.streams:
            raise StaError("UNSUPPORTED", "no Datastream in the response")

    def drop(self, code: str, what: str) -> None:
        self.dropped.setdefault(code, []).append(what)


class SensorThingsConnector(ObservationJsonlConnector):
    """Ingest of recorded SensorThings API responses (``sensorthings.api.yaml``)."""

    def ingest(self, src: Source, opts: Options | None = None) -> OperationResult:
        params = dict(opts.params) if opts else {}
        try:
            if len(src.data) > MAX_BYTES:
                raise StaError("GC-STA-001", f"response over {MAX_BYTES} bytes (GC-PRF-001)")
            try:
                doc = json.loads(src.data.decode("utf-8-sig"))
            except (UnicodeDecodeError, ValueError, RecursionError) as exc:
                raise StaError("GC-STA-001", f"not JSON: {exc}") from None
            _depth(doc)
            mapping = str(params.get("trust_mapping", "generic"))
            try:
                profile = load_profile(params.get("trust_profile", "default"))
            except (TrustError, OSError) as exc:
                raise StaError("GC-STA-004", f"trust profile: {exc}") from None
            if mapping not in profile.mappings:
                raise StaError(
                    "GC-STA-004", f"trust profile {profile.name!r} has no mapping table {mapping!r}"
                )
            collector = _Collector()
            collector.read(doc)
            lines, diagnostics, obs_map, factors = self._readings(collector, params, src.name)
        except StaError as exc:
            if exc.code == "UNSUPPORTED":
                return OperationResult.unsupported("ingest", self.id, str(exc))
            return OperationResult.failed(
                "ingest", self.id, str(exc), [error(exc.code, str(exc), span=Span(src.name))]
            )
        inner = {k: v for k, v in params.items() if k not in ("factors", "trust_mapping", "signed")}
        inner["observation_map"] = obs_map
        result = super().ingest(
            Source(f"{src.name}.readings.jsonl", "".join(lines).encode("utf-8")),
            Options(params=inner),
        )
        result.inputs = [src.ref()]
        result.diagnostics = diagnostics + result.diagnostics
        result.data["datastreams"] = factors
        loss = LossReport(self.id, "ingest", self.claimed_level("ingest"), self._loss(collector))
        result.loss = loss
        if result.outcome in (Outcome.OK, Outcome.OK_WITH_WARNINGS):
            result.outcome = Outcome.OK
        return result.settle()

    def _readings(
        self, collector: _Collector, params: Mapping[str, Any], name: str
    ) -> tuple[list[str], list[Diagnostic], dict[str, Any], dict[str, Any]]:
        names: Mapping[str, str] = params.get("factors") or {}
        obs_map = {k: dict(v) for k, v in (params.get("observation_map") or {}).items()}
        mapping = str(params.get("trust_mapping", "generic"))
        signed = bool(params.get("signed", False))
        lines: list[str] = []
        diagnostics: list[Diagnostic] = []
        factors: dict[str, Any] = {}
        total = 0
        for key, stream in sorted(collector.streams.items()):
            sname = str(stream["name"])
            factor = (
                names.get(sname)
                or names.get(str(stream.get("@iot.id")))
                or identifier(sname, "datastream")
            )
            spec = obs_map.setdefault(factor, {})
            spec.setdefault("trust_mapping", mapping)
            uom = _object(stream, "unitOfMeasurement")
            unit = ucum(uom.get("symbol"))
            if uom.get("symbol") and unit is None:
                collector.drop("LOSS-UNIT-UNMAPPED", f"{sname} ({uom.get('symbol')})")
            kind = str(stream.get("observationType") or "")
            sensor, thing = _object(stream, "Sensor"), _object(stream, "Thing")
            source = str(sensor.get("name") or thing.get("name") or f"sensorthings:{key}")
            prop = _object(stream, "ObservedProperty")
            factors[factor] = {
                "datastream": sname,
                **({"iot_id": stream["@iot.id"]} if "@iot.id" in stream else {}),
                "observation_type": kind.removeprefix(OM) or None,
                "unit_symbol": uom.get("symbol"),
                "units": unit,
                **(
                    {"observed_property": prop.get("name"), "definition": prop.get("definition")}
                    if prop
                    else {}
                ),
                "observations": 0,
            }
            for number, obs in enumerate(collector.observations.get(key, []), start=1):
                total += 1
                if total > MAX_OBSERVATIONS:
                    raise StaError("GC-STA-001", f"more than {MAX_OBSERVATIONS} observations")
                where = Span(file=name, path=f"{sname}/Observations[{number}]")
                try:
                    raw = self._reading(obs, factor, spec, unit, source, signed, collector, sname)
                except (StaError, TimeError, units.UnitError, ValueError, TypeError) as exc:
                    diagnostics.append(
                        error("GC-STA-003", f"observation rejected: {exc}", span=where)
                    )
                    continue
                if raw is not None:
                    lines.append(json.dumps(raw, sort_keys=True) + "\n")
                    factors[factor]["observations"] += 1
        return lines, diagnostics, obs_map, factors

    def _reading(
        self,
        obs: Any,
        factor: str,
        spec: Mapping[str, Any],
        unit: str | None,
        source: str,
        signed: bool,
        collector: _Collector,
        stream: str,
    ) -> dict[str, Any] | None:
        if not isinstance(obs, Mapping):
            raise StaError("GC-STA-003", "an Observation is not an object")
        stamp = obs.get("phenomenonTime")
        if not isinstance(stamp, str) or not stamp:
            raise StaError("GC-STA-003", "no phenomenonTime")
        start, _, end = stamp.partition("/")
        raw: dict[str, Any] = {
            "time": normalize(end or start).utc,
            "time_source": "declared",
            "factor": factor,
            "source": source,
            "signed": signed,
            "sta": {
                k: obs[k] for k in ("@iot.id", "phenomenonTime", "resultTime", "result") if k in obs
            },
        }
        if end:
            raw["sta"]["interval_start"] = normalize(start).utc
        quality = obs.get("resultQuality")
        if isinstance(quality, (str, int, float)) and not isinstance(quality, bool):
            raw["native_trust"] = str(quality)
        elif quality is not None:
            collector.drop("LOSS-STA-QUALITY", f"{stream}: structured resultQuality read as T0")
            raw["native_trust"] = "T0"
        else:
            raw["native_trust"] = "T0"
        for extra in ("validTime", "parameters"):
            if obs.get(extra) is not None:
                collector.drop("LOSS-STA-METADATA", f"{stream}: {extra}")
        if obs.get("FeatureOfInterest") is not None:
            collector.drop("LOSS-STA-LOCATION", f"{stream}: FeatureOfInterest")
        result = obs.get("result")
        if isinstance(result, bool):
            raw["index"] = int(result)
        elif isinstance(result, (int, float)):
            if spec.get("discretize"):
                raw["magnitude"] = float(result)
                if unit:
                    raw["units"] = unit
            else:
                value = float(result)
                target = spec.get("units")
                if target and unit and target != unit:
                    value = units.convert(value, unit, str(target)).value_out
                raw["vector"] = [value]
        elif isinstance(result, str):
            raw["label"] = result
        else:
            collector.drop("LOSS-STA-RESULT", f"{stream}: {type(result).__name__} result")
            return None
        return raw

    def _loss(self, collector: _Collector) -> list[LossItem]:
        details = {
            "LOSS-STA-PAGINATION": "pagination link(s) not followed (recorded responses only)",
            "LOSS-STA-RESULT": "observation(s) with a null or structured result",
            "LOSS-STA-QUALITY": "structured resultQuality value(s) read as T0",
            "LOSS-STA-METADATA": "validTime or parameters not kept in records",
            "LOSS-STA-LOCATION": "locations and features of interest not kept",
            "LOSS-STA-UNMAPPED": "MultiDatastream(s) not read",
            "LOSS-UNIT-UNMAPPED": "unit symbol(s) not in the unit registry (no conversion)",
        }
        warn = {"LOSS-STA-PAGINATION", "LOSS-STA-RESULT", "LOSS-STA-UNMAPPED", "LOSS-UNIT-UNMAPPED"}
        if collector.links:
            collector.dropped["LOSS-STA-PAGINATION"] = collector.links
        out = []
        for code, items in sorted(collector.dropped.items()):
            unique = sorted(set(items))
            out.append(
                LossItem(
                    code,
                    LossSeverity.WARN if code in warn else LossSeverity.INFO,
                    f"{len(items)} {details[code]}",
                    scope=",".join(unique),
                )
            )
        return out
