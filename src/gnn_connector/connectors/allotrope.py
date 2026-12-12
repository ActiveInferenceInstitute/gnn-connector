"""``allotrope.asm``: plate-reader results (Allotrope Simple Model JSON) as observations (#86).

Audited against the plate-reader ASM schemas REC/2025/03 and REC/2024/06 as
vendored by allotropy v0.1.152 (``docs/audits/allotrope.asm.md``):
``plate reader aggregate document`` -> ``plate reader document[]`` ->
``measurement aggregate document`` (``measurement time``) -> ``measurement
document[]`` with a ``sample document`` (``location identifier``, ``well plate
identifier``), a ``device control aggregate document`` and the measured
quantity (``fluorescence`` in ``RFU``, ``absorbance`` in ``mAU``,
``luminescence`` in ``RLU`` or ``Counts/s``, ``transmittance`` in
``(unitless)``, ``mass concentration`` in ``pg/mL``).

Every reading becomes an observation record: categorical (binned by a
:mod:`gnn_connector.core.discretize` declaration) for a quantity named in the
observation map, continuous otherwise. ASM units are aliased into the unit
registry (scope ``allotrope``) and converted explicitly when the map asks for
other units. The source is ``<well plate>:<location>`` (``plate_1:B1``), the
container convention of ``BPLBinding`` observation maps, so instrument results
close the loop after a ``bpl.protocol`` run. Device settings, sample roles and
identifiers stay on each record's raw block; the device and data system
documents are reported in ``data.instrument``.

Plate-reader ASM has no calibration record: the trust tier comes from the
declared ``native_trust`` (default ``Declared``, the ``bpl`` mapping of the
default profile), capped for unsigned files.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from gnn_connector.connectors.base import Connector, Options, Source
from gnn_connector.core import units
from gnn_connector.core.diagnostics import Diagnostic, Span, error, warning
from gnn_connector.core.discretize import DiscretizationError, Strategy, from_declaration
from gnn_connector.core.hashing import canonical_json, sha256_bytes
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import Artifact, OperationResult
from gnn_connector.core.schemas import schema_errors
from gnn_connector.core.time import Clock, TimeError, normalize
from gnn_connector.runtime.streams import ObservationStream, record_id
from gnn_connector.trust.tiers import TrustError, assign_tier, load_profile

MANIFESTS = {
    "http://purl.allotrope.org/manifests/plate-reader/REC/2025/03/plate-reader.manifest": "2025/03",
    "http://purl.allotrope.org/manifests/plate-reader/REC/2024/06/plate-reader.manifest": "2024/06",
}
# quantity -> the unit constants its REC/2025/03 detector schema allows
QUANTITIES: dict[str, tuple[str, ...]] = {
    "fluorescence": ("RFU",),
    "absorbance": ("mAU",),
    "luminescence": ("RLU", "Counts/s"),
    "transmittance": ("(unitless)",),
    "mass concentration": ("pg/mL",),
}
# ASM (QUDT) unit symbols -> registry codes: arbitrary units stay their own dimension
UNIT_ALIASES = {
    "RFU": "{RFU}",
    "RLU": "{RLU}",
    "mAU": "{mAU}",
    "Counts/s": "{counts}/s",
    "(unitless)": "1",
    "#": "1",
    "degC": "Cel",
    "μL": "uL",
}
REGISTRY = units.REGISTRY.with_aliases("allotrope", UNIT_ALIASES)
DERIVED = (
    "calculated data aggregate document",
    "processed data aggregate document",
    "statistics aggregate document",
    "image aggregate document",
    "diagnostic trace aggregate document",
)
CONDITIONS = ("compartment temperature",)
MAX_MEASUREMENTS = 1_000_000


class AsmError(ValueError):
    pass


def _text(value: Any) -> str | None:
    """A tStringValue or tDateTimeStampValue: a string, or ``{"@type", "value"}``."""
    if isinstance(value, str):
        return value
    if isinstance(value, Mapping) and isinstance(value.get("value"), str):
        return str(value["value"])
    return None


def _quantity(value: Any, where: str) -> tuple[float, str]:
    if (
        not isinstance(value, Mapping)
        or isinstance(value.get("value"), bool)
        or not isinstance(value.get("value"), (int, float))
        or not isinstance(value.get("unit"), str)
    ):
        raise AsmError(f"{where}: a quantity is {{value: number, unit: string}}")
    return float(value["value"]), str(value["unit"])


def _required(document: Mapping[str, Any], key: str, where: str) -> Any:
    if key not in document:
        raise AsmError(f"{where}: {key!r} is required")
    return document[key]


def _settings(measurement: Mapping[str, Any]) -> dict[str, Any]:
    """Device control settings (first device control document), units kept."""
    controls = (measurement.get("device control aggregate document") or {}).get(
        "device control document"
    )
    if not isinstance(controls, list) or not controls or not isinstance(controls[0], Mapping):
        return {}
    out: dict[str, Any] = {}
    for key, value in sorted(controls[0].items()):
        if isinstance(value, Mapping) and "value" in value and "unit" in value:
            out[key] = {"value": value["value"], "unit": value["unit"]}
        elif _text(value) is not None:
            out[key] = _text(value)
    return out


class _MapEntry:
    def __init__(self, factor: str, spec: Mapping[str, Any]) -> None:
        self.factor = factor
        quantity = spec.get("quantity")
        if quantity not in QUANTITIES:
            raise AsmError(f"observation_map.{factor}: quantity is one of {sorted(QUANTITIES)}")
        self.quantity = str(quantity)
        if spec.get("discretize") is None:
            raise AsmError(f"observation_map.{factor}: discretize is required")
        try:
            self.strategy: Strategy = from_declaration(spec["discretize"])
        except DiscretizationError as exc:
            raise AsmError(f"observation_map.{factor}: {exc}") from exc
        self.units = spec.get("units")
        if self.units is not None and not REGISTRY.is_known(str(self.units)):
            raise AsmError(f"observation_map.{factor}: unknown units {self.units!r}")
        self.locations = [str(x) for x in spec.get("locations") or []]
        self.trust_mapping = str(spec.get("trust_mapping", "bpl"))

    def wants(self, quantity: str, source: str, location: str) -> bool:
        if quantity != self.quantity:
            return False
        return not self.locations or source in self.locations or location in self.locations


class AllotropeAsmConnector(Connector):
    def ingest(self, src: Source, opts: Options | None = None) -> OperationResult:
        params = dict(opts.params) if opts else {}
        try:
            profile = load_profile(params.get("trust_profile", "default"))
        except (TrustError, OSError) as exc:
            return OperationResult.failed("ingest", self.id, f"trust profile: {exc}")
        try:
            document = json.loads(src.text())
        except ValueError as exc:
            return self._fail(src, f"not JSON: {str(exc)[:200]}")
        if not isinstance(document, dict):
            return self._fail(src, "an ASM document is a JSON object")
        manifest = document.get("$asm.manifest")
        if manifest not in MANIFESTS:
            return OperationResult.unsupported(
                "ingest",
                self.id,
                f"$asm.manifest {manifest!r} is not an audited plate-reader manifest "
                f"({sorted(MANIFESTS)})",
            )
        try:
            entries = [
                _MapEntry(str(f), s) for f, s in (params.get("observation_map") or {}).items()
            ]
            clock = Clock.from_dict(params["clock"]) if params.get("clock") else None
        except (AsmError, TimeError, AttributeError) as exc:
            return self._fail(src, str(exc), "GC-ASM-003")
        loss = LossReport(self.id, "ingest", self.claimed_level("ingest"))
        diagnostics: list[Diagnostic] = []
        lost: dict[str, set[str]] = {}
        try:
            records, instrument = self._walk(
                document, src, entries, clock, params, profile, diagnostics, lost
            )
        except (AsmError, TimeError) as exc:
            return self._fail(src, str(exc))
        except (TrustError, units.UnitError) as exc:
            return self._fail(src, str(exc), "GC-ASM-003")
        self._loss(loss, lost)
        written = 0
        if params.get("stream"):
            sink = ObservationStream(Path(params["stream"]))
            written = sum(1 for r in records if sink.append(r))
        used = {e.factor: e.strategy.record() for e in entries}
        conversions = [r["raw"]["conversion"] for r in records if "conversion" in r["raw"]]
        body = b"".join(canonical_json(r) + b"\n" for r in records)
        return OperationResult(
            "ingest",
            self.id,
            Outcome.OK,
            diagnostics=diagnostics,
            loss=loss,
            inputs=[src.ref()],
            artifacts=[Artifact("observations.jsonl", "application/x-ndjson", body)],
            data={
                "records": len(records),
                "written": written,
                "asm_schema": MANIFESTS[str(manifest)],
                "instrument": instrument,
                "trust_profile": profile.name,
                "trust_profile_hash": profile.hash,
                "unit_aliases": dict(sorted(UNIT_ALIASES.items())),
                **({"discretization": used} if used else {}),
                **({"conversions": conversions} if conversions else {}),
            },
        ).settle()

    def _fail(self, src: Source, reason: str, code: str = "GC-ASM-001") -> OperationResult:
        return OperationResult.failed(
            "ingest", self.id, reason, [error(code, reason, span=Span(src.name))]
        )

    def _walk(
        self,
        document: Mapping[str, Any],
        src: Source,
        entries: list[_MapEntry],
        clock: Clock | None,
        params: Mapping[str, Any],
        profile: Any,
        diagnostics: list[Diagnostic],
        lost: dict[str, set[str]],
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        aggregate = _required(document, "plate reader aggregate document", "<root>")
        if not isinstance(aggregate, Mapping):
            raise AsmError("plate reader aggregate document: an object")
        instrument = {
            key: aggregate[key]
            for key in ("device system document", "data system document")
            if isinstance(aggregate.get(key), Mapping)
        }
        readers = _required(aggregate, "plate reader document", "plate reader aggregate document")
        if not isinstance(readers, list):
            raise AsmError("plate reader document: an array")
        native = str(params.get("native_trust", "Declared"))
        signed = bool(params.get("signed", False))
        records: list[dict[str, Any]] = []
        count = 0
        for r_index, reader in enumerate(readers):
            where = f"plate reader document[{r_index}]"
            if not isinstance(reader, Mapping):
                raise AsmError(f"{where}: an object")
            batch = _required(reader, "measurement aggregate document", where)
            if not isinstance(batch, Mapping):
                raise AsmError(f"{where}.measurement aggregate document: an object")
            self._note_extras(batch, f"{where}.measurement aggregate document", lost)
            default_time = _text(_required(batch, "measurement time", where))
            measurements = _required(batch, "measurement document", where)
            if not isinstance(measurements, list):
                raise AsmError(f"{where}.measurement document: an array")
            for m_index, measurement in enumerate(measurements):
                count += 1
                if count > MAX_MEASUREMENTS:
                    raise AsmError(f"more than {MAX_MEASUREMENTS} measurements (GC-PRF-001)")
                at = f"{where}.measurement document[{m_index}]"
                if not isinstance(measurement, Mapping):
                    raise AsmError(f"{at}: an object")
                records.extend(
                    self._measurement(
                        measurement,
                        at,
                        default_time,
                        src,
                        entries,
                        clock,
                        profile,
                        native,
                        signed,
                        diagnostics,
                        lost,
                    )
                )
        return records, instrument

    def _note_extras(self, part: Mapping[str, Any], where: str, lost: dict[str, set[str]]) -> None:
        for key in part:
            if key in DERIVED:
                lost.setdefault("LOSS-ASM-DERIVED", set()).add(f"{where}.{key}")
            elif key.endswith("data cube"):
                lost.setdefault("LOSS-ASM-DATA-CUBE", set()).add(f"{where}.{key}")
            elif key == "custom information aggregate document":
                lost.setdefault("LOSS-ASM-CUSTOM-INFORMATION", set()).add(f"{where}.{key}")

    def _measurement(
        self,
        measurement: Mapping[str, Any],
        at: str,
        default_time: str | None,
        src: Source,
        entries: list[_MapEntry],
        clock: Clock | None,
        profile: Any,
        native: str,
        signed: bool,
        diagnostics: list[Diagnostic],
        lost: dict[str, set[str]],
    ) -> list[dict[str, Any]]:
        identifier = _text(_required(measurement, "measurement identifier", at))
        sample = _required(measurement, "sample document", at)
        if not isinstance(sample, Mapping):
            raise AsmError(f"{at}.sample document: an object")
        location = _text(_required(sample, "location identifier", f"{at}.sample document"))
        if not location:
            raise AsmError(f"{at}.sample document: location identifier is a string")
        plate = _text(sample.get("well plate identifier"))
        source = f"{plate}:{location}" if plate else location
        stamp = _text(measurement.get("measurement time")) or default_time
        if stamp is None:
            raise AsmError(f"{at}: no measurement time")
        instant = normalize(stamp, clock)
        self._note_extras(measurement, at, lost)
        if isinstance(sample.get("custom information document"), Mapping) or isinstance(
            sample.get("custom information aggregate document"), Mapping
        ):
            lost.setdefault("LOSS-ASM-CUSTOM-INFORMATION", set()).add(f"{at}.sample document")
        errors = (measurement.get("error aggregate document") or {}).get("error document") or []
        failed = {
            _text(e.get("error feature")) or "*"
            for e in errors
            if isinstance(e, Mapping) and _text(e.get("error"))
        }
        conditions = {}
        for key in CONDITIONS:
            if key in measurement:
                magnitude, unit = _quantity(measurement[key], f"{at}.{key}")
                conditions[key] = {"value": magnitude, "unit": unit}
        settings = _settings(measurement)
        base: dict[str, Any] = {
            "measurement_identifier": identifier,
            "sample_identifier": _text(sample.get("sample identifier")),
            "location": source,
            "sample_role": _text(sample.get("sample role type")),
            "settings": settings or None,
            "conditions": conditions or None,
        }
        base = {k: v for k, v in base.items() if v is not None}
        out: list[dict[str, Any]] = []
        for quantity, allowed in QUANTITIES.items():
            if quantity not in measurement:
                continue
            magnitude, unit = _quantity(measurement[quantity], f"{at}.{quantity}")
            if unit not in allowed:
                raise AsmError(f"{at}.{quantity}: unit {unit!r} is not one of {list(allowed)}")
            if quantity in failed or "*" in failed:
                lost.setdefault("LOSS-ASM-ERROR-READING", set()).add(f"{at}.{quantity}")
                diagnostics.append(
                    warning(
                        "GC-ASM-004",
                        f"{source}: {quantity} carries an ASM error document; not ingested",
                        span=Span(file=src.name, path=at),
                    )
                )
                continue
            raw_hash = sha256_bytes(
                canonical_json(
                    {
                        "measurement": identifier,
                        "quantity": quantity,
                        "value": magnitude,
                        "unit": unit,
                    }
                )
            )
            targets: list[_MapEntry | None] = [
                e for e in entries if e.wants(quantity, source, location)
            ]
            if not targets:
                targets = [None]  # readings no map entry selects stay continuous
            for entry in targets:
                raw: dict[str, Any] = {
                    "hash": raw_hash,
                    "magnitude": magnitude,
                    "units": unit,
                    **base,
                }
                value_in = magnitude
                if entry is not None and entry.units:
                    conversion = REGISTRY.convert(magnitude, unit, str(entry.units))
                    raw["conversion"] = conversion.to_dict()
                    value_in = conversion.value_out
                if entry is None:
                    factor = quantity.replace(" ", "_")
                    value: dict[str, Any] = {"type": "continuous", "vector": [magnitude]}
                    mapping = "bpl"
                else:
                    factor = entry.factor
                    binned = entry.strategy.apply(value_in)
                    if binned.clipped:
                        diagnostics.append(
                            warning("GC-OBS-003", f"{factor}: {value_in} outside bins; clipped")
                        )
                    value = {"type": "categorical", "index": binned.index}
                    if binned.probabilities is not None:
                        value["probabilities"] = list(binned.probabilities)
                    mapping = entry.trust_mapping
                assignment = assign_tier(native, mapping, profile, signed=signed)
                trust: dict[str, Any] = {
                    "tier": assignment.tier.value,
                    "signed": signed,
                    "basis": [],
                }
                if assignment.capped_from is not None:
                    trust["capped_from"] = assignment.capped_from.value
                record = {
                    "obs_version": "0.1",
                    "record_id": record_id(raw_hash, instant.utc, source),
                    "time": instant.utc,
                    "time_source": "instrument",
                    "factor": factor,
                    "value": value,
                    "raw": raw,
                    "trust": trust,
                    "source": source,
                    "provenance_ref": f"gc:entity:{raw_hash.split(':', 1)[1]}",
                    "connector": self.id,
                }
                problems = schema_errors("observation", record)
                if problems:
                    raise AsmError(f"{at}: {'; '.join(problems)}")
                out.append(record)
        return out

    def _loss(self, loss: LossReport, lost: dict[str, set[str]]) -> None:
        details = {
            "LOSS-ASM-DATA-CUBE": (
                LossSeverity.WARN,
                "data cubes (spectra, kinetic profiles, images) are not read",
            ),
            "LOSS-ASM-DERIVED": (
                LossSeverity.INFO,
                "calculated, processed and statistics data are not read; readings are",
            ),
            "LOSS-ASM-CUSTOM-INFORMATION": (
                LossSeverity.INFO,
                "vendor custom information documents are not read",
            ),
            "LOSS-ASM-ERROR-READING": (
                LossSeverity.WARN,
                "readings with an ASM error document are not ingested",
            ),
        }
        for code, scopes in sorted(lost.items()):
            severity, detail = details[code]
            loss.add(LossItem(code, severity, detail, scope=",".join(sorted(scopes))))
