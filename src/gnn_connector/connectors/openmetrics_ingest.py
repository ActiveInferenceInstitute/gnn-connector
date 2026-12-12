"""``openmetrics.ingest``: OpenMetrics and Prometheus text exposition files as observations.

A scraped exposition is a set of metric families (``# TYPE``, ``# HELP``,
``# UNIT``) and samples ``name{label="value",...} value [timestamp]``. Each
series (a sample name and its label set) is a stream; a sample of a series
declared in ``metric_map`` becomes one observation record whose value is its
bin under a declared :mod:`core.discretize` strategy (``fixed`` edges,
``quantile`` on a declared window, ``ordinal``, ``soft``). Nothing is
inferred: undeclared series are counted and reported, not observed.

Two formats, told apart by the ``# EOF`` line OpenMetrics requires (or by
``format``):

* OpenMetrics 1.0 text: timestamps are seconds since the epoch (floats),
  exemplars ``# {labels} value [timestamp]`` follow a sample and are kept as
  record metadata (``raw.exemplar``);
* Prometheus text 0.0.4: timestamps are milliseconds (integers), other
  comments are ignored, a metric name may be quoted inside the braces.

Samples without a timestamp take ``scrape_time``; every time goes through the
time service (``clock``, ``time_steps``).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

from gnn_connector.connectors.base import Connector, Options, Source
from gnn_connector.connectors.eventstream import build_record, settings_or_failure
from gnn_connector.core.diagnostics import Diagnostic, Span, error, warning
from gnn_connector.core.discretize import DiscretizationError, Strategy, from_declaration
from gnn_connector.core.fidelity import Level
from gnn_connector.core.hashing import canonical_json
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import Artifact, OperationResult
from gnn_connector.core.schemas import schema_errors
from gnn_connector.core.time import Instant, TimeError, normalize, utc_text

MAX_LINES = 1_000_000  # GC-PRF-001
MAX_LINE = 65_536
TYPES = {"counter", "gauge", "histogram", "gaugehistogram", "stateset", "info", "summary"}
SUFFIXES = {
    "counter": ("_total", "_created"),
    "summary": ("_count", "_sum", "_created", ""),
    "histogram": ("_count", "_sum", "_bucket", "_created"),
    "gaugehistogram": ("_gcount", "_gsum", "_bucket"),
    "info": ("_info",),
}
_NAME = re.compile(r"[a-zA-Z_:][a-zA-Z0-9_:]*")
_LABEL = re.compile(r"[a-zA-Z_][a-zA-Z0-9_]*")
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


class ExpositionError(ValueError):
    pass


@dataclass
class Sample:
    name: str
    labels: dict[str, str]
    value: float
    timestamp: float | None  # seconds
    line: int
    exemplar: dict[str, Any] | None = None


@dataclass
class Exposition:
    format: str
    families: dict[str, dict[str, str]] = field(default_factory=dict)  # name -> type/help/unit
    samples: list[Sample] = field(default_factory=list)
    comments: int = 0

    def family_of(self, sample: str) -> str | None:
        for name in sorted(self.families, key=len, reverse=True):
            kind = self.families[name].get("type", "unknown")
            if sample == name or any(sample == name + suffix for suffix in SUFFIXES.get(kind, ())):
                return name
        return None


def _unescape(text: str) -> str:
    out, i = [], 0
    while i < len(text):
        char = text[i]
        if char == "\\" and i + 1 < len(text):
            nxt = text[i + 1]
            out.append({"n": "\n", '"': '"', "\\": "\\"}.get(nxt, "\\" + nxt))
            i += 2
            continue
        out.append(char)
        i += 1
    return "".join(out)


def _quoted(line: str, i: int) -> tuple[str, int]:
    """A double-quoted escaped string starting at ``line[i] == '"'``: (value, next index)."""
    if i >= len(line) or line[i] != '"':
        raise ExpositionError("expected a quoted string")
    j = i + 1
    while j < len(line):
        if line[j] == "\\":
            j += 2
            continue
        if line[j] == '"':
            return _unescape(line[i + 1 : j]), j + 1
        j += 1
    raise ExpositionError("unterminated quoted string")


def _labels(line: str, i: int, prometheus: bool) -> tuple[dict[str, str], str | None, int]:
    """``{...}`` at ``line[i]``: (labels, quoted metric name or None, next index)."""
    labels: dict[str, str] = {}
    name: str | None = None
    i += 1
    first = True
    while True:
        while i < len(line) and line[i] in " \t":
            i += 1
        if i < len(line) and line[i] == "}":
            return labels, name, i + 1
        if i < len(line) and line[i] == '"' and prometheus:
            key, i = _quoted(line, i)
            if first and (i >= len(line) or line[i] != "="):
                name = key  # {"metric.name", ...}
            else:
                i = _expect(line, i, "=")
                labels[key], i = _quoted(line, i)
        else:
            match = _LABEL.match(line, i)
            if not match:
                raise ExpositionError(f"bad label name at column {i + 1}")
            key = match.group()
            i = _expect(line, match.end(), "=")
            if key in labels:
                raise ExpositionError(f"duplicate label {key!r}")
            labels[key], i = _quoted(line, i)
        first = False
        if i < len(line) and line[i] == ",":
            i += 1
            continue
        if i < len(line) and line[i] == "}":
            return labels, name, i + 1
        raise ExpositionError(f"expected ',' or '}}' at column {i + 1}")


def _expect(line: str, i: int, char: str) -> int:
    if i >= len(line) or line[i] != char:
        raise ExpositionError(f"expected {char!r} at column {i + 1}")
    return i + 1


def _number(token: str) -> float:
    try:
        return float(token)
    except ValueError:
        raise ExpositionError(f"{token!r} is not a number") from None


def parse_exposition(text: str, form: str | None = None) -> tuple[Exposition, list[Diagnostic]]:
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    if len(lines) > MAX_LINES:
        raise ExpositionError(f"more than {MAX_LINES} lines (GC-PRF-001)")
    openmetrics = form == "openmetrics" or (form is None and "# EOF" in (x.rstrip() for x in lines))
    out = Exposition("openmetrics" if openmetrics else "prometheus")
    diagnostics: list[Diagnostic] = []
    ended = False
    for number, raw in enumerate(lines, start=1):
        if len(raw) > MAX_LINE:
            raise ExpositionError(f"line {number} longer than {MAX_LINE} characters (GC-PRF-001)")
        line = raw if openmetrics else raw.strip()
        span = Span(line=number)
        if ended:
            diagnostics.append(error("GC-OM-001", "content after # EOF", span=span))
            break
        try:
            if openmetrics and line == "# EOF":
                ended = True
            elif line.startswith("#"):
                _descriptor(line, out, openmetrics)
            elif line:
                out.samples.append(_sample(line, number, openmetrics))
            elif openmetrics:
                raise ExpositionError("empty line")
        except ExpositionError as exc:
            diagnostics.append(error("GC-OM-001", str(exc), span=span))
    if openmetrics and not ended:
        diagnostics.append(error("GC-OM-001", "an OpenMetrics exposition ends with # EOF"))
    return out, diagnostics


def _descriptor(line: str, out: Exposition, openmetrics: bool) -> None:
    parts = line[1:].strip().split(None, 2) if not openmetrics else line.split(" ", 3)[1:]
    keyword = parts[0] if parts else ""
    if keyword not in ("TYPE", "HELP", "UNIT"):
        if openmetrics:
            raise ExpositionError(f"unknown descriptor {keyword!r}")
        out.comments += 1
        return
    if len(parts) < 2 or not _NAME.fullmatch(parts[1]):
        raise ExpositionError(f"# {keyword} needs a metric name")
    family = out.families.setdefault(parts[1], {})
    value = parts[2] if len(parts) > 2 else ""
    if keyword == "TYPE":
        kind = value.strip()
        known = TYPES | ({"unknown"} if openmetrics else {"untyped"})
        if kind not in known:
            raise ExpositionError(f"unknown metric type {kind!r}")
        family["type"] = "unknown" if kind == "untyped" else kind
    elif keyword == "HELP":
        family["help"] = _unescape(value)
    elif openmetrics:  # UNIT is OpenMetrics only
        family["unit"] = value
    else:
        out.comments += 1


def _sample(line: str, number: int, openmetrics: bool) -> Sample:
    match = _NAME.match(line)
    i = match.end() if match else 0
    name = match.group() if match else None
    labels: dict[str, str] = {}
    if i < len(line) and line[i] == "{":
        labels, quoted, i = _labels(line, i, not openmetrics)
        name = name or quoted
    if not name:
        raise ExpositionError("a sample needs a metric name")
    rest, exemplar = line[i:], None
    if openmetrics and " # " in rest:
        rest, tail = rest.split(" # ", 1)
        exemplar = _exemplar(tail)
    tokens = rest.split() if not openmetrics else rest.split(" ")[1:]
    if openmetrics and not rest.startswith(" "):
        raise ExpositionError("a single space separates the value")
    if not 1 <= len(tokens) <= 2:
        raise ExpositionError(f"expected a value and an optional timestamp, got {tokens!r}")
    value = _number(tokens[0])
    timestamp: float | None = None
    if len(tokens) == 2:
        if openmetrics:
            timestamp = _number(tokens[1])
        else:
            try:
                timestamp = int(tokens[1]) / 1000.0
            except ValueError:
                raise ExpositionError(f"timestamp {tokens[1]!r} is not milliseconds") from None
    return Sample(name, labels, value, timestamp, number, exemplar)


def _exemplar(text: str) -> dict[str, Any]:
    if not text.startswith("{"):
        raise ExpositionError("an exemplar starts with a label set")
    labels, _, i = _labels(text, 0, False)
    tokens = text[i:].split()
    if not 1 <= len(tokens) <= 2:
        raise ExpositionError("an exemplar has a value and an optional timestamp")
    out: dict[str, Any] = {"labels": labels, "value": _number(tokens[0])}
    if len(tokens) == 2:
        out["timestamp"] = _number(tokens[1])
    return out


def series_key(sample: Sample) -> str:
    inner = ",".join(f'{k}="{v}"' for k, v in sorted(sample.labels.items()))
    return f"{sample.name}{{{inner}}}"


def seconds_text(seconds: float) -> str:
    """Epoch seconds as UTC text; raises TimeError outside years 1..9999."""
    if not math.isfinite(seconds) or not -62_135_596_800 <= seconds < 253_402_300_800:
        raise TimeError(f"timestamp {seconds!r} is not a representable time")
    whole = math.floor(seconds)
    micros = round((seconds - whole) * 1_000_000)
    return utc_text(_EPOCH + timedelta(seconds=whole, microseconds=micros))


@dataclass
class _Mapping:
    sample: str
    factor: str
    strategy: Strategy
    labels: dict[str, str]


class OpenmetricsIngestConnector(Connector):
    """Implements the directions declared in ``openmetrics.ingest.yaml``."""

    def ingest(self, src: Source, opts: Options | None = None) -> OperationResult:
        params = dict(opts.params) if opts else {}
        settings = settings_or_failure(self.id, "GC-OM", params, profile="default")
        if isinstance(settings, OperationResult):
            return settings
        settings.mapping = str(params.get("trust_mapping", "generic"))
        settings.native = str(params.get("native_trust", "T0"))
        try:
            exposition, diagnostics = parse_exposition(src.text(), params.get("format"))
            mappings = self._mappings(params.get("metric_map") or {}, exposition)
            scrape = (
                normalize(str(params["scrape_time"]), settings.clock)
                if params.get("scrape_time")
                else None
            )
        except (ExpositionError, DiscretizationError, TimeError, ValueError, KeyError) as exc:
            return OperationResult.failed("ingest", self.id, str(exc))
        records: list[dict[str, Any]] = []
        instants: list[Instant] = []
        unmapped: set[str] = set()
        clipped = filtered = 0
        for sample in exposition.samples:
            span = Span(file=src.name, line=sample.line)
            mapping = next(
                (
                    m
                    for m in mappings
                    if m.sample == sample.name
                    and all(sample.labels.get(k) == v for k, v in m.labels.items())
                ),
                None,
            )
            if mapping is None:
                if any(m.sample == sample.name for m in mappings):
                    filtered += 1  # a series of a declared sample name, not selected by labels
                else:
                    unmapped.add(sample.name)
                continue
            try:
                instant = (
                    normalize(seconds_text(sample.timestamp), settings.clock)
                    if sample.timestamp is not None
                    else scrape
                )
                if instant is None:
                    raise TimeError("no timestamp and no scrape_time")
                binned = mapping.strategy.apply(sample.value)
            except (TimeError, DiscretizationError) as exc:
                diagnostics.append(warning("GC-OM-005", f"{series_key(sample)}: {exc}", span=span))
                continue
            if binned.clipped:
                clipped += 1
            value: dict[str, Any] = {"type": "categorical", "index": binned.index}
            if binned.probabilities is not None:
                value["probabilities"] = list(binned.probabilities)
            family = exposition.family_of(sample.name)
            raw: dict[str, Any] = {
                "magnitude": sample.value,
                "metric": sample.name,
                "labels": sample.labels,
                **({"family": family} if family else {}),
                **({"exemplar": sample.exemplar} if sample.exemplar else {}),
            }
            unit = exposition.families.get(family or "", {}).get("unit")
            if unit:
                raw["units"] = unit
            record = build_record(
                settings,
                factor=mapping.factor,
                value=value,
                instant=instant,
                content={**raw, "timestamp": sample.timestamp},
                raw=raw,
                source=series_key(sample),
                identity=f"om:{series_key(sample)}",
            )
            problems = schema_errors("observation", record)
            if problems:
                diagnostics.append(error("GC-OBS-002", "; ".join(problems), span=span))
                continue
            records.append(record)
            instants.append(instant)
        if clipped:
            diagnostics.append(
                warning("GC-OBS-003", f"{clipped} value(s) outside the bins; clipped")
            )
        if settings.scheme is not None and records:
            try:
                for record, step in zip(records, settings.scheme.steps(instants), strict=True):
                    record["time_step"] = step
            except TimeError as exc:
                diagnostics.append(error("GC-OM-002", f"time steps: {exc}"))
        written = (
            sum(1 for r in records if settings.stream.append(r))
            if settings.stream is not None
            else 0
        )
        body = b"".join(canonical_json(r) + b"\n" for r in records)
        result = OperationResult(
            "ingest",
            self.id,
            Outcome.OK,
            diagnostics=diagnostics,
            inputs=[src.ref()],
            artifacts=[Artifact("observations.jsonl", "application/x-ndjson", body)],
            loss=self._loss(exposition, unmapped, filtered),
            data={
                "format": exposition.format,
                "records": len(records),
                "written": written,
                "samples": len(exposition.samples),
                "series": len({r["source"] for r in records}),
                "families": dict(sorted(exposition.families.items())),
                "discretization": {m.factor: m.strategy.record() for m in mappings},
                **settings.attest(),
            },
        )
        return result.settle()

    @staticmethod
    def _mappings(declared: dict[str, Any], exposition: Exposition) -> list[_Mapping]:
        out = []
        for sample, spec in declared.items():
            entries = spec if isinstance(spec, list) else [spec]
            for entry in entries:
                if not isinstance(entry, dict) or "discretize" not in entry:
                    raise ValueError(f"metric_map.{sample}: declare discretize")
                strategy_raw = entry["discretize"]
                fit = None
                if isinstance(strategy_raw, dict) and strategy_raw.get("strategy") == "quantile":
                    window = strategy_raw.get("window") or {}
                    if "values" not in window:  # fit on this exposition's samples of the series
                        fit = [
                            s.value
                            for s in exposition.samples
                            if s.name == sample and math.isfinite(s.value)
                        ]
                out.append(
                    _Mapping(
                        sample,
                        str(entry.get("factor", sample)),
                        from_declaration(strategy_raw, fit),
                        {str(k): str(v) for k, v in (entry.get("labels") or {}).items()},
                    )
                )
        return out

    def _loss(self, exposition: Exposition, unmapped: set[str], filtered: int) -> LossReport:
        loss = LossReport(self.id, "ingest", self.manifest.fidelity("ingest") or Level.L1)
        if filtered:
            loss.add(
                LossItem(
                    "LOSS-OM-FILTERED",
                    LossSeverity.INFO,
                    f"{filtered} sample(s) of declared names outside the declared label sets",
                )
            )
        if unmapped:
            loss.add(
                LossItem(
                    "LOSS-OM-UNMAPPED",
                    LossSeverity.INFO,
                    f"{len(unmapped)} sample name(s) not in metric_map: "
                    + ", ".join(sorted(unmapped)[:20]),
                )
            )
        if any(f.get("help") or f.get("unit") for f in exposition.families.values()):
            loss.add(
                LossItem(
                    "LOSS-OM-METADATA",
                    LossSeverity.INFO,
                    "HELP texts are reported in data, not records; UNIT is kept as raw units",
                )
            )
        if exposition.comments:
            loss.add(
                LossItem(
                    "LOSS-OM-COMMENTS", LossSeverity.INFO, f"{exposition.comments} comment line(s)"
                )
            )
        return loss
