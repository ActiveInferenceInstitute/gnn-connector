"""``frictionless.package``: Frictionless Data Packages with Table Schemas as observations (W8).

Input is a ``datapackage.json`` descriptor (resources with inline ``data``) or a
ZIP archive holding the descriptor and its CSV files. The descriptor is
validated against the pinned Data Package 2.0 JSON Schema (vendored,
public domain); resource paths must be relative children of the descriptor
(no ``/``, ``..`` or hidden parts) and URLs are never fetched.

Each declared field (``field_map``) of a tabular resource is a modality: every
row's value, cast by its Table Schema type (``missingValues``, ``decimalChar``,
``groupChar``, ``bareNumber``, ``trueValues``/``falseValues``, date and time
formats) and checked against its constraints, becomes a categorical
observation. The strategy is declared, or derived from the schema itself:
``categories`` or an ``enum`` constraint give ordinal levels, booleans give
``false``/``true``, a number range (``minimum``/``maximum``) with a declared
number of ``bins`` gives equal-width bins. Times come from ``time_field`` (or
the resource's first ``datetime``/``date`` field, or ``default_time``) through
the time service.
"""

from __future__ import annotations

import csv
import io
import json
import math
import re
import zipfile
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from datetime import date, datetime, time
from functools import cache
from pathlib import Path, PurePosixPath
from typing import Any

from jsonschema import Draft7Validator

from gnn_connector.connectors.base import Connector, Options, Source
from gnn_connector.connectors.eventstream import Settings, build_record, settings_or_failure
from gnn_connector.core.diagnostics import Diagnostic, Span, error, warning
from gnn_connector.core.discretize import DiscretizationError, Strategy, from_declaration
from gnn_connector.core.fidelity import Level
from gnn_connector.core.hashing import canonical_json
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import Artifact, OperationResult
from gnn_connector.core.schemas import schema_errors
from gnn_connector.core.time import Instant, TimeError, normalize

SCHEMA = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "schemas"
    / "frictionless.datapackage-2.0.schema.json"
)
DESCRIPTOR = "datapackage.json"
MAX_MEMBERS = 1000  # GC-PRF-001
MAX_UNCOMPRESSED = 256 * 1024 * 1024
MAX_RATIO = 200
MAX_ROWS = 1_000_000
TRUE = ("true", "True", "TRUE", "1")
FALSE = ("false", "False", "FALSE", "0")
NUMBER = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")
NUMERIC = ("number", "integer")


class PackageError(ValueError):
    pass


class CastError(ValueError):
    pass


@cache
def _validator() -> Draft7Validator:
    schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
    return Draft7Validator(schema)


def descriptor_errors(descriptor: Any) -> list[str]:
    """Data Package 2.0 schema violations, sorted."""
    try:
        return sorted(
            f"{'/'.join(map(str, e.absolute_path)) or '$'}: {e.message[:200]}"
            for e in _validator().iter_errors(descriptor)
        )
    except RecursionError:
        # A decoder may accept more nesting than a schema diagnostic can format.
        return ["$: JSON nested too deeply for schema validation"]


def _decode_json(data: bytes, error_prefix: str) -> Any:
    try:
        return json.loads(data.decode("utf-8"))
    except ValueError as exc:
        raise PackageError(f"{error_prefix}: {str(exc)[:120]}") from None
    except RecursionError:
        raise PackageError("JSON nested too deeply") from None


def safe_path(path: str) -> str:
    """A resource path that stays inside the package (Data Package glossary: URL or Path)."""
    if re.match(r"^[A-Za-z][A-Za-z0-9+.-]*://", path):
        raise PackageError(f"remote path {path!r} is not fetched")
    parts = PurePosixPath(path).parts
    if path.startswith("/") or "\\" in path or not parts:
        raise PackageError(f"path {path!r} is not a relative POSIX path")
    if any(p in ("..", ".") or p.startswith(".") for p in parts):
        raise PackageError(f"path {path!r} leaves the package or names a hidden file")
    return "/".join(parts)


@dataclass
class Package:
    descriptor: dict[str, Any]
    files: dict[str, bytes] = field(default_factory=dict)


def read_package(src: Source) -> Package:
    """The descriptor (and archive members) of a JSON descriptor or a ZIP package."""
    if src.data[:4] == b"PK\x03\x04":
        return _read_zip(src.data)
    descriptor = _decode_json(src.data, "not JSON or a ZIP archive")
    return Package(descriptor)


def _read_zip(data: bytes) -> Package:
    try:
        archive = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile as exc:
        raise PackageError(f"bad ZIP archive: {exc}") from None
    infos = [i for i in archive.infolist() if not i.is_dir()]
    if len(infos) > MAX_MEMBERS:
        raise PackageError(f"more than {MAX_MEMBERS} archive members (GC-PRF-001)")
    total = sum(i.file_size for i in infos)
    if total > MAX_UNCOMPRESSED:
        raise PackageError(f"archive expands to {total} bytes, above {MAX_UNCOMPRESSED}")
    names = [i.filename for i in infos]
    roots = [n for n in names if PurePosixPath(n).name == DESCRIPTOR]
    if not roots:
        raise PackageError(f"no {DESCRIPTOR} in the archive")
    root = min(roots, key=lambda n: (n.count("/"), n))
    prefix = root[: -len(DESCRIPTOR)]
    if prefix.count("/") > 1:
        raise PackageError(f"{DESCRIPTOR} is nested too deep in the archive")
    files: dict[str, bytes] = {}
    for info in infos:
        if not info.filename.startswith(prefix):
            continue
        name = info.filename[len(prefix) :]
        try:
            safe_path(name)
        except PackageError:
            continue  # members outside the package's own tree are never read
        if info.compress_size and info.file_size / info.compress_size > MAX_RATIO:
            raise PackageError(f"{name}: compression ratio above {MAX_RATIO} (zip bomb?)")
        with archive.open(info) as handle:
            body = handle.read(info.file_size + 1)
        if len(body) != info.file_size:
            raise PackageError(f"{name}: size differs from the archive directory")
        files[name] = body
    descriptor = _decode_json(files.pop(DESCRIPTOR), f"{DESCRIPTOR} is not JSON")
    return Package(descriptor, files)


# ------------------------------------------------------------------ casting
@dataclass
class FieldSpec:
    name: str
    type: str
    raw: dict[str, Any]
    missing: tuple[str, ...]

    @property
    def constraints(self) -> dict[str, Any]:
        value = self.raw.get("constraints")
        return value if isinstance(value, dict) else {}

    def categories(self) -> list[str] | None:
        cats = self.raw.get("categories")
        if not isinstance(cats, list) or not cats:
            return None
        return [str(c.get("value") if isinstance(c, dict) else c) for c in cats]


def _strip_bare(text: str, spec: FieldSpec) -> str:
    if spec.raw.get("bareNumber", True) is False:
        match = re.search(r"[+-]?[\d.,]+(?:[eE][+-]?\d+)?", text)
        return match.group(0) if match else text
    return text


def cast(text: str, spec: FieldSpec) -> Any:
    """A physical value cast to the field's logical type (raises CastError)."""
    kind = spec.type
    if kind in ("string", "any"):
        return text
    if kind == "boolean":
        trues = spec.raw.get("trueValues", TRUE)
        falses = spec.raw.get("falseValues", FALSE)
        if text in trues:
            return True
        if text in falses:
            return False
        raise CastError(f"{text!r} is not a boolean")
    if kind == "integer":
        body = _strip_bare(text, spec)
        if spec.raw.get("groupChar"):
            body = body.replace(str(spec.raw["groupChar"]), "")
        if not re.fullmatch(r"[+-]?\d+", body):
            raise CastError(f"{text!r} is not an integer")
        return int(body)
    if kind == "number":
        body = _strip_bare(text, spec)
        if spec.raw.get("groupChar"):
            body = body.replace(str(spec.raw["groupChar"]), "")
        if spec.raw.get("decimalChar", ".") != ".":
            body = body.replace(str(spec.raw["decimalChar"]), ".")
        special = {"nan": math.nan, "inf": math.inf, "-inf": -math.inf}
        if body.lower() in special:
            return special[body.lower()]
        if not NUMBER.fullmatch(body):
            raise CastError(f"{text!r} is not a number")
        return float(body)
    if kind in ("datetime", "date", "time"):
        return _temporal(text, spec)
    if kind == "year":
        if not re.fullmatch(r"\d{4}", text):
            raise CastError(f"{text!r} is not a year")
        return int(text)
    raise CastError(f"type {kind!r} is not cast")


def _temporal(text: str, spec: FieldSpec) -> str:
    fmt = str(spec.raw.get("format", "default"))
    try:
        if fmt == "default":
            if spec.type == "date":
                return date.fromisoformat(text).isoformat() if len(text) == 10 else _bad(text)
            if spec.type == "time":
                return time.fromisoformat(text).isoformat()
            if "T" not in text:
                return _bad(text)
            return datetime.fromisoformat(text.replace("Z", "+00:00")).isoformat()
        if fmt == "any":
            raise CastError("format 'any' is not read (not reproducible)")
        parsed = datetime.strptime(text, fmt)  # naive: the clock declares the zone
    except ValueError as exc:
        raise CastError(f"{text!r} is not a {spec.type}: {exc}") from None
    if spec.type == "date":
        return parsed.date().isoformat()
    if spec.type == "time":
        return parsed.time().isoformat()
    return parsed.isoformat()


def _bad(text: str) -> str:
    raise CastError(f"{text!r} is not in the default format")


def check_constraints(value: Any, spec: FieldSpec) -> str | None:
    c = spec.constraints
    if "enum" in c and isinstance(c["enum"], list) and value not in c["enum"]:
        return f"{value!r} not in enum"
    cats = spec.categories()
    if cats is not None and str(value) not in cats:
        return f"{value!r} not in categories"
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in c and value < c["minimum"]:
            return f"{value} < minimum {c['minimum']}"
        if "maximum" in c and value > c["maximum"]:
            return f"{value} > maximum {c['maximum']}"
        if "exclusiveMinimum" in c and value <= c["exclusiveMinimum"]:
            return f"{value} <= exclusiveMinimum {c['exclusiveMinimum']}"
        if "exclusiveMaximum" in c and value >= c["exclusiveMaximum"]:
            return f"{value} >= exclusiveMaximum {c['exclusiveMaximum']}"
    if isinstance(value, str):
        if "minLength" in c and len(value) < c["minLength"]:
            return f"length {len(value)} < minLength {c['minLength']}"
        if "maxLength" in c and len(value) > c["maxLength"]:
            return f"length {len(value)} > maxLength {c['maxLength']}"
    return None


# ----------------------------------------------------------------- resources
@dataclass
class Table:
    name: str
    fields: list[FieldSpec]
    rows: list[list[str | None]]  # physical values, None = absent cell
    meta: dict[str, Any]


def _missing(schema: Mapping[str, Any], raw: Mapping[str, Any]) -> tuple[str, ...]:
    values = raw.get("missingValues", schema.get("missingValues", [""]))
    return tuple(str(v.get("value") if isinstance(v, dict) else v) for v in values or [])


def _json_or_member(value: Any, package: Package, what: str) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        name = safe_path(value)
        if name not in package.files:
            raise PackageError(f"{what} {value!r} is not in the package")
        loaded = _decode_json(package.files[name], f"{what} {value!r} is not JSON")
        if isinstance(loaded, dict):
            return loaded
    raise PackageError(f"{what} is not an object or a path")


def read_table(resource: Mapping[str, Any], package: Package) -> Table:
    name = str(resource.get("name"))
    if "schema" not in resource:
        raise PackageError(f"{name}: no Table Schema (not a tabular resource)")
    schema = _json_or_member(resource["schema"], package, f"{name}: schema")
    raw_fields = schema.get("fields")
    if not isinstance(raw_fields, list) or not raw_fields:
        raise PackageError(f"{name}: the Table Schema has no fields")
    fields = [
        FieldSpec(str(f.get("name")), str(f.get("type", "any")), f, _missing(schema, f))
        for f in raw_fields
        if isinstance(f, dict)
    ]
    meta: dict[str, Any] = {
        k: schema[k] for k in ("primaryKey", "foreignKeys", "uniqueKeys") if k in schema
    }
    if "data" in resource:
        rows = _inline(resource["data"], fields, name)
    else:
        rows = _csv(resource, package, fields, name)
    return Table(name, fields, rows, meta)


def _inline(data: Any, fields: list[FieldSpec], name: str) -> list[list[str | None]]:
    if not isinstance(data, list):
        raise PackageError(f"{name}: inline data is an array")
    names = [f.name for f in fields]
    out: list[list[str | None]] = []
    rows: Iterator[Any] = iter(data)
    if data and isinstance(data[0], list):
        next(rows)  # the header row of array-of-arrays data
    for row in rows:
        if isinstance(row, dict):
            out.append([_text(row.get(n)) if n in row else None for n in names])
        elif isinstance(row, list):
            out.append([_text(v) for v in row])
        else:
            raise PackageError(f"{name}: inline rows are arrays or objects")
    return out


def _text(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return "true" if value else "false"
    return value if isinstance(value, str) else json.dumps(value)


def _csv(
    resource: Mapping[str, Any], package: Package, fields: list[FieldSpec], name: str
) -> list[list[str | None]]:
    paths = resource.get("path")
    paths = paths if isinstance(paths, list) else [paths]
    fmt = str(resource.get("format") or PurePosixPath(str(paths[0])).suffix.lstrip(".")).lower()
    if fmt not in ("csv", "tsv"):
        raise PackageError(f"{name}: format {fmt!r} is not read (CSV only)")
    dialect = _json_or_member(resource.get("dialect") or {}, package, f"{name}: dialect")
    unsupported = [
        k for k in ("headerRows", "headerJoin", "commentRows", "nullSequence") if k in dialect
    ]
    if unsupported:
        raise PackageError(f"{name}: dialect properties not read: {', '.join(unsupported)}")
    options: dict[str, Any] = {
        "delimiter": str(dialect.get("delimiter", "\t" if fmt == "tsv" else ",")),
        "quotechar": str(dialect.get("quoteChar", '"')),
        "doublequote": bool(dialect.get("doubleQuote", True)),
        "skipinitialspace": bool(dialect.get("skipInitialSpace", False)),
        "strict": True,
    }
    if dialect.get("escapeChar"):
        options["escapechar"] = str(dialect["escapeChar"])
    comment = dialect.get("commentChar")
    out: list[list[str | None]] = []
    for index, path in enumerate(paths):
        member = safe_path(str(path))
        if member not in package.files:
            raise PackageError(f"{name}: {member} is not in the package")
        try:
            text = package.files[member].decode(str(resource.get("encoding", "utf-8")))
            reader = csv.reader(io.StringIO(text, newline=""), **options)
            lines = [r for r in reader if not (comment and r and r[0].startswith(str(comment)))]
        except (UnicodeDecodeError, LookupError, csv.Error, TypeError) as exc:
            raise PackageError(f"{name}: {member}: {exc}") from None
        if dialect.get("header", True) and lines:
            header = lines.pop(0)
            if index == 0 and header != [f.name for f in fields]:
                raise PackageError(
                    f"{name}: header {header[:10]} does not match the schema's field names"
                )
        out.extend([list(r) for r in lines])
        if len(out) > MAX_ROWS:
            raise PackageError(f"{name}: more than {MAX_ROWS} rows (GC-PRF-001)")
    return out


# ------------------------------------------------------------------ modalities
@dataclass
class Modality:
    resource: str
    field: str
    factor: str
    strategy: Strategy
    basis: str


def derive_strategy(spec: FieldSpec, entry: Mapping[str, Any]) -> tuple[Strategy, str]:
    if "discretize" in entry:
        return from_declaration(entry["discretize"]), "declared"
    levels = spec.categories()
    basis = "categories"
    if levels is None and isinstance(spec.constraints.get("enum"), list):
        levels, basis = [str(v) for v in spec.constraints["enum"]], "enum"
    if levels is None and spec.type == "boolean":
        levels, basis = ["false", "true"], "boolean"
    if levels is not None:
        declaration = {"strategy": "ordinal", "levels": levels, "map": {v: v for v in levels}}
        return from_declaration(declaration), basis
    c = spec.constraints
    if spec.type in NUMERIC and "minimum" in c and "maximum" in c and "bins" in entry:
        bins = int(entry["bins"])
        low, high = float(c["minimum"]), float(c["maximum"])
        if bins < 1 or not high > low:
            raise DiscretizationError(f"{spec.name}: bins >= 1 over minimum < maximum")
        edges = [low + (high - low) * i / bins for i in range(bins)] + [high]
        return from_declaration(edges), "constraints"
    raise DiscretizationError(
        f"{spec.name}: declare discretize, or give the field categories, an enum, a boolean "
        "type, or minimum/maximum constraints with bins"
    )


def _reading(value: Any, strategy: Strategy) -> Any:
    if isinstance(value, bool):
        return "true" if value else "false"
    if strategy.kind == "ordinal" and not isinstance(value, str):
        return str(value)
    return value


class FrictionlessPackageConnector(Connector):
    """Implements the directions declared in ``frictionless.package.yaml``."""

    def ingest(self, src: Source, opts: Options | None = None) -> OperationResult:
        params = dict(opts.params) if opts else {}
        settings = settings_or_failure(self.id, "GC-FDP", params, profile="default")
        if isinstance(settings, OperationResult):
            return settings
        settings.mapping = str(params.get("trust_mapping", "generic"))
        settings.native = str(params.get("native_trust", "T0"))
        try:
            package = read_package(src)
        except PackageError as exc:
            return OperationResult.failed(
                "ingest", self.id, str(exc), [error("GC-FDP-001", str(exc))]
            )
        problems = descriptor_errors(package.descriptor)
        if problems:
            return OperationResult.failed(
                "ingest",
                self.id,
                f"{len(problems)} Data Package schema violation(s)",
                [error("GC-FDP-002", p) for p in problems[:50]],
            )
        diagnostics: list[Diagnostic] = []
        skipped: dict[str, str] = {}
        tables: dict[str, Table] = {}
        wanted = params.get("resources")
        for resource in package.descriptor["resources"]:
            name = str(resource.get("name"))
            if wanted is not None and name not in wanted:
                continue
            try:
                tables[name] = read_table(resource, package)
            except PackageError as exc:
                skipped[name] = str(exc)
                diagnostics.append(warning("GC-FDP-003", str(exc), span=Span(path=name)))
        try:
            modalities = self._modalities(params.get("field_map") or {}, tables)
            default_time = (
                normalize(str(params["default_time"]), settings.clock)
                if params.get("default_time")
                else None
            )
        except (DiscretizationError, TimeError, ValueError, TypeError) as exc:
            return OperationResult.failed("ingest", self.id, f"declaration: {exc}", diagnostics)
        records: list[tuple[Instant, dict[str, Any]]] = []
        violations = 0
        for table in tables.values():
            mine = [m for m in modalities if m.resource == table.name]
            if not mine:
                continue
            time_field = self._time_field(table, params.get("time_field"))
            source_field = params.get("source_field")
            for number, row in enumerate(table.rows, start=1):
                span = Span(file=src.name, path=f"{table.name}/{number}")
                values, bad = self._row(table, row, span, diagnostics)
                violations += bad
                if values is None:
                    continue
                stamp = values.get(time_field) if time_field else None
                try:
                    instant = (
                        normalize(str(stamp), settings.clock) if stamp is not None else default_time
                    )
                except TimeError as exc:
                    diagnostics.append(error("GC-FDP-005", str(exc), span=span))
                    continue
                if instant is None:
                    diagnostics.append(error("GC-FDP-005", "no time for this row", span=span))
                    continue
                source = str(values.get(source_field)) if source_field else table.name
                for modality in mine:
                    if values.get(modality.field) is None:
                        continue
                    made = self._record(
                        settings, modality, values, instant, source, number, diagnostics, span
                    )
                    if made is not None:
                        records.append((instant, made))
        records.sort(
            key=lambda r: (
                r[0].seconds,
                r[1]["raw"]["resource"],
                r[1]["raw"]["row"],
                r[1]["factor"],
            )
        )
        out = [r for _, r in records]
        if settings.scheme is not None and out:
            try:
                steps = settings.scheme.steps([i for i, _ in records])
                for item, step in zip(out, steps, strict=True):
                    item["time_step"] = step
            except TimeError as exc:
                diagnostics.append(error("GC-FDP-005", f"time steps: {exc}"))
        written = (
            sum(1 for r in out if settings.stream.append(r)) if settings.stream is not None else 0
        )
        descriptor = package.descriptor
        result = OperationResult(
            "ingest",
            self.id,
            Outcome.OK,
            diagnostics=diagnostics,
            inputs=[src.ref()],
            artifacts=[
                Artifact(
                    "observations.jsonl",
                    "application/x-ndjson",
                    b"".join(canonical_json(r) + b"\n" for r in out),
                )
            ],
            loss=self._loss(tables, modalities, skipped, violations, descriptor),
            data={
                "package": {
                    k: descriptor[k]
                    for k in ("name", "id", "title", "version", "licenses")
                    if k in descriptor
                },
                "resources": sorted(tables),
                "records": len(out),
                "written": written,
                "modalities": {
                    m.factor: {
                        "resource": m.resource,
                        "field": m.field,
                        "basis": m.basis,
                        "strategy": m.strategy.record(),
                    }
                    for m in modalities
                },
                **settings.attest(),
            },
        )
        return result.settle()

    @staticmethod
    def _modalities(declared: Mapping[str, Any], tables: dict[str, Table]) -> list[Modality]:
        out = []
        for key, entry in sorted(declared.items()):
            if not isinstance(entry, dict):
                raise ValueError(f"field_map.{key}: an object")
            resource, _, name = key.rpartition("/")
            candidates = [t for t in tables.values() if not resource or t.name == resource]
            matches = [(t, f) for t in candidates for f in t.fields if f.name == name]
            if len(matches) != 1:
                where = "no" if not matches else f"{len(matches)}"
                raise ValueError(f"field_map.{key}: {where} matching field (use resource/field)")
            table, spec = matches[0]
            strategy, basis = derive_strategy(spec, entry)
            out.append(
                Modality(table.name, spec.name, str(entry.get("factor", name)), strategy, basis)
            )
        return out

    @staticmethod
    def _time_field(table: Table, declared: Any) -> str | None:
        if declared:
            return str(declared) if any(f.name == declared for f in table.fields) else None
        return next((f.name for f in table.fields if f.type in ("datetime", "date")), None)

    @staticmethod
    def _row(
        table: Table, row: list[str | None], span: Span, diagnostics: list[Diagnostic]
    ) -> tuple[dict[str, Any] | None, int]:
        if len(row) != len(table.fields):
            diagnostics.append(
                warning(
                    "GC-FDP-004",
                    f"{len(row)} cells for {len(table.fields)} fields; row skipped",
                    span=span,
                )
            )
            return None, 1
        values: dict[str, Any] = {}
        bad = 0
        for spec, cell in zip(table.fields, row, strict=True):
            if cell is None or cell in spec.missing:
                if spec.constraints.get("required"):
                    diagnostics.append(
                        warning("GC-FDP-004", f"{spec.name}: required value missing", span=span)
                    )
                    bad += 1
                values[spec.name] = None
                continue
            try:
                value = cast(cell, spec)
            except CastError as exc:
                diagnostics.append(warning("GC-FDP-004", f"{spec.name}: {exc}", span=span))
                values[spec.name] = None
                bad += 1
                continue
            problem = check_constraints(value, spec)
            if problem:
                diagnostics.append(warning("GC-FDP-004", f"{spec.name}: {problem}", span=span))
                values[spec.name] = None
                bad += 1
                continue
            values[spec.name] = value
        return values, bad

    def _record(
        self,
        settings: Settings,
        modality: Modality,
        values: dict[str, Any],
        instant: Instant,
        source: str,
        number: int,
        diagnostics: list[Diagnostic],
        span: Span,
    ) -> dict[str, Any] | None:
        value = values[modality.field]
        if isinstance(value, float) and not math.isfinite(value):
            diagnostics.append(warning("GC-FDP-006", f"{modality.field}: {value}", span=span))
            return None
        reading = _reading(value, modality.strategy)
        try:
            binned = modality.strategy.apply(reading)
        except DiscretizationError as exc:
            diagnostics.append(warning("GC-FDP-006", f"{modality.field}: {exc}", span=span))
            return None
        if binned.clipped:
            diagnostics.append(
                warning(
                    "GC-OBS-003", f"{modality.field}: {reading} outside bins; clipped", span=span
                )
            )
        out: dict[str, Any] = {"type": "categorical", "index": binned.index}
        if binned.probabilities is not None:
            out["probabilities"] = list(binned.probabilities)
        raw: dict[str, Any] = {
            "resource": modality.resource,
            "row": number,
            "field": modality.field,
        }
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            raw["magnitude"] = float(value)
        else:
            raw["label"] = str(reading)
        record = build_record(
            settings,
            factor=modality.factor,
            value=out,
            instant=instant,
            content={**raw, "values": {k: v for k, v in values.items() if v is not None}},
            raw=raw,
            source=source,
            identity=f"fdp:{modality.resource}:{number}",
        )
        problems = schema_errors("observation", record)
        if problems:
            diagnostics.append(error("GC-OBS-002", "; ".join(problems), span=span))
            return None
        return record

    def _loss(
        self,
        tables: dict[str, Table],
        modalities: list[Modality],
        skipped: dict[str, str],
        violations: int,
        descriptor: Mapping[str, Any],
    ) -> LossReport:
        loss = LossReport(self.id, "ingest", self.manifest.fidelity("ingest") or Level.L1)
        used = {(m.resource, m.field) for m in modalities}
        unmapped = sorted(
            f"{t.name}/{f.name}"
            for t in tables.values()
            for f in t.fields
            if (t.name, f.name) not in used
        )
        if unmapped:
            loss.add(
                LossItem(
                    "LOSS-FDP-UNMAPPED",
                    LossSeverity.INFO,
                    f"{len(unmapped)} field(s) not in field_map (hashed into raw only): "
                    + ", ".join(unmapped[:20]),
                )
            )
        if skipped:
            loss.add(
                LossItem(
                    "LOSS-FDP-RESOURCE",
                    LossSeverity.WARN,
                    f"{len(skipped)} resource(s) not read: " + ", ".join(sorted(skipped)),
                )
            )
        if violations:
            loss.add(
                LossItem(
                    "LOSS-FDP-INVALID",
                    LossSeverity.WARN,
                    f"{violations} value(s) failing their type or constraints not observed",
                )
            )
        unique = any(f.constraints.get("unique") for t in tables.values() for f in t.fields)
        if unique or any(t.meta for t in tables.values()):
            loss.add(
                LossItem(
                    "LOSS-FDP-KEYS",
                    LossSeverity.INFO,
                    "primary, unique and foreign keys and unique constraints are not checked",
                )
            )
        patterns = sum(1 for t in tables.values() for f in t.fields if "pattern" in f.constraints)
        if patterns:
            loss.add(
                LossItem(
                    "LOSS-FDP-PATTERN",
                    LossSeverity.INFO,
                    f"{patterns} pattern constraint(s) not evaluated (untrusted regexes)",
                )
            )
        extra = sorted(
            set(descriptor) & {"contributors", "sources", "keywords", "image", "homepage"}
        )
        if extra:
            loss.add(
                LossItem("LOSS-FDP-METADATA", LossSeverity.INFO, "not carried: " + ", ".join(extra))
            )
        return loss
