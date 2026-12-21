"""``darwincore.occ``: Darwin Core Archive occurrences as spatial observations (SPEC 23.5, #87).

Input is a Darwin Core Archive (zip) whose ``meta.xml`` declares an Occurrence core;
the core file is read with the declared delimiter, enclosure, encoding and
header lines. The archive is read in memory with caps on members, declared
sizes (per member and in total) and compression ratios; symbolic links,
encrypted and duplicate members are refused, only ``meta.xml``, ``eml.xml``
and the core file are read, nothing is extracted and no ``<location>`` URL is
fetched.

Each occurrence with ``decimalLatitude``/``decimalLongitude`` becomes an
observation record whose value is a cell of the declared spatial index
(:mod:`gnn_connector.core.spatial`, ``Options.params["spatial"]``). With
``coordinateUncertaintyInMeters`` the assignment is soft: the uncertainty
circle is approximated by the uniform square of equal area, and each cell gets
the fraction of that square it holds (equirectangular degrees; mass outside
the grid is dropped and the rest renormalized). The record's index is the most
probable cell. ``eventDate`` becomes the time (UTC; the start of a partial date
or interval, with the precision reported); ``identificationVerificationStatus``
maps to a trust tier through the ``biodiversity`` profile.

The GBIF API (an S1 read) is not implemented.
"""

from __future__ import annotations

import csv
import io
import math
import re
import stat
import zipfile
import zlib
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

from gnn_connector.connectors import xmlsafe
from gnn_connector.connectors.base import Connector, Options, Source
from gnn_connector.connectors.taskmodel import identifier
from gnn_connector.core import spatial
from gnn_connector.core.diagnostics import Diagnostic, Span, error, warning
from gnn_connector.core.hashing import canonical_json, sha256_bytes
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import Artifact, OperationResult
from gnn_connector.core.schemas import schema_errors
from gnn_connector.core.time import Clock, TimeError, normalize
from gnn_connector.runtime.streams import ObservationStream, record_id
from gnn_connector.trust.tiers import TrustError, assign_tier, load_profile

DWC = "http://rs.tdwg.org/dwc/terms/"
OCCURRENCE = DWC + "Occurrence"
TEXT_NS = "http://rs.tdwg.org/dwc/text/"
MAX_MEMBERS = 1_000
MAX_MEMBER_BYTES = 256 * 1024 * 1024
MAX_TOTAL_BYTES = 1024 * 1024 * 1024  # declared uncompressed bytes of all members (zip bombs)
MAX_RATIO = 200  # uncompressed / compressed, per member (zip bombs)
MAX_ROWS = 1_000_000
MAX_SOFT_CELLS = 10_000
METERS_PER_DEGREE = 2 * math.pi * 6_371_008.8 / 360  # mean Earth radius, spherical
ENCODINGS = {
    "utf-8": "utf-8",
    "utf8": "utf-8",
    "utf-16": "utf-16",
    "iso-8859-1": "iso-8859-1",
    "latin-1": "iso-8859-1",
    "windows-1252": "cp1252",
    "cp1252": "cp1252",
}
WGS84 = {"wgs84", "epsg:4326", "wgs 84", "world geodetic system 1984"}
KEPT = (
    "occurrenceID",
    "scientificName",
    "taxonID",
    "basisOfRecord",
    "individualCount",
    "sex",
    "lifeStage",
    "eventDate",
    "decimalLatitude",
    "decimalLongitude",
    "coordinateUncertaintyInMeters",
    "geodeticDatum",
    "identificationVerificationStatus",
    "occurrenceStatus",
)
ABSENT = {"absent", "notdetected", "not detected"}
_DATE = re.compile(r"^(\d{4})(?:-(\d{2})(?:-(\d{2}))?)?$")
_MINUTES = re.compile(r"^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2})(Z|[+-]\d{2}:?\d{2})?$")
_OFFSET = re.compile(r"T.*(Z|[+-]\d{2}:?\d{2})$")


class DwcError(ValueError):
    def __init__(self, message: str, code: str = "GC-DWC-001") -> None:
        super().__init__(message)
        self.code = code


def _escape(text: str) -> str:
    return text.replace("\\t", "\t").replace("\\n", "\n").replace("\\r", "\r")


@dataclass
class CoreFile:
    location: str
    delimiter: str
    enclosure: str
    lines: str
    encoding: str
    header_lines: int
    date_format: str
    fields: dict[int, str]  # column -> term local name
    defaults: dict[str, str]
    extensions: list[str] = field(default_factory=list)


def read_meta(data: bytes) -> CoreFile:
    try:
        root = xmlsafe.parse(data)
    except xmlsafe.XmlError as exc:
        raise DwcError(f"meta.xml: {exc}") from exc
    if xmlsafe.local(root.tag) != "archive":
        raise DwcError("meta.xml: the root element is not <archive>")
    cores = xmlsafe.children(root, "core")
    if len(cores) != 1:
        raise DwcError("meta.xml: an archive has exactly one <core>")
    core = cores[0]
    row_type = core.get("rowType")
    if row_type != OCCURRENCE:
        raise DwcError(f"core rowType {row_type!r} is not dwc:Occurrence", "GC-DWC-UNSUPPORTED")
    files = xmlsafe.child(core, "files")
    locations = [] if files is None else [(e.text or "").strip() for e in files]
    if len(locations) != 1 or not locations[0]:
        raise DwcError("meta.xml: the core names exactly one file (more is not supported)")
    encoding = ENCODINGS.get((core.get("encoding") or "UTF-8").strip().lower())
    if encoding is None:
        raise DwcError(f"meta.xml: unsupported encoding {core.get('encoding')!r}")
    try:
        header_lines = int(core.get("ignoreHeaderLines") or "0")
    except ValueError as exc:
        raise DwcError("meta.xml: ignoreHeaderLines is an integer") from exc
    if header_lines < 0:
        raise DwcError("meta.xml: ignoreHeaderLines cannot be negative")
    fields: dict[int, str] = {}
    defaults: dict[str, str] = {}
    for item in xmlsafe.children(core, "field"):
        term = item.get("term") or ""
        name = term.rsplit("/", 1)[-1]
        if item.get("index") is not None:
            try:
                index = int(item.get("index") or "")
            except ValueError as exc:
                raise DwcError(f"meta.xml: field {term}: index is an integer") from exc
            if index < 0 or index in fields:
                raise DwcError(f"meta.xml: negative or repeated field index {index}")
            fields[index] = name
        if item.get("default") is not None:
            defaults[name] = str(item.get("default"))
    if not fields:
        raise DwcError("meta.xml: the core maps no column")
    return CoreFile(
        location=locations[0],
        delimiter=_escape(core.get("fieldsTerminatedBy", ",")),
        enclosure=core.get("fieldsEnclosedBy", '"'),
        lines=_escape(core.get("linesTerminatedBy", "\\n")),
        encoding=encoding,
        header_lines=header_lines,
        date_format=core.get("dateFormat", "YYYY-MM-DD"),
        fields=fields,
        defaults=defaults,
        extensions=[str(e.get("rowType")) for e in xmlsafe.children(root, "extension")],
    )


@dataclass
class DwcArchive:
    """A checked archive: members are read on demand, each with its declared size enforced."""

    archive: zipfile.ZipFile
    infos: dict[str, zipfile.ZipInfo]

    def __contains__(self, name: object) -> bool:
        return name in self.infos

    def read(self, name: str) -> bytes:
        info = self.infos[name]
        try:
            with self.archive.open(info) as handle:
                content = handle.read(MAX_MEMBER_BYTES + 1)
        except (zipfile.BadZipFile, OSError, RuntimeError, NotImplementedError, zlib.error) as exc:
            raise DwcError(f"member {name}: unreadable: {exc}") from exc
        if len(content) > MAX_MEMBER_BYTES or len(content) != info.file_size:
            raise DwcError(f"member {name}: larger than declared (GC-PRF-001)")
        return content

    def get(self, name: str) -> bytes | None:
        return self.read(name) if name in self.infos else None


def open_archive(data: bytes) -> DwcArchive:
    """A DwC-A checked under caps before any member is read; never extracted."""
    try:
        archive = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile as exc:
        raise DwcError(f"not a zip archive: {exc}") from exc
    members = archive.infolist()
    if len(members) > MAX_MEMBERS:
        raise DwcError(f"more than {MAX_MEMBERS} members (GC-PRF-001)")
    infos: dict[str, zipfile.ZipInfo] = {}
    total = 0
    for info in members:
        if info.is_dir():
            continue
        name = PurePosixPath(info.filename)
        if name.is_absolute() or ".." in name.parts:
            raise DwcError(f"member {info.filename!r} escapes the archive")
        if stat.S_ISLNK(info.external_attr >> 16):
            raise DwcError(f"member {info.filename!r} is a symbolic link")
        if info.flag_bits & 0x1:
            raise DwcError(f"member {info.filename!r} is encrypted")
        if name.as_posix() in infos:
            raise DwcError(f"member {info.filename!r} appears twice")
        if info.file_size > MAX_MEMBER_BYTES:
            raise DwcError(f"member {info.filename}: {info.file_size} bytes (GC-PRF-001)")
        if info.compress_size and info.file_size / info.compress_size > MAX_RATIO:
            raise DwcError(f"member {info.filename}: compression ratio above {MAX_RATIO}")
        total += info.file_size
        if total > MAX_TOTAL_BYTES:
            raise DwcError(f"more than {MAX_TOTAL_BYTES} uncompressed bytes (GC-PRF-001)")
        infos[name.as_posix()] = info
    return DwcArchive(archive, infos)


def read_rows(core: CoreFile, data: bytes) -> list[dict[str, str]]:
    try:
        text = data.decode(core.encoding)
    except UnicodeDecodeError as exc:
        raise DwcError(f"{core.location}: not {core.encoding}: {exc.reason}") from exc
    if text.startswith("﻿"):
        text = text[1:]
    if core.lines not in ("\n", "\r\n"):
        text = text.replace(core.lines, "\n")
    if len(core.delimiter) != 1:
        raise DwcError(f"fieldsTerminatedBy {core.delimiter!r} is not one character")
    if core.enclosure and len(core.enclosure) != 1:
        raise DwcError(f"fieldsEnclosedBy {core.enclosure!r} is not one character")
    reader = csv.reader(
        io.StringIO(text),
        delimiter=core.delimiter,
        quotechar=core.enclosure or None,
        quoting=csv.QUOTE_MINIMAL if core.enclosure else csv.QUOTE_NONE,
    )
    rows: list[dict[str, str]] = []
    try:
        for number, cells in enumerate(reader):
            if number < core.header_lines or not cells or cells == [""]:
                continue
            if len(rows) >= MAX_ROWS:
                raise DwcError(f"more than {MAX_ROWS} occurrences (GC-PRF-001)")
            row = dict(core.defaults)
            for index, term in core.fields.items():
                if index < len(cells) and cells[index].strip():
                    row[term] = cells[index].strip()
            row["_line"] = str(number + 1)
            rows.append(row)
    except csv.Error as exc:
        raise DwcError(f"{core.location}: {exc}") from exc
    return rows


def event_time(text: str, clock: Clock | None) -> tuple[str, str, bool]:
    """(UTC time, precision, had an offset) of an ISO 8601 eventDate (interval start)."""
    start = text.split("/", 1)[0].strip()
    interval = "/" in text
    match = _DATE.match(start)
    if match:
        year, month, day = match.groups()
        stamp = f"{year}-{month or '01'}-{day or '01'}T00:00:00"
        precision = "day" if day else "month" if month else "year"
        instant = normalize(stamp, clock)
        return instant.utc, "interval" if interval else precision, False
    minutes = _MINUTES.match(start)
    if minutes:  # ISO 8601 allows hh:mm; the time service wants seconds
        start = f"{minutes.group(1)}:00{minutes.group(2) or ''}"
    offset = bool(_OFFSET.search(start))
    instant = normalize(start, clock)
    return instant.utc, "interval" if interval else "instant", offset


def soft_cells(
    index: spatial.LatLonGrid, lat: float, lon: float, radius_m: float
) -> tuple[list[float], float]:
    """Cell probabilities of the equal-area square of the uncertainty circle; kept mass."""
    side = radius_m * math.sqrt(math.pi)
    dlat = side / METERS_PER_DEGREE / 2
    dlon = side / (METERS_PER_DEGREE * max(math.cos(math.radians(lat)), 1e-9)) / 2
    south, north = lat - dlat, lat + dlat
    west, east = lon - dlon, lon + dlon
    total = (north - south) * (east - west)
    probabilities = [0.0] * index.size
    row0 = max(0, math.floor((south - index.south) / index.cell_deg))
    row1 = min(index.rows - 1, math.floor((north - index.south) / index.cell_deg))
    col0 = max(0, math.floor((west - index.west) / index.cell_deg))
    col1 = min(index.cols - 1, math.floor((east - index.west) / index.cell_deg))
    kept = 0.0
    for row in range(row0, row1 + 1):
        for col in range(col0, col1 + 1):
            cell = row * index.cols + col
            s, w, n, e = index.bounds(cell)
            overlap = max(0.0, min(n, north) - max(s, south)) * max(
                0.0, min(e, east) - max(w, west)
            )
            if overlap > 0:
                probabilities[cell] = overlap / total
                kept += overlap / total
    if kept > 0:
        probabilities = [p / kept for p in probabilities]
    return probabilities, kept


class DarwincoreOccConnector(Connector):
    def ingest(self, src: Source, opts: Options | None = None) -> OperationResult:
        params = dict(opts.params) if opts else {}
        try:
            profile = load_profile(params.get("trust_profile", "biodiversity"))
        except (TrustError, OSError) as exc:
            return OperationResult.failed("ingest", self.id, f"trust profile: {exc}")
        declaration = params.get("spatial")
        try:
            if not isinstance(declaration, Mapping):
                raise DwcError("needs a spatial index declaration (param spatial)", "GC-DWC-003")
            grid = spatial.index_from_declaration(declaration)
            clock = Clock.from_dict(params["clock"]) if params.get("clock") else None
            members = open_archive(src.data)
            if "meta.xml" not in members:
                raise DwcError("the archive has no meta.xml")
            core = read_meta(members.read("meta.xml"))
            if core.location.startswith(("http://", "https://", "ftp://", "/")):
                raise DwcError(f"core location {core.location!r} is not a member of the archive")
            if core.location not in members:
                raise DwcError(f"the core file {core.location!r} is not in the archive")
            rows = read_rows(core, members.read(core.location))
            eml = members.get("eml.xml")
        except (spatial.SpatialError, TimeError) as exc:
            return self._fail(src, str(exc), "GC-DWC-003")
        except DwcError as exc:
            if exc.code == "GC-DWC-UNSUPPORTED":
                return OperationResult.unsupported("ingest", self.id, str(exc))
            return self._fail(src, str(exc), exc.code)
        if not isinstance(grid, spatial.LatLonGrid):
            return self._fail(src, "occurrences need a latlon_grid index", "GC-DWC-003")
        taxa: Mapping[str, str] = params.get("taxa") or {}
        default_factor = str(params.get("factor", "occurrence"))
        loss = LossReport(self.id, "ingest", self.claimed_level("ingest"))
        lost: dict[str, set[str]] = {}
        diagnostics: list[Diagnostic] = []
        records: list[dict[str, Any]] = []
        for row in rows:
            line = row.pop("_line")
            where = f"{core.location}:{line}"
            name = row.get("scientificName") or row.get("taxonID") or "unknown"
            if taxa and name not in taxa:
                lost.setdefault("LOSS-DWC-TAXON-UNMAPPED", set()).add(name)
                continue
            factor = taxa.get(name, default_factor) if taxa else default_factor
            if (row.get("occurrenceStatus") or "").strip().lower() in ABSENT:
                lost.setdefault("LOSS-DWC-ABSENCE", set()).add(where)
                continue
            try:
                record = self._record(row, where, factor, grid, clock, profile, params, lost)
            except (DwcError, TimeError, ValueError) as exc:
                diagnostics.append(
                    warning("GC-DWC-004", f"{where}: {exc}", span=Span(file=src.name, path=where))
                )
                lost.setdefault("LOSS-DWC-ROW-SKIPPED", set()).add(where)
                continue
            if record is not None:
                records.append(record)
        unmapped = sorted({*core.fields.values(), *core.defaults} - set(KEPT))
        if unmapped:
            lost.setdefault("LOSS-DWC-TERM-UNMAPPED", set()).update(unmapped)
        if core.extensions:
            lost.setdefault("LOSS-DWC-EXTENSION", set()).update(core.extensions)
        if core.date_format.upper() != "YYYY-MM-DD":
            lost.setdefault("LOSS-DWC-DATE-FORMAT", set()).add(core.date_format)
        self._loss(loss, lost)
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
            artifacts=[Artifact("observations.jsonl", "application/x-ndjson", body)],
            data={
                "records": len(records),
                "occurrences": len(rows),
                "written": written,
                "spatial": {"declaration": grid.declaration(), "hash": spatial.index_hash(grid)},
                "dataset": _eml(eml),
                "trust_profile": profile.name,
                "trust_profile_hash": profile.hash,
            },
        ).settle()

    def _fail(self, src: Source, reason: str, code: str = "GC-DWC-001") -> OperationResult:
        return OperationResult.failed(
            "ingest", self.id, reason, [error(code, reason, span=Span(src.name))]
        )

    def _record(
        self,
        row: dict[str, str],
        where: str,
        factor: str,
        grid: spatial.LatLonGrid,
        clock: Clock | None,
        profile: Any,
        params: Mapping[str, Any],
        lost: dict[str, set[str]],
    ) -> dict[str, Any] | None:
        if "decimalLatitude" not in row or "decimalLongitude" not in row:
            lost.setdefault("LOSS-DWC-NO-COORDINATES", set()).add(where)
            return None
        lat, lon = float(row["decimalLatitude"]), float(row["decimalLongitude"])
        if not (math.isfinite(lat) and math.isfinite(lon)):
            raise DwcError("coordinates are not finite numbers")
        datum = (row.get("geodeticDatum") or "").strip().lower()
        if datum and datum not in WGS84:
            lost.setdefault("LOSS-DWC-DATUM", set()).add(row["geodeticDatum"])
        if row.get("dataGeneralizations") or row.get("informationWithheld"):
            lost.setdefault("LOSS-DWC-GENERALIZED", set()).add(where)
        try:
            cell = grid.cell((lat, lon))
        except spatial.SpatialError:
            lost.setdefault("LOSS-DWC-OUTSIDE-GRID", set()).add(where)
            return None
        value: dict[str, Any] = {"type": "categorical", "index": cell}
        uncertainty = row.get("coordinateUncertaintyInMeters")
        if uncertainty is not None:
            radius = float(uncertainty)
            if not (math.isfinite(radius) and radius > 0):
                raise DwcError(f"coordinateUncertaintyInMeters {uncertainty!r} is not positive")
            if grid.size > MAX_SOFT_CELLS:
                lost.setdefault("LOSS-DWC-UNCERTAINTY-IGNORED", set()).add(where)
            else:
                probabilities, inside = soft_cells(grid, lat, lon, radius)
                if inside < 1.0 - 1e-9:
                    lost.setdefault("LOSS-DWC-UNCERTAINTY-CLIPPED", set()).add(where)
                best = max(range(len(probabilities)), key=lambda i: (probabilities[i], -i))
                value = {"type": "categorical", "index": best, "probabilities": probabilities}
        if "eventDate" not in row:
            raise DwcError("no eventDate")
        time, precision, offset = event_time(row["eventDate"], clock)
        if precision not in ("instant", "day"):
            lost.setdefault("LOSS-DWC-DATE-PRECISION", set()).add(where)
        if precision == "instant" and not offset:
            lost.setdefault("LOSS-DWC-LOCAL-TIME", set()).add(where)
        status = row.get("identificationVerificationStatus") or "declared"
        signed = bool(params.get("signed", False))
        assignment = assign_tier(
            status.strip(),
            str(params.get("trust_mapping", "dwc_verification")),
            profile,
            signed=signed,
        )
        trust: dict[str, Any] = {"tier": assignment.tier.value, "signed": signed, "basis": []}
        if assignment.capped_from is not None:
            trust["capped_from"] = assignment.capped_from.value
        kept = {k: row[k] for k in KEPT if k in row}
        raw_hash = sha256_bytes(canonical_json(kept))
        source = row.get("occurrenceID") or where
        record: dict[str, Any] = {
            "obs_version": "0.1",
            "record_id": record_id(raw_hash, time, source),
            "time": time,
            "time_source": "declared",
            "factor": identifier(factor),
            "value": value,
            "raw": {
                "hash": raw_hash,
                "position": [lat, lon],
                "date_precision": precision,
                **{
                    k: v
                    for k, v in kept.items()
                    if k not in ("decimalLatitude", "decimalLongitude")
                },
            },
            "trust": trust,
            "source": source,
            "provenance_ref": f"gc:entity:{raw_hash.split(':', 1)[1]}",
            "connector": self.id,
        }
        problems = schema_errors("observation", record)
        if problems:
            raise DwcError("; ".join(problems))
        return record

    def _loss(self, loss: LossReport, lost: dict[str, set[str]]) -> None:
        details = {
            "LOSS-DWC-ABSENCE": (LossSeverity.WARN, "absence records are not cell observations"),
            "LOSS-DWC-NO-COORDINATES": (LossSeverity.WARN, "occurrences without coordinates"),
            "LOSS-DWC-OUTSIDE-GRID": (LossSeverity.WARN, "occurrences outside the spatial index"),
            "LOSS-DWC-ROW-SKIPPED": (LossSeverity.WARN, "rows that could not be read"),
            "LOSS-DWC-DATUM": (
                LossSeverity.WARN,
                "coordinates in a datum other than WGS84 are used without transformation",
            ),
            "LOSS-DWC-GENERALIZED": (
                LossSeverity.WARN,
                "coordinates or details generalized or withheld by the publisher",
            ),
            "LOSS-DWC-UNCERTAINTY-CLIPPED": (
                LossSeverity.INFO,
                "uncertainty mass outside the spatial index dropped (renormalized)",
            ),
            "LOSS-DWC-UNCERTAINTY-IGNORED": (
                LossSeverity.WARN,
                f"indexes above {MAX_SOFT_CELLS} cells get hard cells",
            ),
            "LOSS-DWC-DATE-PRECISION": (
                LossSeverity.INFO,
                "partial dates and intervals are placed at their start",
            ),
            "LOSS-DWC-LOCAL-TIME": (
                LossSeverity.INFO,
                "times without an offset read in the declared clock zone (default UTC)",
            ),
            "LOSS-DWC-DATE-FORMAT": (
                LossSeverity.WARN,
                "dateFormat hints other than YYYY-MM-DD are not applied",
            ),
            "LOSS-DWC-TERM-UNMAPPED": (LossSeverity.INFO, "terms not carried on records"),
            "LOSS-DWC-TAXON-UNMAPPED": (LossSeverity.INFO, "taxa outside the taxa map"),
            "LOSS-DWC-EXTENSION": (LossSeverity.INFO, "extension files are not read"),
        }
        for code, scopes in sorted(lost.items()):
            severity, detail = details[code]
            loss.add(LossItem(code, severity, detail, scope=",".join(sorted(scopes))))


def _eml(data: bytes | None) -> dict[str, Any]:
    """Title and intellectual rights from the archive's EML metadata, when readable."""
    if data is None:
        return {}
    try:
        root = xmlsafe.parse(data)
    except xmlsafe.XmlError:
        return {"eml": "unreadable"}
    dataset = xmlsafe.child(root, "dataset")
    if dataset is None:
        return {}
    out: dict[str, Any] = {}
    title = xmlsafe.child_text(dataset, "title")
    if title:
        out["title"] = title
    rights = xmlsafe.child(dataset, "intellectualRights")
    if rights is not None:
        out["intellectual_rights"] = " ".join("".join(rights.itertext()).split())
    return out
