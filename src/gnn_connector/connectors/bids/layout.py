"""BIDS layout rules for task events, audited against BIDS 1.11.2 (schema 2.0.0).

What this module checks is the subset of the BIDS schema
(``src/schema/rules/files/raw/events.yaml``, ``rules/tabular_data/events.yaml``,
``rules/json/dataset.yaml``, ``rules/entities.yaml``, ``objects/formats.yaml``)
that concerns ``*_events.tsv`` files; see ``docs/audits/bids.events.md``:

* file names ``sub-<label>[_ses-<label>]_task-<label>[_acq-<label>][_run-<index>]...
  _events.tsv``: entities in the schema's order, ``sub`` and ``task`` required,
  labels alphanumeric (``+`` allowed), indices digits;
* location ``sub-<label>/[ses-<label>/]<datatype>/`` with the file's own subject
  and session and a datatype that holds events (``beh``, ``eeg``, ``func``, ...);
* tabular rules: UTF-8, a header of unique, non-blank names, ``onset`` and
  ``duration`` first, ``n/a`` for missing values, numeric onsets, non-negative
  durations, one value per header column;
* ``dataset_description.json`` with ``Name`` and ``BIDSVersion``;
* JSON sidecars by the inheritance principle: every ``*_events.json`` at the
  file's level or above whose entities are a subset of the file's, merged from
  the top of the hierarchy down (lower levels override).

Nothing here follows symbolic links out of the dataset or reads files other
than events tables, their sidecars, ``dataset_description.json`` and
``*_scans.tsv``; the number of files and their sizes are capped (GC-PRF-001).
"""

from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from gnn_connector.core.sources import DEFAULT_MAX_BYTES

BIDS_VERSION = "1.11.2"
SCHEMA_VERSION = "2.0.0"
NA = "n/a"
MAX_FILES = 10_000
MAX_ROWS = 1_000_000
# rules/entities.yaml: the order entities take in a file name (the ones an events file may hold).
ENTITY_ORDER = (
    ("sub", "subject"),
    ("ses", "session"),
    ("task", "task"),
    ("acq", "acquisition"),
    ("ce", "ceagent"),
    ("rec", "reconstruction"),
    ("dir", "direction"),
    ("run", "run"),
    ("recording", "recording"),
)
ENTITY_KEYS = tuple(k for k, _ in ENTITY_ORDER)
INDEX_ENTITIES = frozenset({"run"})
REQUIRED_ENTITIES = ("sub", "task")
# rules/files/raw/events.yaml: datatypes whose directories hold events files.
EVENT_DATATYPES = frozenset({"beh", "eeg", "ieeg", "meg", "nirs", "func", "emg", "motion"})
LABEL = re.compile(r"^[A-Za-z0-9+]+$")
INDEX = re.compile(r"^[0-9]+$")


class BidsError(ValueError):
    """A file or dataset that breaks the audited BIDS rules."""


@dataclass(frozen=True)
class Entities:
    values: tuple[tuple[str, str], ...]
    suffix: str

    def get(self, key: str) -> str | None:
        return dict(self.values).get(key)

    @property
    def subject(self) -> str:
        return str(self.get("sub"))

    @property
    def stream(self) -> str:
        """The stream key: ``sub-01/ses-1/task-bandit/run-1`` (entities in order)."""
        return "/".join(f"{k}-{v}" for k, v in self.values)

    def subset_of(self, other: Entities) -> bool:
        mine, theirs = dict(self.values), dict(other.values)
        return self.suffix == other.suffix and all(theirs.get(k) == v for k, v in mine.items())


def parse_name(name: str, *, extension: str, data_file: bool = True) -> Entities:
    """Entities and suffix of ``name``; ``data_file`` requires ``sub`` and ``task``."""
    if not name.endswith(extension):
        raise BidsError(f"{name}: expected a {extension} file")
    stem = name[: -len(extension)]
    parts = stem.split("_")
    suffix = parts[-1]
    if suffix != "events":
        raise BidsError(f"{name}: suffix {suffix!r} is not events")
    values: list[tuple[str, str]] = []
    for part in parts[:-1]:
        key, sep, value = part.partition("-")
        if not sep or key not in ENTITY_KEYS:
            raise BidsError(f"{name}: {part!r} is not an entity an events file can hold")
        pattern = INDEX if key in INDEX_ENTITIES else LABEL
        if not pattern.match(value):
            raise BidsError(f"{name}: {key}-{value} is not a valid {pattern.pattern} value")
        values.append((key, value))
    keys = [k for k, _ in values]
    if len(set(keys)) != len(keys):
        raise BidsError(f"{name}: repeated entity")
    if keys != sorted(keys, key=ENTITY_KEYS.index):
        raise BidsError(f"{name}: entities out of the BIDS order {ENTITY_KEYS}")
    if data_file:
        missing = [k for k in REQUIRED_ENTITIES if k not in keys]
        if missing:
            raise BidsError(f"{name}: required entities missing: {missing}")
    return Entities(tuple(values), suffix)


@dataclass
class Table:
    """A BIDS TSV: header and rows of text, ``n/a`` kept as ``None``."""

    columns: list[str]
    rows: list[list[str | None]]

    def column(self, name: str) -> list[str | None]:
        index = self.columns.index(name)
        return [row[index] for row in self.rows]

    def records(self) -> list[dict[str, str | None]]:
        return [dict(zip(self.columns, row, strict=True)) for row in self.rows]


def read_tsv(data: bytes, name: str, *, events: bool = True, max_rows: int | None = None) -> Table:
    """A BIDS tabular file (common principles, Tabular files); events rules when ``events``."""
    max_rows = MAX_ROWS if max_rows is None else max_rows
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise BidsError(f"{name}: TSV files MUST be UTF-8 ({exc.reason})") from exc
    if text.startswith("﻿"):
        text = text[1:]
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    lines = [line[:-1] if line.endswith("\r") else line for line in lines]
    if not lines:
        raise BidsError(f"{name}: empty file; a TSV starts with a header line")
    columns = lines[0].split("\t")
    if any(not c.strip() for c in columns):
        raise BidsError(f"{name}: blank column name")
    if len(set(columns)) != len(columns):
        raise BidsError(f"{name}: duplicated column names")
    if events and columns[:2] != ["onset", "duration"]:
        raise BidsError(f"{name}: events files start with the columns onset, duration")
    if len(lines) - 1 > max_rows:
        raise BidsError(f"{name}: more than {max_rows} rows (GC-PRF-001)")
    rows: list[list[str | None]] = []
    for number, line in enumerate(lines[1:], start=2):
        cells = _cells(line)
        if len(cells) != len(columns):
            raise BidsError(f"{name}:{number}: {len(cells)} values for {len(columns)} columns")
        rows.append([None if c == NA else c for c in cells])
    if events:
        for number, row in enumerate(rows, start=2):
            _check_time(row[0], name, number, "onset", minimum=None)
            _check_time(row[1], name, number, "duration", minimum=0.0)
    return Table(columns, rows)


def _cells(line: str) -> list[str]:
    """Tab-separated values; a value with tabs is enclosed in double quotes."""
    if '"' not in line:
        return line.split("\t")
    cells, current, quoted, i = [], [], False, 0
    while i < len(line):
        char = line[i]
        if quoted:
            if char == '"' and line[i + 1 : i + 2] == '"':
                current.append('"')
                i += 1
            elif char == '"':
                quoted = False
            else:
                current.append(char)
        elif char == '"' and not current:
            quoted = True
        elif char == "\t":
            cells.append("".join(current))
            current = []
        else:
            current.append(char)
        i += 1
    cells.append("".join(current))
    return cells


def number(text: str | None, what: str) -> float | None:
    """A BIDS number (dot decimal separator, optional exponent) or ``None`` for ``n/a``."""
    if text is None:
        return None
    try:
        value = float(text)
    except ValueError:
        raise BidsError(f"{what}: {text!r} is not a number") from None
    if not math.isfinite(value):
        raise BidsError(f"{what}: {text!r} is not a finite number")
    return value


def _check_time(text: str | None, name: str, line: int, column: str, minimum: float | None) -> None:
    value = number(text, f"{name}:{line}: {column}")
    if value is not None and minimum is not None and value < minimum:
        raise BidsError(f"{name}:{line}: {column} {value} is below {minimum}")


def dataset_description(data: bytes, name: str = "dataset_description.json") -> dict[str, Any]:
    """``dataset_description.json``: a JSON object with ``Name`` and ``BIDSVersion``."""
    try:
        doc = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise BidsError(f"{name}: not JSON: {exc}") from exc
    if not isinstance(doc, dict):
        raise BidsError(f"{name}: not a JSON object")
    missing = [k for k in ("Name", "BIDSVersion") if not isinstance(doc.get(k), str)]
    if missing:
        raise BidsError(f"{name}: required fields missing: {missing}")
    return doc


def sidecar_object(data: bytes, name: str) -> dict[str, Any]:
    try:
        doc = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise BidsError(f"{name}: not JSON: {exc}") from exc
    if not isinstance(doc, dict):
        raise BidsError(f"{name}: a sidecar is a JSON object")
    return doc


@dataclass
class EventsFile:
    """One events table with its entities, location and merged sidecar."""

    path: str  # relative to the dataset root, POSIX separators
    entities: Entities
    data: bytes
    sidecar: dict[str, Any] = field(default_factory=dict)
    sidecars: list[str] = field(default_factory=list)  # applicable files, top first
    acq_time: str | None = None  # from the session's *_scans.tsv


@dataclass
class Dataset:
    root: Path
    description: dict[str, Any]
    files: list[EventsFile]
    ignored: list[str]


def _inside(root: Path, path: Path) -> bool:
    try:
        Path(os.path.realpath(path)).relative_to(root)
    except ValueError:
        return False
    return True


def _read(root: Path, path: Path, max_bytes: int) -> bytes:
    if not _inside(root, path) or not path.is_file():
        raise BidsError(f"{path.relative_to(root)}: not a regular file inside the dataset")
    size = path.stat().st_size
    if size > max_bytes:
        raise BidsError(f"{path.relative_to(root)}: {size} bytes; cap is {max_bytes} (GC-PRF-001)")
    return path.read_bytes()


def check_location(rel: Path, entities: Entities) -> None:
    """``sub-<label>/[ses-<label>/]<datatype>/<file>`` matching the file's entities."""
    parts = rel.parts[:-1]
    expected = [f"sub-{entities.subject}"]
    if entities.get("ses") is not None:
        expected.append(f"ses-{entities.get('ses')}")
    if list(parts[:-1]) != expected or len(parts) != len(expected) + 1:
        raise BidsError(f"{rel.as_posix()}: expected under {'/'.join(expected)}/<datatype>/")
    if parts[-1] not in EVENT_DATATYPES:
        raise BidsError(f"{rel.as_posix()}: datatype {parts[-1]!r} holds no events files")


def scan(root: Path, *, max_bytes: int = DEFAULT_MAX_BYTES, max_files: int = MAX_FILES) -> Dataset:
    """Every ``*_events.tsv`` of a raw dataset, with sidecars and acquisition times."""
    root = Path(os.path.realpath(root))
    if not root.is_dir():
        raise BidsError(f"{root}: not a directory")
    description = dataset_description(_read(root, root / "dataset_description.json", max_bytes))
    found: list[Path] = []
    ignored: list[str] = []
    for subject in sorted(root.glob("sub-*")):
        if not subject.is_dir() or not _inside(root, subject):
            continue
        for path in sorted(subject.rglob("*")):
            rel = path.relative_to(root)
            if any(part.startswith(".") for part in rel.parts) or path.is_dir():
                continue
            if path.name.endswith("_events.tsv"):
                found.append(path)
            elif not path.name.endswith(("_events.json", "_scans.tsv")):
                ignored.append(rel.as_posix())
            if len(found) > max_files:
                raise BidsError(f"more than {max_files} events files (GC-PRF-001)")
    files = []
    for path in found:
        rel = path.relative_to(root)
        entities = parse_name(path.name, extension=".tsv")
        check_location(rel, entities)
        events = EventsFile(rel.as_posix(), entities, _read(root, path, max_bytes))
        _attach_sidecars(root, path, events, max_bytes)
        events.acq_time = _acq_time(root, rel, entities, max_bytes)
        files.append(events)
    return Dataset(root, description, files, ignored)


def _attach_sidecars(root: Path, path: Path, events: EventsFile, max_bytes: int) -> None:
    """Inheritance principle: applicable ``*_events.json`` files merged top-down."""
    parts = path.relative_to(root).parts
    directories = [root] + [root / Path(*parts[:i]) for i in range(1, len(parts))]
    for directory in directories:
        applicable = []
        for candidate in sorted(directory.glob("*_events.json")):
            try:
                entities = parse_name(candidate.name, extension=".json", data_file=False)
            except BidsError:
                continue
            if entities.subset_of(events.entities):
                applicable.append(candidate)
        if len(applicable) > 1:
            names = [p.relative_to(root).as_posix() for p in applicable]
            raise BidsError(f"{events.path}: several sidecars apply at one level: {names}")
        for candidate in applicable:
            rel = candidate.relative_to(root).as_posix()
            events.sidecar.update(sidecar_object(_read(root, candidate, max_bytes), rel))
            events.sidecars.append(rel)


def _acq_time(root: Path, rel: Path, entities: Entities, max_bytes: int) -> str | None:
    """``acq_time`` of the file's row in the session's ``*_scans.tsv``, if any."""
    session_dir = (
        root / rel.parts[0] if entities.get("ses") is None else root / Path(*rel.parts[:2])
    )
    prefix = f"sub-{entities.subject}" + (
        f"_ses-{entities.get('ses')}" if entities.get("ses") is not None else ""
    )
    scans = session_dir / f"{prefix}_scans.tsv"
    if not scans.is_file():
        return None
    table = read_tsv(_read(root, scans, max_bytes), scans.name, events=False)
    if "filename" not in table.columns or "acq_time" not in table.columns:
        return None
    # schema 2.0.0: filename is participant_relative; session-relative names are still common
    names = {
        Path(*rel.parts[len(session_dir.relative_to(root).parts) :]).as_posix(),
        Path(*rel.parts[1:]).as_posix(),
    }
    for row in table.records():
        if row.get("filename") in names:
            return row.get("acq_time")
    return None
