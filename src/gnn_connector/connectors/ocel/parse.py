"""OCEL 2.0 in its three serializations -> :class:`OcelLog` (one in-memory form).

* JSON: ``objectTypes``/``eventTypes`` (``name``, ``attributes`` of ``name``
  and ``type``), ``objects`` (``id``, ``type``, ``attributes`` of ``name``,
  ``time``, ``value``, ``relationships`` of ``objectId``, ``qualifier``) and
  ``events`` (``id``, ``type``, ``time``, ``attributes`` of ``name``,
  ``value``, ``relationships``).
* XML (read with DTDs and entities forbidden, GC-SAF-010): ``<log>`` with
  ``<object-types>``, ``<event-types>``, ``<objects>`` and ``<events>``;
  relationships are ``<relationship object-id=... qualifier=...>`` inside
  ``<objects>``; attribute values are element text.
* SQLite: the database is deserialized into memory (never a file handle on
  the input), made ``query_only``, and read through a fixed list of
  ``SELECT`` statements under an authorizer that denies every action but
  reading (no pragmas, functions, writes or attached databases). Type tables
  (``event_<map>``, ``object_<map>``) are read only when ``event_map_type`` /
  ``object_map_type`` name them and ``sqlite_master`` lists them as tables.

Attribute values are canonicalized by their declared type (numbers, booleans,
times), so one log gives the same observations in every serialization.
"""

from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any
from xml.etree.ElementTree import Element, ParseError

from defusedxml import DefusedXmlException
from defusedxml.ElementTree import fromstring

from gnn_connector.core.time import TimeError, to_utc_text

MAX_EVENTS = 1_000_000  # GC-PRF-001, as xes.log
MAX_OBJECTS = 1_000_000
MAX_RELATIONS = 5_000_000
SQLITE_MAGIC = b"SQLite format 3\x00"
EPOCH = "1970-01-01T00:00:00Z"
SQLITE_STEPS = 50_000  # progress-handler callbacks of SQLITE_PERIOD VM instructions each
SQLITE_PERIOD = 1_000


class OcelError(ValueError):
    pass


@dataclass
class OcelEvent:
    id: str
    type: str
    time: Any  # as written (text, or a number in SQLite)
    attributes: dict[str, Any] = field(default_factory=dict)
    relationships: list[tuple[str, str | None]] = field(default_factory=list)


@dataclass
class OcelObject:
    id: str
    type: str
    attributes: list[tuple[str, Any, Any]] = field(default_factory=list)  # (name, time, value)
    relationships: list[tuple[str, str | None]] = field(default_factory=list)


@dataclass
class OcelLog:
    format: str
    event_types: dict[str, dict[str, str]] = field(default_factory=dict)
    object_types: dict[str, dict[str, str]] = field(default_factory=dict)
    events: list[OcelEvent] = field(default_factory=list)
    objects: dict[str, OcelObject] = field(default_factory=dict)

    def add_event(self, event: OcelEvent) -> None:
        if len(self.events) >= MAX_EVENTS:
            raise OcelError(f"more than {MAX_EVENTS} events (GC-PRF-001)")
        self.events.append(event)

    def add_object(self, obj: OcelObject) -> None:
        if obj.id in self.objects:
            raise OcelError(f"duplicate object id {obj.id!r}")
        if len(self.objects) >= MAX_OBJECTS:
            raise OcelError(f"more than {MAX_OBJECTS} objects (GC-PRF-001)")
        self.objects[obj.id] = obj


def sniff(data: bytes) -> str:
    if data.startswith(SQLITE_MAGIC):
        return "sqlite"
    head = data.lstrip()[:1]
    if head in (b"{", b"["):
        return "json"
    if head == b"<":
        return "xml"
    raise OcelError("not an OCEL 2.0 JSON, XML or SQLite file")


def parse_ocel(data: bytes, form: str | None = None) -> OcelLog:
    form = form or sniff(data)
    if form == "json":
        return _json(data)
    if form == "xml":
        return _xml(data)
    if form == "sqlite":
        return _sqlite(data)
    raise OcelError(f"unknown OCEL format {form!r} (json, xml, sqlite)")


# -- canonical values ------------------------------------------------------------
NUMERIC = {"float", "double", "int", "integer", "boolean", "real"}


def canonical(value: Any, kind: str | None) -> Any:
    """A value in the form every serialization agrees on, by its declared type group.

    Numbers, integers and booleans share one form (SQLite stores booleans as
    integers and declares only column types): ``1``, ``0``, ``129.9``. Times are
    UTC text. Everything else is text.
    """
    if value is None:
        return None
    kind = (kind or "string").lower()
    if kind in ("time", "date", "timestamp"):
        try:
            return to_utc_text(str(value).strip())
        except TimeError:
            return str(value)
    if kind in NUMERIC:
        if isinstance(value, bool):
            return "1" if value else "0"
        text = str(value).strip().lower()
        if text in ("true", "false"):
            return "1" if text == "true" else "0"
        try:
            number = float(text)
        except ValueError:
            return str(value)
        if number.is_integer() and abs(number) < 2**53:
            return str(int(number))
        return repr(number)
    return str(value)


def _require(item: Any, key: str, kind: type, where: str) -> Any:
    if not isinstance(item, dict) or not isinstance(item.get(key), kind):
        raise OcelError(f"{where}: {key!r} must be a {kind.__name__}")
    return item[key]


def _types(items: Any, where: str) -> dict[str, dict[str, str]]:
    if not isinstance(items, list):
        raise OcelError(f"{where} must be a list")
    out: dict[str, dict[str, str]] = {}
    for item in items:
        name = str(_require(item, "name", str, where))
        attrs = item.get("attributes") or []
        if not isinstance(attrs, list):
            raise OcelError(f"{where} {name}: attributes must be a list")
        out[name] = {
            str(_require(a, "name", str, f"{where} {name}")): str(a.get("type", "string"))
            for a in attrs
        }
    return out


def _relations(items: Any, where: str) -> list[tuple[str, str | None]]:
    if items is None:
        return []
    if not isinstance(items, list):
        raise OcelError(f"{where}: relationships must be a list")
    out = []
    for item in items:
        target = _require(item, "objectId", str, where)
        qualifier = item.get("qualifier")
        out.append((str(target), None if qualifier is None else str(qualifier)))
    return out


def _json(data: bytes) -> OcelLog:
    try:
        doc = json.loads(data)
    except (ValueError, UnicodeDecodeError) as exc:
        raise OcelError(f"malformed JSON: {exc}") from None
    if not isinstance(doc, dict) or not isinstance(doc.get("events"), list):
        raise OcelError("not an OCEL 2.0 JSON log (no 'events' list)")
    if not isinstance(doc.get("objects", []), list):
        raise OcelError("'objects' must be a list")
    log = OcelLog(
        "json",
        _types(doc.get("eventTypes", []), "eventTypes"),
        _types(doc.get("objectTypes", []), "objectTypes"),
    )
    for item in doc.get("objects", []):
        oid = str(_require(item, "id", str, "object"))
        attrs = item.get("attributes") or []
        if not isinstance(attrs, list):
            raise OcelError(f"object {oid}: attributes must be a list")
        log.add_object(
            OcelObject(
                oid,
                str(_require(item, "type", str, f"object {oid}")),
                [
                    (str(_require(a, "name", str, f"object {oid}")), a.get("time"), a.get("value"))
                    for a in attrs
                ],
                _relations(item.get("relationships"), f"object {oid}"),
            )
        )
    for item in doc["events"]:
        eid = str(_require(item, "id", str, "event"))
        attrs = item.get("attributes") or []
        if not isinstance(attrs, list):
            raise OcelError(f"event {eid}: attributes must be a list")
        log.add_event(
            OcelEvent(
                eid,
                str(_require(item, "type", str, f"event {eid}")),
                _require(item, "time", str, f"event {eid}"),
                {str(_require(a, "name", str, f"event {eid}")): a.get("value") for a in attrs},
                _relations(item.get("relationships"), f"event {eid}"),
            )
        )
    return log


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _children(element: Element, name: str) -> Iterator[Element]:
    return (c for c in element if _local(str(c.tag)) == name)


def _xml_types(section: Element | None, tag: str) -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    for item in _children(section, tag) if section is not None else ():
        name = item.get("name")
        if name is None:
            raise OcelError(f"<{tag}> without a name")
        out[name] = {
            str(a.get("name")): str(a.get("type", "string"))
            for attrs in _children(item, "attributes")
            for a in _children(attrs, "attribute")
        }
    return out


def _xml_relations(element: Element) -> list[tuple[str, str | None]]:
    out = []
    for group in _children(element, "objects"):
        for rel in group:
            target = rel.get("object-id")
            if _local(str(rel.tag)) != "relationship" or target is None:
                raise OcelError(f"<{_local(str(rel.tag))}> is not a relationship with object-id")
            out.append((target, rel.get("qualifier")))
    return out


def _xml(data: bytes) -> OcelLog:
    try:
        root = fromstring(data, forbid_dtd=True, forbid_entities=True, forbid_external=True)
    except DefusedXmlException as exc:
        raise OcelError(f"unsafe XML refused (GC-SAF-010): {type(exc).__name__}") from exc
    except ParseError as exc:
        raise OcelError(f"malformed XML: {exc}") from exc
    if _local(str(root.tag)) != "log":
        raise OcelError("root element is not an OCEL <log>")
    sections = {_local(str(c.tag)): c for c in root}
    log = OcelLog(
        "xml",
        _xml_types(sections.get("event-types"), "event-type"),
        _xml_types(sections.get("object-types"), "object-type"),
    )
    objects = sections.get("objects")
    for item in _children(objects, "object") if objects is not None else ():
        oid, kind = item.get("id"), item.get("type")
        if oid is None or kind is None:
            raise OcelError("<object> needs id and type")
        changes: list[tuple[str, Any, Any]] = [
            (str(a.get("name")), a.get("time"), a.text or "")
            for group in _children(item, "attributes")
            for a in _children(group, "attribute")
        ]
        log.add_object(OcelObject(oid, kind, changes, _xml_relations(item)))
    events = sections.get("events")
    for item in _children(events, "event") if events is not None else ():
        eid, kind, time = item.get("id"), item.get("type"), item.get("time")
        if eid is None or kind is None or time is None:
            raise OcelError("<event> needs id, type and time")
        values: dict[str, Any] = {
            str(a.get("name")): a.text or ""
            for group in _children(item, "attributes")
            for a in _children(group, "attribute")
        }
        log.add_event(OcelEvent(eid, kind, time, values, _xml_relations(item)))
    return log


# -- SQLite ----------------------------------------------------------------------
QUERIES = {
    "tables": "SELECT name, sql FROM sqlite_master WHERE type = 'table'",
    "event": "SELECT ocel_id, ocel_type FROM event",
    "object": "SELECT ocel_id, ocel_type FROM object",
    "event_map_type": "SELECT ocel_type, ocel_type_map FROM event_map_type",
    "object_map_type": "SELECT ocel_type, ocel_type_map FROM object_map_type",
    "event_object": "SELECT ocel_event_id, ocel_object_id, ocel_qualifier FROM event_object",
    "object_object": "SELECT ocel_source_id, ocel_target_id, ocel_qualifier FROM object_object",
    "type_table": 'SELECT * FROM "{table}"',  # table: a listed table named by a map
}
_ALLOWED = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ}


def _authorize(action: int, *_: Any) -> int:
    return sqlite3.SQLITE_OK if action in _ALLOWED else sqlite3.SQLITE_DENY


class _Database:
    def __init__(self, data: bytes) -> None:
        self.conn = sqlite3.connect(":memory:")
        try:
            try:
                self.conn.deserialize(data)
                self.conn.execute("PRAGMA query_only = ON")
                self.conn.execute("PRAGMA trusted_schema = OFF")
            except sqlite3.Error as exc:
                raise OcelError(f"not a readable SQLite database: {exc}") from None
            self.conn.set_authorizer(_authorize)
            self.budget = SQLITE_STEPS
            self.conn.set_progress_handler(self._progress, SQLITE_PERIOD)
            self.tables = {str(name): str(sql or "") for name, sql in self.query("tables")}
        except BaseException:
            self.conn.close()
            raise

    def declared(self, table: str) -> dict[str, str]:
        """Column types from the table's CREATE statement (pragmas are not allowed)."""
        body = self.tables.get(table, "")
        body = body[body.find("(") + 1 :] if "(" in body else ""
        out = {}
        for name, sql_type in _COLUMN.findall(body):
            out[name.replace('""', '"')] = _SQL_TYPES.get(sql_type.upper(), "string")
        return out

    def _progress(self) -> int:
        self.budget -= 1
        return 0 if self.budget > 0 else 1

    def query(self, name: str, table: str | None = None) -> list[tuple[Any, ...]]:
        sql = QUERIES[name]
        if table is not None:
            if name != "type_table" or table not in self.tables:
                raise OcelError(f"table {table!r} is not a table of this database")
            sql = sql.format(table=table.replace('"', '""'))
        try:
            return list(self.conn.execute(sql))
        except sqlite3.Error as exc:
            hint = " (query budget exhausted, GC-PRF-001)" if self.budget <= 0 else ""
            raise OcelError(f"SQLite query {name!r} failed: {exc}{hint}") from None

    def columns(self, table: str) -> tuple[list[str], list[tuple[Any, ...]]]:
        if table not in self.tables:
            raise OcelError(f"table {table!r} is not a table of this database")
        try:
            cursor = self.conn.execute(QUERIES["type_table"].format(table=table.replace('"', '""')))
            rows = list(cursor)
        except sqlite3.Error as exc:
            raise OcelError(f"SQLite table {table!r}: {exc}") from None
        return [str(d[0]) for d in cursor.description or ()], rows

    def close(self) -> None:
        self.conn.close()


_SQL_TYPES = {
    "REAL": "float",
    "FLOAT": "float",
    "DOUBLE": "float",
    "INTEGER": "integer",
    "INT": "integer",
    "BOOLEAN": "boolean",
    "TIMESTAMP": "time",
    "DATETIME": "time",
}
_COLUMN = re.compile(r'"((?:[^"]|"")+)"\s+([A-Za-z]+)')


def _sqlite(data: bytes) -> OcelLog:
    if not data.startswith(SQLITE_MAGIC):
        raise OcelError("not a SQLite database")
    db = _Database(data)
    try:
        missing = {"event", "object", "event_object", "event_map_type", "object_map_type"}
        missing -= set(db.tables)
        if missing:
            raise OcelError(f"not an OCEL 2.0 database: no table(s) {', '.join(sorted(missing))}")
        log = OcelLog("sqlite")
        event_maps = {str(t): str(m) for t, m in db.query("event_map_type")}
        object_maps = {str(t): str(m) for t, m in db.query("object_map_type")}
        kinds = {str(i): str(t) for i, t in db.query("object")}
        if len(kinds) > MAX_OBJECTS:
            raise OcelError(f"more than {MAX_OBJECTS} objects (GC-PRF-001)")
        for oid, kind in kinds.items():
            log.add_object(OcelObject(oid, kind))
        for kind, mapped in sorted(object_maps.items()):
            columns, rows = db.columns(f"object_{mapped}")
            attrs = [c for c in columns if c not in ("ocel_id", "ocel_time", "ocel_changed_field")]
            declared = db.declared(f"object_{mapped}")
            log.object_types[kind] = {c: declared.get(c, "string") for c in attrs}
            for row in rows:
                values = dict(zip(columns, row, strict=True))
                obj = log.objects.get(str(values.get("ocel_id")))
                if obj is None:
                    continue
                changed = values.get("ocel_changed_field")
                for name in attrs if not changed else [str(changed)]:
                    if values.get(name) is not None:
                        obj.attributes.append((name, values.get("ocel_time"), values[name]))
        types = {str(i): str(t) for i, t in db.query("event")}
        if len(types) > MAX_EVENTS:
            raise OcelError(f"more than {MAX_EVENTS} events (GC-PRF-001)")
        rows_of: dict[str, tuple[Any, dict[str, Any]]] = {}
        for kind, mapped in sorted(event_maps.items()):
            columns, rows = db.columns(f"event_{mapped}")
            attrs = [c for c in columns if c not in ("ocel_id", "ocel_time")]
            declared = db.declared(f"event_{mapped}")
            log.event_types[kind] = {c: declared.get(c, "string") for c in attrs}
            for row in rows:
                values = dict(zip(columns, row, strict=True))
                rows_of[str(values.get("ocel_id"))] = (
                    values.get("ocel_time"),
                    {a: values[a] for a in attrs if values.get(a) is not None},
                )
        relations: dict[str, list[tuple[str, str | None]]] = {}
        for count, (eid, oid, qualifier) in enumerate(db.query("event_object"), start=1):
            if count > MAX_RELATIONS:
                raise OcelError(f"more than {MAX_RELATIONS} relations (GC-PRF-001)")
            relations.setdefault(str(eid), []).append(
                (str(oid), None if qualifier is None else str(qualifier))
            )
        if "object_object" in db.tables:
            for source, target, qualifier in db.query("object_object"):
                obj = log.objects.get(str(source))
                if obj is not None:
                    obj.relationships.append(
                        (str(target), None if qualifier is None else str(qualifier))
                    )
        for eid, kind in types.items():
            time, found = rows_of.get(eid, (None, {}))
            if time is None:
                raise OcelError(f"event {eid}: no row with ocel_time in its type table")
            log.add_event(OcelEvent(eid, kind, time, found, relations.get(eid, [])))
        return log
    finally:
        db.close()
