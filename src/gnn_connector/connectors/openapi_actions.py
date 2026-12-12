"""``openapi.actions``: OpenAPI 3.0 and 3.1 operations as an action catalog (W7, import only).

Every operation of ``paths`` becomes a value of one action factor (its
``operationId``); finite parameters and finite top-level fields of a JSON
request body become argument factors; the declared response keys (status
codes, ranges, ``default``) become the values of the operation's observation
modality, and finite top-level fields of JSON responses further modalities
(:mod:`gnn_connector.connectors.actioncatalog`).

The document is checked against the vendored OpenAPI schema for its version
(``data/vendor/openapi``). No request is ever made: servers, security schemes
and links are reported and not imported, and ``$ref`` is resolved only inside
the document. A safety-class suggestion per operation follows the HTTP
method: safe methods (RFC 9110: GET, HEAD, OPTIONS, TRACE) read an external
service (S1); every other method may change it (S2).
"""

from __future__ import annotations

import json
import re
from functools import cache
from pathlib import Path
from typing import Any

from jsonschema import Draft4Validator, Draft202012Validator

from gnn_connector.cir.validate import validate
from gnn_connector.connectors.actioncatalog import (
    Catalog,
    CatalogError,
    Entry,
    Factor,
    Refs,
    build_cir,
    catalog_document,
    finite_values,
    load_document,
    object_properties,
    safety_counts,
)
from gnn_connector.connectors.base import Connector, Options, Source
from gnn_connector.core.diagnostics import Diagnostic, error, warning
from gnn_connector.core.hashing import pretty_json
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import Artifact, OperationResult

VENDOR = Path(__file__).resolve().parents[1] / "data" / "vendor" / "openapi"
METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
SAFE_METHODS = ("get", "head", "options", "trace")  # RFC 9110 section 9.2.1
LOCATIONS = ("path", "query", "header", "cookie")
MAX_SCHEMA_ERRORS = 20
_VERSION = re.compile(r"^3\.(0|1)\.\d+(-.+)?$")


@cache
def _validator(minor: str) -> Draft4Validator | Draft202012Validator:
    schema = json.loads((VENDOR / f"schema-3.{minor}.json").read_text(encoding="utf-8"))
    return Draft4Validator(schema) if minor == "0" else Draft202012Validator(schema)


def schema_problems(document: dict[str, Any], minor: str) -> list[str]:
    errors = _validator(minor).iter_errors(document)
    return sorted(
        f"{'/'.join(str(p) for p in e.absolute_path) or '<root>'}: {e.message[:200]}"
        for e in errors
    )


def _is_json(media_type: str) -> bool:
    base = media_type.split(";", 1)[0].strip().lower()
    return base == "application/json" or base.endswith("+json")


class _Reader:
    """Reads one validated document into a :class:`Catalog`."""

    def __init__(self, document: dict[str, Any]) -> None:
        self.doc = document
        self.refs = Refs(document)
        self.diagnostics: list[Diagnostic] = []
        self.counts = {
            "unbounded": 0,
            "non_json_bodies": 0,
            "callbacks": 0,
            "links": 0,
            "schema_fields": 0,
            "deprecated": 0,
        }

    def catalog(self) -> Catalog:
        info = self.doc.get("info") or {}
        entries: list[Entry] = []
        seen: dict[str, str] = {}
        paths = self.doc.get("paths") or {}
        for path, raw_item in paths.items():
            item = self.refs.deref(raw_item)
            if not isinstance(item, dict):
                continue
            shared = self._parameters(item.get("parameters"))
            for method in METHODS:
                operation = item.get(method)
                if not isinstance(operation, dict):
                    continue
                entry = self._entry(str(path), method, operation, shared)
                if entry.key in seen:
                    raise CatalogError(
                        f"operationId {entry.key!r} is used by {seen[entry.key]} and "
                        f"{method.upper()} {path} (it MUST be unique)"
                    )
                seen[entry.key] = f"{method.upper()} {path}"
                entries.append(entry)
        return Catalog(
            "openapi",
            str(self.doc.get("openapi")),
            str(info.get("title") or "OpenAPI description"),
            str(info["version"]) if info.get("version") is not None else None,
            entries,
        )

    def _parameters(self, raw: Any) -> dict[tuple[str, str], dict[str, Any]]:
        out: dict[tuple[str, str], dict[str, Any]] = {}
        for item in raw if isinstance(raw, list) else []:
            param = self.refs.deref(item)
            if isinstance(param, dict) and "name" in param and param.get("in") in LOCATIONS:
                out[(str(param["name"]), str(param["in"]))] = param
        return out

    def _entry(
        self,
        path: str,
        method: str,
        operation: dict[str, Any],
        shared: dict[tuple[str, str], dict[str, Any]],
    ) -> Entry:
        key = operation.get("operationId")
        if not isinstance(key, str) or not key:
            key = re.sub(r"\W+", "_", f"{method} {path}", flags=re.ASCII).strip("_")
            self.diagnostics.append(
                warning(
                    "GC-OPENAPI-004",
                    f"{method.upper()} {path} has no operationId; its action value is {key!r}",
                )
            )
        safe = method in SAFE_METHODS
        entry = Entry(
            key=key,
            kind="http-operation",
            safety="S1" if safe else "S2",
            basis=(
                f"{method.upper()} is a safe method (RFC 9110 9.2.1): it reads an external service"
                if safe
                else f"{method.upper()} is not a safe method: it may change an external service"
            ),
            label=operation.get("summary") if isinstance(operation.get("summary"), str) else None,
            description=(
                operation.get("description")
                if isinstance(operation.get("description"), str)
                else None
            ),
            details={"method": method.upper(), "path": path},
        )
        if operation.get("deprecated") is True:
            entry.details["deprecated"] = True
            self.counts["deprecated"] += 1
        if isinstance(operation.get("tags"), list):
            entry.details["tags"] = [str(t) for t in operation["tags"]]
        merged = {**shared, **self._parameters(operation.get("parameters"))}
        for (name, where), param in merged.items():
            self._argument(entry, name, where, param)
        self._body(entry, operation.get("requestBody"))
        self._responses(entry, operation.get("responses"))
        if operation.get("callbacks"):
            self.counts["callbacks"] += len(operation["callbacks"])
        return entry

    def _schema_of(self, holder: dict[str, Any]) -> Any:
        if "schema" in holder:
            return holder["schema"]
        content = holder.get("content")
        if isinstance(content, dict) and len(content) == 1:
            media = self.refs.deref(next(iter(content.values())))
            return media.get("schema") if isinstance(media, dict) else None
        return None

    def _argument(self, entry: Entry, name: str, where: str, param: dict[str, Any]) -> None:
        schema = self._schema_of(param)
        values = finite_values(schema, self.refs)
        if values is None:
            node = self.refs.deref(schema)
            kind = node.get("type") if isinstance(node, dict) else None
            entry.unbounded.append(
                {"name": name, "in": where, "type": str(kind) if kind is not None else "any"}
            )
            self.counts["unbounded"] += 1
            return
        description = param.get("description")
        entry.arguments.append(
            Factor(
                f"{where}_{name}" if where != "query" else name,
                values,
                f"{where} parameter",
                description if isinstance(description, str) else None,
                bool(param.get("required", where == "path")),
            )
        )

    def _body(self, entry: Entry, raw: Any) -> None:
        body = self.refs.deref(raw)
        if not isinstance(body, dict) or not isinstance(body.get("content"), dict):
            return
        json_media = [m for m in body["content"] if _is_json(str(m))]
        if not json_media:
            self.counts["non_json_bodies"] += 1
            entry.unbounded.append({"name": "<body>", "in": "body", "type": "non-JSON content"})
            self.counts["unbounded"] += 1
            return
        media = self.refs.deref(body["content"][json_media[0]])
        schema = media.get("schema") if isinstance(media, dict) else None
        for name, sub, required in object_properties(schema, self.refs):
            values = finite_values(sub, self.refs)
            if values is None:
                entry.unbounded.append({"name": name, "in": "body", "type": "unbounded"})
                self.counts["unbounded"] += 1
                continue
            entry.arguments.append(
                Factor(f"body_{name}", values, "request body field", None, required)
            )

    def _responses(self, entry: Entry, raw: Any) -> None:
        responses = raw if isinstance(raw, dict) else {}
        codes = [str(code) for code in responses]
        if codes:
            entry.observations.append(Factor("", codes, "response status", None, None))
        fields: dict[str, list[str]] = {}
        for code in responses:
            response = self.refs.deref(responses[code])
            if not isinstance(response, dict):
                continue
            if response.get("links"):
                self.counts["links"] += len(response["links"])
            content = response.get("content")
            if not isinstance(content, dict):
                continue
            for media_type, raw_media in content.items():
                if not _is_json(str(media_type)):
                    continue
                media = self.refs.deref(raw_media)
                schema = media.get("schema") if isinstance(media, dict) else None
                for name, sub, _ in object_properties(schema, self.refs):
                    values = finite_values(sub, self.refs)
                    if values is None:
                        self.counts["schema_fields"] += 1
                        continue
                    merged = fields.setdefault(name, [])
                    merged.extend(v for v in values if v not in merged)
        for name, values in fields.items():
            entry.observations.append(Factor(name, values, "response field", None, None))


class OpenapiActionsConnector(Connector):
    """Implements the directions declared in ``openapi.actions.yaml``."""

    def import_(self, src: Source, opts: Options | None = None) -> OperationResult:
        params = dict(opts.params) if opts else {}
        try:
            document = load_document(src.data)
        except CatalogError as exc:
            return OperationResult.failed(
                "import", self.id, str(exc), [error("GC-OPENAPI-001", str(exc))]
            )
        if not isinstance(document, dict):
            return OperationResult.failed("import", self.id, "the document is not a mapping")
        version = document.get("openapi")
        if version is None and document.get("swagger") is not None:
            return OperationResult.unsupported(
                "import", self.id, "Swagger 2.0 is not supported; convert to OpenAPI 3.x"
            )
        match = _VERSION.match(str(version)) if isinstance(version, str) else None
        if match is None:
            return OperationResult.unsupported(
                "import", self.id, f"openapi {version!r}: only 3.0.x and 3.1.x are supported"
            )
        problems = schema_problems(document, match.group(1))
        if problems:
            diagnostics = [error("GC-OPENAPI-002", p) for p in problems[:MAX_SCHEMA_ERRORS]]
            return OperationResult.failed(
                "import",
                self.id,
                f"{len(problems)} violation(s) of the OpenAPI 3.{match.group(1)} schema",
                diagnostics,
            )
        reader = _Reader(document)
        action = str(params.get("action_factor", "u"))
        try:
            catalog = reader.catalog()
            graph = build_cir(catalog, self.id, src.hash, action)
        except CatalogError as exc:
            return OperationResult.failed(
                "import", self.id, str(exc), [error("GC-OPENAPI-003", str(exc))]
            )
        diagnostics = list(reader.diagnostics) + validate(graph)
        loss = self._loss(document, reader)
        result = OperationResult(
            "import",
            self.id,
            Outcome.OK,
            diagnostics=diagnostics,
            cir=graph,
            loss=loss,
            inputs=[src.ref()],
            artifacts=[
                Artifact(
                    "catalog.json",
                    "application/json",
                    pretty_json(catalog_document(catalog, action)),
                )
            ],
            data={
                "openapi": catalog.version,
                "operations": len(catalog.entries),
                "safety_suggestions": safety_counts(catalog),
                "requests_made": 0,
            },
        )
        return result.settle()

    def _loss(self, document: dict[str, Any], reader: _Reader) -> LossReport:
        loss = LossReport(self.id, "import", self.claimed_level("import"))
        counts = reader.counts

        def add(code: str, severity: LossSeverity, detail: str) -> None:
            loss.add(LossItem(f"LOSS-OPENAPI-{code}", severity, detail))

        add(
            "SCHEMAS",
            LossSeverity.INFO,
            "parameter, body and response schemas are kept only as finite value sets",
        )
        if counts["unbounded"]:
            add(
                "UNBOUNDED-ARGUMENTS",
                LossSeverity.INFO,
                f"{counts['unbounded']} argument(s) without a finite domain are listed on their "
                "entry, not modeled as factors",
            )
        if counts["schema_fields"]:
            add(
                "RESPONSE-FIELDS",
                LossSeverity.INFO,
                f"{counts['schema_fields']} response field(s) without a finite domain",
            )
        if counts["non_json_bodies"]:
            add(
                "NON-JSON-BODIES",
                LossSeverity.INFO,
                f"{counts['non_json_bodies']} request body(ies) without JSON content",
            )
        if document.get("servers"):
            add("SERVERS", LossSeverity.INFO, "servers are not imported: nothing is ever called")
        components = document.get("components") or {}
        if document.get("security") or components.get("securitySchemes"):
            add("SECURITY", LossSeverity.INFO, "security requirements and schemes")
        if counts["callbacks"]:
            add("CALLBACKS", LossSeverity.INFO, f"{counts['callbacks']} callback(s)")
        if counts["links"]:
            add("LINKS", LossSeverity.INFO, f"{counts['links']} response link(s)")
        if document.get("webhooks"):
            add("WEBHOOKS", LossSeverity.INFO, f"{len(document['webhooks'])} webhook(s)")
        if reader.refs.external:
            add(
                "EXTERNAL-REFS",
                LossSeverity.WARN,
                f"{len(reader.refs.external)} external reference(s) never fetched: "
                + ", ".join(sorted(reader.refs.external)[:5]),
            )
        if reader.refs.broken:
            add(
                "BROKEN-REFS",
                LossSeverity.WARN,
                f"{len(reader.refs.broken)} unresolvable or cyclic reference(s): "
                + ", ".join(sorted(reader.refs.broken)[:5]),
            )
        return loss
