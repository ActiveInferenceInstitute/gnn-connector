"""``asyncapi.events``: AsyncAPI 3.0 descriptions as observation channels (W7, import only).

From the application's point of view an AsyncAPI 3.0 document says which
channels it receives messages from and which it sends to:

* every channel some ``receive`` operation uses (every channel, when the
  document declares no operations) becomes an observation modality whose
  values are the channel's message ids; finite top-level payload fields and
  channel-address parameters with an ``enum`` become further modalities;
* every ``send`` operation becomes a value of the action factor, an entry
  that is never sent (safety suggestion S2: an external communication); its
  messages' ids, finite payload fields and channel parameters with an
  ``enum`` become argument factors
  (:mod:`gnn_connector.connectors.actioncatalog`).

The document is checked against the vendored AsyncAPI 3.0.0 schema
(``data/vendor/asyncapi``). Servers, bindings, security, correlation ids,
traits and replies are reported, never used; ``$ref`` is resolved only inside
the document. AsyncAPI 2.x (``publish``/``subscribe`` inside channels) is not
supported.
"""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path
from typing import Any

from jsonschema import Draft7Validator

from gnn_connector.cir.validate import validate
from gnn_connector.connectors.actioncatalog import (
    Catalog,
    CatalogError,
    Channel,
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

SCHEMA = (
    Path(__file__).resolve().parents[1] / "data" / "vendor" / "asyncapi" / "asyncapi-3.0.0.json"
)
VERSION = "3.0.0"
MAX_SCHEMA_ERRORS = 20
# Schema formats whose schemas are JSON Schema (AsyncAPI 3.0 "Schema formats table").
JSON_SCHEMA_FORMATS = (
    "application/vnd.aai.asyncapi",
    "application/vnd.aai.asyncapi+json",
    "application/vnd.aai.asyncapi+yaml",
    "application/schema+json",
    "application/schema+yaml",
)


@cache
def _validator() -> Draft7Validator:
    return Draft7Validator(json.loads(SCHEMA.read_text(encoding="utf-8")))


def schema_problems(document: dict[str, Any]) -> list[str]:
    return sorted(
        f"{'/'.join(str(p) for p in e.absolute_path) or '<root>'}: {e.message[:200]}"
        for e in _validator().iter_errors(document)
    )


class _Reader:
    def __init__(self, document: dict[str, Any]) -> None:
        self.doc = document
        self.refs = Refs(document)
        self.diagnostics: list[Diagnostic] = []
        self.counts = {
            "unbounded": 0,
            "foreign_payloads": 0,
            "traits": 0,
            "replies": 0,
            "bindings": 0,
            "correlation": 0,
            "headers": 0,
        }

    def _channel_key(self, ref: Any) -> str | None:
        """The key of a root channel a ``{"$ref": "#/channels/<key>"}`` points to."""
        if isinstance(ref, dict) and isinstance(ref.get("$ref"), str):
            text = str(ref["$ref"])
            if text.startswith("#/channels/"):
                key = text[len("#/channels/") :].replace("~1", "/").replace("~0", "~")
                if key in (self.doc.get("channels") or {}):
                    return key
        return None

    def _messages(self, channel: dict[str, Any], refs: Any) -> list[tuple[str, dict[str, Any]]]:
        """(message id, message) of a channel, restricted to an operation's list if given."""
        raw_messages = channel.get("messages")
        declared = (
            {str(k): v for k, v in raw_messages.items()} if isinstance(raw_messages, dict) else {}
        )
        if isinstance(refs, list):
            keep = []
            for ref in refs:
                target = ref.get("$ref") if isinstance(ref, dict) else None
                key = str(target).rsplit("/messages/", 1)[-1] if target else None
                if key in declared and key not in keep:
                    keep.append(key)
            chosen = [(k, declared[k]) for k in keep]
        else:
            chosen = list(declared.items())
        out = []
        for key, raw in chosen:
            message = self.refs.deref(raw)
            if isinstance(message, dict):
                self._count_message(message)
                out.append((key, message))
        return out

    def _count_message(self, message: dict[str, Any]) -> None:
        for name in ("traits", "bindings", "correlationId", "headers"):
            if message.get(name):
                counter = {"correlationId": "correlation"}.get(name, name)
                self.counts[counter] += 1

    def _payload_fields(self, message: dict[str, Any], source: str) -> list[Factor]:
        payload = self.refs.deref(message.get("payload"))
        if isinstance(payload, dict) and "schemaFormat" in payload and "schema" in payload:
            fmt = str(payload["schemaFormat"]).split(";", 1)[0].strip()
            if fmt not in JSON_SCHEMA_FORMATS:
                self.counts["foreign_payloads"] += 1
                return []
            payload = payload["schema"]
        out = []
        for name, sub, required in object_properties(payload, self.refs):
            values = finite_values(sub, self.refs)
            if values is None:
                self.counts["unbounded"] += 1
                continue
            out.append(Factor(name, values, source, None, required))
        return out

    def _parameters(self, channel: dict[str, Any], source: str) -> list[Factor]:
        out = []
        for name, raw in (channel.get("parameters") or {}).items():
            param = self.refs.deref(raw)
            if isinstance(param, dict) and isinstance(param.get("enum"), list) and param["enum"]:
                values = list(dict.fromkeys(str(v) for v in param["enum"]))
                out.append(Factor(f"param_{name}", values, source, None, True))
            else:
                self.counts["unbounded"] += 1
        return out

    @staticmethod
    def _merge(factors: list[Factor]) -> list[Factor]:
        """One factor per name across a channel's messages (values in first-seen order)."""
        merged: dict[str, Factor] = {}
        for factor in factors:
            if factor.label in merged:
                target = merged[factor.label]
                target.values.extend(v for v in factor.values if v not in target.values)
            else:
                merged[factor.label] = Factor(
                    factor.label, list(factor.values), factor.source, None, factor.required
                )
        return list(merged.values())

    def catalog(self) -> Catalog:
        info = self.doc.get("info") or {}
        channels = self.doc.get("channels") or {}
        operations = self.doc.get("operations") or {}
        received: dict[str, Any] = {}
        entries: list[Entry] = []
        for op_key, raw_op in operations.items():
            operation = self.refs.deref(raw_op)
            if not isinstance(operation, dict):
                continue
            channel_key = self._channel_key(operation.get("channel"))
            if channel_key is None:
                self.diagnostics.append(
                    warning("GC-ASYNCAPI-004", f"operation {op_key}: channel is not a root channel")
                )
                continue
            if operation.get("traits"):
                self.counts["traits"] += 1
            if operation.get("reply"):
                self.counts["replies"] += 1
            if operation.get("bindings"):
                self.counts["bindings"] += 1
            channel = self.refs.deref(channels[channel_key]) or {}
            if operation.get("action") == "receive":
                refs = operation.get("messages")
                if channel_key not in received:
                    received[channel_key] = refs
                else:  # several receive operations on one channel: the union of their messages
                    previous = received[channel_key]
                    received[channel_key] = (
                        None
                        if previous is None or refs is None
                        else previous + [r for r in refs if r not in previous]
                    )
                continue
            messages = self._messages(channel, operation.get("messages"))
            entry = Entry(
                key=str(op_key),
                kind="message-send",
                safety="S2",
                basis="sending a message is an external communication",
                label=operation.get("summary") or operation.get("title"),
                description=operation.get("description"),
                details={
                    "channel": channel_key,
                    **({"address": channel["address"]} if channel.get("address") else {}),
                    "messages": [k for k, _ in messages],
                },
            )
            if len(messages) > 1:
                entry.arguments.append(
                    Factor("message", [k for k, _ in messages], "message id", None, True)
                )
            fields = [f for _, m in messages for f in self._payload_fields(m, "payload field")]
            entry.arguments.extend(self._merge(fields))
            entry.arguments.extend(self._parameters(channel, "channel parameter"))
            entries.append(entry)
        if not operations:
            received = {key: None for key in channels}
        observed: list[Channel] = []
        for key in channels:
            if key not in received:
                continue
            channel = self.refs.deref(channels[key])
            if not isinstance(channel, dict):
                continue
            if channel.get("bindings"):
                self.counts["bindings"] += 1
            messages = self._messages(channel, received[key])
            observations = []
            if messages:
                observations.append(Factor("", [k for k, _ in messages], "message id", None, None))
            fields = [f for _, m in messages for f in self._payload_fields(m, "payload field")]
            observations.extend(self._merge(fields))
            observations.extend(self._parameters(channel, "channel parameter"))
            observed.append(
                Channel(
                    str(key),
                    {
                        **({"address": channel["address"]} if channel.get("address") else {}),
                        "messages": [k for k, _ in messages],
                    },
                    observations,
                    channel.get("description"),
                )
            )
        return Catalog(
            "asyncapi",
            str(self.doc.get("asyncapi")),
            str(info.get("title") or "AsyncAPI description"),
            str(info["version"]) if info.get("version") is not None else None,
            entries,
            observed,
        )


class AsyncapiEventsConnector(Connector):
    """Implements the directions declared in ``asyncapi.events.yaml``."""

    def import_(self, src: Source, opts: Options | None = None) -> OperationResult:
        params = dict(opts.params) if opts else {}
        try:
            document = load_document(src.data)
        except CatalogError as exc:
            return OperationResult.failed(
                "import", self.id, str(exc), [error("GC-ASYNCAPI-001", str(exc))]
            )
        if not isinstance(document, dict):
            return OperationResult.failed("import", self.id, "the document is not a mapping")
        version = document.get("asyncapi")
        if version != VERSION:
            return OperationResult.unsupported(
                "import", self.id, f"asyncapi {version!r}: only {VERSION} is supported"
            )
        problems = schema_problems(document)
        if problems:
            return OperationResult.failed(
                "import",
                self.id,
                f"{len(problems)} violation(s) of the AsyncAPI {VERSION} schema",
                [error("GC-ASYNCAPI-002", p) for p in problems[:MAX_SCHEMA_ERRORS]],
            )
        reader = _Reader(document)
        action = str(params.get("action_factor", "u"))
        try:
            catalog = reader.catalog()
            graph = build_cir(catalog, self.id, src.hash, action)
        except CatalogError as exc:
            return OperationResult.failed(
                "import", self.id, str(exc), [error("GC-ASYNCAPI-003", str(exc))]
            )
        result = OperationResult(
            "import",
            self.id,
            Outcome.OK,
            diagnostics=[*reader.diagnostics, *validate(graph)],
            cir=graph,
            loss=self._loss(document, reader),
            inputs=[src.ref()],
            artifacts=[
                Artifact(
                    "catalog.json",
                    "application/json",
                    pretty_json(catalog_document(catalog, action)),
                )
            ],
            data={
                "asyncapi": catalog.version,
                "channels_observed": len(catalog.channels),
                "send_operations": len(catalog.entries),
                "safety_suggestions": safety_counts(catalog),
                "messages_sent": 0,
            },
        )
        return result.settle()

    def _loss(self, document: dict[str, Any], reader: _Reader) -> LossReport:
        loss = LossReport(self.id, "import", self.claimed_level("import"))
        counts = reader.counts

        def add(code: str, severity: LossSeverity, detail: str) -> None:
            loss.add(LossItem(f"LOSS-ASYNCAPI-{code}", severity, detail))

        add("SCHEMAS", LossSeverity.INFO, "payload schemas are kept only as finite value sets")
        if counts["unbounded"]:
            add(
                "UNBOUNDED-FIELDS",
                LossSeverity.INFO,
                f"{counts['unbounded']} payload field(s) or parameter(s) without a finite domain",
            )
        if counts["foreign_payloads"]:
            add(
                "SCHEMA-FORMAT",
                LossSeverity.WARN,
                f"{counts['foreign_payloads']} payload(s) in a non-JSON-Schema format (Avro, "
                "Protobuf, RAML, ...)",
            )
        if document.get("servers"):
            add("SERVERS", LossSeverity.INFO, "servers are not imported: nothing is ever sent")
        components = document.get("components") or {}
        if components.get("securitySchemes"):
            add("SECURITY", LossSeverity.INFO, "security schemes")
        for key, code, what in (
            ("bindings", "BINDINGS", "protocol binding(s)"),
            ("traits", "TRAITS", "operation or message trait(s) not merged"),
            ("replies", "REPLIES", "request-reply definition(s)"),
            ("correlation", "CORRELATION", "correlation id(s)"),
            ("headers", "HEADERS", "message header schema(s)"),
        ):
            if counts[key]:
                severity = LossSeverity.WARN if key == "traits" else LossSeverity.INFO
                add(code, severity, f"{counts[key]} {what}")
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
