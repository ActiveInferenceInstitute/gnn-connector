"""``mcp.tools``: Model Context Protocol tool listings as safety-classified actions (W7).

Import only, from a file: a recorded ``tools/list`` response (a JSON-RPC
response, its ``result``, or a bare list of tools). Every tool becomes a value
of the action factor (:mod:`gnn_connector.connectors.actioncatalog`):

* finite input properties (``enum``, ``const``, booleans, ``oneOf``/``anyOf``
  of constants) of ``inputSchema`` are argument factors;
* the call's outcome is an observation modality ``success``/``error``
  (``CallToolResult.isError``), and finite ``outputSchema`` properties are
  further modalities;
* the tool's annotations give a safety-class suggestion, recorded as data:
  read-only and closed-world (``readOnlyHint`` true, ``openWorldHint`` false)
  is S0, read-only in an open world S1 (an external read), anything else S2
  (``destructiveHint`` defaults to true when ``readOnlyHint`` is false). The
  protocol calls annotations untrusted hints: a suggestion never lowers the
  class a policy applies.

Tools are never called: the connector has no dispatch direction. Each tool
is checked against ``$defs/Tool`` of the vendored MCP schema 2026-07-28
(``data/vendor/mcp``).
"""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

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

SCHEMA = Path(__file__).resolve().parents[1] / "data" / "vendor" / "mcp" / "schema-2026-07-28.json"
PROTOCOL_VERSION = "2026-07-28"
MAX_TOOLS = 5_000


@cache
def _tool_validator() -> Draft202012Validator:
    schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
    return Draft202012Validator(
        {"$schema": schema["$schema"], "$ref": "#/$defs/Tool", "$defs": schema["$defs"]}
    )


def tool_problems(tool: Any) -> list[str]:
    return sorted(
        f"{'/'.join(str(p) for p in e.absolute_path) or '<root>'}: {e.message[:200]}"
        for e in _tool_validator().iter_errors(tool)
    )


def tools_of(document: Any) -> tuple[list[Any], dict[str, Any]]:
    """The tool list and envelope facts of a recorded ``tools/list`` response."""
    envelope: dict[str, Any] = {}
    if isinstance(document, list):
        return document, {"shape": "tool list"}
    if not isinstance(document, dict):
        raise CatalogError("not a tools/list response, result or tool list")
    if "error" in document and "result" not in document:
        raise CatalogError("the recorded response is a JSON-RPC error, not a tool listing")
    if "result" in document:
        envelope["shape"] = "JSON-RPC response"
        if document.get("jsonrpc") != "2.0":
            raise CatalogError("a JSON-RPC response must carry jsonrpc '2.0'")
        document = document["result"]
        if not isinstance(document, dict):
            raise CatalogError("result is not an object")
    else:
        envelope["shape"] = "result"
    tools = document.get("tools")
    if not isinstance(tools, list):
        raise CatalogError("no tools list in the response")
    if isinstance(document.get("nextCursor"), str):
        envelope["next_cursor"] = True
    return tools, envelope


def suggestion(annotations: Any) -> tuple[str, str]:
    """(class, basis) from the tool's hints, with the schema's documented defaults."""
    hints = annotations if isinstance(annotations, dict) else {}
    read_only = hints.get("readOnlyHint") is True  # default false
    open_world = hints.get("openWorldHint", True) is not False  # default true
    destructive = hints.get("destructiveHint", True) is not False  # default true
    if read_only and not open_world:
        return "S0", "readOnlyHint true and openWorldHint false: reads a closed domain"
    if read_only:
        return "S1", "readOnlyHint true in an open world: an external read"
    if destructive:
        return "S2", "readOnlyHint false and destructiveHint true (or default): may destroy state"
    return "S2", "readOnlyHint false: may change its environment (additive updates)"


class McpToolsConnector(Connector):
    """Implements the directions declared in ``mcp.tools.yaml``."""

    def import_(self, src: Source, opts: Options | None = None) -> OperationResult:
        params = dict(opts.params) if opts else {}
        try:
            tools, envelope = tools_of(load_document(src.data))
        except CatalogError as exc:
            return OperationResult.failed(
                "import", self.id, str(exc), [error("GC-MCP-001", str(exc))]
            )
        if len(tools) > MAX_TOOLS:
            return OperationResult.refused(
                "import", self.id, [f"more than {MAX_TOOLS} tools (GC-PRF-001)"]
            )
        diagnostics: list[Diagnostic] = []
        for index, tool in enumerate(tools):
            for problem in tool_problems(tool):
                diagnostics.append(error("GC-MCP-002", f"tools/{index}: {problem}"))
        if diagnostics:
            return OperationResult.failed(
                "import",
                self.id,
                f"tools violate the MCP {PROTOCOL_VERSION} Tool schema",
                diagnostics[:20],
            )
        counts = {"unbounded": 0, "output_fields": 0, "meta": 0, "icons": 0, "untyped_output": 0}
        entries: list[Entry] = []
        seen: set[str] = set()
        for tool in tools:
            name = str(tool["name"])
            if name in seen:
                return OperationResult.failed(
                    "import", self.id, f"tool name {name!r} is listed twice"
                )
            seen.add(name)
            entries.append(self._entry(tool, counts))
        if envelope.get("next_cursor"):
            diagnostics.append(
                warning(
                    "GC-MCP-003",
                    "the listing is paginated (nextCursor): only this page is imported",
                )
            )
        catalog = Catalog(
            "mcp",
            PROTOCOL_VERSION,
            str(params.get("server_name") or "MCP tools"),
            None,
            entries,
        )
        action = str(params.get("action_factor", "u"))
        try:
            graph = build_cir(catalog, self.id, src.hash, action)
        except CatalogError as exc:
            return OperationResult.failed(
                "import", self.id, str(exc), [error("GC-MCP-001", str(exc))]
            )
        graph.metadata["interface"]["listing"] = envelope["shape"]
        result = OperationResult(
            "import",
            self.id,
            Outcome.OK,
            diagnostics=[*diagnostics, *validate(graph)],
            cir=graph,
            loss=self._loss(counts, envelope),
            inputs=[src.ref()],
            artifacts=[
                Artifact(
                    "catalog.json",
                    "application/json",
                    pretty_json(catalog_document(catalog, action)),
                )
            ],
            data={
                "protocol_version": PROTOCOL_VERSION,
                "tools": len(entries),
                "safety_suggestions": safety_counts(catalog),
                "calls_made": 0,
            },
        )
        return result.settle()

    @staticmethod
    def _entry(tool: dict[str, Any], counts: dict[str, int]) -> Entry:
        raw_annotations = tool.get("annotations")
        annotations: dict[str, Any] = raw_annotations if isinstance(raw_annotations, dict) else {}
        safety, basis = suggestion(annotations)
        title = tool.get("title") or annotations.get("title")  # the spec's display precedence
        entry = Entry(
            key=str(tool["name"]),
            kind="tool",
            safety=safety,
            basis=basis,
            label=str(title) if title else None,
            description=tool.get("description")
            if isinstance(tool.get("description"), str)
            else None,
            details={
                "hints": {
                    k: annotations[k]
                    for k in ("readOnlyHint", "destructiveHint", "idempotentHint", "openWorldHint")
                    if isinstance(annotations.get(k), bool)
                },
                "hints_trusted": False,
            },
        )
        input_schema = tool["inputSchema"]
        refs = Refs(input_schema)
        for name, sub, required in object_properties(input_schema, refs):
            values = finite_values(sub, refs)
            if values is None:
                node = refs.deref(sub)
                kind = node.get("type") if isinstance(node, dict) else None
                entry.unbounded.append({"name": name, "in": "input", "type": str(kind or "any")})
                counts["unbounded"] += 1
                continue
            description = sub.get("description") if isinstance(sub, dict) else None
            entry.arguments.append(Factor(name, values, "input property", description, required))
        entry.observations.append(Factor("", ["success", "error"], "CallToolResult.isError"))
        output = tool.get("outputSchema")
        if isinstance(output, dict):
            out_refs = Refs(output)
            for name, sub, _ in object_properties(output, out_refs):
                values = finite_values(sub, out_refs)
                if values is None:
                    counts["output_fields"] += 1
                    continue
                entry.observations.append(Factor(name, values, "structured output field"))
        else:
            counts["untyped_output"] += 1
        if tool.get("_meta"):
            counts["meta"] += 1
        if tool.get("icons"):
            counts["icons"] += 1
        return entry

    def _loss(self, counts: dict[str, int], envelope: dict[str, Any]) -> LossReport:
        loss = LossReport(self.id, "import", self.claimed_level("import"))

        def add(code: str, severity: LossSeverity, detail: str) -> None:
            loss.add(LossItem(f"LOSS-MCP-{code}", severity, detail))

        add("SCHEMAS", LossSeverity.INFO, "input and output schemas are kept only as finite values")
        add(
            "CONTENT",
            LossSeverity.INFO,
            "unstructured result content (text, images, resources) is not modeled",
        )
        if counts["unbounded"]:
            add(
                "UNBOUNDED-ARGUMENTS",
                LossSeverity.INFO,
                f"{counts['unbounded']} input property(ies) without a finite domain are listed on "
                "their entry, not modeled as factors",
            )
        if counts["output_fields"]:
            add(
                "OUTPUT-FIELDS",
                LossSeverity.INFO,
                f"{counts['output_fields']} output field(s) without a finite domain",
            )
        if counts["meta"] or counts["icons"]:
            add("META", LossSeverity.INFO, "_meta and icons are not imported")
        if envelope.get("next_cursor"):
            add("PAGINATION", LossSeverity.WARN, "later pages of the listing are not imported")
        return loss
