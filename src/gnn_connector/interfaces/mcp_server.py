"""MCP tools (SPEC 14.3) over the same API as the CLI.

Read-only tools (S0/S1): ``gc_list``, ``gc_describe``, ``gc_admit``, ``gc_import``,
``gc_export``, ``gc_roundtrip``, ``gc_loss_report``, ``gc_attest``, ``gc_diff``.
Gated tools: ``gc_lower`` (artifact + validator report, never dispatch),
``gc_request_approval`` (an UNSIGNED request a human signs out of band) and
``gc_dispatch``, which verifies a signed approval against keys configured for
the server (never passed by the client) and refuses approvals issued by this
server session (confused-deputy defence).

``TOOLS`` is importable without the ``mcp`` package; ``build_server()`` and
``serve()`` need it (``uv sync --extra mcp``).
"""

from __future__ import annotations

import base64
import json
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from gnn_connector.core.config import load_config
from gnn_connector.core.hashing import file_hash
from gnn_connector.core.results import OperationResult
from gnn_connector.core.sources import (
    DEFAULT_MAX_BYTES,
    max_bytes_from_config,
    read_bounded_bytes,
)
from gnn_connector.interfaces import api

SESSION_ID = f"mcp-{uuid.uuid4()}"
# Per-process replay ledger: a verified approval is single-use within this MCP process.
USED_APPROVALS: set[str] = set()


def _out(result: Any) -> dict[str, Any]:
    data: dict[str, Any] = result.to_dict()
    return data


def gc_list(
    family: str | None = None, pattern: str | None = None, safety: str | None = None
) -> dict[str, Any]:
    """List connectors, optionally filtered by family, pattern (P1-P6) or safety class."""
    items = api.registry().list(family=family, pattern=pattern, safety=safety)
    return {"connectors": [m.summary() for m in items]}


def gc_describe(connector_id: str) -> dict[str, Any]:
    """Describe a connector: patterns, directions, fidelity, safety class, tools."""
    return _out(api.describe(connector_id))


def gc_admit(
    connector_id: str,
    direction: str,
    model: str | None = None,
    target_compliance: str | None = None,
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Admission outcome for a connector/direction/model (and the request's parameters,
    such as an ingest endpoint) without executing anything."""
    return api.admit(
        connector_id, direction, model=model, params=params, target_compliance=target_compliance
    ).to_dict()


def _with_artifacts(result: OperationResult) -> dict[str, Any]:
    """Preserve the exact bytes named by each artifact hash."""
    out = _out(result)
    text: dict[str, str] = {}
    binary: dict[str, str] = {}
    for artifact in result.artifacts:
        data = artifact.data
        try:
            text[artifact.name] = data.decode("utf-8")
        except UnicodeDecodeError:
            binary[artifact.name] = base64.b64encode(data).decode("ascii")
    out["artifacts_text"] = text
    if binary:
        out["artifacts_base64"] = binary
    return out


def gc_import(connector_id: str, path: str, emit_gnn: bool = False) -> dict[str, Any]:
    """Import a target-format file to CIR; optionally emit GNN Markdown."""
    return _with_artifacts(api.import_(connector_id, path, emit_gnn=emit_gnn))


def gc_export(connector_id: str, model: str) -> dict[str, Any]:
    """Export to artifacts_text (UTF-8) and artifacts_base64 (other bytes), keyed by name."""
    return _with_artifacts(api.export(connector_id, model))


def gc_roundtrip(connector_id: str, path: str) -> dict[str, Any]:
    """Round-trip a GNN model or a native file and report the achieved fidelity."""
    result = api.roundtrip(connector_id, path)
    out = _out(result)
    out["data"] = {k: v for k, v in result.data.items() if k != "stages"}
    return out


def gc_loss_report(connector_id: str, model: str) -> dict[str, Any]:
    """The loss report an export of ``model`` would carry."""
    result = api.export(connector_id, model)
    return (
        result.loss.to_dict()
        if result.loss
        else {"outcome": result.outcome.value, "reasons": result.reasons}
    )


def gc_attest(connector_id: str, model: str) -> dict[str, Any]:
    """Export and return the attestation record for that operation."""
    return api.attest(api.export(connector_id, model))


def gc_diff(cir_a: str, cir_b: str) -> dict[str, Any]:
    """Structural and parametric diff of two CIR JSON files."""
    return api.diff(cir_a, cir_b, config=load_config())


def gc_lower(connector_id: str, plan: str) -> dict[str, Any]:
    """Lower a policy plan to a target artifact plus validator report; never dispatches."""
    return _out(api.lower(connector_id, Path(plan)))


def gc_request_approval(connector_id: str, artifact: str, target: str) -> dict[str, Any]:
    """Prepare an UNSIGNED approval request for a human to review and sign out of band."""
    return {
        "approval_request": {
            "connector": connector_id,
            "artifact_hash": file_hash(Path(artifact)),
            "target": target,
            "requested_by_session": SESSION_ID,
        },
        "note": "Not an approval. A human signs it with a key this session cannot read.",
    }


def _json_object(path: Path, what: str, *, max_bytes: int | None = None) -> dict[str, Any]:
    if max_bytes is None:
        try:
            max_bytes = max_bytes_from_config(load_config())
        except (OSError, ValueError):
            max_bytes = DEFAULT_MAX_BYTES
    try:
        text = read_bounded_bytes(path, max_bytes=max_bytes).decode("utf-8")
        document = json.loads(text)
    except (OSError, ValueError) as exc:
        raise ValueError(f"{what} {path}: {exc}") from exc
    if not isinstance(document, dict):
        raise ValueError(f"{what} {path}: expected a JSON object")
    return document


def _dispatch_keys(path: Path, *, max_bytes: int | None = None) -> dict[str, bytes]:
    document = _json_object(path, "approval keys file", max_bytes=max_bytes)
    keys: dict[str, bytes] = {}
    for key_id, value in document.items():
        if not isinstance(key_id, str) or not isinstance(value, str):
            raise ValueError(f"approval keys file {path}: key {key_id!r} must map to a hex string")
        try:
            keys[key_id] = bytes.fromhex(value)
        except ValueError as exc:
            raise ValueError(
                f"approval keys file {path}: key {key_id!r} is not hex: {exc}"
            ) from exc
    return keys


def gc_dispatch(
    connector_id: str, artifact: str, approval: str, target: str = "simulation"
) -> dict[str, Any]:
    """Dispatch an S2 artifact. Fails unless a valid out-of-band approval is supplied.

    Approvals are single-use for the lifetime of this MCP process: ``USED_APPROVALS``
    is the per-process replay ledger passed to :func:`api.dispatch`.
    """
    config = load_config()
    keys_file = config["approvals"]["keys_file"]
    if not keys_file:
        return {"outcome": "refused", "reasons": ["no approval keys configured for this server"]}
    max_bytes = max_bytes_from_config(config)
    try:
        keys = _dispatch_keys(Path(keys_file), max_bytes=max_bytes)
        document = _json_object(Path(approval), "approval file", max_bytes=max_bytes)
    except ValueError as exc:
        return OperationResult.failed("dispatch", connector_id, str(exc)).to_dict()
    return _out(
        api.dispatch(
            connector_id,
            artifact,
            document,
            keys=keys,
            target=target,
            session_id=SESSION_ID,
            used_approvals=USED_APPROVALS,
            config=config,
        )
    )


READ_ONLY: dict[str, Callable[..., dict[str, Any]]] = {
    f.__name__: f
    for f in (
        gc_list,
        gc_describe,
        gc_admit,
        gc_import,
        gc_export,
        gc_roundtrip,
        gc_loss_report,
        gc_attest,
        gc_diff,
    )
}
GATED: dict[str, Callable[..., dict[str, Any]]] = {
    f.__name__: f for f in (gc_lower, gc_request_approval, gc_dispatch)
}
TOOLS = {**READ_ONLY, **GATED}


def build_server() -> Any:
    """An MCP server with every tool registered; works with the MCP SDK 2.x and 1.x."""
    import importlib

    try:  # MCP Python SDK 2.x
        server_cls = importlib.import_module("mcp.server.mcpserver").MCPServer
    except ImportError:  # pragma: no cover - SDK 1.x
        server_cls = importlib.import_module("mcp.server.fastmcp").FastMCP
    annotations = importlib.import_module("mcp.types").ToolAnnotations

    server = server_cls("gnn-connector")
    for name, function in TOOLS.items():
        # model_validate with the wire (camelCase) names works across SDK versions.
        hints = annotations.model_validate(
            {"readOnlyHint": True}
            if name in READ_ONLY
            else {"readOnlyHint": False, "destructiveHint": name == "gc_dispatch"}
        )
        server.tool(name=name, annotations=hints)(function)
    return server


def serve() -> None:  # pragma: no cover - run by MCP clients (gnn-connector-mcp)
    build_server().run()


if __name__ == "__main__":  # pragma: no cover
    serve()
