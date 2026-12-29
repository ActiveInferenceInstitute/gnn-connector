"""Hash-bound CIR sidecars (GC-FID-021) shared by every lossy text/diagram connector.

A sidecar is the canonical JSON of the full source CIR. Its SHA-256 is written
into the target document's versioned header (a comment line, a BPMN extension
element or a PNML tool-specific element; see the header codec below), so a
sidecar can only be reattached to the document it was exported with. On
import, :func:`reattach` restores the full model (L2) when the connector's own
view of the imported document still equals its view of the sidecar model;
when the document was edited, it reattaches only what still fits (tensor
values and ontology by node id and shape) and says so.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from gnn_connector.cir.graph import CIRGraph, NodeKind
from gnn_connector.cir.validate import UNSPECIFIED, validate
from gnn_connector.core.diagnostics import Diagnostic, Severity, error, info, warning
from gnn_connector.core.fidelity import nested_shape
from gnn_connector.core.hashing import canonical_json, sha256_bytes
from gnn_connector.core.loss import Sidecar
from gnn_connector.core.results import Artifact
from gnn_connector.core.schemas import schema_errors

SIDECAR_NAME = "model.cir-sidecar.json"
SIDECAR_VERSION = "0.2"
HEADER_TAG = "gnn-connector"
HEADER_VERSION = "1"
_CIR_ERRORS = (
    AttributeError,
    IndexError,
    KeyError,
    OverflowError,
    RecursionError,
    TypeError,
    ValueError,
)


def build(graph: CIRGraph) -> Artifact:
    body = {"sidecar_version": SIDECAR_VERSION, "cir": graph.to_dict()}
    return Artifact(SIDECAR_NAME, "application/json", canonical_json(body))


def ref(artifact: Artifact) -> Sidecar:
    return Sidecar(artifact.name, artifact.hash, artifact.media_type)


# ------------------------------------------------------------------ header codec
# Every export names its CIR and sidecar in one ``gnn-connector key=value`` header,
# whatever the notation: a comment line (Mermaid ``%%``, PlantUML ``'``, DOT ``//``),
# BPMN ``gc:cir`` attributes or PNML ``toolspecific`` text. All of them go through
# this codec. ``v`` is the header format version; headers written before it existed
# carry none and read as version 1.


class Header(dict[str, str]):
    """Decoded header fields (``v`` included when the document declares it)."""

    @property
    def version(self) -> str | None:
        return self.get("v")

    def diagnostics(self) -> list[Diagnostic]:
        """A warning when the document declares a header version this reader predates."""
        if self.version in (None, HEADER_VERSION):
            return []
        return [
            warning(
                "GC-SC-004",
                f"header version {self.version!r} is newer than this reader "
                f"(version {HEADER_VERSION}); fields read as version {HEADER_VERSION}",
                repair_hint="upgrade gnn-connector to read this export exactly",
            )
        ]


def _escape(value: str) -> str:
    return re.sub(
        r"[%\s]", lambda m: "".join(f"%{b:02X}" for b in m.group().encode("utf-8")), value
    )


def _unescape(value: str) -> str:
    return re.sub(
        r"(?:%[0-9A-F]{2})+",
        lambda m: bytes.fromhex(m.group().replace("%", "")).decode("utf-8", "replace"),
        value,
    )


def header_attributes(**fields: str | None) -> dict[str, str]:
    """The versioned field map: ``v`` first, then every non-empty field, escaped so a
    value is one token (``%`` and whitespace as ``%XX``)."""
    out = {"v": HEADER_VERSION}
    for key, value in fields.items():
        if value:
            out[key] = _escape(str(value))
    return out


def header_fields(**fields: str | None) -> str:
    """``gnn-connector v=1 key=value ...``: the header text a comment line carries."""
    return " ".join([HEADER_TAG, *(f"{k}={v}" for k, v in header_attributes(**fields).items())])


def decode_attributes(attributes: Mapping[str, str]) -> Header:
    """Fields from an attribute map (BPMN ``gc:cir``); no ``v`` means version 1."""
    return Header({str(k): _unescape(str(v)) for k, v in attributes.items()})


def decode_header(text: str) -> Header:
    """``gnn-connector key=value ...`` (no comment marker) -> fields; empty otherwise."""
    stripped = text.strip()
    if not stripped.startswith(HEADER_TAG):
        return Header()
    parts = stripped[len(HEADER_TAG) :].split()
    return decode_attributes(dict(part.split("=", 1) for part in parts if "=" in part))


def parse_header(lines: list[str], comment: str) -> Header:
    """The first ``<comment> gnn-connector ...`` line's fields; empty when there is none."""
    marker = f"{comment} {HEADER_TAG}"
    for line in lines:
        stripped = line.strip()
        if stripped.startswith(marker):
            return decode_header(stripped[len(comment) :])
    return Header()


def load(data: bytes | str, expected_hash: str | None) -> tuple[CIRGraph | None, str | None]:
    """Return (graph, problem). Hash, version and graph id must all check out."""
    try:
        raw = data.encode("utf-8") if isinstance(data, str) else data
    except UnicodeEncodeError as exc:
        return None, f"sidecar is not UTF-8: {exc}"
    actual = sha256_bytes(raw)
    if not expected_hash:
        return None, "the document declares no sidecar hash; refusing an unbound sidecar"
    if actual != expected_hash:
        return None, f"sidecar hash {actual} does not match the document header {expected_hash}"
    try:
        body = json.loads(raw)
    except (ValueError, RecursionError) as exc:
        return None, f"sidecar is not JSON: {exc}"
    if not isinstance(body, dict):
        return None, "sidecar must be a JSON object"
    if body.get("sidecar_version") != SIDECAR_VERSION:
        return None, f"unsupported sidecar version {body.get('sidecar_version')!r}"
    if not isinstance(body.get("cir"), dict):
        return None, "sidecar CIR is invalid: expected a JSON object"
    try:
        # Construction fills defaults for missing fields and coerces mappings.
        # Check what the document actually supplied before either can happen.
        problems = schema_errors("cir", body["cir"])
        if problems:
            return None, f"sidecar CIR is invalid: {problems[0]}"
        graph = CIRGraph.from_dict(body["cir"])
        if any(not isinstance(node.get("name", node.id), str) for node in graph.nodes.values()):
            return None, "sidecar CIR is invalid: node names must be strings"
        for problem in validate(graph):
            if problem.severity is Severity.ERROR:
                return None, f"sidecar CIR is invalid: {problem.message}"
        return graph, None
    except _CIR_ERRORS as exc:
        return None, f"sidecar CIR is invalid: {exc}"


@dataclass
class Reattachment:
    graph: CIRGraph
    restored: bool
    diagnostics: list[Diagnostic] = field(default_factory=list)
    sidecar: Sidecar | None = None


def reattach(
    imported: CIRGraph,
    data: bytes | str | None,
    declared_hash: str | None,
    views_equal: Any,
) -> Reattachment:
    """``views_equal(imported, sidecar_graph) -> list of differences`` decides full restore."""
    if data is None:
        return Reattachment(imported, False)
    source, problem = load(data, declared_hash)
    if source is None:
        return Reattachment(
            imported,
            False,
            [
                error(
                    "GC-SC-001",
                    problem or "sidecar rejected",
                    repair_hint="pass the sidecar exported with this document",
                )
            ],
        )
    raw = data.encode("utf-8") if isinstance(data, str) else data
    handle = Sidecar(SIDECAR_NAME, sha256_bytes(raw), "application/json")
    try:
        differences = views_equal(imported, source)
        return _restore(imported, source, handle, differences)
    except _CIR_ERRORS as exc:
        # Projections and copying can both consume metadata outside the CIR schema.
        return Reattachment(imported, False, [error("GC-SC-001", f"cannot restore sidecar: {exc}")])


def _restore(
    imported: CIRGraph, source: CIRGraph, handle: Sidecar, differences: list[Any]
) -> Reattachment:
    if not differences:
        restored = source.copy()
        restored.provenance = {
            **restored.provenance,
            "restored_from_sidecar": handle.hash,
            "via": imported.provenance.get("connector"),
        }
        message = "full model restored from the sidecar (document view unchanged)"
        return Reattachment(restored, True, [info("GC-SC-003", message)], handle)
    patched = imported.copy()
    copied = 0
    for node_id, node in patched.nodes.items():
        original = source.nodes.get(node_id)
        if original is None:
            continue
        if node.kind is NodeKind.DISTRIBUTION and node.get("values") in (None, UNSPECIFIED):
            values = original.get("values")
            if isinstance(values, list) and (node.get("shape") in (None, nested_shape(values))):
                node.attrs["values"] = values
                copied += 1
        if original.get("ontology") and not node.get("ontology"):
            node.attrs["ontology"] = original.get("ontology")
    return Reattachment(
        patched,
        False,
        [
            warning(
                "GC-SC-002",
                f"document differs from the sidecar model in {len(differences)} place(s); "
                f"reattached {copied} tensor(s) that still fit",
            )
        ],
        handle,
    )
