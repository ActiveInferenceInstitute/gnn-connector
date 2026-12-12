"""Reading RDF for the RDF connectors: Turtle in process, other syntaxes through rdflib.

Turtle and N-Triples are read by :mod:`connectors.rdf.terms` in this process.
RDF/XML is first checked with ``defusedxml`` (DTDs, entities and external
references refused, element cap) and then parsed by the pinned rdflib in a
lease (``data/tools/rdf_tool.py``, tool ``rdf``), which returns canonical
N-Triples; without the tool that is ``unavailable``. pySHACL validation runs
in the same environment.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import Any

from gnn_connector.connectors import toolscript, xmlsafe
from gnn_connector.connectors.rdf.terms import MAX_TRIPLES, RdfSyntaxError, Triple, parse_turtle
from gnn_connector.core.outcomes import Outcome

TOOL = "rdf"
SCRIPT = "rdf_tool.py"
FORMATS = ("turtle", "nt", "xml")
EXTENSIONS = {".ttl": "turtle", ".nt": "nt", ".rdf": "xml", ".owl": "xml", ".xml": "xml"}


@dataclass
class Parsed:
    """Triples, or why there are none (``outcome`` not ok)."""

    outcome: Outcome
    triples: list[Triple] = field(default_factory=list)
    reason: str | None = None
    format: str = "turtle"
    tools: list[dict[str, Any]] = field(default_factory=list)
    lease: dict[str, Any] | None = None


def detect_format(name: str, data: bytes, declared: str | None = None) -> str:
    """``declared``, else the file extension, else a sniff of the first bytes."""
    if declared:
        if declared not in FORMATS:
            raise ValueError(f"format {declared!r} is not one of {', '.join(FORMATS)}")
        return declared
    suffix = PurePosixPath(name).suffix.lower()
    if suffix in EXTENSIONS:
        return EXTENSIONS[suffix]
    head = data[:512].lstrip()
    return "xml" if head.startswith(b"<?xml") or head.startswith(b"<rdf:RDF") else "turtle"


def read(
    name: str, data: bytes, declared: str | None = None, *, max_triples: int = MAX_TRIPLES
) -> Parsed:
    """Triples of an RDF document (Turtle/N-Triples here, RDF/XML in a lease)."""
    try:
        fmt = detect_format(name, data, declared)
    except ValueError as exc:
        return Parsed(Outcome.FAILED, reason=str(exc))
    if fmt in ("turtle", "nt"):
        try:
            return Parsed(Outcome.OK, parse_turtle(data.decode("utf-8"), max_triples=max_triples))
        except UnicodeDecodeError as exc:
            return Parsed(Outcome.FAILED, reason=f"not UTF-8: {exc}", format=fmt)
        except RdfSyntaxError as exc:
            return Parsed(Outcome.FAILED, reason=f"Turtle: {exc}", format=fmt)
    try:
        xmlsafe.parse(data)
    except xmlsafe.XmlError as exc:
        return Parsed(Outcome.FAILED, reason=f"RDF/XML: {exc}", format=fmt)
    run = toolscript.run_script(TOOL, SCRIPT, ["ntriples", "data.rdf", fmt], {"data.rdf": data})
    if not run.ok or run.payload is None:
        return Parsed(run.outcome, reason=run.reason, format=fmt, tools=run.tool, lease=run.lease)
    try:
        triples = parse_turtle(str(run.payload.get("ntriples", "")), max_triples=max_triples)
    except RdfSyntaxError as exc:  # pragma: no cover - rdflib writes valid N-Triples
        return Parsed(Outcome.FAILED, reason=f"rdflib output: {exc}", format=fmt)
    return Parsed(Outcome.OK, triples, None, fmt, run.tool, run.lease)
