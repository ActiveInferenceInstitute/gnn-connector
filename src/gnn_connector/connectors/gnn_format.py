"""``gnn.format``: GNN's own serializers and parsers for twenty formats.

GNN ships a serializer and a parser for each of its interchange formats
(JSON, XML, YAML, Python, Lean, Coq, Isabelle, Agda, Haskell, Scala, TLA+,
Alloy, Z, ASN.1, PKL, Protobuf, Maxima, BNF, EBNF, XSD). This connector drives
them in the leased GNN child instead of re-implementing any of them:

* **export**: CIR -> GNN Markdown (``gnn_bridge.emit``) -> GNN's serializer
  for the format. The probe parses the text back with GNN's parser for the
  same format and compares every model field, so each field that does not
  survive becomes a loss item: the loss is measured, not claimed. The probe
  fixes GNN's parse-time ``created_at``/``modified_at`` stamps to the Unix
  epoch (GNN 6 serializers no longer write them) and serializes twice; a
  serializer whose two texts still differ (one that writes the current time,
  as GNN 5.4.x's PKL and Python serializers did) is reported as
  ``LOSS-GNN-FORMAT-NONDETERMINISTIC`` (``warn``): its output is not
  reproducible. On the pinned GNN every serializer is byte-stable.
* **import**: GNN's parser for the format -> GNN Markdown -> the ``gnn.model``
  bridge (parser, extractor, model kinds, both gates) -> CIR.
"""

from __future__ import annotations

import tempfile
import time
from pathlib import Path
from typing import Any

from gnn_connector.cir.graph import CIRGraph
from gnn_connector.cir.validate import validate
from gnn_connector.connectors.base import Connector, Options, Source
from gnn_connector.core.diagnostics import warning
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import Artifact, OperationResult
from gnn_connector.gnn_bridge.emit import emit_gnn, representable
from gnn_connector.gnn_bridge.reader import locate_interpreter, read_gnn, run_format_probe
from gnn_connector.gnn_bridge.to_cir import record_to_cir

DEFAULT_FORMAT = "json"
NONDETERMINISTIC = "LOSS-GNN-FORMAT-NONDETERMINISTIC"

# Format -> (file extension, media type) of the exported artifact.
FORMATS: dict[str, tuple[str, str]] = {
    "agda": (".agda", "text/x-agda"),
    "alloy": (".als", "text/x-alloy"),
    "asn1": (".asn1", "text/x-asn1"),
    "bnf": (".bnf", "text/x-bnf"),
    "coq": (".v", "text/x-coq"),
    "ebnf": (".ebnf", "text/x-ebnf"),
    "haskell": (".hs", "text/x-haskell"),
    "isabelle": (".thy", "text/x-isabelle"),
    "json": (".json", "application/json"),
    "lean": (".lean", "text/x-lean"),
    "maxima": (".mac", "text/x-maxima"),
    "pkl": (".pkl", "text/x-pkl"),
    "protobuf": (".proto", "text/x-protobuf"),
    "python": (".py", "text/x-python"),
    "scala": (".scala", "text/x-scala"),
    "tla_plus": (".tla", "text/x-tla"),
    "xml": (".xml", "application/xml"),
    "xsd": (".xsd", "application/xml"),
    "yaml": (".yaml", "application/yaml"),
    "z_notation": (".zed", "text/x-z"),
}

# Model fields the probe compares after GNN's own round trip.
FIELD_MEANING = {
    "name": "model name",
    "version": "model version",
    "annotation": "model annotation",
    "variables": "variable declarations (names, dimensions, types)",
    "descriptions": "variable descriptions",
    "connections": "connections",
    "parameters": "parameter values",
    "parameter_sections": "parameter sections (InitialParameterization or ModelParameters)",
    "ontology": "ontology annotations",
    "equations": "equations",
    "time": "time specification",
    "sections": "GNNSection, Footer, Signature and custom sections",
}


def loss_code(field_name: str) -> str:
    """The loss code of one measured field (``parameter_sections`` ->
    ``LOSS-GNN-FORMAT-PARAMETER-SECTIONS``)."""
    return "LOSS-GNN-FORMAT-" + field_name.upper().replace("_", "-")


def _format(opts: Options | None) -> str:
    value = (opts.params if opts else {}).get("format") or DEFAULT_FORMAT
    return str(value)


def _lease_data(result: OperationResult, read: Any) -> None:
    if read.lease is not None:
        result.data.setdefault("leases", []).append(read.lease.to_dict())
    if read.record is not None or read.interpreter is not None:
        result.tools = [read.tool]


class GnnFormatConnector(Connector):
    def tool_status(self) -> list[dict[str, object]]:
        interpreter = locate_interpreter()
        return [
            {
                "name": "gnn",
                "found": interpreter is not None,
                "path": interpreter.python if interpreter else None,
                "origin": interpreter.origin if interpreter else None,
            }
        ]

    def export(self, cir: CIRGraph, opts: Options | None = None) -> OperationResult:
        started = time.monotonic()
        fmt = _format(opts)
        if fmt not in FORMATS:
            return OperationResult.failed("export", self.id, f"unknown GNN format {fmt!r}")
        if locate_interpreter() is None:
            return OperationResult(
                "export",
                self.id,
                Outcome.UNAVAILABLE,
                reasons=["no GNN interpreter: GNN's serializers run only in the leased child"],
            )
        try:
            text = emit_gnn(cir)
        except ValueError as exc:
            return OperationResult.failed("export", self.id, f"cannot emit GNN: {exc}")
        with tempfile.TemporaryDirectory(prefix="gnn-connector-format-") as work:
            source = Path(work) / "model.gnn.md"
            source.write_text(text, encoding="utf-8")
            read = run_format_probe(["--export-format", fmt, str(source)])
        result = OperationResult("export", self.id, read.outcome, reasons=list(read.reasons))
        _lease_data(result, read)
        payload = read.record or {}
        if not read.outcome.succeeded or payload.get("text") is None:
            result.outcome = Outcome.FAILED
            result.reasons.extend(payload.get("errors") or [])
            return result.settle()

        loss = LossReport(self.id, "export", self.claimed_level("export"))
        dropped = sorted(set(cir.nodes) - representable(cir))
        if dropped:
            loss.add(
                LossItem(
                    "LOSS-GNN-NODES-NOT-REPRESENTED",
                    LossSeverity.INFO,
                    f"{len(dropped)} non-variable node(s) (process, event, agent, "
                    "annotation) have no GNN section",
                    scope=",".join(dropped),
                )
            )
        if payload.get("deterministic") is False:
            loss.add(
                LossItem(
                    NONDETERMINISTIC,
                    LossSeverity.WARN,
                    f"GNN's {fmt} serializer writes different text for the same model "
                    "(a generation time); this export is not reproducible",
                    scope=fmt,
                )
            )
        round_trip = payload.get("round_trip") or {}
        if not round_trip.get("parsed"):
            loss.add(
                LossItem(
                    "LOSS-GNN-FORMAT-UNREADABLE",
                    LossSeverity.WARN,
                    f"GNN's {fmt} parser could not read GNN's own {fmt} output: "
                    + "; ".join(round_trip.get("errors") or ["no model"]),
                )
            )
        else:
            for field_name, kept in sorted((round_trip.get("fields") or {}).items()):
                if not kept:
                    loss.add(
                        LossItem(
                            loss_code(field_name),
                            LossSeverity.WARN,
                            f"{FIELD_MEANING.get(field_name, field_name)} do not survive "
                            f"GNN's {fmt} serializer and parser",
                            scope=fmt,
                        )
                    )
        extension, media_type = FORMATS[fmt]
        name = str((opts.params if opts else {}).get("name") or f"model{extension}")
        result.artifacts = [Artifact(name, media_type, payload["text"])]
        result.loss = loss
        result.data["format"] = fmt
        result.data["round_trip"] = round_trip
        result.data["deterministic"] = payload.get("deterministic")
        result.timing_ms = int((time.monotonic() - started) * 1000)
        return result.settle()

    def import_(self, src: Source, opts: Options | None = None) -> OperationResult:
        started = time.monotonic()
        fmt = _format(opts)
        if fmt not in FORMATS:
            return OperationResult.failed("import", self.id, f"unknown GNN format {fmt!r}")
        with tempfile.TemporaryDirectory(prefix="gnn-connector-format-") as work:
            path = Path(work) / ("source" + FORMATS[fmt][0])
            path.write_bytes(src.data)
            parsed = run_format_probe(["--import-format", fmt, str(path)])
            result = OperationResult(
                "import",
                self.id,
                parsed.outcome,
                reasons=list(parsed.reasons),
                inputs=[src.ref()],
            )
            _lease_data(result, parsed)
            payload = parsed.record or {}
            for message in (payload.get("parse") or {}).get("warnings", []):
                result.diagnostics.append(warning("GC-GNN-030", f"GNN {fmt} parser: {message}"))
            markdown = payload.get("markdown")
            if not parsed.outcome.succeeded or markdown is None:
                result.outcome = Outcome.FAILED
                result.reasons.extend((payload.get("parse") or {}).get("errors") or [])
                if not result.reasons:
                    result.reasons.append(f"GNN's {fmt} parser produced no model")
                return result.settle()
            model_path = Path(work) / "model.gnn.md"
            model_path.write_text(markdown, encoding="utf-8")
            read = read_gnn(model_path, strict=False)
        _lease_data(result, read)
        result.diagnostics.extend(read.diagnostics)
        result.reasons.extend(read.reasons)
        if not read.outcome.succeeded or read.record is None:
            result.outcome = read.outcome if not read.outcome.succeeded else Outcome.FAILED
            return result.settle()
        graph = record_to_cir(read.record)
        result.outcome = Outcome.OK
        result.cir = graph
        result.diagnostics.extend(validate(graph))
        result.loss = LossReport(self.id, "import", self.claimed_level("import"), list(graph.loss))
        result.data["format"] = fmt
        result.data["model_kinds"] = graph.metadata.get("model_kinds")
        result.data["gnn_validated"] = graph.metadata.get("gnn_validated")
        result.timing_ms = int((time.monotonic() - started) * 1000)
        return result.settle()
