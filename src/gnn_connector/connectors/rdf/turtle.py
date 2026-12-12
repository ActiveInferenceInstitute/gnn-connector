"""``rdf.turtle``: GNN-CIR as RDF 1.1 Turtle, checked by SHACL shapes (SPEC 23.10, W8).

The Turtle is the RDF graph of the ``jsonld.cir`` document (same vocabulary,
same node IRIs; :mod:`connectors.rdf.cirrdf`), written deterministically, so
CIR becomes queryable with SPARQL and checkable with standard SHACL tools.
Import reads Turtle or N-Triples in this process (RDF/XML through the pinned
rdflib in a lease) and rebuilds the CIR; the declared ``graph_id`` is
verified. ``validate_target`` runs pySHACL against ``spec/cir-shapes.ttl`` and
rdflib's isomorphism check against the JSON-LD document, both in a lease.
"""

from __future__ import annotations

from typing import Any

from gnn_connector.cir.graph import CIRGraph
from gnn_connector.cir.jsonld import CONTEXT, from_jsonld
from gnn_connector.cir.validate import validate
from gnn_connector.connectors import toolscript
from gnn_connector.connectors.base import Connector, Options, Source
from gnn_connector.connectors.rdf import tool
from gnn_connector.connectors.rdf.cirrdf import (
    CirRdfError,
    differences,
    from_triples,
    to_rdf,
)
from gnn_connector.connectors.rdf.terms import RdfSyntaxError, parse_turtle, to_ntriples
from gnn_connector.core.admission import AdmissionRequest, AdmissionResult, evaluate
from gnn_connector.core.diagnostics import Diagnostic, error, warning
from gnn_connector.core.fidelity import Level
from gnn_connector.core.hashing import canonical_json, pretty_json
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import Artifact, OperationResult
from gnn_connector.core.schemas import schema_dir

TURTLE = "text/turtle"
NTRIPLES = "application/n-triples"
SHAPES = "cir-shapes.ttl"
MAX_RESULTS = 50


def _message(result: dict[str, Any]) -> str:
    return str(result.get("message") or result.get("constraint"))


def shapes() -> bytes:
    return (schema_dir() / SHAPES).read_bytes()


class RdfTurtleConnector(Connector):
    """Implements the directions declared in ``rdf.turtle.yaml``."""

    def admit(self, request: AdmissionRequest) -> AdmissionResult:
        # Turtle and N-Triples need no tool; RDF/XML and validate_target report
        # `unavailable` themselves when the pinned rdflib is missing.
        return evaluate(self.manifest, request, missing_tools=[])

    def export(self, cir: CIRGraph, opts: Options | None = None) -> OperationResult:
        params = dict(opts.params) if opts else {}
        serialization = str(params.get("serialization", "turtle"))
        if serialization not in ("turtle", "ntriples"):
            return OperationResult.failed(
                "export", self.id, f"serialization {serialization!r} is not turtle or ntriples"
            )
        try:
            written = to_rdf(cir)
            back = from_triples(written.triples)
        except (CirRdfError, ValueError) as exc:
            return OperationResult.failed("export", self.id, f"cannot write RDF: {exc}")
        loss = LossReport(self.id, "export", self.claimed_level("export"))
        loss.extend(back.loss)
        try:
            restored = from_jsonld({k: v for k, v in back.document.items() if k != "graph_id"})
            changed = list(differences(cir.content(), restored.content()))
        except (ValueError, KeyError, TypeError) as exc:
            changed = [f"$ ({exc})"]
        if changed and not back.loss:
            loss.add(
                LossItem(
                    "LOSS-RDF-CONTENT",
                    LossSeverity.WARN,
                    f"{len(changed)} value(s) the RDF graph does not carry exactly",
                    scope=",".join(changed[:20]),
                )
            )
        if serialization == "ntriples":
            artifact = Artifact("model.cir.nt", NTRIPLES, to_ntriples(written.triples))
        else:
            artifact = Artifact("model.cir.ttl", TURTLE, written.turtle)
        return OperationResult(
            "export",
            self.id,
            Outcome.OK,
            artifacts=[artifact],
            loss=loss,
            data={"triples": len(written.triples), "serialization": serialization},
        ).settle()

    def import_(self, src: Source, opts: Options | None = None) -> OperationResult:
        params = dict(opts.params) if opts else {}
        parsed = tool.read(src.name, src.data, params.get("format"))
        if parsed.outcome is not Outcome.OK:
            result = OperationResult(
                "import", self.id, parsed.outcome, reasons=[str(parsed.reason)], tools=parsed.tools
            )
            if parsed.outcome is Outcome.FAILED:
                result.diagnostics.append(error("GC-RDF-001", str(parsed.reason)))
            return result
        try:
            read = from_triples(parsed.triples)
        except CirRdfError as exc:
            return OperationResult.failed(
                "import", self.id, str(exc), [error("GC-RDF-002", str(exc))]
            )
        document = read.document
        diagnostics: list[Diagnostic] = []
        if params.get("verify_graph_id", True) is False and "graph_id" in document:
            declared = document.pop("graph_id")
            diagnostics.append(
                warning("GC-RDF-003", f"declared graph_id {declared} not verified (option)")
            )
        try:
            graph = from_jsonld(document)
        except (ValueError, KeyError, TypeError) as exc:
            code = "GC-RDF-003" if "graph_id" in str(exc) else "GC-RDF-002"
            return OperationResult.failed(
                "import", self.id, f"invalid CIR graph: {exc}", [error(code, str(exc))]
            )
        loss = LossReport(self.id, "import", self.claimed_level("import"))
        loss.extend(read.loss)
        result = OperationResult(
            "import",
            self.id,
            Outcome.OK,
            diagnostics=diagnostics + validate(graph),
            inputs=[src.ref()],
            cir=graph,
            loss=loss,
            tools=parsed.tools,
            data={
                "triples": len(parsed.triples),
                "format": parsed.format,
                "foreign_triples": read.foreign,
                **({"lease": parsed.lease} if parsed.lease else {}),
            },
        )
        return result.settle()

    def validate_target(self, artifact: Artifact) -> OperationResult:
        """pySHACL against ``spec/cir-shapes.ttl`` and isomorphism with the JSON-LD graph."""
        name = artifact.name if artifact.name.endswith((".ttl", ".nt")) else "model.ttl"
        fmt = "nt" if name.endswith(".nt") else "turtle"
        inputs = {f"data.{fmt}": artifact.data, SHAPES: shapes()}
        args = ["validate", f"data.{fmt}", fmt, SHAPES]
        try:
            document = from_triples(parse_turtle(artifact.data.decode("utf-8"))).document
            jsonld = {"@context": CONTEXT, **document}  # the graph as read, id not verified
        except (RdfSyntaxError, CirRdfError, UnicodeDecodeError) as exc:
            return OperationResult.failed(
                "validate_target",
                self.id,
                f"not a CIR graph: {exc}",
                [error("GC-RDF-002", str(exc))],
            )
        inputs["model.jsonld"] = canonical_json(jsonld)
        args.append("model.jsonld")
        run = toolscript.run_script(tool.TOOL, tool.SCRIPT, args, inputs)
        if not run.ok or run.payload is None:
            return OperationResult(
                "validate_target", self.id, run.outcome, reasons=[str(run.reason)], tools=run.tool
            )
        payload: dict[str, Any] = run.payload
        diagnostics = [
            error("GC-RDF-010", f"{r.get('focus')} {r.get('path') or ''}: {_message(r)}")
            for r in payload.get("results", [])[:MAX_RESULTS]
        ]
        if payload.get("isomorphic") is False:
            diagnostics.append(
                error("GC-RDF-011", "the Turtle graph is not isomorphic to the JSON-LD graph")
            )
        result = OperationResult(
            "validate_target",
            self.id,
            Outcome.OK,
            diagnostics=diagnostics,
            artifacts=[Artifact("shacl.json", "application/json", pretty_json(payload))],
            tools=run.tool,
            data={
                "conforms": payload.get("conforms"),
                "isomorphic": payload.get("isomorphic"),
                "triples": payload.get("triples"),
                "lease": run.lease,
            },
        )
        return result.settle()

    def projection(self, graph: CIRGraph, level: Level) -> dict[str, Any]:
        return graph.content()  # L2: the jsonld.cir graph, everything but provenance
