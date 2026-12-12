"""``sbol.design``: SBOL 3 genetic designs <-> structural CIR and belief annotations (#79).

Import reads SBOL 3 RDF in this process (RDF/XML through defusedxml, or
N-Triples; :mod:`..sysbio.rdf`) and maps components, features, interactions
with SBO roles and constraints to a structural CIR with one action variable,
``design``, over the design alternatives (:mod:`.design`). Turtle and JSON-LD
are converted to N-Triples by pySBOL3 in the pinned ``sbol`` tool (a lease);
without it they are ``unsupported``.

Export writes **belief annotations onto a design**: the design document
(option ``design``) as sorted N-Triples, each alternative annotated with
``urn:aii:gnn-connector:sbol#belief`` (an ``xsd:double``) and the CIR graph id
the beliefs come from (``#beliefSource``). SBOL 3 allows such annotations on
any object with predicates outside its namespace (SBOL 3.1.0, Section 6.11).
``validate_target`` runs pySBOL3's validator on any SBOL document.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from gnn_connector.cir.graph import CIRGraph, Origin
from gnn_connector.connectors.base import Connector, Options, Source
from gnn_connector.connectors.sbol.design import GC, DesignError, build_design
from gnn_connector.connectors.sysbio.probe import ProbeResult, run_probe
from gnn_connector.connectors.sysbio.rdf import (
    XSD,
    RdfError,
    Term,
    Triple,
    parse_ntriples,
    parse_rdfxml,
    sniff,
    write_ntriples,
)
from gnn_connector.core.admission import AdmissionRequest, AdmissionResult, evaluate
from gnn_connector.core.diagnostics import Span, error, warning
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import Artifact, OperationResult

TOOL = "sbol"
CHILD = Path(__file__).with_name("child.py")
TOOL_SCHEMA = "gnn-connector/sbol-tool/v1"
MEDIA_TYPE = "application/n-triples"
SUFFIX = {"rdfxml": "xml", "ntriples": "nt", "turtle": "ttl", "jsonld": "jsonld"}


def probe(data: bytes, fmt: str, *, ntriples: bool = False) -> ProbeResult:
    name = f"design.{SUFFIX[fmt]}"
    request = {"document": name, "format": fmt, "ntriples": ntriples}
    return run_probe(TOOL, CHILD, request, {name: data}, TOOL_SCHEMA)


def read_triples(data: bytes, name: str) -> tuple[list[Triple], str, ProbeResult | None]:
    """Triples of an SBOL document; Turtle and JSON-LD go through pySBOL3 (the tool)."""
    fmt = sniff(data, name)
    if fmt == "rdfxml":
        return parse_rdfxml(data), fmt, None
    if fmt == "ntriples":
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise RdfError(f"N-Triples must be UTF-8: {exc}") from None
        return parse_ntriples(text), fmt, None
    converted = probe(data, fmt, ntriples=True)
    if not converted.ok:
        return [], fmt, converted
    if converted.data.get("read_error"):
        raise RdfError(f"pySBOL3 could not read the {fmt} document: {converted.data['read_error']}")
    return parse_ntriples(str(converted.data.get("ntriples") or "")), fmt, converted


class SbolDesignConnector(Connector):
    def admit(self, request: AdmissionRequest) -> AdmissionResult:
        # RDF/XML and N-Triples need no tool; Turtle, JSON-LD and validation do.
        return evaluate(self.manifest, request, missing_tools=[])

    def import_(self, src: Source, opts: Options | None = None) -> OperationResult:
        params = dict(opts.params) if opts else {}
        try:
            triples, fmt, converted = read_triples(src.data, src.name)
        except RdfError as exc:
            return OperationResult.failed(
                "import", self.id, str(exc), [error("GC-SBOL-001", str(exc), span=Span(src.name))]
            )
        if converted is not None and not converted.ok:
            reason = f"{fmt} needs pySBOL3 to convert it: {converted.reason}"
            if converted.outcome is Outcome.UNAVAILABLE:
                return OperationResult.unsupported("import", self.id, reason)
            return OperationResult.failed("import", self.id, reason)
        chosen = [str(a) for a in params.get("alternatives", [])] or None
        try:
            design = build_design(triples, Origin(self.id, src.hash), chosen)
        except DesignError as exc:
            return OperationResult.failed(
                "import", self.id, str(exc), [error("GC-SBOL-002", str(exc), span=Span(src.name))]
            )
        graph = design.graph
        graph.metadata["sbol"]["format"] = fmt
        graph.metadata["sbol"]["triples"] = len(triples)
        loss = LossReport(self.id, "import", self.claimed_level("import"), design.loss)
        result = OperationResult(
            "import",
            self.id,
            Outcome.OK,
            cir=graph,
            loss=loss,
            inputs=[src.ref()],
            data={
                "format": fmt,
                "triples": len(triples),
                "components": graph.metadata["sbol"]["components"],
                "alternatives": [a["label"] for a in design.alternatives],
                "beliefs": {
                    n.get("display_id"): n.get("belief")
                    for n in graph.nodes.values()
                    if n.get("belief") is not None
                },
            },
            tools=[converted.tool] if converted and converted.tool else [],
        )
        if not design.alternatives:
            result.diagnostics.append(
                warning("GC-SBOL-003", "no design alternatives: no action variable was built")
            )
        return result.settle()

    def export(self, cir: CIRGraph, opts: Options | None = None) -> OperationResult:
        """The design (option ``design``) as N-Triples with belief annotations."""
        params = dict(opts.params) if opts else {}
        document = params.get("design")
        if document is None:
            return OperationResult.unsupported(
                "export",
                self.id,
                "sbol.design exports belief annotations onto a design: pass the SBOL document "
                "as the design option",
            )
        data = document.encode("utf-8") if isinstance(document, str) else bytes(document)
        name = str(params.get("design_name", ""))  # empty: the format is sniffed
        try:
            triples, fmt, converted = read_triples(data, name)
            if converted is not None and not converted.ok:
                return OperationResult.unsupported(
                    "export", self.id, f"{fmt} design needs pySBOL3: {converted.reason}"
                )
            design = build_design(triples, Origin(self.id), None)
        except (RdfError, DesignError) as exc:
            return OperationResult.failed("export", self.id, f"design: {exc}")
        beliefs = params.get("beliefs")
        if beliefs is None:
            beliefs = (cir.metadata.get("sbol") or {}).get("beliefs")
        if not isinstance(beliefs, dict) or not beliefs:
            return OperationResult.failed(
                "export", self.id, "no beliefs: pass beliefs {alternative: value}"
            )
        targets = {a["label"]: a["sbol"] for a in design.alternatives}
        targets.update({a["sbol"]: a["sbol"] for a in design.alternatives})
        unknown = sorted(str(k) for k in beliefs if k not in targets)
        if unknown:
            return OperationResult.failed(
                "export",
                self.id,
                "beliefs name no design alternative: " + ", ".join(unknown),
            )
        values: dict[str, float] = {}
        for key, value in beliefs.items():
            number = float(value)
            if not (math.isfinite(number) and 0.0 <= number <= 1.0):
                return OperationResult.failed(
                    "export", self.id, f"belief for {key} must be a probability in [0, 1]"
                )
            values[targets[key]] = number
        annotated = {GC + "belief", GC + "beliefSource"}
        kept = [t for t in triples if not (t[1].value in annotated and t[0].value in values)]
        source = Term.literal(cir.graph_id)
        for iri, number in sorted(values.items()):
            subject = Term.iri(iri)
            kept.append(
                (subject, Term.iri(GC + "belief"), Term.literal(repr(number), XSD + "double"))
            )
            kept.append((subject, Term.iri(GC + "beliefSource"), source))
        loss = LossReport(self.id, "export", self.claimed_level("export"))
        if fmt != "ntriples":
            loss.add(
                LossItem(
                    "LOSS-SBOL-SERIALIZATION",
                    LossSeverity.INFO,
                    f"the {fmt} design is written back as N-Triples (same triples)",
                )
            )
        missing = [a["label"] for a in design.alternatives if a["sbol"] not in values]
        if missing:
            loss.add(
                LossItem(
                    "LOSS-SBOL-BELIEF-MISSING",
                    LossSeverity.WARN,
                    "alternatives without a belief: " + ", ".join(missing),
                )
            )
        text = write_ntriples(kept)
        return OperationResult(
            "export",
            self.id,
            Outcome.OK,
            loss=loss,
            artifacts=[Artifact("design.annotated.nt", MEDIA_TYPE, text)],
            data={
                "annotated": {k: values[v] for k, v in targets.items() if v in values and k != v},
                "triples": len(kept),
                "belief_source": cir.graph_id,
            },
        ).settle()

    def validate_target(self, artifact: Artifact) -> OperationResult:
        """pySBOL3's validator on an SBOL document (``unavailable`` without the tool)."""
        fmt = sniff(artifact.data, artifact.name)
        checked = probe(artifact.data, fmt)
        if checked.outcome is Outcome.UNAVAILABLE:
            return OperationResult.unavailable(
                "validate_target", self.id, str(checked.reason or "sbol tool missing")
            )
        if not checked.ok:
            return OperationResult.failed(
                "validate_target", self.id, str(checked.reason or "probe failed")
            )
        span = Span(file=artifact.name)
        problems = [str(checked.data["read_error"])] if checked.data.get("read_error") else []
        diagnostics = [
            error("GC-SBOL-010", f"pySBOL3: {p}", span=span, origin="pysbol3")
            for p in problems + list(checked.data.get("errors") or [])
        ] + [
            warning("GC-SBOL-011", f"pySBOL3: {w}", span=span, origin="pysbol3")
            for w in checked.data.get("warnings") or []
        ]
        data: dict[str, Any] = {
            "format": fmt,
            "objects": checked.data.get("objects"),
            "sbol3": checked.data.get("sbol3"),
        }
        return OperationResult(
            "validate_target",
            self.id,
            Outcome.OK,
            diagnostics=diagnostics,
            inputs=[artifact.ref()],
            data=data,
            tools=[checked.tool] if checked.tool else [],
        ).settle()
