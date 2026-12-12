"""``jsonld.cir``: CIR <-> JSON-LD 1.1, a lossless bijection (SPEC 4.4, W1)."""

from __future__ import annotations

import json
from typing import Any

from gnn_connector.cir.graph import CIRGraph
from gnn_connector.cir.jsonld import from_jsonld, to_jsonld
from gnn_connector.cir.validate import validate
from gnn_connector.connectors.base import Connector, Options, Source
from gnn_connector.core.fidelity import Level
from gnn_connector.core.hashing import pretty_json
from gnn_connector.core.loss import LossReport
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import Artifact, OperationResult
from gnn_connector.core.schemas import schema_errors

MEDIA_TYPE = "application/ld+json"


class JsonLdConnector(Connector):
    def export(self, cir: CIRGraph, opts: Options | None = None) -> OperationResult:
        document = to_jsonld(cir)
        return OperationResult(
            "export",
            self.id,
            Outcome.OK,
            artifacts=[Artifact("model.cir.jsonld", MEDIA_TYPE, pretty_json(document))],
            loss=LossReport(self.id, "export", self.claimed_level("export")),
        ).settle()

    def import_(self, src: Source, opts: Options | None = None) -> OperationResult:
        result = OperationResult("import", self.id, Outcome.OK, inputs=[src.ref()])
        try:
            document = json.loads(src.text())
        except (ValueError, UnicodeDecodeError) as exc:
            return OperationResult.failed("import", self.id, f"not JSON: {exc}")
        problems = schema_errors("cir", document)
        if problems:
            return OperationResult.failed("import", self.id, "; ".join(problems))
        try:
            graph = from_jsonld(document)
        except (ValueError, KeyError) as exc:
            return OperationResult.failed("import", self.id, f"invalid CIR JSON-LD: {exc}")
        result.cir = graph
        result.diagnostics = validate(graph)
        result.loss = LossReport(self.id, "import", self.claimed_level("import"))
        return result.settle()

    def projection(self, graph: CIRGraph, level: Level) -> dict[str, Any]:
        return graph.content()  # bijection: everything but provenance must survive
