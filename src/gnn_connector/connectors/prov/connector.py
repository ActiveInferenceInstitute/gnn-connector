"""``prov.o``: PROV-O JSON-LD from attestations, or from CIR provenance (SPEC 12.1)."""

from __future__ import annotations

from typing import Any

from gnn_connector.cir.graph import CIRGraph
from gnn_connector.connectors.base import Connector, Options
from gnn_connector.core.hashing import pretty_json
from gnn_connector.core.loss import LossReport
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import Artifact, OperationResult
from gnn_connector.prov.export import PROV_CONTEXT, prov_document


def cir_prov(cir: CIRGraph) -> dict[str, Any]:
    """Minimal PROV for a CIR graph: the graph entity derived from its source entity."""
    graph_entity = f"gc:entity:{cir.graph_id.split(':', 1)[1]}"
    nodes: list[dict[str, Any]] = [
        {"@id": graph_entity, "@type": "prov:Entity", "prov:label": "GNN-CIR graph"}
    ]
    source = cir.provenance.get("source") or {}
    if source.get("sha256"):
        source_entity = f"gc:entity:{str(source['sha256']).split(':', 1)[1]}"
        nodes.append(
            {
                "@id": source_entity,
                "@type": "prov:Entity",
                "prov:label": source.get("name", "source"),
            }
        )
        nodes[0]["prov:wasDerivedFrom"] = {"@id": source_entity}
    for tool in cir.provenance.get("tools", []):
        agent = f"gc:agent:{tool['name']}@{tool.get('version')}"
        nodes.append(
            {
                "@id": agent,
                "@type": ["prov:Agent", "prov:SoftwareAgent"],
                "prov:label": tool["name"],
            }
        )
        nodes[0].setdefault("prov:wasAttributedTo", []).append({"@id": agent})
    return {"@context": PROV_CONTEXT, "@graph": sorted(nodes, key=lambda n: n["@id"])}


class ProvConnector(Connector):
    def export(self, cir: CIRGraph, opts: Options | None = None) -> OperationResult:
        attestations = (opts.params if opts else {}).get("attestations")
        document = prov_document(attestations) if attestations else cir_prov(cir)
        return OperationResult(
            "export",
            self.id,
            Outcome.OK,
            artifacts=[
                Artifact("provenance.prov.jsonld", "application/ld+json", pretty_json(document))
            ],
            loss=LossReport(self.id, "export", self.claimed_level("export")),
        ).settle()
