"""``rocrate.package``: RO-Crate 1.1 metadata over produced artifacts (SPEC 12.3)."""

from __future__ import annotations

from gnn_connector.cir.graph import CIRGraph
from gnn_connector.connectors.base import Connector, Options
from gnn_connector.core.hashing import pretty_json
from gnn_connector.core.loss import LossReport
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import Artifact, OperationResult
from gnn_connector.prov.export import rocrate_metadata


class RoCrateConnector(Connector):
    def export(self, cir: CIRGraph, opts: Options | None = None) -> OperationResult:
        params = opts.params if opts else {}
        cir_file = Artifact("model.cir.json", "application/json", pretty_json(cir.to_dict()))
        extra: list[Artifact] = list(params.get("artifacts", []))
        files = [{**a.ref(), "size": len(a.data)} for a in [cir_file, *extra]]
        metadata = rocrate_metadata(
            str(params.get("name") or cir.metadata.get("model_name") or "GNN-Connector run"),
            files,
            params.get("attestations", []),
            description=str(params.get("description", "")),
            license_id=params.get("license"),
        )
        return OperationResult(
            "export",
            self.id,
            Outcome.OK,
            artifacts=[
                Artifact("ro-crate-metadata.json", "application/ld+json", pretty_json(metadata)),
                cir_file,
            ],
            loss=LossReport(self.id, "export", self.claimed_level("export")),
        ).settle()
