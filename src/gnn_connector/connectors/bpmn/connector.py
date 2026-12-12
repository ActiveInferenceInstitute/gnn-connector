"""``bpmn.process``: BPMN 2.0 <-> CIR with the ``bpmn.skeleton`` profile (SPEC 22).

Import lifts the process to BPMN-native CIR nodes (Process, Event, Control,
``flows_to``), runs the SPEC 22.6 checks, then derives the GNN skeleton through
the declarative mapping profile. Export writes BPMN from BPMN-native nodes, or,
for a CIR derived from a GNN model, from the transition support of its first
categorical factor. The round-trip view (L1) is the process structure: flow
nodes by id/type/kind and sequence flows with guards.
"""

from __future__ import annotations

from typing import Any

from gnn_connector.cir import sidecar
from gnn_connector.cir.graph import CIRGraph, EdgeKind, NodeKind
from gnn_connector.cir.validate import validate
from gnn_connector.cir.views import SelectionError
from gnn_connector.connectors.base import Connector, Options, Source
from gnn_connector.connectors.bpmn.parse import BpmnError, flow_nodes, parse_bpmn
from gnn_connector.connectors.bpmn.semantics import SemanticsError
from gnn_connector.connectors.bpmn.skeleton import build_profile_model
from gnn_connector.connectors.bpmn.write import derive_process, has_process, write_bpmn
from gnn_connector.core.diagnostics import error
from gnn_connector.core.fidelity import Level
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import Artifact, OperationResult
from gnn_connector.mapping.engine import load_profile

MEDIA_TYPE = "application/bpmn+xml"
PROFILES = ("bpmn.skeleton", "bpmn.reactive", "bpmn.agentic")


class BpmnConnector(Connector):
    def import_(self, src: Source, opts: Options | None = None) -> OperationResult:
        profile_name = opts.profile if opts and opts.profile else "bpmn.skeleton"
        if profile_name not in PROFILES:
            return OperationResult.unsupported(
                "import", self.id, f"profile {profile_name} is not one of {', '.join(PROFILES)}"
            )
        try:
            parsed = parse_bpmn(src.data, src.hash, self.id, src.name)
        except BpmnError as exc:
            return OperationResult.failed(
                "import", self.id, str(exc), [error("GC-BPMN-001", str(exc))]
            )
        loss = LossReport(self.id, "import", self.claimed_level("import"), list(parsed.loss))
        profile = load_profile(profile_name)
        try:
            mapping_diags, mapping_loss = build_profile_model(
                parsed.graph, profile, self.id, src.hash
            )
        except SemanticsError as exc:
            return OperationResult.unsupported("import", self.id, f"{profile_name}: {exc}")
        loss.extend(mapping_loss)
        guards = sum(1 for e in parsed.graph.edges_of(EdgeKind.FLOWS_TO) if e.get("guard"))
        if guards:
            loss.add(
                LossItem(
                    "LOSS-BPMN-GUARD-NOT-IN-GNN",
                    LossSeverity.INFO,
                    f"{guards} condition expression(s) kept in CIR, not in emitted GNN",
                    recoverable_via="bpmn export",
                )
            )
        result = OperationResult(
            "import",
            self.id,
            Outcome.OK,
            inputs=[src.ref()],
            diagnostics=[*parsed.diagnostics, *mapping_diags],
            loss=loss,
        )
        graph = self.reattach_sidecar(parsed.graph, parsed.header, opts, result, loss)
        result.cir = graph
        result.diagnostics.extend(validate(graph))
        result.data["mapping_profile"] = graph.metadata.get("mapping_profile")
        result.data["completion_required"] = graph.metadata.get("completion_required")
        return result.settle()

    def export(self, cir: CIRGraph, opts: Options | None = None) -> OperationResult:
        loss = LossReport(self.id, "export", self.claimed_level("export"))
        side = sidecar.build(cir)
        if has_process(cir):
            native = cir
        else:
            try:
                native = derive_process(cir, (opts.params if opts else {}).get("factor"))
            except SelectionError as exc:
                return OperationResult.unsupported("export", self.id, str(exc))
            loss.add(
                LossItem(
                    "LOSS-PROBABILITIES-DROPPED",
                    LossSeverity.INFO,
                    "process carries transition support only",
                    recoverable_via="sidecar",
                )
            )
        inner = [
            e.target
            for e in native.edges_of(EdgeKind.CONTAINS)
            if native.nodes[e.source].kind is NodeKind.PROCESS
        ]
        if inner:
            loss.add(
                LossItem(
                    "LOSS-BPMN-SUBPROCESS-INNER-DROPPED",
                    LossSeverity.WARN,
                    f"{len(inner)} node(s) inside sub-processes not written",
                    scope=",".join(sorted(inner)),
                )
            )
        loss.add(LossItem("LOSS-LAYOUT", LossSeverity.INFO, "no diagram interchange written"))
        loss.sidecars.append(sidecar.ref(side))
        text = write_bpmn(native, sidecar_hash=side.hash)
        return OperationResult(
            "export",
            self.id,
            Outcome.OK,
            loss=loss,
            artifacts=[Artifact("model.bpmn", MEDIA_TYPE, text), side],
        ).settle()

    def projection(self, graph: CIRGraph, level: Level) -> dict[str, Any]:
        try:
            native = graph if has_process(graph) else derive_process(graph)
        except SelectionError as exc:
            return {"error": str(exc)}
        nodes = flow_nodes(native)
        return {
            "flow_nodes": sorted(
                [
                    str(n.get("bpmn_id")),
                    n.kind.value,
                    str(n.get("variant")),
                    str(n.get("name") or ""),
                ]
                for n in nodes
            ),
            "flows": sorted(
                [
                    str(native.nodes[e.source].get("bpmn_id")),
                    str(native.nodes[e.target].get("bpmn_id")),
                    str(e.get("guard") or ""),
                ]
                for e in native.edges_of(EdgeKind.FLOWS_TO)
                if e.source in {n.id for n in nodes}
            ),
        }
