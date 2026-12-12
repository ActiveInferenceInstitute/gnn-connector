"""``scxml.statechart``: W3C SCXML statecharts <-> hierarchical discrete models (SPEC 23.4, W2).

Import reads SCXML safely (:mod:`.parse`) into the hierarchical statechart
service (:mod:`gnn_connector.cir.statechart`): top-level states are one
hidden-state factor, compound states gated child factors, parallel regions
separate gated factors, events one shared action variable. Datamodel,
``cond`` expressions, executable content, ``<invoke>`` and ``<script>`` are
never evaluated; each is a loss item (or, for scripts, a warning too).

Export writes the statechart view of a CIR (:mod:`gnn_connector.cir.chartview`):
a single-factor model as a flat SCXML document, a model built by the
statechart service as nested and parallel states, with the transition support
(probabilities are recoverable from the hash-bound sidecar). L1 is that view:
:meth:`ScxmlConnector.projection` compares it; the sidecar restores L2.
"""

from __future__ import annotations

from typing import Any

from gnn_connector.cir import sidecar
from gnn_connector.cir.chartview import chart_view, export_loss, projection
from gnn_connector.cir.graph import CIRGraph, Origin
from gnn_connector.cir.validate import validate
from gnn_connector.cir.views import SelectionError
from gnn_connector.connectors.base import Connector, Options, Source
from gnn_connector.connectors.scxml.parse import ScxmlError, parse_scxml
from gnn_connector.connectors.scxml.write import write_scxml
from gnn_connector.core.diagnostics import Span, error, has_errors
from gnn_connector.core.fidelity import Level
from gnn_connector.core.loss import LossReport
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import Artifact, OperationResult

MEDIA_TYPE = "application/scxml+xml"
MAX_TENSOR_ENTRIES = 4_000_000  # GC-PRF-001: states^2 x actions x parent states per factor


class ScxmlConnector(Connector):
    def import_(self, src: Source, opts: Options | None = None) -> OperationResult:
        try:
            parsed = parse_scxml(src.data, src.name)
        except ScxmlError as exc:
            return OperationResult.failed(
                "import", self.id, str(exc), [error("GC-SCXML-001", str(exc), span=Span(src.name))]
            )
        result = OperationResult(
            "import", self.id, Outcome.OK, inputs=[src.ref()], diagnostics=parsed.diagnostics
        )
        loss = LossReport(self.id, "import", self.claimed_level("import"), list(parsed.loss))
        chart = parsed.chart
        if has_errors(parsed.diagnostics):
            return OperationResult.failed(
                "import", self.id, "the SCXML document is not well formed", parsed.diagnostics
            )
        if not chart.states:
            return OperationResult.failed("import", self.id, "the document declares no states")
        actions = max(1, len(chart.actions))
        largest = max(
            len(region.states) ** 2 * actions * len(chart.region_of[str(region.owner)].states)
            if region.owner is not None
            else len(region.states) ** 2 * actions
            for region in [chart.root, *(r for rs in chart.children.values() for r in rs)]
        )
        if largest > MAX_TENSOR_ENTRIES:
            return OperationResult.failed(
                "import",
                self.id,
                f"a transition tensor would hold {largest} entries (cap {MAX_TENSOR_ENTRIES}, "
                "GC-PRF-001)",
            )
        head = dict(parsed.header)
        title = head.get("title") or parsed.title or f"{src.name} (SCXML)"
        graph = chart.build(head, title, Origin(self.id, src.hash))
        for record in (graph.metadata.get("statechart") or {}).get("factors", [])[1:]:
            wrapper = parsed.region_ids.get((record["parent_state"], record["region"]))
            if wrapper is not None:
                record["region_id"] = wrapper
        loss.extend(chart.loss)
        result.data["statechart"] = {
            "states": parsed.states,
            "transitions": parsed.transitions,
            "events": len(chart.actions),
            "factors": len((graph.metadata.get("statechart") or {}).get("factors", [])) or 1,
        }
        graph = self.reattach_sidecar(graph, parsed.header, opts, result, loss)
        result.cir, result.loss = graph, loss
        result.diagnostics.extend(validate(graph))
        return result.settle()

    def export(self, cir: CIRGraph, opts: Options | None = None) -> OperationResult:
        try:
            view = chart_view(cir, (opts.params if opts else {}).get("factor"))
        except SelectionError as exc:
            return OperationResult.unsupported("export", self.id, str(exc))
        loss = export_loss(cir, view, self.id)
        side = sidecar.build(cir)
        loss.sidecars.append(sidecar.ref(side))
        top = view.top
        title = cir.metadata.get("model_name")
        header = sidecar.header_attributes(
            cir=cir.graph_id,
            title=str(title) if title else None,
            factor=top.factor,
            b=view.b_name,
            d=view.d_name,
            action=view.action_variable,
            actions=",".join(view.event_names()),
            sidecar=side.hash,
        )
        text = write_scxml(view, str(title) if title else None, header)
        return OperationResult(
            "export",
            self.id,
            Outcome.OK,
            loss=loss,
            artifacts=[Artifact("model.scxml", MEDIA_TYPE, text), side],
            data={
                "factors": len(view.regions),
                "states": sum(r.n_states for r in view.regions),
            },
        ).settle()

    def validate_target(self, artifact: Artifact) -> OperationResult:
        """Structural check against the SCXML core content model (no XSD processor)."""
        try:
            parsed = parse_scxml(artifact.data, artifact.name)
        except ScxmlError as exc:
            return OperationResult.failed("validate_target", self.id, str(exc))
        result = OperationResult(
            "validate_target",
            self.id,
            Outcome.OK,
            diagnostics=parsed.diagnostics,
            data={"checked": "SCXML 1.0 core content model, ids and IDREFs", "xsd": False},
        )
        if has_errors(parsed.diagnostics):
            result.outcome = Outcome.FAILED
            result.reasons.append("the document violates the SCXML core content model")
        return result

    def projection(self, graph: CIRGraph, level: Level) -> dict[str, Any]:
        return projection(graph)
