"""``pnml.petri``: PNML place/transition nets <-> CIR (SPEC 23.4, W2).

Import reads a P/T net safely (:mod:`.parse`), lifts places, transitions and
arcs into CIR (convention in :mod:`.net`) and derives a fully specified
single-factor GNN model with the labeled Petri-net service
(:mod:`gnn_connector.cir.petri`) and :mod:`gnn_connector.cir.builders`, as
``bpmn.reactive`` does: hidden states are (marking, last transition label)
pairs, labeled transitions are observed, unlabeled and ``tau`` transitions
are silent, the scheduler is uniform and runs end when tokens sit only on sink
places. Unbounded or very large nets are ``unsupported``.

Export writes the CIR's own net, or, for a GNN model, the state machine net of
its transition view. The round-trip view (L1) is the net structure; the full
CIR travels in the hash-bound sidecar named in the ``toolspecific`` header.
"""

from __future__ import annotations

from typing import Any

from gnn_connector.cir import sidecar
from gnn_connector.cir.builders import build_discrete_model
from gnn_connector.cir.graph import CIRGraph, Origin
from gnn_connector.cir.petri import MAX_STATES, MAX_TOKENS, PetriError, model_spec, reachability
from gnn_connector.cir.validate import validate
from gnn_connector.cir.views import SelectionError
from gnn_connector.connectors.base import Connector, Options, Source
from gnn_connector.connectors.pnml.net import PnmlNet, derive_net, has_net, native_net
from gnn_connector.connectors.pnml.parse import PnmlError, parse_pnml
from gnn_connector.connectors.pnml.write import write_pnml
from gnn_connector.core.diagnostics import Span, error
from gnn_connector.core.fidelity import Level
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import Artifact, OperationResult

MEDIA_TYPE = "application/xml"
OBSERVATION_NOISE = 0.02  # as bpmn.reactive: impossible events get a large, finite surprise
DESCRIPTIONS = {
    "marking": "marking of the Petri net after the last observed transition",
    "activity": "label of the last fired observable transition",
    "B": "uniform scheduler over enabled transitions; silent transitions closed per time step",
}


def build_model(
    net: PnmlNet, graph: CIRGraph, origin: Origin, params: dict[str, Any]
) -> tuple[int, list[LossItem]]:
    """Add the net's reactive single-factor model to ``graph``: (state count, loss)."""
    petri = net.petri()
    reach = reachability(
        petri,
        controllable=False,
        max_states=int(params.get("max_states", MAX_STATES)),
        max_tokens=int(params.get("max_tokens", MAX_TOKENS)),
    )
    noise = float(params.get("observation_noise", OBSERVATION_NOISE))
    spec = model_spec(
        petri, reach, controllable=False, observation_noise=noise, descriptions=DESCRIPTIONS
    )
    build_discrete_model(
        spec,
        origin,
        graph=graph,
        metadata={
            "assumptions": {
                "scheduler": "uniform over enabled transitions",
                "time_step": "one labeled transition, silent transitions closed",
                "silent": "transitions without a name, named tau, or ProM $invisible$",
                "final_marking": "tokens only on sink places",
                "observation_noise": noise,
            }
        },
    )
    return len(reach.states), reach.loss


class PnmlConnector(Connector):
    def import_(self, src: Source, opts: Options | None = None) -> OperationResult:
        params = dict(opts.params) if opts else {}
        try:
            parsed = parse_pnml(src.data, src.name)
        except PnmlError as exc:
            return OperationResult.failed(
                "import", self.id, str(exc), [error("GC-PNML-001", str(exc), span=Span(src.name))]
            )
        result = OperationResult(
            "import", self.id, Outcome.OK, inputs=[src.ref()], diagnostics=parsed.diagnostics
        )
        loss = LossReport(self.id, "import", self.claimed_level("import"), list(parsed.loss))
        net = parsed.net
        origin = Origin(self.id, src.hash)
        graph = CIRGraph(
            metadata={
                "model_name": net.name or f"{src.name} (PNML)",
                "model_kind": "discrete",
                **({"source_cir": parsed.header["cir"]} if parsed.header.get("cir") else {}),
            }
        )
        net.to_cir(graph, origin)
        if parsed.diagnostics:
            result.cir, result.loss = graph, loss
            return result.settle()  # an ill-formed net gets no model
        try:
            states, semantic_loss = build_model(
                net, graph, Origin(self.id, src.hash, "semantics"), params
            )
        except PetriError as exc:
            return OperationResult.unsupported("import", self.id, f"{self.id}: {exc}")
        loss.extend(semantic_loss)
        result.data["net"] = {
            "places": len(net.places),
            "transitions": len(net.transitions),
            "arcs": len(net.arcs),
            "reachable_states": states,
        }
        graph = self.reattach_sidecar(graph, parsed.header, opts, result, loss)
        result.cir, result.loss = graph, loss
        result.diagnostics.extend(validate(graph))
        return result.settle()

    def export(self, cir: CIRGraph, opts: Options | None = None) -> OperationResult:
        loss = LossReport(self.id, "export", self.claimed_level("export"))
        side = sidecar.build(cir)
        if has_net(cir):
            net = native_net(cir)
            shown = {n.id for n in cir.nodes.values() if n.get("pnml_id")}
        else:
            try:
                net = derive_net(cir, (opts.params if opts else {}).get("factor"))
            except SelectionError as exc:
                return OperationResult.unsupported("export", self.id, str(exc))
            shown = set()
            loss.add(
                LossItem(
                    "LOSS-PROBABILITIES-DROPPED",
                    LossSeverity.INFO,
                    "state machine net carries transition support only",
                    recoverable_via="sidecar",
                )
            )
        others = sorted(set(cir.nodes) - shown)
        if others:
            loss.add(
                LossItem(
                    "LOSS-NOT-IN-VIEW",
                    LossSeverity.INFO,
                    f"{len(others)} node(s) are not part of the net",
                    scope=",".join(others),
                    recoverable_via="sidecar",
                )
            )
        loss.sidecars.append(sidecar.ref(side))
        header = sidecar.header_fields(cir=cir.graph_id, sidecar=side.hash)
        return OperationResult(
            "export",
            self.id,
            Outcome.OK,
            loss=loss,
            artifacts=[Artifact("model.pnml", MEDIA_TYPE, write_pnml(net, header)), side],
            data={"net": {"places": len(net.places), "transitions": len(net.transitions)}},
        ).settle()

    def projection(self, graph: CIRGraph, level: Level) -> dict[str, Any]:
        try:
            return native_net(graph).structure()
        except SelectionError as exc:
            return {"error": str(exc)}
