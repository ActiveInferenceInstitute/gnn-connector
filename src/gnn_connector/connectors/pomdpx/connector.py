"""``pomdpx.appl``: factored POMDPX (APPL/SARSOP) <-> CIR, with SARSOP policies (issue #48).

Import reads TBL parameters of a POMDPX document safely (:mod:`.document`)
into a factored GNN-shaped model (:mod:`.model`); export writes one
``StateVar`` per factor, one ``ActionVar`` per control group and one ``ObsVar``
per modality, so factored models keep their factors. The claimed level (L2)
is the POMDPX the model induces (variables, value names and every table,
exactly; the discount is an export option). ``validate_target`` solves the
document with the pinned SARSOP ``pomdpsol`` in a lease and returns its
alpha vectors as ``value`` and ``strategy`` annotations.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from gnn_connector.cir import sidecar
from gnn_connector.cir.factor import factored_model
from gnn_connector.cir.graph import CIRGraph, Origin
from gnn_connector.cir.validate import validate
from gnn_connector.connectors.base import Connector, Options, Source
from gnn_connector.connectors.pomdp import solve
from gnn_connector.connectors.pomdpx.document import PomdpxError, PomdpxLimit, parse, write
from gnn_connector.connectors.pomdpx.model import ModelError, cir_from_document, document_from_cir
from gnn_connector.core.admission import AdmissionRequest, AdmissionResult, evaluate
from gnn_connector.core.diagnostics import Span, error
from gnn_connector.core.fidelity import Level
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import Artifact, OperationResult

MEDIA_TYPE = "application/xml"
ARTIFACT = "model.pomdpx"


class PomdpxApplConnector(Connector):
    """Implements import and export (``pomdpx.appl.yaml``)."""

    def admit(self, request: AdmissionRequest) -> AdmissionResult:
        # Reading and writing XML needs no solver; pomdpsol is only for validate_target.
        return evaluate(self.manifest, request, missing_tools=[])

    def import_(self, src: Source, opts: Options | None = None) -> OperationResult:
        params = dict(opts.params) if opts else {}
        try:
            doc = parse(src.data)
            built = cir_from_document(
                doc,
                Origin(self.id, src.hash),
                model_name=doc.description or doc.model_id or f"{Path(src.name).stem} (POMDPX)",
                observation_action=int(params.get("observation_action", 0)),
            )
        except (PomdpxLimit, ModelError) as exc:
            return OperationResult.unsupported("import", self.id, f"{self.id}: {exc}")
        except PomdpxError as exc:
            return OperationResult.failed(
                "import", self.id, str(exc), [error(exc.code, str(exc), span=Span(src.name))]
            )
        graph = built.graph
        if doc.header.get("cir"):
            graph.metadata["source_cir"] = doc.header["cir"]
        result = OperationResult("import", self.id, Outcome.OK, inputs=[src.ref()])
        loss = LossReport(self.id, "import", self.claimed_level("import"), built.loss)
        graph = self.reattach_sidecar(graph, doc.header, opts, result, loss)
        result.data["pomdpx"] = _summary(doc)
        result.cir, result.loss = graph, loss
        result.diagnostics.extend(validate(graph))
        return result.settle()

    def export(self, cir: CIRGraph, opts: Options | None = None) -> OperationResult:
        params = dict(opts.params) if opts else {}
        loss = LossReport(self.id, "export", self.claimed_level("export"))
        try:
            exported = document_from_cir(cir, discount=params.get("discount"))
        except ModelError as exc:
            return OperationResult.unsupported("export", self.id, f"{self.id}: {exc}")
        doc = exported.document
        loss.extend(exported.loss)
        others = sorted(set(cir.nodes) - exported.represented)
        if others:
            loss.add(
                LossItem(
                    "LOSS-NOT-IN-VIEW",
                    LossSeverity.INFO,
                    f"{len(others)} node(s) have no place in a POMDPX document",
                    scope=",".join(others),
                    recoverable_via="sidecar",
                )
            )
        side = sidecar.build(cir)
        loss.sidecars.append(sidecar.ref(side))
        doc.header = sidecar.decode_header(
            sidecar.header_fields(cir=cir.graph_id, sidecar=side.hash)
        )
        doc.description = cir.metadata.get("model_name")
        doc.model_id = _model_id(cir)
        return OperationResult(
            "export",
            self.id,
            Outcome.OK,
            loss=loss,
            artifacts=[Artifact(ARTIFACT, MEDIA_TYPE, write(doc)), side],
            data={"pomdpx": _summary(doc)},
        ).settle()

    def projection(self, graph: CIRGraph, level: Level) -> dict[str, Any]:
        try:
            return document_from_cir(graph, discount=0.5).document.comparable()
        except (ModelError, ValueError) as exc:
            return {"error": str(exc)}

    def validate_target(self, artifact: Artifact) -> OperationResult:
        """Solve the document with SARSOP; the policy comes back as annotations."""
        src = Source(artifact.name, artifact.data, artifact.media_type)
        imported = self.import_(src)
        if not imported.outcome.succeeded or imported.cir is None:
            return OperationResult.failed(
                "validate_target",
                self.id,
                "the artifact is not a POMDPX document this connector reads",
                imported.diagnostics,
            )
        doc = parse(src.data)
        actions = doc.of_kind("action")
        if not doc.of_kind("observation") or len(actions) != 1:
            return OperationResult.unsupported(
                "validate_target",
                self.id,
                f"{self.id}: SARSOP solves POMDPs with one action variable and observations",
            )
        if any(s.fully_observed for s in doc.of_kind("state")):
            return OperationResult.unsupported(
                "validate_target", self.id, f"{self.id}: fully observed state variables (MOMDP)"
            )
        graph = imported.cir
        factors = factored_model(graph).factors  # declaration order, as SARSOP's joint index
        layout = solve.Layout(
            factors=tuple((f"v:{f.name}", f.size) for f in factors),
            actions=_actions(graph, actions[0].name, actions[0].size),
            start=_start(graph, doc),
        )
        return solve.solve(
            self.id,
            artifact,
            graph,
            input_name=ARTIFACT,
            input_data=src.text(),
            layout=layout,
            fast=False,
            discount=doc.discount,
        )


def _summary(doc: Any) -> dict[str, Any]:
    return {
        "states": [v.size for v in doc.of_kind("state")],
        "actions": [v.size for v in doc.of_kind("action")],
        "observations": [v.size for v in doc.of_kind("observation")],
        "rewards": len(doc.of_kind("reward")),
        "discount": doc.discount,
    }


def _model_id(cir: CIRGraph) -> str | None:
    name = cir.metadata.get("model_name")
    return (
        "".join(c if c.isalnum() else "_" for c in str(name)).strip("_") or None if name else None
    )


def _actions(graph: CIRGraph, name: str, size: int) -> tuple[tuple[str, int], ...]:
    if size == 1:
        return ()
    node = f"v:{name}"
    return ((node, size),) if node in graph.nodes else ()


def _start(graph: CIRGraph, doc: Any) -> tuple[tuple[float, ...], ...] | None:
    priors = [f.d for f in factored_model(graph).factors]
    if any(d is None for d in priors):
        return None
    return tuple(tuple(float(x) for x in d) for d in priors if d is not None)
