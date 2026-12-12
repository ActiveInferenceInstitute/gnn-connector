"""``pomdp.cassandra``: Cassandra ``.POMDP`` files <-> CIR (SPEC 23.4, issue #47).

Import parses a ``.POMDP`` (or MDP) file safely (:mod:`.cassandra`) and builds a
single-factor GNN-shaped model (:mod:`.model`); export writes the flat
(PO)MDP a model induces, flattening factored models through
:mod:`gnn_connector.cir.factor`. The claimed level (L2) is the flat (PO)MDP:
state, action and observation names, ``T``, ``O``, start and rewards exactly;
the full CIR travels in the hash-bound sidecar named in a ``#`` header line.
``validate_target`` solves the document with SARSOP's ``pomdpsol`` in a lease
and returns its alpha vectors as ``value`` and ``strategy`` annotations.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from gnn_connector.cir import sidecar
from gnn_connector.cir.graph import CIRGraph, Origin
from gnn_connector.cir.validate import validate
from gnn_connector.connectors.base import Connector, Options, Source
from gnn_connector.connectors.pomdp import solve
from gnn_connector.connectors.pomdp.cassandra import (
    DEFAULT_MAX_OBSERVATIONS,
    DEFAULT_MAX_STATES,
    CassandraError,
    CassandraLimit,
    PomdpDocument,
    parse,
    write,
)
from gnn_connector.connectors.pomdp.model import ModelError, cir_from_document, document_from_cir
from gnn_connector.core.admission import AdmissionRequest, AdmissionResult, evaluate
from gnn_connector.core.diagnostics import Span, error
from gnn_connector.core.fidelity import Level
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import Artifact, OperationResult

MEDIA_TYPE = "text/plain"
ARTIFACT = "model.pomdp"
MODEL_COMMENT = "model:"


def comparable(doc: PomdpDocument) -> dict[str, Any]:
    """What L2 preserves: the flat (PO)MDP without its discount (an export option)."""
    return {
        "states": doc.states or doc.n_states,
        "actions": doc.actions or doc.n_actions,
        "observations": None if doc.is_mdp else (doc.observations or doc.n_observations),
        "start": doc.start,
        "T": doc.transitions,
        "O": doc.observation_probs,
        "rewards": [r.to_dict() for r in doc.rewards],
        "values": doc.values,
    }


class PomdpCassandraConnector(Connector):
    """Implements import and export (``pomdp.cassandra.yaml``)."""

    def admit(self, request: AdmissionRequest) -> AdmissionResult:
        # Reading and writing text needs no solver; pomdpsol is only for validate_target.
        return evaluate(self.manifest, request, missing_tools=[])

    # ------------------------------------------------------------- import
    def import_(self, src: Source, opts: Options | None = None) -> OperationResult:
        params = dict(opts.params) if opts else {}
        try:
            doc = parse(
                src.text(),
                max_states=int(params.get("max_states", DEFAULT_MAX_STATES)),
                max_observations=int(params.get("max_observations", DEFAULT_MAX_OBSERVATIONS)),
            )
        except CassandraLimit as exc:
            return OperationResult.unsupported("import", self.id, f"{self.id}: {exc}")
        except (CassandraError, ValueError) as exc:
            code = exc.code if isinstance(exc, CassandraError) else "GC-POMDP-001"
            line = str(exc.line) if isinstance(exc, CassandraError) and exc.line else None
            return OperationResult.failed(
                "import",
                self.id,
                str(exc),
                [error(code, str(exc), span=Span(src.name, path=line))],
            )
        try:
            action = self._observation_action(doc, params.get("observation_action"))
        except ValueError as exc:
            return OperationResult.failed("import", self.id, str(exc))
        name = next(
            (c[len(MODEL_COMMENT) :].strip() for c in doc.comments if c.startswith(MODEL_COMMENT)),
            f"{Path(src.name).stem} (POMDP)",
        )
        graph, items = cir_from_document(
            doc, Origin(self.id, src.hash), model_name=name, observation_action=action
        )
        if doc.header.get("cir"):
            graph.metadata["source_cir"] = doc.header["cir"]
        result = OperationResult("import", self.id, Outcome.OK, inputs=[src.ref()])
        loss = LossReport(self.id, "import", self.claimed_level("import"), items)
        graph = self.reattach_sidecar(graph, doc.header, opts, result, loss)
        result.data["pomdp"] = {
            "problem": "mdp" if doc.is_mdp else "pomdp",
            "states": doc.n_states,
            "actions": doc.n_actions,
            "observations": doc.n_observations,
            "discount": doc.discount,
        }
        result.cir, result.loss = graph, loss
        result.diagnostics.extend(validate(graph))
        return result.settle()

    @staticmethod
    def _observation_action(doc: PomdpDocument, wanted: Any) -> int:
        if wanted is None:
            return 0
        if isinstance(wanted, int) and not isinstance(wanted, bool):
            if 0 <= wanted < doc.n_actions:
                return wanted
        elif doc.actions and str(wanted) in doc.actions:
            return doc.actions.index(str(wanted))
        raise ValueError(f"observation_action {wanted!r} names no action of this file")

    # ------------------------------------------------------------- export
    def export(self, cir: CIRGraph, opts: Options | None = None) -> OperationResult:
        params = dict(opts.params) if opts else {}
        loss = LossReport(self.id, "export", self.claimed_level("export"))
        try:
            exported = document_from_cir(
                cir,
                discount=params.get("discount"),
                max_states=int(params.get("max_states", DEFAULT_MAX_STATES)),
            )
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
                    f"{len(others)} node(s) have no place in a (PO)MDP file",
                    scope=",".join(others),
                    recoverable_via="sidecar",
                )
            )
        side = sidecar.build(cir)
        loss.sidecars.append(sidecar.ref(side))
        doc.comments = [
            sidecar.header_fields(cir=cir.graph_id, sidecar=side.hash),
            *(
                [f"{MODEL_COMMENT} {cir.metadata['model_name']}"]
                if cir.metadata.get("model_name")
                else []
            ),
        ]
        text = write(doc)
        return OperationResult(
            "export",
            self.id,
            Outcome.OK,
            loss=loss,
            artifacts=[Artifact(ARTIFACT, MEDIA_TYPE, text), side],
            data={
                "pomdp": {
                    "problem": "mdp" if doc.is_mdp else "pomdp",
                    "states": doc.n_states,
                    "actions": doc.n_actions,
                    "observations": doc.n_observations,
                    "discount": doc.discount,
                    "flattened": exported.factored,
                }
            },
        ).settle()

    def projection(self, graph: CIRGraph, level: Level) -> dict[str, Any]:
        try:
            return comparable(document_from_cir(graph, discount=1.0, max_states=1 << 20).document)
        except ModelError as exc:
            return {"error": str(exc)}

    # ---------------------------------------------------- validate_target
    def validate_target(self, artifact: Artifact) -> OperationResult:
        """Solve the document with SARSOP; the policy comes back as annotations."""
        src = Source(artifact.name, artifact.data, artifact.media_type)
        imported = self.import_(src)
        if not imported.outcome.succeeded or imported.cir is None:
            return OperationResult.failed(
                "validate_target",
                self.id,
                "the artifact is not a readable .POMDP document",
                imported.diagnostics,
            )
        doc = parse(src.text(), max_states=imported.cir.nodes["v:s"].get("domain")["size"])
        try:
            text = solve.fast_text(doc)
        except ValueError as exc:
            return OperationResult.unsupported("validate_target", self.id, f"{self.id}: {exc}")
        graph = imported.cir
        layout = solve.Layout(
            factors=(("v:s", doc.n_states),),
            actions=(("v:u", doc.n_actions),) if "v:u" in graph.nodes else (),
            start=(tuple(doc.start),) if doc.start is not None else None,
        )
        return solve.solve(
            self.id,
            artifact,
            graph,
            input_name=ARTIFACT,
            input_data=text,
            layout=layout,
            fast=True,
            discount=doc.discount,
        )
