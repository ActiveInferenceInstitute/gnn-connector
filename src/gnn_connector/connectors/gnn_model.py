"""``gnn.model``: GNN Markdown <-> CIR through the pinned GNN parser.

Import runs GNN's parser, extractor and model-kind detector in a leased child
(GC-ARCH-002). Export emits GNN Markdown from CIR and, when a GNN interpreter
is present, re-reads the emitted text with GNN so the result is validated by
GNN itself (SPEC 5.4 step 6).
"""

from __future__ import annotations

import tempfile
import time
from pathlib import Path
from typing import Any

from gnn_connector.cir.graph import CIRGraph
from gnn_connector.cir.validate import validate
from gnn_connector.connectors.base import Options, Source
from gnn_connector.connectors.gnn_reader import GnnReaderConnector
from gnn_connector.core.admission import AdmissionRequest, AdmissionResult, evaluate
from gnn_connector.core.diagnostics import warning
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import Artifact, OperationResult
from gnn_connector.gnn_bridge.emit import emit_gnn, representable
from gnn_connector.gnn_bridge.reader import ENV_VAR, locate_interpreter, read_gnn
from gnn_connector.gnn_bridge.to_cir import record_to_cir

MEDIA_TYPE = "text/markdown; variant=gnn"


def _safe_name(value: Any) -> str:
    """A plain artifact filename; refuse traversal, separators, dot names and empties."""
    if (
        not isinstance(value, str)
        or not value
        or value in {".", ".."}
        or ".." in value
        or "/" in value
        or "\\" in value
        or "\x00" in value
        or Path(value).is_absolute()
    ):
        raise ValueError(
            f"unsafe GNN model name {value!r}: expected a plain filename "
            "without path separators or '..'"
        )
    return value


class GnnModelConnector(GnnReaderConnector):
    def admit(self, request: AdmissionRequest) -> AdmissionResult:
        # Import reads through the pinned GNN. Export emits in process and validates
        # with GNN only when it is present (GC-GNN-020 otherwise), so it needs no tool.
        if request.direction == "export" and locate_interpreter() is None:
            return evaluate(self.manifest, request, missing_tools=[])
        return super().admit(request)

    def missing_tools(self) -> list[str]:
        if locate_interpreter() is not None:
            return []
        return [f"gnn (no GNN interpreter: set {ENV_VAR} or run ./run.sh gnn-env)"]

    def import_(self, src: Source, opts: Options | None = None) -> OperationResult:
        started = time.monotonic()
        try:
            filename = _safe_name(src.name)
        except ValueError as exc:
            return OperationResult.failed("import", self.id, str(exc))
        with tempfile.TemporaryDirectory(prefix="gnn-connector-model-") as work:
            path = Path(work) / (filename if filename.endswith(".md") else filename + ".md")
            path.write_bytes(src.data)
            read = read_gnn(path)
        result = OperationResult(
            "import",
            self.id,
            read.outcome,
            diagnostics=list(read.diagnostics),
            reasons=list(read.reasons),
            inputs=[src.ref()],
        )
        if read.lease is not None:
            result.data["lease"] = read.lease.to_dict()
        if read.record is not None:
            result.tools = [read.tool]
        if not read.outcome.succeeded or read.record is None:
            return result
        graph = record_to_cir(read.record)
        result.cir = graph
        result.diagnostics.extend(validate(graph))
        result.loss = LossReport(self.id, "import", self.claimed_level("import"), list(graph.loss))
        result.data["model_kinds"] = graph.metadata.get("model_kinds")
        result.data["typecheck"] = read.record.get("typecheck")
        result.data["gnn_validated"] = graph.metadata.get("gnn_validated")
        result.timing_ms = int((time.monotonic() - started) * 1000)
        return result.settle()

    def export(self, cir: CIRGraph, opts: Options | None = None) -> OperationResult:
        started = time.monotonic()
        requested = (opts.params if opts else {}).get("name")
        try:
            name = _safe_name("model.gnn.md" if requested is None else requested)
        except ValueError as exc:
            return OperationResult.failed("export", self.id, str(exc))
        try:
            text = emit_gnn(cir)
        except ValueError as exc:
            return OperationResult.failed("export", self.id, f"cannot emit GNN: {exc}")
        loss = LossReport(self.id, "export", self.claimed_level("export"))
        dropped = sorted(set(cir.nodes) - representable(cir))
        if dropped:
            loss.add(
                LossItem(
                    "LOSS-GNN-NODES-NOT-REPRESENTED",
                    LossSeverity.INFO,
                    f"{len(dropped)} non-variable node(s) (process, event, agent, "
                    "annotation) have no GNN section",
                    scope=",".join(dropped),
                )
            )
        result = OperationResult(
            "export", self.id, Outcome.OK, artifacts=[Artifact(name, MEDIA_TYPE, text)], loss=loss
        )
        if locate_interpreter() is None:
            result.diagnostics.append(
                warning("GC-GNN-020", f"emitted GNN not validated: no GNN interpreter ({ENV_VAR})")
            )
        else:
            check = self.import_(Source.from_text(name, text))
            result.tools = check.tools
            result.data["gnn_validation"] = {
                "outcome": check.outcome.value,
                "reasons": check.reasons,
            }
            result.diagnostics.extend(check.diagnostics)
            if not check.outcome.succeeded:
                result.outcome = Outcome.FAILED
                result.reasons.append("GNN rejected the emitted model")
        result.timing_ms = int((time.monotonic() - started) * 1000)
        return result.settle()
