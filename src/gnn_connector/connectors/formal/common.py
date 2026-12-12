"""Helpers the formal connectors share: options, the exact model, loss, tool runs."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from gnn_connector.cir.graph import CIRGraph
from gnn_connector.connectors.base import Connector
from gnn_connector.connectors.formal.exact import (
    DEFAULT_MAX_STATES,
    ExactError,
    ExactModel,
    exact_model,
)
from gnn_connector.core.admission import AdmissionRequest, AdmissionResult, evaluate
from gnn_connector.core.diagnostics import error
from gnn_connector.core.fidelity import Level
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.rational import DEFAULT_MAX_DENOMINATOR
from gnn_connector.core.results import Artifact, OperationResult
from gnn_connector.runtime import tools

MAX_ARTIFACT_BYTES = 16 * 1024 * 1024


def params(opts: Any) -> dict[str, Any]:
    return dict(opts.params) if opts is not None and getattr(opts, "params", None) else {}


def model_for(
    connector_id: str,
    operation: str,
    cir: CIRGraph,
    p: Mapping[str, Any],
    level: Level = Level.L2,
) -> ExactModel | OperationResult:
    """The exact model, or the ``unsupported``/``failed`` result explaining why not."""
    try:
        return exact_model(
            cir,
            policy=str(p.get("renormalize", "exact")),
            max_denominator=int(p.get("max_denominator", DEFAULT_MAX_DENOMINATOR)),
            max_states=int(p.get("max_states", DEFAULT_MAX_STATES)),
        )
    except ExactError as exc:
        if exc.outcome == "failed":
            result = OperationResult.failed(operation, connector_id, str(exc))
            result.loss = LossReport(connector_id, operation, level, list(exc.loss))
            return result
        return OperationResult.unsupported(operation, connector_id, f"{connector_id}: {exc}")


def not_in_view(cir: CIRGraph, used: Iterable[str | None]) -> LossItem | None:
    """``LOSS-NOT-IN-VIEW`` for the nodes an export does not carry (policy, EFE, time...)."""
    kept = {u for u in used if u}
    others = sorted(set(cir.nodes) - kept)
    if not others:
        return None
    return LossItem(
        "LOSS-NOT-IN-VIEW",
        LossSeverity.INFO,
        f"{len(others)} node(s) are not part of the exported model",
        scope=",".join(others),
    )


def model_nodes(model: ExactModel) -> set[str]:
    """CIR node ids the exact model is made of."""
    out: set[str] = set()
    for f in model.factors:
        out |= {f.node, f.b_node, *(x for x in (f.d_node,) if x)}
    for g in model.controls:
        out.add(g.node)
    for m in model.modalities:
        out |= {m.a_node, *(x for x in (m.node, m.c_node) if x)}
    return out


def artifact_text(artifact: Artifact, operation: str, connector_id: str) -> str | OperationResult:
    """The artifact as UTF-8 text within the size cap, or a ``failed`` result."""
    data = artifact.data
    if len(data) > MAX_ARTIFACT_BYTES:
        return OperationResult.failed(
            operation, connector_id, f"artifact larger than {MAX_ARTIFACT_BYTES} bytes"
        )
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return OperationResult.failed(operation, connector_id, "artifact is not UTF-8 text")


def record_tool(result: OperationResult, run: tools.ToolRun, key: str) -> None:
    """The attested tool identity (once) and the lease of one run."""
    if run.location is not None:
        record = tools.tool_record(run.tool, run.location)
        if record not in result.tools:
            result.tools.append(record)
    if run.lease is not None:
        result.data.setdefault("leases", {})[key] = run.lease.to_dict()


def did_not_run(result: OperationResult, run: tools.ToolRun, code: str) -> OperationResult:
    """``unavailable`` (no tool) or ``failed`` (did not start, timed out)."""
    if run.outcome is Outcome.UNAVAILABLE:
        result.outcome = Outcome.UNAVAILABLE
        result.reasons.append(run.problem() or f"{run.tool} is not available")
        return result
    result.outcome = Outcome.FAILED
    problem = run.problem() or f"{run.tool} did not run"
    result.reasons.append(problem)
    result.diagnostics.append(error(code, problem))
    return result


class ToolCheckedConnector(Connector):
    """Exports are pure text; only ``validate_target`` needs the pinned tool.

    Admission therefore never makes an export ``unavailable`` for a missing
    tool (``describe`` still reports it, and ``validate_target`` is
    ``unavailable`` without it).
    """

    def admit(self, request: AdmissionRequest) -> AdmissionResult:
        return evaluate(self.manifest, request, missing_tools=[])
