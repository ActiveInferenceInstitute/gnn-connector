"""Export and validation shared by the proof-assistant certificates (Lean, Coq).

Export states the model (:mod:`.certificate`) and prints it with the
assistant's printer; ``validate_target`` checks the file with the pinned
assistant in a lease. A lemma the assistant rejects is reported by name with
what it states (``GC-<NS>-004``); any other error (``GC-<NS>-001``) means the
file itself is not accepted.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from gnn_connector.cir.graph import CIRGraph
from gnn_connector.connectors.base import Options
from gnn_connector.connectors.formal import common
from gnn_connector.connectors.formal.certificate import CertificateError, Statement, statement
from gnn_connector.core.diagnostics import error, warning
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.rational import DEFAULT_MAX_DENOMINATOR
from gnn_connector.core.results import Artifact, OperationResult
from gnn_connector.runtime import tools

_THEOREM = re.compile(r"^\s*(?:theorem|Lemma|Theorem)\s+([A-Za-z_][A-Za-z0-9_']*)")


@dataclass(frozen=True)
class Message:
    line: int
    severity: str  # error | warning | information
    text: str


@dataclass(frozen=True)
class Prover:
    namespace: str  # LEAN | COQ (diagnostic codes)
    tool: str  # runtime.tools name
    file: str
    media_type: str
    render: Callable[[Statement, bool], tuple[str, dict[str, str]]]
    args: Callable[[str], list[str]]
    messages: Callable[[tools.ToolRun, str], list[Message]]


def lemma_at(text: str, line: int) -> str | None:
    """The theorem whose statement or proof contains ``line`` (1-based)."""
    lines = text.splitlines()
    for number in range(min(line, len(lines)), 0, -1):
        found = _THEOREM.match(lines[number - 1])
        if found:
            return found.group(1)
    return None


def export(
    connector_id: str, prover: Prover, level: Any, cir: CIRGraph, opts: Options | None
) -> OperationResult:
    p = common.params(opts)
    try:
        stated = statement(
            cir,
            policy=str(p.get("renormalize", "none")),
            max_denominator=int(p.get("max_denominator", DEFAULT_MAX_DENOMINATOR)),
            max_entries=int(p.get("max_entries", 20_000)),
        )
    except CertificateError as exc:
        if exc.loss is not None and exc.loss.severity is LossSeverity.ERROR:
            result = OperationResult.failed("export", connector_id, str(exc))
            result.loss = LossReport(connector_id, "export", level, [exc.loss])
            return result
        return OperationResult.unsupported("export", connector_id, f"{connector_id}: {exc}")
    text, claims = prover.render(stated, bool(p.get("per_column", True)))
    loss = LossReport(connector_id, "export", level, list(stated.loss))
    kept = {t.node for t in stated.tensors}
    dropped = common.not_in_view(cir, kept)
    if dropped is not None:
        loss.add(
            LossItem(
                "LOSS-NOT-IN-VIEW",
                LossSeverity.INFO,
                f"{dropped.detail}: the certificate covers well-formedness of the normalized "
                "tensors only (no behavioural claims; C and parameters are not probabilities)",
                scope=dropped.scope,
            )
        )
    unstochastic = [t.tensor for t in stated.tensors if not t.stochastic]
    data: dict[str, Any] = {
        "certificate": {
            "theorems": sorted(claims),
            "bundle": next((n for n in claims if n.startswith("wellFormed")), None),
            "tensors": [
                {"tensor": t.tensor, "node": t.node, "den": t.den, "shape": list(t.shape)}
                for t in stated.tensors
            ],
            "expected_to_hold": not unstochastic,
        }
    }
    result = OperationResult(
        "export",
        connector_id,
        Outcome.OK,
        loss=loss,
        artifacts=[Artifact(prover.file, prover.media_type, text)],
        data=data,
    )
    if unstochastic:
        result.diagnostics.append(
            warning(
                f"GC-{prover.namespace}-009",
                f"the certificate will not check: {', '.join(unstochastic)} not stochastic",
            )
        )
    if p.get("check"):
        checked = validate(connector_id, prover, result.artifacts[0])
        result.tools.extend(checked.tools)
        result.diagnostics.extend(checked.diagnostics)
        result.data["validation"] = {"outcome": checked.outcome.value, **checked.data}
        if checked.outcome is Outcome.UNAVAILABLE:
            result.diagnostics.append(
                warning(f"GC-{prover.namespace}-010", f"not checked: {'; '.join(checked.reasons)}")
            )
        elif not checked.outcome.succeeded:
            result.outcome = checked.outcome
            result.reasons.extend(checked.reasons)
    return result.settle()


def validate(connector_id: str, prover: Prover, artifact: Artifact) -> OperationResult:
    text = common.artifact_text(artifact, "validate_target", connector_id)
    if isinstance(text, OperationResult):
        return text
    result = OperationResult("validate_target", connector_id, Outcome.OK, inputs=[artifact.ref()])
    run = tools.run(prover.tool, prover.args(prover.file), inputs={prover.file: artifact.data})
    common.record_tool(result, run, "check")
    if run.outcome is not Outcome.OK:
        return common.did_not_run(result, run, f"GC-{prover.namespace}-003")
    messages = prover.messages(run, prover.file)
    failed: list[dict[str, Any]] = []
    for message in messages:
        if message.severity != "error":
            continue
        lemma = lemma_at(text, message.line)
        if lemma is not None and _is_decision_failure(message.text):
            failed.append({"lemma": lemma, "line": message.line, "message": message.text})
            result.diagnostics.append(
                error(f"GC-{prover.namespace}-004", f"lemma {lemma} does not hold: {message.text}")
            )
        else:
            result.diagnostics.append(
                error(f"GC-{prover.namespace}-001", f"line {message.line}: {message.text}")
            )
    accepted = run.exit_code == 0 and not any(m.severity == "error" for m in messages)
    if run.exit_code != 0 and not result.diagnostics:
        result.diagnostics.append(
            error(f"GC-{prover.namespace}-001", f"{prover.tool} exited {run.exit_code}")
        )
    theorems = [m.group(1) for line in text.splitlines() if (m := _THEOREM.match(line))]
    result.data["check"] = {
        "accepted": accepted,
        "theorems": len(theorems),
        "failed_lemmas": failed,
        "bundle": next((t for t in theorems if t.startswith("wellFormed")), None),
    }
    return result.settle()


def _is_decision_failure(text: str) -> bool:
    lowered = text.lower()
    return "is false" in lowered or "unable to unify" in lowered or "decide" in lowered
