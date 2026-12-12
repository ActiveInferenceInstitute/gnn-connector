"""``smtlib.check``: SMT-LIB 2.6 encodings of a CIR model, checked by z3 and cvc5 (W2, #45).

Export writes one ``.smt2`` problem per check (:mod:`.encode`): the exact
stochasticity certificate of every normalized tensor, bounded reachability of
each preferred observation, and the feasibility of an admissibility mask, the
last two on the model's support LTS (:mod:`cir.lts`). ``validate_target``
runs both pinned solvers in leases (:mod:`.solve`), requires that they agree,
and reads their models back: a flagged column with its entries, or a run as
a CIR ``trace`` annotation (:mod:`cir.annotations`).
"""

from __future__ import annotations

from typing import Any

from gnn_connector.cir.annotations import AnnotationSet, References, attach
from gnn_connector.cir.factor import FactorError, factored_model
from gnn_connector.cir.graph import CIRGraph
from gnn_connector.cir.lts import LTSError, build_lts
from gnn_connector.connectors.base import Options
from gnn_connector.connectors.formal import common
from gnn_connector.connectors.formal.exact import horizon_of
from gnn_connector.connectors.smtlib import encode
from gnn_connector.connectors.smtlib.encode import Problem
from gnn_connector.connectors.smtlib.solve import (
    SOLVERS,
    Answer,
    ModelError,
    run_path,
    solve,
    trace_annotation,
    witness_columns,
)
from gnn_connector.core.diagnostics import error, warning
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.rational import DEFAULT_MAX_DENOMINATOR
from gnn_connector.core.results import Artifact, OperationResult
from gnn_connector.runtime import tools

MEDIA_TYPE = "application/smt2"
CHECKS = ("stochastic", "reachability", "mask")


class SmtlibCheckConnector(common.ToolCheckedConnector):
    # ------------------------------------------------------------------ export
    def export(self, cir: CIRGraph, opts: Options | None = None) -> OperationResult:
        p = common.params(opts)
        level = self.claimed_level("export")
        checks = list(p.get("checks") or CHECKS)
        loss = LossReport(self.id, "export", level)
        problems: list[Problem] = []
        tensors, tensor_loss = encode.model_tensors(
            cir,
            str(p.get("renormalize", "none")),
            int(p.get("max_denominator", DEFAULT_MAX_DENOMINATOR)),
        )
        loss.extend(tensor_loss)
        if not tensors:
            return OperationResult.unsupported(
                "export", self.id, f"{self.id}: the model has no normalized discrete tensor"
            )
        if "stochastic" in checks:
            problems.append(encode.stochastic(cir.graph_id, tensors))
        if {"reachability", "mask"} & set(checks):
            try:
                problems += self._support_problems(cir, p, checks, loss)
            except (FactorError, LTSError, ValueError) as exc:
                if isinstance(exc, LTSError) and exc.loss is not None:
                    loss.add(exc.loss)
                return OperationResult.unsupported("export", self.id, f"{self.id}: {exc}")
        used = {node for node, _ in tensors}
        dropped = common.not_in_view(cir, used)
        if dropped is not None:
            loss.add(
                LossItem(
                    "LOSS-NOT-IN-VIEW",
                    LossSeverity.INFO,
                    f"{dropped.detail}: only normalized tensors are certified "
                    "(C and parameters are not probabilities)",
                    scope=dropped.scope,
                )
            )
        result = OperationResult(
            "export",
            self.id,
            Outcome.OK,
            loss=loss,
            artifacts=[Artifact(f"{pr.name}.smt2", MEDIA_TYPE, pr.text) for pr in problems],
            data={
                "smtlib": {
                    "problems": [{"file": f"{pr.name}.smt2", "kind": pr.kind} for pr in problems]
                }
            },
        )
        if p.get("check"):
            self._check(cir, result)
        return result.settle()

    def _support_problems(
        self, cir: CIRGraph, p: dict[str, Any], checks: list[str], loss: LossReport
    ) -> list[Problem]:
        model = factored_model(cir)
        lts = build_lts(cir, max_states=int(p.get("max_states", 4096)))
        loss.extend(list(lts.loss))  # LOSS-LTS-PROBABILITIES: runs, not probabilities
        refs = References(cir)
        names = {n: refs.node_id(n) for n in (*lts.factors, *lts.controls)}
        node_ids = {k: v for k, v in names.items() if v is not None}
        horizon = p.get("horizon") or horizon_of(cir)
        if horizon is None:
            horizon = encode.DEFAULT_HORIZON
            loss.add(
                LossItem(
                    "LOSS-SMT-HORIZON",
                    LossSeverity.INFO,
                    f"no horizon in the model: bounded checks unroll {horizon} steps",
                )
            )
        out: list[Problem] = []
        if "reachability" in checks:
            for name, best, goal in encode.preferred_goals(model, lts):
                about = (
                    f"a state where {name} = {best} (most preferred) is the most likely "
                    f"observation is reachable within {horizon} steps"
                )
                out.append(
                    encode.reachability(
                        cir.graph_id,
                        lts,
                        goal,
                        int(horizon),
                        node_ids,
                        name=f"reach_{name}",
                        about=about,
                    )
                )
        if "mask" in checks:
            forbidden = encode.forbidden_pairs(lts, p.get("mask"))
            out.append(encode.mask(cir.graph_id, lts, forbidden, int(horizon), node_ids))
        return out

    def _check(self, cir: CIRGraph, result: OperationResult) -> None:
        annotations = AnnotationSet.for_graph(cir)
        checked: list[dict[str, Any]] = []
        for artifact in result.artifacts:
            outcome = self.validate_target(artifact)
            checked.append(
                {"file": artifact.name, "outcome": outcome.outcome.value, **outcome.data}
            )
            result.tools.extend(t for t in outcome.tools if t not in result.tools)
            result.diagnostics.extend(outcome.diagnostics)
            for item in (outcome.data.get("annotations") or {}).get("annotations", []):
                annotations.add(item)
            if outcome.outcome is Outcome.UNAVAILABLE:
                result.diagnostics.append(
                    warning("GC-SMT-010", f"not checked: {'; '.join(outcome.reasons)}")
                )
                break
            if not outcome.outcome.succeeded:
                result.outcome = outcome.outcome
                result.reasons.extend(f"{artifact.name}: {r}" for r in outcome.reasons)
        result.data["checks"] = checked
        if annotations.annotations:
            graph = cir.copy()
            result.diagnostics.extend(attach(graph, annotations))
            if graph.annotations:
                result.cir = graph

    # --------------------------------------------------------- validate_target
    def validate_target(self, artifact: Artifact) -> OperationResult:
        text = common.artifact_text(artifact, "validate_target", self.id)
        if isinstance(text, OperationResult):
            return text
        result = OperationResult("validate_target", self.id, Outcome.OK, inputs=[artifact.ref()])
        mapping = encode.read_map(text)
        answers: list[Answer] = []
        for solver in SOLVERS:
            answer = solve(solver, artifact.data)
            if answer.run is not None:
                common.record_tool(result, answer.run, solver)
            if answer.run is not None and answer.run.outcome is Outcome.UNAVAILABLE:
                continue
            answers.append(answer)
        if not answers:
            missing = [tools.get(s).missing_reason() for s in SOLVERS]
            return OperationResult.unavailable("validate_target", self.id, "; ".join(missing))
        result.data["solvers"] = [a.to_dict() for a in answers]
        for answer in answers:
            for message in answer.errors:
                result.diagnostics.append(error("GC-SMT-001", f"{answer.solver}: {message}"))
        if any(a.errors or a.verdict is None for a in answers):
            result.reasons.append("a solver rejected the problem or gave no verdict")
            return result.settle()
        verdicts = {a.verdict for a in answers}
        if len(verdicts) != 1:
            result.diagnostics.append(
                error(
                    "GC-SMT-005",
                    "the solvers disagree: "
                    + ", ".join(f"{a.solver} {a.verdict}" for a in answers),
                )
            )
            return result.settle()
        verdict = answers[0].verdict
        result.data["verdict"] = verdict
        result.data["agreement"] = [a.solver for a in answers]
        if len(answers) < len(SOLVERS):
            result.diagnostics.append(
                warning("GC-SMT-006", "only one solver ran: the verdict is not cross-checked")
            )
        if verdict == "unknown":
            result.diagnostics.append(warning("GC-SMT-007", "the solvers returned unknown"))
            return result.settle()
        if mapping is None:
            result.diagnostics.append(
                warning("GC-SMT-002", "no gnn-connector map: the verdict is not interpreted")
            )
            return result.settle()
        try:
            self._interpret(mapping, answers, verdict or "", artifact, result)
        except (ModelError, KeyError, TypeError, ValueError) as exc:
            result.diagnostics.append(error("GC-SMT-003", f"model not usable: {exc}"))
        return result.settle()

    def _interpret(
        self,
        mapping: dict[str, Any],
        answers: list[Answer],
        verdict: str,
        artifact: Artifact,
        result: OperationResult,
    ) -> None:
        kind = mapping.get("kind")
        result.data["kind"] = kind
        if kind == "stochastic":
            holds = verdict == "unsat"
            result.data["certificate"] = {"holds": holds, "checked_by": [a.solver for a in answers]}
            if not holds:
                columns = {a.solver: witness_columns(mapping, a.model) for a in answers}
                result.data["witness"] = columns
                first = next(iter(columns.values()))
                for column in first:
                    result.diagnostics.append(
                        error(
                            "GC-SMT-004",
                            f"{column['tensor']} column {column['column']} sums to "
                            f"{column['sum']}, not 1 (entries "
                            + ", ".join(f"{e['index']}={e['value']}" for e in column["entries"])
                            + ")",
                        )
                    )
            return
        if kind not in ("reachability", "mask"):
            raise ValueError(f"unknown problem kind {kind!r}")
        found = verdict == "sat"
        result.data["found"] = found
        if kind == "mask":
            result.data["certificate"] = {"holds": not found}
        if not found:
            return
        annotations = AnnotationSet(str(mapping.get("graph_id") or ""))
        for answer in answers:
            path = run_path(mapping, answer.model)
            source = {
                "tool": answer.solver,
                "version": _version(answer),
                "connector": self.id,
                "artifact_hash": artifact.hash,
            }
            name = artifact.name.rsplit(".", 1)[0]
            annotations.add(
                trace_annotation(
                    mapping, path, annotation_id=f"smtlib.{name}.{answer.solver}", source=source
                )
            )
        result.data["annotations"] = annotations.to_dict()
        if kind == "mask":
            result.diagnostics.append(
                error("GC-SMT-008", "a reachable state has no admissible action (see the trace)")
            )


def _version(answer: Answer) -> str | None:
    if answer.run is None or answer.run.location is None:
        return None
    found = tools.identity(answer.solver, answer.run.location).get("version")
    return str(found) if found is not None else None
