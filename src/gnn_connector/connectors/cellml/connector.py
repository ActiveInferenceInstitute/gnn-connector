"""``cellml.model``: CellML 2.0 ODE models -> linearized continuous GNN models (#80).

Import reads CellML 2.0 in this process (:mod:`.model`: defusedxml, MathML into
expression trees evaluated with a fixed operator set), joins equivalent
variables, orders the explicit algebraic equations, and linearizes the ODEs
through the shared service exactly as ``sbml.model`` does (zero-order hold over
``dt`` seconds, declared noise, measured validity). Units map to UCUM through
``core/units.py`` and the variable of integration's unit converts the Jacobian
to seconds.

The pinned ``cellml`` tool (libCellML 0.7.2, ``./run.sh tool-env cellml``) runs
in a lease when present: the strict parser, validator and analyser, and the
Jacobian of the rates libCellML generates for the model, which must agree with
this reader's (``GC-CELLML-012``). Resets are loss; imports, implicit
equations and DAEs are ``unsupported``.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from gnn_connector.cir import linearize as lin
from gnn_connector.cir.graph import Origin
from gnn_connector.connectors.base import Connector, Options, Source
from gnn_connector.connectors.cellml.model import Built, CellmlError, build_ode, parse_cellml
from gnn_connector.connectors.sysbio import expr as ex
from gnn_connector.connectors.sysbio import ode
from gnn_connector.connectors.sysbio.probe import ProbeResult, run_probe
from gnn_connector.core.admission import AdmissionRequest, AdmissionResult, evaluate
from gnn_connector.core.diagnostics import Diagnostic, Span, error, info, warning
from gnn_connector.core.loss import LossReport
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import Artifact, OperationResult

TOOL = "cellml"
CHILD = Path(__file__).with_name("child.py")
TOOL_SCHEMA = "gnn-connector/cellml-tool/v1"
JACOBIAN_TOLERANCE = 1e-5
NOISE_BASIS = "cellml.model defaults or options (process_noise, observation_noise, prior_cov)"


def probe(data: bytes, point: dict[str, Any] | None = None) -> ProbeResult:
    request = {"model": "model.cellml", "point": point}
    return run_probe(TOOL, CHILD, request, {"model.cellml": data}, TOOL_SCHEMA)


def issue_diagnostics(data: dict[str, Any], file: str, strict: bool) -> list[Diagnostic]:
    out = []
    for stage in ("parser", "validator", "analyser"):
        for issue in data.get(stage) or []:
            make = error if strict and issue.get("level") == "error" else warning
            if issue.get("level") not in ("error", "warning"):
                continue
            out.append(
                make(
                    "GC-CELLML-010",
                    f"libCellML {stage}: {issue.get('message')}",
                    span=Span(file=file),
                    origin="libcellml",
                    upstream=issue,
                )
            )
    return out


class CellmlModelConnector(Connector):
    def admit(self, request: AdmissionRequest) -> AdmissionResult:
        return evaluate(self.manifest, request, missing_tools=[])  # the tool only checks

    def import_(self, src: Source, opts: Options | None = None) -> OperationResult:
        params = dict(opts.params) if opts else {}
        checks = str(params.get("tool_checks", "auto"))
        try:
            built = build_ode(parse_cellml(src.data))
            result = ode.linearize(
                built.ode,
                dt=float(params.get("dt", 1.0)),
                noise=lin.NoiseAssumption(
                    q=params.get("process_noise", 1e-6),
                    r=params.get("observation_noise", 1e-4),
                    basis=str(params.get("noise_basis", NOISE_BASIS)),
                    q_kind=str(params.get("process_noise_kind", "discrete")),
                    prior_cov=params.get("prior_cov", 1.0),
                ),
                operating_point=str(params.get("operating_point", "initial")),
                x0=params.get("x0"),
                radius=params.get("validity_radius"),
                horizon=int(params.get("validity_horizon", 10)),
            )
        except CellmlError as exc:
            if exc.unsupported:
                return OperationResult.unsupported("import", self.id, f"{self.id}: {exc}")
            return OperationResult.failed(
                "import", self.id, str(exc), [error("GC-CELLML-001", str(exc), span=Span(src.name))]
            )
        except (ex.EvalError, ex.ExprError, ode.OdeError, lin.LinearizationError) as exc:
            message = f"cannot linearize: {exc}"
            return OperationResult.failed(
                "import", self.id, message, [error("GC-CELLML-003", message, span=Span(src.name))]
            )
        graph = ode.to_cir(
            built.ode,
            result,
            Origin(self.id, src.hash),
            section="CellML",
            source={"source_hash": src.hash, **built.record},
        )
        loss = LossReport(self.id, "import", self.claimed_level("import"), list(graph.loss))
        out = OperationResult(
            "import",
            self.id,
            Outcome.OK,
            cir=graph,
            loss=loss,
            inputs=[src.ref()],
            data={
                "states": [q.id for q in built.ode.states],
                "operating_point": result.model.x0,
                "dt_s": result.model.dt,
                "validity": result.model.validity,
                "model_kinds": ["continuous"],
            },
        )
        if checks != "off":
            checked = self._tool_checks(src, built, result, out)
            if checked is None and checks == "required":
                return OperationResult.unavailable(
                    "import", self.id, f"tool_checks required: {out.data['tool_checks']}"
                )
        return out.settle()

    def _tool_checks(
        self, src: Source, built: Built, result: ode.Linearized, out: OperationResult
    ) -> dict[str, Any] | None:
        point = {
            "states": [[list(key) for key in group] for group in built.members],
            "values": result.model.x0,
        }
        checked = probe(src.data, point)
        if checked.outcome is Outcome.UNAVAILABLE:
            out.data["tool_checks"] = f"not run: {checked.reason}"
            out.diagnostics.append(
                info("GC-CELLML-013", f"libCellML checks not run: {checked.reason}")
            )
            return None
        if not checked.ok:
            out.data["tool_checks"] = f"failed: {checked.reason}"
            out.diagnostics.append(
                warning("GC-CELLML-014", f"libCellML probe failed: {checked.reason}")
            )
            return checked.tool
        out.tools = [checked.tool] if checked.tool else []
        out.diagnostics.extend(issue_diagnostics(checked.data, src.name, strict=False))
        report: dict[str, Any] = {
            "libcellml": checked.data.get("libcellml"),
            "type": checked.data.get("type"),
            "issues": {
                stage: len(checked.data.get(stage) or [])
                for stage in ("parser", "validator", "analyser")
            },
        }
        reference = checked.data.get("jacobian")
        if isinstance(reference, dict):
            theirs = reference.get("matrix") or []
            ours = result.jacobian_model_time
            same_shape = len(theirs) == len(ours) and all(
                len(ra) == len(rb) for ra, rb in zip(theirs, ours, strict=False)
            )
            worst = (
                max(
                    (
                        abs(float(a) - b)
                        for ra, rb in zip(theirs, ours, strict=True)
                        for a, b in zip(ra, rb, strict=True)
                    ),
                    default=0.0,
                )
                if same_shape
                else math.inf
            )
            scale = max((abs(float(a)) for row in theirs for a in row), default=0.0)
            tolerance = JACOBIAN_TOLERANCE * (1.0 + scale)
            agree = math.isfinite(worst) and worst <= tolerance
            report["jacobian"] = {
                "method": reference.get("method"),
                "max_abs_difference": worst,
                "tolerance": tolerance,
                "agree": agree,
            }
            if not agree:
                out.diagnostics.append(
                    error(
                        "GC-CELLML-012",
                        f"this reader's Jacobian differs from libCellML's by {worst:.3g}",
                        span=Span(file=src.name),
                    )
                )
        elif checked.data.get("error"):
            report["jacobian"] = {"agree": False, "reason": checked.data["error"]}
        out.data["tool_checks"] = report
        return checked.tool

    def validate_target(self, artifact: Artifact) -> OperationResult:
        """libCellML's strict parser, validator and analyser (``unavailable`` without the tool)."""
        checked = probe(artifact.data)
        if checked.outcome is Outcome.UNAVAILABLE:
            return OperationResult.unavailable("validate_target", self.id, str(checked.reason))
        if not checked.ok:
            return OperationResult.failed("validate_target", self.id, str(checked.reason))
        return OperationResult(
            "validate_target",
            self.id,
            Outcome.OK,
            diagnostics=issue_diagnostics(checked.data, artifact.name, strict=True),
            inputs=[artifact.ref()],
            data={"type": checked.data.get("type"), "libcellml": checked.data.get("libcellml")},
            tools=[checked.tool] if checked.tool else [],
        ).settle()
