"""``sbml.model``: SBML Level 3 reaction networks -> linearized continuous GNN models (#78).

Import reads SBML Level 3 core in this process (:mod:`.parse`, defusedxml;
math becomes expression trees and is evaluated with a fixed operator set,
never executed), builds the ODE right-hand side (:mod:`.semantics`: species
amounts and rate-rule variables are states, reactions contribute
``stoichiometry * rate``), and linearizes it through the shared service
(:mod:`gnn_connector.connectors.sysbio.ode` -> :mod:`gnn_connector.cir.linearize`):
zero-order hold over ``dt`` seconds, declared noise, validity measured against
the nonlinear model (RK4). Units go through :mod:`gnn_connector.core.units`.

The pinned ``sbml`` tool (libSBML + libRoadRunner, ``./run.sh tool-env sbml``)
runs in a lease when present: libSBML's consistency checks, the conversion of
other SBML levels to Level 3 Version 2, and libRoadRunner's Jacobian at the
same operating point, which must agree with this reader's (``GC-SBML-012``).
Events, delays, constraints, annotations and packages are loss items.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from gnn_connector.cir import linearize as lin
from gnn_connector.cir.graph import Origin
from gnn_connector.connectors.base import Connector, Options, Source
from gnn_connector.connectors.sbml.parse import NotLevel3, SbmlError, parse_sbml
from gnn_connector.connectors.sbml.semantics import Built, SemanticsError, build_ode
from gnn_connector.connectors.sysbio import expr as ex
from gnn_connector.connectors.sysbio import ode
from gnn_connector.connectors.sysbio.probe import ProbeResult, run_probe
from gnn_connector.core.admission import AdmissionRequest, AdmissionResult, evaluate
from gnn_connector.core.diagnostics import Diagnostic, Span, error, info, warning
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import Artifact, OperationResult

TOOL = "sbml"
CHILD = Path(__file__).with_name("child.py")
TOOL_SCHEMA = "gnn-connector/sbml-tool/v1"
TARGET_LEVEL = (3, 2)
DEFAULT_DT = 1.0
DEFAULT_Q = 1e-6
DEFAULT_R = 1e-4
JACOBIAN_TOLERANCE = 1e-5
NOISE_BASIS = "sbml.model defaults or options (process_noise, observation_noise, prior_cov)"


def probe(
    data: bytes,
    *,
    convert: tuple[int, int] | None = None,
    consistency: bool = False,
    point: dict[str, Any] | None = None,
) -> ProbeResult:
    """libSBML (and libRoadRunner for ``point``) on ``data`` in the pinned ``sbml`` tool."""
    request = {
        "model": "model.xml",
        "convert": list(convert) if convert else None,
        "consistency": consistency,
        "jacobian": point,
    }
    return run_probe(TOOL, CHILD, request, {"model.xml": data}, TOOL_SCHEMA)


def consistency_diagnostics(messages: list[dict[str, Any]], file: str) -> list[Diagnostic]:
    """libSBML errors as warnings (the model still imports); warnings stay in ``data``."""
    out = []
    for message in messages:
        if message.get("severity") in ("error", "fatal"):
            out.append(
                warning(
                    "GC-SBML-010",
                    f"libSBML {message.get('id')}: {message.get('message')}",
                    span=Span(file=file, line=message.get("line") or None),
                    origin="libsbml",
                    upstream=message,
                )
            )
    return out


def _noise(params: dict[str, Any]) -> lin.NoiseAssumption:
    return lin.NoiseAssumption(
        q=params.get("process_noise", DEFAULT_Q),
        r=params.get("observation_noise", DEFAULT_R),
        basis=str(params.get("noise_basis", NOISE_BASIS)),
        q_kind=str(params.get("process_noise_kind", "discrete")),
        prior_cov=params.get("prior_cov", 1.0),
    )


class SbmlModelConnector(Connector):
    def admit(self, request: AdmissionRequest) -> AdmissionResult:
        # Import needs no tool: libSBML checks run when the tool is present (tool_checks).
        return evaluate(self.manifest, request, missing_tools=[])

    def import_(self, src: Source, opts: Options | None = None) -> OperationResult:
        params = dict(opts.params) if opts else {}
        checks = str(params.get("tool_checks", "auto"))
        tool_wanted = checks != "off"
        diagnostics: list[Diagnostic] = []
        loss = LossReport(self.id, "import", self.claimed_level("import"))
        tools_used: list[dict[str, Any]] = []
        data = src.data
        try:
            model = parse_sbml(data)
        except NotLevel3 as exc:
            if not tool_wanted:
                return OperationResult.unsupported("import", self.id, f"{exc}; tool_checks is off")
            converted = probe(data, convert=TARGET_LEVEL)
            if converted.outcome is Outcome.UNAVAILABLE:
                return OperationResult.unsupported(
                    "import",
                    self.id,
                    f"{exc}: converting it needs libSBML ({converted.reason})",
                )
            if not converted.ok or not converted.data.get("document"):
                detail = converted.reason or converted.data.get("converted")
                return OperationResult.failed(
                    "import", self.id, f"libSBML could not convert {src.name}: {detail}"
                )
            tools_used.append(converted.tool or {})
            data = str(converted.data["document"]).encode("utf-8")
            loss.add(
                LossItem(
                    "LOSS-SBML-CONVERTED",
                    LossSeverity.INFO,
                    f"SBML Level {exc.level} Version {exc.version} converted to Level 3 Version 2 "
                    f"by libSBML {converted.data.get('libsbml')} before reading",
                )
            )
            try:
                model = parse_sbml(data)
            except SbmlError as again:
                return OperationResult.failed("import", self.id, f"converted document: {again}")
        except SbmlError as exc:
            if exc.unsupported:
                return OperationResult.unsupported("import", self.id, f"{self.id}: {exc}")
            return OperationResult.failed(
                "import", self.id, str(exc), [error("GC-SBML-001", str(exc), span=Span(src.name))]
            )
        inputs = [str(p) for p in params.get("inputs", [])]
        outputs = [str(p) for p in params.get("outputs", [])]
        try:
            built = build_ode(model, inputs, outputs)
            result = ode.linearize(
                built.ode,
                dt=float(params.get("dt", DEFAULT_DT)),
                noise=_noise(params),
                operating_point=str(params.get("operating_point", "initial")),
                x0=params.get("x0"),
                radius=params.get("validity_radius"),
                horizon=int(params.get("validity_horizon", 10)),
            )
        except SemanticsError as exc:
            if exc.unsupported:
                return OperationResult.unsupported("import", self.id, f"{self.id}: {exc}")
            return OperationResult.failed(
                "import", self.id, str(exc), [error("GC-SBML-002", str(exc), span=Span(src.name))]
            )
        except (ex.EvalError, ex.ExprError, ode.OdeError, lin.LinearizationError) as exc:
            message = f"cannot linearize {model.label}: {exc}"
            return OperationResult.failed(
                "import", self.id, message, [error("GC-SBML-003", message, span=Span(src.name))]
            )
        source = {
            "source_hash": src.hash,
            "units": built.units,
            "network": built.network,
        }
        graph = ode.to_cir(
            built.ode, result, Origin(self.id, src.hash), section="SBML", source=source
        )
        loss.extend(graph.loss)
        out = OperationResult(
            "import",
            self.id,
            Outcome.OK,
            diagnostics=diagnostics,
            cir=graph,
            loss=loss,
            inputs=[src.ref()],
            data={
                "states": [q.id for q in built.ode.states],
                "inputs": inputs,
                "outputs": outputs,
                "operating_point": result.model.x0,
                "dt_s": result.model.dt,
                "validity": result.model.validity,
                "model_kinds": ["continuous"],
            },
        )
        if tool_wanted:
            checked = self._tool_checks(data, built, result, src.name, out)
            if checked is not None:
                tools_used.append(checked)
            elif checks == "required":
                return OperationResult.unavailable(
                    "import", self.id, f"tool_checks required: {out.data['tool_checks']}"
                )
        out.tools = [t for t in tools_used if t]
        return out.settle()

    def _tool_checks(
        self,
        data: bytes,
        built: Built,
        result: ode.Linearized,
        file: str,
        out: OperationResult,
    ) -> dict[str, Any] | None:
        """libSBML consistency and libRoadRunner's Jacobian at the operating point."""
        driven = [q.id for q in built.ode.states if q.kind == "species amount"]
        point = {
            "amounts": {
                q.id: v
                for q, v in zip(built.ode.states, result.model.x0, strict=True)
                if q.kind == "species amount"
            },
            "parameters": {q.id: q.value for q in built.ode.inputs},
        }
        checked = probe(data, consistency=True, point=point)
        if checked.outcome is Outcome.UNAVAILABLE:
            out.data["tool_checks"] = f"not run: {checked.reason}"
            out.diagnostics.append(
                info("GC-SBML-013", f"libSBML/libRoadRunner checks not run: {checked.reason}")
            )
            return None
        if not checked.ok:
            out.data["tool_checks"] = f"failed: {checked.reason}"
            out.diagnostics.append(
                warning("GC-SBML-014", f"libSBML/libRoadRunner probe failed: {checked.reason}")
            )
            return checked.tool
        messages = list(checked.data.get("consistency") or [])
        out.diagnostics.extend(consistency_diagnostics(messages, file))
        report: dict[str, Any] = {
            "libsbml": checked.data.get("libsbml"),
            "roadrunner": checked.data.get("roadrunner"),
            "consistency": {
                severity: sum(1 for m in messages if m.get("severity") == severity)
                for severity in ("fatal", "error", "warning", "info")
            },
        }
        reference = checked.data.get("jacobian")
        if isinstance(reference, dict) and driven:
            report["jacobian"] = jacobian_agreement(
                reference, [q.id for q in built.ode.states], result.jacobian_model_time
            )
            if not report["jacobian"]["agree"]:
                out.diagnostics.append(
                    error(
                        "GC-SBML-012",
                        "this reader's Jacobian differs from libRoadRunner's by "
                        f"{report['jacobian']['max_abs_difference']:.3g} (tolerance "
                        f"{report['jacobian']['tolerance']:.3g})",
                        span=Span(file=file),
                    )
                )
        out.data["tool_checks"] = report
        return checked.tool

    def validate_target(self, artifact: Artifact) -> OperationResult:
        """libSBML's consistency checks on an SBML document (``unavailable`` without the tool)."""
        checked = probe(artifact.data, consistency=True)
        if checked.outcome is Outcome.UNAVAILABLE:
            return OperationResult.unavailable(
                "validate_target", self.id, str(checked.reason or "sbml tool missing")
            )
        if not checked.ok:
            return OperationResult.failed(
                "validate_target", self.id, str(checked.reason or "probe failed")
            )
        read = list(checked.data.get("read_errors") or [])
        messages = read + list(checked.data.get("consistency") or [])
        diagnostics = [
            error(
                "GC-SBML-010",
                f"libSBML {m.get('id')}: {m.get('message')}",
                span=Span(file=artifact.name, line=m.get("line") or None),
                origin="libsbml",
                upstream=m,
            )
            if m.get("severity") in ("error", "fatal")
            else warning(
                "GC-SBML-011",
                f"libSBML {m.get('id')}: {m.get('message')}",
                span=Span(file=artifact.name, line=m.get("line") or None),
                origin="libsbml",
                upstream=m,
            )
            for m in messages
        ]
        result = OperationResult(
            "validate_target",
            self.id,
            Outcome.OK,
            diagnostics=diagnostics,
            inputs=[artifact.ref()],
            data={
                "level": checked.data.get("level"),
                "version": checked.data.get("version"),
                "libsbml": checked.data.get("libsbml"),
            },
            tools=[checked.tool] if checked.tool else [],
        )
        return result.settle()


def jacobian_agreement(
    reference: dict[str, Any], states: list[str], ours: list[list[float]]
) -> dict[str, Any]:
    """Compare libRoadRunner's amount Jacobian with ours on the species both have."""
    rows = [str(r) for r in reference.get("rows") or []]
    cols = [str(c) for c in reference.get("columns") or []]
    matrix = reference.get("matrix") or []
    common = [s for s in states if s in rows and s in cols]
    worst, scale = 0.0, 0.0
    for a in common:
        for b in common:
            theirs = float(matrix[rows.index(a)][cols.index(b)])
            mine = ours[states.index(a)][states.index(b)]
            worst = max(worst, abs(theirs - mine))
            scale = max(scale, abs(theirs))
    tolerance = JACOBIAN_TOLERANCE * (1.0 + scale)
    return {
        "method": reference.get("method"),
        "species": common,
        "max_abs_difference": worst,
        "tolerance": tolerance,
        "agree": bool(common) and worst <= tolerance and math.isfinite(worst),
    }
