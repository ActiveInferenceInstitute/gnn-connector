"""``bpl.protocol`` (GNN-BPL, SPEC 21), audited against BPL 2.4.0 (milestones B0-B1).

* ``describe``: ``bplc`` version and commit (read from its interpreter: ``bplc``
  has no ``--version``), grammar hash, catalog hash and audited flag.
* ``export``: a GNN model with a valid ``BPLBinding`` plus a policy plan
  (``Options.params["plan"]``, a list of action indices) becomes BPL source via the
  audited catalog; without a plan, the declaration skeleton (declarations plus an
  empty protocol, which BPL's grammar accepts).
* ``lower``: the same from ``{"plan": [...], "cir": {...}}`` or
  ``{"plan": [...], "binding": ...}``, then ``validate_target`` when ``bplc`` exists.
* ``validate_target``: ``bplc validate`` (parse, semantic, plan/DAG, capability
  gates) in a lease; upstream diagnostics are kept verbatim under ``upstream`` and
  mapped to ``GC-BPL-1xx``; ``data["feasibility"]`` is the SPEC 11.2 mask entry.
* ``dispatch``: S2-gated by ``api.dispatch`` (signed, hash-bound approval). There
  is no hardware target: only ``simulation`` targets run (``bplc simulate`` in a
  lease, trace returned as an artifact); every other target is refused.

``bplc`` runs only in leased child processes (see :mod:`.tool`).
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

from gnn_connector.cir.graph import CIRGraph, NodeKind
from gnn_connector.connectors.base import Connector, Options
from gnn_connector.connectors.bpl.binding import SECTION, BPLBinding, parse_binding
from gnn_connector.connectors.bpl.catalog import BplCatalog, load_catalog
from gnn_connector.connectors.bpl.emit import EmitError, Emitter, parse_plan, protocol_name
from gnn_connector.connectors.bpl.tool import (
    ENV_VAR,
    TRACE_TIMEZONE,
    Bplc,
    BplcRun,
    locate_bplc,
    run_bplc,
    source_filename,
    tool_record,
)
from gnn_connector.core.admission import AdmissionRequest, AdmissionResult, evaluate
from gnn_connector.core.diagnostics import (
    Diagnostic,
    Severity,
    Span,
    error,
    has_errors,
    warning,
)
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import Artifact, OperationResult
from gnn_connector.core.units import UnitRequirement
from gnn_connector.runtime.lease import LeaseLimits

MEDIA_TYPE = "text/x-bpl"
TRACE_MEDIA_TYPE = "application/json"
TRACE_FILE = "trace.json"
TARGET_HEADER = re.compile(r"^//.*\(bplc target: (?P<target>[a-z_]+)\)", re.MULTILINE)
NOT_AUDITED = (
    "BPL catalog is not audited or its catalog_hash does not verify; regenerate it with "
    "scripts/gen_bpl_catalog.py from the pinned BPL (SPEC 20.2) before emitting BPL"
)
NO_BPLC = f"bplc not found: set {ENV_VAR} to a pinned bplc executable"
NO_HARDWARE = (
    "bpl.protocol has no hardware target: dispatch runs only on simulation targets "
    "(bplc simulate); manual and liquid-handler dispatch are not implemented (SPEC 13.2)"
)
GATES = ("parse", "semantic", "plan", "capability")
GATE_BY_EXIT = {10: "parse", 11: "semantic", 20: "plan", 40: "capability", 30: "simulation"}


class BplConnector(Connector):
    # -------------------------------------------------------------- tools
    def catalog(self) -> BplCatalog:
        return load_catalog()

    def catalog_audited(self) -> bool:
        return self.catalog().audited

    def bplc(self) -> Bplc | None:
        return locate_bplc()

    def tool_status(self) -> list[dict[str, Any]]:
        found = self.bplc()
        return [
            {
                "name": "bplc",
                "found": found is not None,
                "path": found.path if found else None,
                "origin": found.origin if found else None,
            }
        ]

    def describe(self) -> OperationResult:
        result = super().describe()
        result.data["catalog"] = self.catalog().summary()
        found = self.bplc()
        result.data["bplc"] = (
            {**tool_record(found), "found": True}
            if found
            else {"name": "bplc", "found": False, "hint": NO_BPLC}
        )
        return result

    # ---------------------------------------------------------- admission
    def admit(self, request: AdmissionRequest) -> AdmissionResult:
        # Emission is pure text (S0) and needs no bplc; dispatch runs bplc.
        missing = self.missing_tools() if request.direction == "dispatch" else []
        result = evaluate(self.manifest, request, missing_tools=missing)
        if result.outcome is not Outcome.OK:
            return result
        if request.direction in ("export", "lower") and not self.catalog_audited():
            result.outcome = Outcome.UNAVAILABLE
            result.reasons.append(NOT_AUDITED)
        elif request.direction == "dispatch" and not request.target_is_simulation:
            result.outcome = Outcome.REFUSED
            result.reasons.append(NO_HARDWARE)
        result.checks.append(
            {"check": "bpl", "passed": result.outcome is Outcome.OK, "detail": "catalog, target"}
        )
        return result

    def unit_requirements(self, cir: CIRGraph) -> tuple[UnitRequirement, ...]:
        """CIR quantities plus every ``unit_bindings`` entry with its declared ``dim``."""
        out = list(super().unit_requirements(cir))
        text = (cir.metadata.get("sections") or {}).get(SECTION)
        if text is not None:
            for name, spec in sorted(parse_binding(text).unit_bindings.items()):
                if spec.get("unit") is not None:
                    dim = spec.get("dim")
                    out.append(
                        UnitRequirement(
                            f"{SECTION}.unit_bindings.{name}",
                            str(spec["unit"]),
                            None if dim is None else str(dim),
                        )
                    )
        return tuple(out)

    # ------------------------------------------------------------ binding
    def binding_from(self, cir: CIRGraph) -> OperationResult:
        text = (cir.metadata.get("sections") or {}).get(SECTION)
        if text is None:
            return OperationResult.unsupported("bind", self.id, f"model has no {SECTION} section")
        binding = parse_binding(text)
        diagnostics = binding.diagnostics + self.catalog_checks(binding)
        return OperationResult(
            "bind",
            self.id,
            Outcome.OK,
            diagnostics=diagnostics,
            data={"binding": binding.data},
        ).settle()

    def catalog_checks(self, binding: BPLBinding) -> list[Diagnostic]:
        """Binding vs the audited catalog: pinned version, intents, units."""
        catalog = self.catalog()
        if not catalog.audited:
            return []
        out: list[Diagnostic] = []
        pin = binding.catalog_pin
        if pin is not None and not catalog.pinned_by(pin):
            out.append(
                warning(
                    "GC-BPL-019",
                    f"bpl_catalog pins {pin!r}; the audited catalog is {catalog.version} "
                    f"({catalog.declared_hash})",
                    repair_hint=f'bpl_catalog: "catalogs/bpl.intents.yaml@{catalog.version}"',
                )
            )
        for action, calls in sorted(binding.action_steps().items()):
            for call in calls:
                if catalog.intent(str(call["intent"])) is None:
                    out.append(
                        error(
                            "GC-BPL-010",
                            f"action {action}: {call['intent']!r} is not a BPL intent "
                            f"(catalog {catalog.version})",
                            repair_hint="use one of: " + ", ".join(catalog.intent_names),
                        )
                    )
        for name, spec in sorted(binding.unit_bindings.items()):
            unit = str(spec.get("unit"))
            if catalog.bpl_unit_for(unit) is None:
                out.append(
                    warning(
                        "GC-BPL-014",
                        f"unit binding {name}: {unit!r} has no BPL equivalent; "
                        "values bound to it are refused",
                    )
                )
        return out

    # ------------------------------------------------------------- export
    def export(self, cir: CIRGraph, opts: Options | None = None) -> OperationResult:
        started = time.monotonic()
        params = dict(opts.params) if opts else {}
        if not self.catalog_audited():
            return OperationResult.unavailable("export", self.id, NOT_AUDITED)
        bound = self.binding_from(cir)
        if bound.outcome is Outcome.UNSUPPORTED:
            return OperationResult.unsupported("export", self.id, bound.reasons[0])
        if has_errors(bound.diagnostics):
            return OperationResult(
                "export",
                self.id,
                Outcome.FAILED,
                diagnostics=bound.diagnostics,
                reasons=[f"{SECTION} is invalid"],
            )
        binding = parse_binding((cir.metadata.get("sections") or {})[SECTION])
        try:
            plan = None if params.get("plan") is None else parse_plan(params["plan"])
        except EmitError as exc:
            return OperationResult(
                "export",
                self.id,
                Outcome.FAILED,
                diagnostics=[*bound.diagnostics, exc.diagnostic],
                reasons=[exc.diagnostic.message],
            )
        result = self._emit(cir, binding, plan, params.get("name"), bound.diagnostics)
        result.timing_ms = int((time.monotonic() - started) * 1000)
        return result

    def _emit(
        self,
        cir: CIRGraph,
        binding: BPLBinding,
        plan: list[int] | None,
        name: Any,
        prior: list[Diagnostic],
    ) -> OperationResult:
        catalog = self.catalog()
        model_name = str(cir.metadata.get("model_name") or "GNN policy")
        target = catalog.target_for_backend(binding.target_backend) or "simulation"
        header = [
            f"Generated by GNN-Connector {self.id} {self.manifest.version}; "
            "regenerate it, do not edit it.",
            f"GNN model: {model_name} ({cir.graph_id})",
            f"Catalog: bpl.intents {catalog.version} ({catalog.declared_hash})",
            f"Target backend: {binding.target_backend} (bplc target: {target})",
            f"Policy: {plan}" if plan is not None else "Policy: none (declaration skeleton)",
        ]
        emission = Emitter(binding, catalog, model_name=model_name, header=header).emit(plan)
        diagnostics = [*prior, *emission.diagnostics]
        if emission.text is None:
            outcome = Outcome.REFUSED if emission.refused else Outcome.FAILED
            reason = next(d.message for d in emission.diagnostics if d.severity is Severity.ERROR)
            return OperationResult(
                "export", self.id, outcome, diagnostics=diagnostics, reasons=[reason]
            )
        loss = LossReport(self.id, "export", self.claimed_level("export"))
        model_nodes = sorted(
            n.id for n in cir.nodes.values() if n.kind in (NodeKind.VARIABLE, NodeKind.DISTRIBUTION)
        )
        loss.add(
            LossItem(
                "LOSS-BPL-GENERATIVE-MODEL",
                LossSeverity.INFO,
                f"{len(model_nodes)} variable and distribution node(s) stay GNN-side; BPL "
                "carries only the chosen actions (SPEC 21.2)",
                scope=",".join(model_nodes) or None,
                recoverable_via="GNN source",
            )
        )
        unwritten = sorted(
            k
            for k in ("observation_trace_map", "trust_policy", "unit_bindings", "bpl_catalog")
            if k in binding.data
        )
        if unwritten:
            loss.add(
                LossItem(
                    "LOSS-BPL-BINDING-METADATA",
                    LossSeverity.INFO,
                    "binding keys used by GNN-Connector, not by BPL: " + ", ".join(unwritten),
                    recoverable_via="GNN source",
                )
            )
        filename = str(name) if name else protocol_name(model_name, catalog.reserved_words)
        artifact = Artifact(source_filename(filename), MEDIA_TYPE, emission.text)
        return OperationResult(
            "export",
            self.id,
            Outcome.OK,
            diagnostics=diagnostics,
            artifacts=[artifact],
            loss=loss,
            data={
                "bplc_target": target,
                "target_backend": binding.target_backend,
                "compliance_context": binding.compliance,
                "plan": plan,
                "steps": emission.steps,
                "conversions": emission.conversions,
                "catalog": catalog.summary(),
            },
        ).settle()

    # -------------------------------------------------------------- lower
    def lower(self, plan: dict[str, Any], opts: Options | None = None) -> OperationResult:
        if not self.catalog_audited():
            return OperationResult.unavailable("lower", self.id, NOT_AUDITED)
        document: object = plan  # CLI and MCP pass whatever JSON the file holds
        if not isinstance(document, dict):
            return OperationResult.failed("lower", self.id, "a plan document is a JSON object")
        actions = plan.get("plan", plan.get("actions"))
        if actions is None:
            return OperationResult.failed(
                "lower",
                self.id,
                'lower needs {"plan": [action indices]} plus "cir" or "binding"',
            )
        try:
            cir = _plan_model(plan)
        except (KeyError, TypeError, ValueError) as exc:
            return OperationResult.failed("lower", self.id, f"plan model: {exc}")
        params = {**(opts.params if opts else {}), "plan": actions}
        result = self.export(cir, Options(opts.profile if opts else None, params))
        result.operation = "lower"
        if not result.outcome.succeeded or not result.artifacts:
            return result
        if self.bplc() is None:
            result.diagnostics.append(
                warning("GC-BPL-023", f"lowered artifact not validated: {NO_BPLC}")
            )
            return result.settle()
        checked = self.validate_target(result.artifacts[0])
        result.diagnostics.extend(checked.diagnostics)
        result.tools.extend(checked.tools)
        result.data["validation"] = {"outcome": checked.outcome.value, **checked.data}
        if not checked.outcome.succeeded:
            result.outcome = checked.outcome
            result.reasons.extend(checked.reasons)
        return result.settle()

    # ---------------------------------------------------- validate_target
    def validate_target(self, artifact: Artifact) -> OperationResult:
        found = self.bplc()
        if found is None:
            return OperationResult.unavailable("validate_target", self.id, NO_BPLC)
        catalog = self.catalog()
        target = artifact_target(artifact, catalog)
        run = run_bplc(
            found,
            "validate",
            source=artifact.data,
            source_name=artifact.name,
            args=["--target", target],
            limits=self._limits(),
        )
        result = OperationResult(
            "validate_target", self.id, Outcome.OK, inputs=[artifact.ref()], tools=[]
        )
        self._record_run(result, found, run, artifact, catalog)
        if run.lease.error or run.lease.timed_out:
            return _did_not_run(result, run)
        exit_code = run.exit_code
        gates = gate_status(exit_code, result.diagnostics)
        mask = int(all(gates[g] in ("pass", "warn") for g in ("parse", "semantic", "plan")))
        result.data["feasibility"] = {
            "artifact_hash": artifact.hash,
            "mask": mask,
            "target": target,
            "gates": gates,
            "exit_code": exit_code,
            "command": "bplc validate",
            "upstream_codes": sorted({str(d.get("code")) for d in run.diagnostics}),
        }
        if exit_code not in (0, *GATE_BY_EXIT):
            result.outcome = Outcome.FAILED
            result.reasons.append(f"bplc validate exited {exit_code} (usage or internal error)")
        elif not mask:
            result.outcome = Outcome.FAILED
            failed = next(g for g in GATES if gates[g] == "fail")
            result.reasons.append(f"bplc rejected the artifact at the {failed} gate")
        return result.settle()

    # ----------------------------------------------------------- dispatch
    def dispatch(self, artifact: Artifact, target: str) -> OperationResult:
        if target.split(":", 1)[0] != "simulation":
            return OperationResult.refused("dispatch", self.id, [f"{NO_HARDWARE}; got {target!r}"])
        found = self.bplc()
        if found is None:
            return OperationResult.unavailable("dispatch", self.id, NO_BPLC)
        catalog = self.catalog()
        run = run_bplc(
            found,
            "simulate",
            source=artifact.data,
            source_name=artifact.name,
            args=["--target", "simulation", "--trace", TRACE_FILE],
            outputs=[TRACE_FILE],
            limits=self._limits(),
        )
        result = OperationResult("dispatch", self.id, Outcome.OK, inputs=[artifact.ref()])
        self._record_run(result, found, run, artifact, catalog)
        result.data["target"] = target
        if run.lease.error or run.lease.timed_out:
            return _did_not_run(result, run)
        trace = run.files.get(TRACE_FILE)
        if run.exit_code != 0 or trace is None:
            gate = GATE_BY_EXIT.get(run.exit_code or -1, "bplc")
            result.outcome = Outcome.FAILED
            result.reasons.append(
                f"bplc simulate failed at the {gate} stage (exit {run.exit_code})"
            )
            return result
        try:
            summary = json.loads(trace)
        except ValueError as exc:
            result.outcome = Outcome.FAILED
            result.reasons.append(f"bplc simulate wrote an unreadable trace: {exc}")
            return result
        stem = Path(source_filename(artifact.name)).stem
        trace_artifact = Artifact(f"{stem}.trace.json", TRACE_MEDIA_TYPE, trace)
        result.artifacts.append(trace_artifact)
        result.data["simulation"] = {
            key: summary.get(key)
            for key in (
                "status",
                "plan_id",
                "steps_executed",
                "steps_failed",
                "unsupported_primitives",
                "unsupported_step_count",
                "final_state_hash",
            )
        }
        result.data["trace_timezone"] = TRACE_TIMEZONE  # bplc ran with TZ=UTC
        result.data["receipt"] = {
            "kind": "simulation",
            "artifact_hash": artifact.hash,
            "trace_hash": trace_artifact.hash,
        }
        return result.settle()

    # ------------------------------------------------------------ helpers
    def _limits(self) -> LeaseLimits:
        return LeaseLimits.from_dict(self.manifest.runtime.get("limits"))

    def _record_run(
        self,
        result: OperationResult,
        found: Bplc,
        run: BplcRun,
        artifact: Artifact,
        catalog: BplCatalog,
    ) -> None:
        result.tools.append(tool_record(found))
        result.data["lease"] = run.lease.to_dict()
        result.data["bplc_manifest"] = run.manifest
        result.diagnostics.extend(
            upstream_diagnostic(d, catalog, artifact.name) for d in run.diagnostics
        )


def artifact_target(artifact: Artifact, catalog: BplCatalog) -> str:
    """The ``bplc`` target named in the exporter's header comment; ``simulation`` otherwise."""
    match = TARGET_HEADER.search(artifact.data.decode("utf-8", "replace"))
    target = match["target"] if match else "simulation"
    return target if target in catalog.targets else "simulation"


def upstream_diagnostic(raw: dict[str, Any], catalog: BplCatalog, name: str) -> Diagnostic:
    """A ``bplc`` diagnostic mapped to ``GC-BPL-1xx``, kept verbatim under ``upstream``."""
    code = str(raw.get("code") or "UNKNOWN")
    mapping = catalog.diagnostic(code)
    severity = {"error": Severity.ERROR, "warning": Severity.WARNING}.get(
        str(raw.get("severity")), Severity.INFO
    )
    span = None
    location = raw.get("location")
    if isinstance(location, dict) and isinstance(location.get("start"), dict):
        start = location["start"]
        span = Span(file=name, line=start.get("line"), col=start.get("col"))
    return Diagnostic(
        mapping.gc_code,
        severity,
        f"bplc {mapping.gate} gate: {code}: {raw.get('message')}",
        span=span,
        repair_hint=raw.get("hint"),
        origin="upstream",
        upstream=raw,
    )


def gate_status(exit_code: int | None, diagnostics: list[Diagnostic]) -> dict[str, str]:
    """Per-gate verdict from ``bplc validate``'s exit code (gates run in order)."""
    if exit_code != 0 and exit_code not in GATE_BY_EXIT:
        return dict.fromkeys(GATES, "not_run")
    stopped = GATE_BY_EXIT.get(exit_code) if exit_code else None
    out: dict[str, str] = {}
    reached = True
    for gate in GATES:
        if not reached:
            out[gate] = "not_run"
        elif gate == stopped:
            out[gate] = "fail"
            reached = False
        else:
            out[gate] = "pass"
    warned = any(d.severity is Severity.WARNING and d.code == "GC-BPL-105" for d in diagnostics)
    if out["capability"] == "pass" and warned:
        out["capability"] = "warn"
    return out


def _did_not_run(result: OperationResult, run: BplcRun) -> OperationResult:
    result.outcome = Outcome.FAILED
    detail = run.lease.error or f"timed out after {run.lease.limits.wall_seconds}s"
    result.reasons.append(f"bplc did not complete: {detail}")
    return result


def _plan_model(plan: dict[str, Any]) -> CIRGraph:
    if "cir" in plan:
        return CIRGraph.from_dict(plan["cir"])
    binding = plan["binding"]
    text = binding if isinstance(binding, str) else _binding_text(binding)
    return CIRGraph(
        metadata={
            "model_name": str(plan.get("model_name") or "GNN policy"),
            "sections": {SECTION: text},
        }
    )


def _binding_text(binding: Any) -> str:
    """A binding mapping as section text: one ``- key: <JSON flow value>`` item per key."""
    if not isinstance(binding, dict):
        raise TypeError("binding is the BPLBinding section text or a mapping")
    return "\n".join(f"- {key}: {json.dumps(value)}" for key, value in binding.items())
