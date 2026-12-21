"""``prism.export``: PRISM DTMC/MDP/POMDP models with generated properties (W2, #35).

Export prints the exact model of a discrete CIR graph (:mod:`.model`) and a
properties file. ``validate_target`` uses a local PRISM executable in leases.

1. ``prism model.prism -exact -exportmodel model.tra,sta`` builds the model
   with exact rational arithmetic; its transition matrix must equal, entry by
   entry, the matrix the header map's exact ``B`` (and ``A`` for augmented
   POMDP observations) defines (GC-FID: the L2 claim);
2. ``prism model.prism check.props`` checks the generated properties; each
   result comes back as a CIR ``value`` annotation carrying the property text
   (per state for DTMCs and MDPs through ``filter(printall, ...)``, for the
   initial belief otherwise).

The export option ``check`` runs both and attaches the annotations to the
returned CIR (``graph_id`` is unchanged).
"""

from __future__ import annotations

from fractions import Fraction
from typing import Any

from gnn_connector.cir.annotations import AnnotationSet, attach
from gnn_connector.cir.graph import CIRGraph
from gnn_connector.connectors.base import Options
from gnn_connector.connectors.formal import common
from gnn_connector.connectors.formal.exact import ExactError, ExactModel
from gnn_connector.connectors.formal.views import View
from gnn_connector.connectors.prism.model import (
    START,
    PrismError,
    PrismExport,
    build,
    expected,
    factor_vars,
    plan_from_header,
    read_header,
)
from gnn_connector.connectors.prism.output import (
    PrismOutputError,
    Result,
    parse_results,
    parse_states,
    parse_transitions,
)
from gnn_connector.core.diagnostics import error, warning
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import Artifact, OperationResult
from gnn_connector.runtime import tools
from gnn_connector.runtime.lease import LeaseLimits

MODEL_MEDIA_TYPE = "text/x-prism"
PROPS_MEDIA_TYPE = "text/x-prism-properties"
MODEL_FILE = "model.prism"
CHECK_FILE = "check.props"
MAX_MISMATCHES = 20
# PRISM's grid-based POMDP analysis can take long even for small models: bounded.
POMDP_CHECK_LIMITS = LeaseLimits(cpu_seconds=120, memory_mb=1024, wall_seconds=120, rlimit_as=False)


class PrismExportConnector(common.ToolCheckedConnector):
    """Export to the PRISM language; validate by building with PRISM and checking properties."""

    # ------------------------------------------------------------------ export
    def export(self, cir: CIRGraph, opts: Options | None = None) -> OperationResult:
        p = common.params(opts)
        level = self.claimed_level("export")
        model = common.model_for(self.id, "export", cir, p, level)
        if isinstance(model, OperationResult):
            return model
        try:
            out = build(
                model,
                model_type=str(p.get("model_type", "auto")),
                layout=str(p.get("layout", "factored")),
                max_states=int(p.get("max_states", 4096)),
                max_branches=int(p.get("max_branches", 200_000)),
                describe=lambda: {"connector": self.id, "version": self.manifest.version},
            )
        except PrismError as exc:
            return OperationResult.unsupported("export", self.id, f"{self.id}: {exc}")
        except ExactError as exc:
            result = OperationResult.unsupported("export", self.id, f"{self.id}: {exc}")
            result.loss = LossReport(self.id, "export", level, list(exc.loss))
            return result
        loss = LossReport(self.id, "export", level, [*model.loss, *out.loss])
        loss.extend(semantic_loss(model, out))
        dropped = common.not_in_view(cir, common.model_nodes(model))
        if dropped is not None:
            loss.add(dropped)
        result = OperationResult(
            "export",
            self.id,
            Outcome.OK,
            loss=loss,
            artifacts=[
                Artifact(MODEL_FILE, MODEL_MEDIA_TYPE, out.text),
                Artifact("model.props", PROPS_MEDIA_TYPE, out.props),
            ],
            data={
                "prism": {
                    "model_type": out.plan.model_type,
                    "layout": out.plan.layout,
                    "start_state": out.plan.start,
                    "variables": [v.name for v in out.plan.variables],
                    "actions": out.view.action_names,
                    "properties": [item["text"] for item in out.properties],
                    "reachable": out.size,
                    **model.summary(),
                }
            },
        )
        if p.get("check"):
            self._check(cir, result)
        return result.settle()

    def _check(self, cir: CIRGraph, result: OperationResult) -> None:
        checked = self.validate_target(result.artifacts[0])
        result.tools.extend(t for t in checked.tools if t not in result.tools)
        result.diagnostics.extend(checked.diagnostics)
        result.data["validation"] = {"outcome": checked.outcome.value, **checked.data}
        if checked.outcome is Outcome.UNAVAILABLE:
            result.diagnostics.append(
                warning("GC-PRISM-010", f"not checked: {'; '.join(checked.reasons)}")
            )
            return
        if not checked.outcome.succeeded:
            result.outcome = checked.outcome
            result.reasons.extend(checked.reasons)
            return
        found = checked.data.get("annotations")
        if found:
            graph = cir.copy()
            problems = attach(graph, AnnotationSet.from_dict(found))
            result.diagnostics.extend(problems)
            if graph.annotations:
                result.cir = graph

    # --------------------------------------------------------- validate_target
    def validate_target(self, artifact: Artifact) -> OperationResult:
        text = common.artifact_text(artifact, "validate_target", self.id)
        if isinstance(text, OperationResult):
            return text
        result = OperationResult("validate_target", self.id, Outcome.OK, inputs=[artifact.ref()])
        header = read_header(text)
        view = plan = None
        if header is None:
            result.diagnostics.append(
                warning(
                    "GC-PRISM-002",
                    "no gnn-connector map in the model: PRISM builds it, but its transition "
                    "matrix is not compared with B and no annotations are produced",
                )
            )
        else:
            try:
                view, plan = plan_from_header(header)
            except (KeyError, TypeError, ValueError) as exc:
                return OperationResult.failed(
                    "validate_target", self.id, f"unreadable gnn-connector map: {exc}"
                )
        data = artifact.data
        build_run = tools.run(
            "prism",
            [MODEL_FILE, "-exact", "-exportmodel", "model.tra,sta"],
            inputs={MODEL_FILE: data},
            outputs=["model.tra", "model.sta"],
        )
        common.record_tool(result, build_run, "build")
        if build_run.outcome is not Outcome.OK:
            return common.did_not_run(result, build_run, "GC-PRISM-003")
        _, errors = parse_results(build_run.stdout)
        if build_run.exit_code != 0 or errors or "model.tra" not in build_run.files:
            reason = "; ".join(errors) or f"PRISM exited {build_run.exit_code}"
            result.diagnostics.append(
                error("GC-PRISM-001", f"PRISM did not build the model: {reason}")
            )
            result.outcome = Outcome.FAILED
            result.reasons.append(f"PRISM rejected the model: {reason}")
            return result
        try:
            names, states = parse_states(build_run.files["model.sta"].decode("utf-8"))
            matrix = parse_transitions(build_run.files["model.tra"].decode("utf-8"))
        except (PrismOutputError, UnicodeDecodeError, KeyError) as exc:
            return OperationResult.failed("validate_target", self.id, f"PRISM output: {exc}")
        result.data["build"] = {
            "model_type": matrix.model_type,
            "states": len(states),
            "choices": len(matrix.rows),
            "transitions": sum(len(row) for row in matrix.rows.values()),
            "variables": names,
        }
        if view is None or plan is None:
            return result.settle()
        try:
            comparison = compare(view, plan, names, states, matrix)
        except ExactError as exc:
            return OperationResult.failed("validate_target", self.id, str(exc))
        result.data["comparison"] = comparison
        if not comparison["equal"]:
            result.outcome = Outcome.FAILED
            result.reasons.append(
                "PRISM's exact transition matrix differs from the one B defines "
                f"({len(comparison['mismatches'])} mismatch(es) shown)"
            )
            first = comparison["mismatches"][0] if comparison["mismatches"] else ""
            result.diagnostics.append(
                error("GC-PRISM-004", f"transition matrix differs from B: {first}")
            )
            return result
        properties = [str(p) for p in header.get("properties") or []] if header else []
        if properties:
            self._model_check(artifact, data, view, plan, header or {}, properties, result)
        return result.settle()

    def _model_check(
        self,
        artifact: Artifact,
        data: bytes,
        view: View,
        plan: Any,
        header: dict[str, Any],
        properties: list[str],
        result: OperationResult,
    ) -> None:
        per_state = plan.model_type in ("dtmc", "mdp")
        guard = f"{START}=1" if plan.start else "true"
        lines = [f"filter(printall, {p}, {guard});" if per_state else f"{p};" for p in properties]
        run = tools.run(
            "prism",
            [MODEL_FILE, CHECK_FILE],
            inputs={MODEL_FILE: data, CHECK_FILE: ("\n".join(lines) + "\n").encode()},
            limits=None if per_state else POMDP_CHECK_LIMITS,
        )
        common.record_tool(result, run, "check")
        if run.outcome is not Outcome.OK:
            # The model was built and compared; unfinished properties are not a failure.
            result.diagnostics.append(
                warning("GC-PRISM-007", f"properties not checked: {run.problem()}")
            )
            return
        results, errors = parse_results(run.stdout)
        for message in errors:
            result.diagnostics.append(warning("GC-PRISM-005", f"PRISM: {message}"))
        annotations = AnnotationSet(str(header.get("graph_id") or ""))
        version = tools.identity("prism", run.location).get("version") if run.location else None
        source = {
            "tool": "PRISM",
            "version": version,
            "connector": self.id,
            "artifact_hash": artifact.hash,
        }
        rows = []
        for index, (text, found) in enumerate(zip(properties, results, strict=False)):
            rows.append({**found.to_dict(), "property": text})
            if found.error is not None:
                result.diagnostics.append(
                    warning("GC-PRISM-006", f"PRISM could not check {text}: {found.error}")
                )
                continue
            item = value_annotation(view, plan, header, found, text, f"prism.p{index}", source)
            if item is not None:
                annotations.add(item)
        result.data["results"] = rows
        if annotations.annotations:
            result.data["annotations"] = annotations.to_dict()


# ------------------------------------------------------------------ loss
def semantic_loss(model: ExactModel, out: PrismExport) -> list[LossItem]:
    plan = out.plan
    items: list[LossItem] = []
    labels = [m.name for m in model.modalities if plan.observations.get(m.name) == "labels"]
    if labels:
        items.append(
            LossItem(
                "LOSS-PRISM-OBSERVATIONS",
                LossSeverity.WARN,
                f"a {plan.model_type} has no observation model: A of {', '.join(labels)} becomes "
                "labels (possible observations) and the expected preference reward; export "
                "with model_type=pomdp to keep it",
                scope=",".join(m.a_node for m in model.modalities if m.name in labels),
            )
        )
    augmented_names = [
        m.name for m in model.modalities if plan.observations.get(m.name) == "augmented"
    ]
    if augmented_names:
        items.append(
            LossItem(
                "LOSS-PRISM-OBS-AUGMENTED",
                LossSeverity.INFO,
                f"stochastic observations of {', '.join(augmented_names)} are state variables "
                "drawn with the next state (exact; PRISM observes them through observables)",
            )
        )
    if plan.start:
        items.append(
            LossItem(
                "LOSS-PRISM-START-STATE",
                LossSeverity.INFO,
                "the initial distribution is drawn by a [start] step from a dedicated start "
                "state: step bounds in the properties are one larger than the horizon",
            )
        )
    shifted = [m for m in model.modalities if m.c is not None and m.offset != 0]
    if shifted:
        offsets = ", ".join(f"{m.c_name}: {m.offset}" for m in shifted)
        items.append(
            LossItem(
                "LOSS-PRISM-PREFERENCE-SHIFTED",
                LossSeverity.INFO,
                "PRISM rewards are non-negative: the preference reward is E[C - min C] per "
                f"modality (offsets {offsets}); log-preferences are shift-invariant",
                recoverable_via="header map (model.modalities[].c)",
            )
        )
    if any(m.c is not None for m in model.modalities) and model.horizon is None:
        items.append(
            LossItem(
                "LOSS-PRISM-NO-HORIZON",
                LossSeverity.INFO,
                "no ModelTimeHorizon/num_timesteps: no bounded or cumulative properties",
            )
        )
    return items


# ------------------------------------------------------------- comparison
def compare(
    view: View,
    plan: Any,
    names: list[str],
    states: dict[int, tuple[int, ...]],
    matrix: Any,
) -> dict[str, Any]:
    """PRISM's exact matrix against the one the exact model defines, row by row."""
    order = [v.name for v in plan.variables]
    missing = [n for n in order if n not in names]
    if missing:
        return {"equal": False, "rows": 0, "mismatches": [f"PRISM has no variable {missing}"]}
    position = [names.index(n) for n in order]

    def mine(index: int) -> tuple[int, ...]:
        values = states[index]
        return tuple(values[i] for i in position)

    _, rows = expected(view, plan)
    dtmc = plan.model_type == "dtmc"
    found: dict[tuple[tuple[int, ...], str | None], dict[tuple[int, ...], Fraction]] = {}
    for (src, label), row in matrix.rows.items():
        key = (mine(src), None if dtmc else label)
        target = found.setdefault(key, {})
        for dst, p in row.items():
            target[mine(dst)] = target.get(mine(dst), Fraction(0)) + p
    mismatches: list[str] = []
    for key in sorted(set(rows) | set(found), key=repr):
        want, got = rows.get(key), found.get(key)
        if want != got:
            mismatches.append(
                f"state {dict(zip(order, key[0], strict=True))} action {key[1]}: expected "
                f"{_show(want)}, PRISM {_show(got)}"
            )
    return {
        "equal": not mismatches,
        "rows": len(rows),
        "states": len({k[0] for k in rows}),
        "exact": True,
        "mismatches": mismatches[:MAX_MISMATCHES],
    }


def _show(row: dict[tuple[int, ...], Fraction] | None) -> str:
    if row is None:
        return "no row"
    return "{" + ", ".join(f"{k}: {v}" for k, v in sorted(row.items())) + "}"


# ------------------------------------------------------------- annotations
def value_annotation(
    view: View,
    plan: Any,
    header: dict[str, Any],
    found: Result,
    text: str,
    annotation_id: str,
    source: dict[str, Any],
) -> dict[str, Any] | None:
    """A ``value`` annotation for one property result (None when there is nothing to map)."""
    original = view.original
    fvars = factor_vars(plan)
    order = [v.name for v in plan.variables]
    entries: list[dict[str, Any]] = []
    for values, value in sorted(found.states.items()):
        if len(values) != len(order):
            continue
        named = dict(zip(order, values, strict=True))
        if plan.start and named.get(START) == 0:
            continue
        state = tuple(named[v.name] for v in fvars)
        digits = view.decode(state)
        entries.append({"state": original.state_assignment(digits), "value": value})
    belief = header.get("initial_belief")
    if found.value is not None:
        if plan.start and belief:
            entries.append({"belief": belief, "value": found.value})
        elif not entries:
            init = original.initial_state()
            if init is not None:
                entries.append({"state": original.state_assignment(init), "value": found.value})
    if not entries:
        return None
    note = f"PRISM {plan.model_type} ({plan.layout}); value in the initial state {found.value}"
    if found.bounds is not None:
        note += f"; bounds [{found.bounds[0]}, {found.bounds[1]}]"
    if found.estimated:
        note += " (estimated accuracy)"
    return {
        "id": annotation_id,
        "kind": "value",
        "source": source,
        "property": text,
        "entries": entries,
        "note": note,
    }
