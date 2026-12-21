"""``storm.check``: Storm on the PRISM and JANI exports of a CIR model.

Storm reads the PRISM language and JANI; this connector does not translate
models itself. ``export`` writes the model with ``prism.export`` (default) or
``jani.model`` and runs Storm on it; ``validate_target`` runs Storm on such an
artifact:

* DTMCs and MDPs: ``storm --prism model.prism --prop model.props`` (JANI:
  ``storm --jani model.jani --janiproperty``); each result becomes a CIR
  ``value`` annotation, and for MDPs every unbounded reachability property is
  checked once more with ``--exportscheduler scheduler.json
  --buildfull --buildstateval --buildchoicelab``: the scheduler becomes a ``strategy``
  annotation over CIR state and action values (compare it with a GNN policy
  through ``cir.annotations.compare_strategy``);
* POMDPs (PRISM only): ``storm-pomdp ... --belief-exploration both`` gives
  lower and upper bounds on what any policy achieves, kept in the value
  annotation (``note`` and the bounds' midpoint as value).

Storm runs only in leases from a binary on ``PATH`` or named by
``GNN_CONNECTOR_STORM`` / ``GNN_CONNECTOR_STORM_POMDP``. A missing engine
is reported as ``unavailable``. No binary is downloaded.
"""

from __future__ import annotations

import json
import math
from typing import Any

from gnn_connector.cir.annotations import AnnotationSet, attach
from gnn_connector.cir.graph import CIRGraph
from gnn_connector.connectors.base import Connector, Options
from gnn_connector.connectors.formal import common
from gnn_connector.connectors.formal.views import View
from gnn_connector.connectors.jani.model import MAP_KEY, plan_from_map
from gnn_connector.connectors.jani.model import properties as jani_properties
from gnn_connector.connectors.prism.model import (
    START,
    Plan,
    factor_vars,
    make_plan,
    plan_from_header,
    read_header,
)
from gnn_connector.connectors.storm.output import (
    SchedulerEntry,
    StormOutputError,
    StormResult,
    parse_output,
    parse_scheduler,
)
from gnn_connector.core.admission import AdmissionRequest, AdmissionResult, evaluate
from gnn_connector.core.diagnostics import error, has_errors, warning
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import Artifact, OperationResult
from gnn_connector.runtime import tools

PRISM_FILE = "model.prism"
JANI_FILE = "model.jani"
PROPS_FILE = "model.props"
SCHEDULER = "scheduler.json"
NO_JANI_POMDP = "JANI has no POMDPs: use format prism for belief exploration"


def _check_results(
    run: tools.ToolRun, properties: list[str], jani: bool, mapped: bool
) -> tuple[list[StormResult], list[str]]:
    if run.lease is not None and run.lease.truncated:
        raise StormOutputError("truncated Storm output")
    results, errors = parse_output(run.stdout)
    if run.stderr:
        extra, messages = parse_output(run.stderr)
        if extra:
            raise StormOutputError("unexpected results on standard error")
        errors.extend(messages)
    if errors:
        return results, errors
    if len(results) != len(properties):
        raise StormOutputError(f"{len(results)} results for {len(properties)} properties")
    named = any(r.formula is not None for r in results)
    for index, (found, prop) in enumerate(zip(results, properties, strict=True), start=1):
        # PRISM assigns one-based names in the generated property file.
        # JANI names come from the document. storm-pomdp reports bare results.
        if named and (found.formula is None or found.property != (prop if jani else str(index))):
            raise StormOutputError("unexpected property order")
        if mapped and (jani or prop.startswith("P")):
            values = (found.value, *(found.bounds or ()))
            if any(v is not None and not 0 <= v <= 1 for v in values):
                raise StormOutputError(f"probability outside [0, 1] for {prop}")
    return results, errors


class StormCheckConnector(Connector):
    def admit(self, request: AdmissionRequest) -> AdmissionResult:
        missing = self.missing_tools()
        if request.direction == "export" and request.params.get("model_type") == "pomdp":
            if request.params.get("format") == "jani":
                return AdmissionResult(Outcome.UNSUPPORTED, reasons=[NO_JANI_POMDP])
            if tools.locate("storm_pomdp") is None:
                missing.append("storm-pomdp")
        return evaluate(self.manifest, request, missing_tools=missing)

    # ------------------------------------------------------------------ export
    def export(self, cir: CIRGraph, opts: Options | None = None) -> OperationResult:
        from gnn_connector.interfaces import api  # the exporters are other connectors

        p = common.params(opts)
        target = "jani.model" if p.get("format") == "jani" else "prism.export"
        passed = {k: v for k, v in p.items() if k in ("model_type", "layout", "renormalize")}
        if target == "jani.model" and passed.get("model_type") == "pomdp":
            return OperationResult.unsupported("export", self.id, NO_JANI_POMDP)
        exported = api.get(target).export(cir, Options(params=passed))
        if exported.loss is not None:
            # Keep the underlying export's loss items, but Storm promises only L0.
            exported.loss.connector = self.id
            exported.loss.claimed_level = self.claimed_level()
            exported.loss.achieved_level = None
        if not exported.outcome.succeeded or not exported.artifacts:
            exported.connector = self.id
            return exported
        analysed = self.validate_target(exported.artifacts[0])
        result = OperationResult(
            "export",
            self.id,
            analysed.outcome,
            diagnostics=[*exported.diagnostics, *analysed.diagnostics],
            artifacts=exported.artifacts,
            loss=exported.loss,
            reasons=list(analysed.reasons),
            data={"model": exported.data, "storm": analysed.data},
            tools=analysed.tools,
        )
        found = analysed.data.get("annotations")
        if found and analysed.outcome.succeeded:
            graph = cir.copy()
            result.diagnostics.extend(attach(graph, AnnotationSet.from_dict(found)))
            if graph.annotations:
                result.cir = graph
        return result.settle() if result.outcome.succeeded else result

    # --------------------------------------------------------- validate_target
    def validate_target(self, artifact: Artifact) -> OperationResult:
        text = common.artifact_text(artifact, "validate_target", self.id)
        if isinstance(text, OperationResult):
            return text
        result = OperationResult("validate_target", self.id, Outcome.OK, inputs=[artifact.ref()])
        try:
            view, plan, properties, jani = _read_artifact(text)
        except (
            KeyError,
            TypeError,
            ValueError,
            AttributeError,
            ArithmeticError,
            RecursionError,
        ) as exc:
            return OperationResult.failed("validate_target", self.id, f"unreadable artifact: {exc}")
        if not properties:
            return OperationResult.unsupported(
                "validate_target", self.id, "Storm needs at least one property to check"
            )
        pomdp = plan is not None and plan.model_type == "pomdp"
        tool = "storm_pomdp" if pomdp else "storm"
        model_file = JANI_FILE if jani else PRISM_FILE
        inputs = {model_file: artifact.data}
        args = ["--jani" if jani else "--prism", model_file]
        if jani:
            args.append("--janiproperty")
        else:
            args += ["--prop", PROPS_FILE]
        if pomdp:
            args += ["--belief-exploration", "both"]
        if plan is None:
            result.diagnostics.append(
                warning("GC-STORM-002", "no gnn-connector map: results are not mapped to CIR")
            )
        # storm-pomdp 2.0 checks only the first property in a file. Keep all
        # results provisional until every requested property has been checked.
        batches = [[prop] for prop in properties] if pomdp else [properties]
        results: list[StormResult] = []
        result.data["tool"] = tools.get(tool).label
        for index, batch in enumerate(batches):
            if not jani:
                inputs[PROPS_FILE] = "".join(f"{q};\n" for q in batch).encode()
            run = tools.run(tool, args, inputs=inputs)
            common.record_tool(result, run, "check" if len(batches) == 1 else f"check{index}")
            if run.outcome is not Outcome.OK:
                return common.did_not_run(result, run, "GC-STORM-003")
            try:
                checked, errors = _check_results(run, batch, jani, plan is not None)
            except StormOutputError as exc:
                result.diagnostics.append(error("GC-STORM-004", str(exc)))
                return result.settle()
            for message in errors:
                result.diagnostics.append(error("GC-STORM-001", f"Storm: {message}"))
            if run.exit_code != 0 and not errors:
                result.diagnostics.append(error("GC-STORM-001", f"{tool} exited {run.exit_code}"))
            if has_errors(result.diagnostics):
                return result.settle()
            if pomdp:
                checked[0].property = batch[0]
            results.extend(checked)
        result.data["results"] = [r.to_dict() for r in results]
        if view is None or plan is None:
            return result.settle()
        annotations = AnnotationSet(str(view.original.graph_id))
        source = {
            "tool": tools.get(tool).label,
            "version": result.tools[0]["version"] if result.tools else None,
            "connector": self.id,
            "artifact_hash": artifact.hash,
        }
        for index, (found, text_of) in enumerate(zip(results, properties, strict=True)):
            item = value_annotation(view, plan, found, text_of, f"storm.p{index}", source, pomdp)
            if item is not None:
                annotations.add(item)
        if plan.model_type == "mdp":
            self._schedulers(
                artifact, view, plan, properties, results, jani, source, annotations, result
            )
        if annotations.annotations:
            result.data["annotations"] = annotations.to_dict()
        return result.settle()

    def _schedulers(
        self,
        artifact: Artifact,
        view: View,
        plan: Plan,
        properties: list[str],
        results: list[StormResult],
        jani: bool,
        source: dict[str, Any],
        annotations: AnnotationSet,
        result: OperationResult,
    ) -> None:
        if jani:
            # Only select generated unbounded properties by name. Never pass an
            # arbitrary document field as a command-line option.
            expected = {
                p["name"]: p["expression"]
                for p in jani_properties(view, plan)
                if "step-bounds" not in p["expression"]["values"]["exp"]
            }
            queries = json.loads(artifact.data)["properties"]
        for index, prop in enumerate(properties):
            if jani:
                if prop not in expected or queries[index].get("expression") != expected[prop]:
                    continue
                args = ["--jani", JANI_FILE, "--janiproperty", prop]
                inputs = {JANI_FILE: artifact.data}
            else:
                if not prop.startswith("Pmax=? [ F "):
                    continue
                args = ["--prism", PRISM_FILE, "--prop", PROPS_FILE]
                inputs = {PRISM_FILE: artifact.data, PROPS_FILE: f"{prop};\n".encode()}
            # Otherwise Storm may replace a goal's choices by an unlabelled loop.
            run = tools.run(
                "storm",
                [
                    *args,
                    "--buildfull",
                    "--buildstateval",
                    "--buildchoicelab",
                    "--exportscheduler",
                    SCHEDULER,
                ],
                inputs=inputs,
                outputs=[SCHEDULER],
            )
            common.record_tool(result, run, f"scheduler{index}")
            if run.outcome is not Outcome.OK or run.exit_code != 0 or SCHEDULER not in run.files:
                detail = run.problem() or (
                    f"exit {run.exit_code}" if run.exit_code else "none written"
                )
                result.diagnostics.append(
                    warning("GC-STORM-006", f"no scheduler for {prop}: {detail}")
                )
                continue
            try:
                repeated, errors = _check_results(run, [prop], jani, mapped=True)
                value = results[index].value
                if (
                    errors
                    or value is None
                    or repeated[0].value is None
                    or not math.isclose(repeated[0].value, value, rel_tol=1e-6, abs_tol=1e-9)
                ):
                    raise StormOutputError("scheduler run did not reproduce the property value")
                entries = parse_scheduler(run.files[SCHEDULER].decode("utf-8"))
                item = strategy_annotation(view, plan, entries, prop, f"storm.s{index}", source)
            except ValueError as exc:
                result.diagnostics.append(warning("GC-STORM-005", f"scheduler not usable: {exc}"))
                continue
            annotations.add(item)


def _read_artifact(text: str) -> tuple[View | None, Plan | None, list[str], bool]:
    """(view, plan, properties, is_jani) of a PRISM or JANI export (view None without a map)."""
    stripped = text.lstrip()
    if stripped.startswith("{"):
        document = json.loads(text)
        if not isinstance(document, dict) or "jani-version" not in document:
            raise ValueError("JSON that is not a JANI model")
        mapping = document.get(MAP_KEY)
        properties = document.get("properties", [])
        if not isinstance(properties, list) or any(
            not isinstance(p, dict) or not isinstance(p.get("name"), str) for p in properties
        ):
            raise ValueError("JANI properties must be a list of named objects")
        names = [p["name"] for p in properties]
        if any(not name.strip() for name in names) or len(set(names)) != len(names):
            raise ValueError("JANI properties need unique, nonempty names")
        if MAP_KEY not in document:
            return None, None, names, True
        if not isinstance(mapping, dict):
            raise ValueError("invalid JANI map")
        view, plan = plan_from_map(mapping)
        _check_plan(view, plan, mapping)
        return view, plan, names, True
    header = read_header(text)
    if header is None:
        return None, None, [], False
    view, plan = plan_from_header(header)
    _check_plan(view, plan, header)
    queries = header.get("properties", [])
    if not isinstance(queries, list) or any(
        not isinstance(q, str) or not q.strip() or ";" in q or len(q.splitlines()) != 1
        for q in queries
    ):
        raise ValueError("each PRISM property must be a single nonempty query")
    return view, plan, queries, False


def _check_plan(view: View, plan: Plan, mapping: dict[str, Any]) -> None:
    if plan.model_type not in ("dtmc", "mdp", "pomdp"):
        raise ValueError("unsupported mapped model type")
    expected, _ = make_plan(view, plan.model_type)
    # JANI can retain the original observation names even in the flat layout.
    # Only the variable map and initial phase are used to decode scheduler states.
    if (
        plan.variables != expected.variables
        or plan.start != expected.start
        or plan.init != expected.init
        or mapping.get("graph_id") != view.original.graph_id
    ):
        raise ValueError("state variables or graph id do not match the mapped model")


def _initial_entry(view: View, plan: Plan) -> dict[str, Any] | None:
    original = view.original
    if plan.start:
        belief = original.initial_belief()
        return {"belief": belief} if belief else None
    state = original.initial_state()
    return {"state": original.state_assignment(state)} if state is not None else None


def value_annotation(
    view: View,
    plan: Plan,
    found: StormResult,
    prop: str,
    annotation_id: str,
    source: dict[str, Any],
    pomdp: bool,
) -> dict[str, Any] | None:
    entry = _initial_entry(view, plan)
    if entry is None or found.value is None:
        return None
    note = f"Storm {plan.model_type} on the {plan.layout} export; result {found.raw}"
    if pomdp and found.bounds is not None:
        note += (
            " (belief exploration: lower and upper bounds over all policies;"
            " the value is their midpoint)"
        )
    return {
        "id": annotation_id,
        "kind": "value",
        "source": source,
        "property": prop,
        "entries": [{**entry, "value": found.value}],
        "note": note,
    }


def strategy_annotation(
    view: View,
    plan: Plan,
    entries: list[SchedulerEntry],
    prop: str,
    annotation_id: str,
    source: dict[str, Any],
) -> dict[str, Any]:
    """A ``strategy`` annotation from Storm's scheduler (state valuations and choice labels)."""
    original = view.original
    fvars = factor_vars(plan)
    out = []
    seen = set()
    for entry in entries:
        if not isinstance(entry.state, dict):
            raise ValueError("scheduler states have no valuations (--buildstateval)")
        if plan.start:
            if entry.state.get(START) not in (0, 1):
                raise ValueError("missing or invalid scheduler start state")
            if entry.state[START] == 0:
                continue
        if any(v.name not in entry.state or not 0 <= entry.state[v.name] < v.size for v in fvars):
            raise ValueError("missing or out-of-range scheduler state valuation")
        values = tuple(entry.state[v.name] for v in fvars)
        digits = view.decode(values)
        if digits in seen:
            raise ValueError("repeated scheduler state")
        seen.add(digits)
        actions = []
        for choice in entry.choices:
            if len(choice.labels) != 1 or choice.labels[0] not in view.action_names:
                raise ValueError(f"cannot map scheduler choice labels {choice.labels}")
            action = view.action_digits(choice.labels[0])
            actions.append(
                {"action": original.action_assignment(action), "probability": choice.probability}
            )
        out.append({"state": original.state_assignment(digits), "actions": actions})
    if not out:
        raise ValueError("no scheduler state maps to the model")
    return {
        "id": annotation_id,
        "kind": "strategy",
        "source": source,
        "property": prop,
        "entries": out,
        "note": "Storm's optimal scheduler for the property",
    }
