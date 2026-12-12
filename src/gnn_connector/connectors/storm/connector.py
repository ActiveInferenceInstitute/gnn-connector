"""``storm.check``: Storm on the PRISM and JANI exports of a CIR model (W2, #36).

Storm reads the PRISM language and JANI; this connector does not translate
models itself. ``export`` writes the model with ``prism.export`` (default) or
``jani.model`` and runs Storm on it; ``validate_target`` runs Storm on such an
artifact:

* DTMCs and MDPs: ``storm --prism model.prism --prop model.props`` (JANI:
  ``storm --jani model.jani --janiproperty``); each result becomes a CIR
  ``value`` annotation, and for MDPs every unbounded reachability property is
  checked once more with ``--exportscheduler scheduler.json
  --buildstateval --buildchoicelab``: the scheduler becomes a ``strategy``
  annotation over CIR state and action values (compare it with a GNN policy
  through ``cir.annotations.compare_strategy``);
* POMDPs (PRISM only): ``storm-pomdp ... --belief-exploration both`` gives
  lower and upper bounds on what any policy achieves, kept in the value
  annotation (``note`` and the bounds' midpoint as value).

Storm runs only in leases from a binary on ``PATH`` or named by
``GNN_CONNECTOR_STORM`` / ``GNN_CONNECTOR_STORM_POMDP``: Storm publishes no
Linux binary, so nothing is downloaded (``.github/storm-pin.json`` pins the
version the identity is checked against). Without Storm every direction is
``unavailable``.
"""

from __future__ import annotations

import json
from typing import Any

from gnn_connector.cir.annotations import AnnotationSet, attach
from gnn_connector.cir.graph import CIRGraph
from gnn_connector.connectors.base import Connector, Options
from gnn_connector.connectors.formal import common
from gnn_connector.connectors.formal.views import View
from gnn_connector.connectors.jani.model import MAP_KEY, plan_from_map
from gnn_connector.connectors.prism.model import (
    START,
    Plan,
    factor_vars,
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
from gnn_connector.core.diagnostics import error, warning
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import Artifact, OperationResult
from gnn_connector.runtime import tools

PRISM_FILE = "model.prism"
JANI_FILE = "model.jani"
PROPS_FILE = "model.props"
SCHEDULER = "scheduler.json"


def _unbounded_reachability(prop: str) -> bool:
    return "[ F " in prop and "F<=" not in prop and "C<=" not in prop


class StormCheckConnector(Connector):
    # ------------------------------------------------------------------ export
    def export(self, cir: CIRGraph, opts: Options | None = None) -> OperationResult:
        from gnn_connector.interfaces import api  # the exporters are other connectors

        p = common.params(opts)
        target = "jani.model" if p.get("format") == "jani" else "prism.export"
        passed = {k: v for k, v in p.items() if k in ("model_type", "layout", "renormalize")}
        if target == "jani.model" and passed.get("model_type") == "pomdp":
            return OperationResult.unsupported(
                "export", self.id, "JANI has no POMDPs: use format prism for belief exploration"
            )
        exported = api.get(target).export(cir, Options(params=passed))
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
        if result.loss is not None:
            result.loss.connector = self.id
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
        except (KeyError, TypeError, ValueError) as exc:
            return OperationResult.failed("validate_target", self.id, f"unreadable artifact: {exc}")
        pomdp = plan is not None and plan.model_type == "pomdp"
        tool = "storm_pomdp" if pomdp else "storm"
        model_file = JANI_FILE if jani else PRISM_FILE
        inputs = {model_file: artifact.data}
        args = ["--jani" if jani else "--prism", model_file]
        if jani:
            args.append("--janiproperty")
        elif properties:
            inputs[PROPS_FILE] = ("\n".join(f"{q};" for q in properties) + "\n").encode()
            args += ["--prop", PROPS_FILE]
        if pomdp:
            args += ["--belief-exploration", "both"]
        if plan is None:
            result.diagnostics.append(
                warning("GC-STORM-002", "no gnn-connector map: results are not mapped to CIR")
            )
        run = tools.run(tool, args, inputs=inputs)
        common.record_tool(result, run, "check")
        if run.outcome is not Outcome.OK:
            return common.did_not_run(result, run, "GC-STORM-003")
        results, errors = parse_output(run.stdout)
        for message in errors:
            result.diagnostics.append(error("GC-STORM-001", f"Storm: {message}"))
        if run.exit_code != 0 and not errors:
            result.diagnostics.append(error("GC-STORM-001", f"{tool} exited {run.exit_code}"))
        result.data["results"] = [r.to_dict() for r in results]
        result.data["tool"] = tools.get(tool).label
        if result.diagnostics and any(d.severity.value == "error" for d in result.diagnostics):
            return result.settle()
        if view is None or plan is None:
            return result.settle()
        annotations = AnnotationSet(str(view.original.graph_id))
        source = {
            "tool": "Storm",
            "version": _version(run),
            "connector": self.id,
            "artifact_hash": artifact.hash,
        }
        for index, found in enumerate(results):
            text_of = properties[index] if index < len(properties) else (found.formula or "")
            item = value_annotation(view, plan, found, text_of, f"storm.p{index}", source, pomdp)
            if item is not None:
                annotations.add(item)
        if plan.model_type == "mdp" and not jani:
            self._schedulers(artifact, view, plan, properties, source, annotations, result)
        if annotations.annotations:
            result.data["annotations"] = annotations.to_dict()
        return result.settle()

    def _schedulers(
        self,
        artifact: Artifact,
        view: View,
        plan: Plan,
        properties: list[str],
        source: dict[str, Any],
        annotations: AnnotationSet,
        result: OperationResult,
    ) -> None:
        for index, prop in enumerate(properties):
            if not _unbounded_reachability(prop):
                continue
            run = tools.run(
                "storm",
                [
                    "--prism",
                    PRISM_FILE,
                    "--prop",
                    PROPS_FILE,
                    "--buildstateval",
                    "--buildchoicelab",
                    "--exportscheduler",
                    SCHEDULER,
                ],
                inputs={PRISM_FILE: artifact.data, PROPS_FILE: f"{prop};\n".encode()},
                outputs=[SCHEDULER],
            )
            common.record_tool(result, run, f"scheduler{index}")
            if run.outcome is not Outcome.OK or SCHEDULER not in run.files:
                result.diagnostics.append(
                    warning(
                        "GC-STORM-006",
                        f"no scheduler for {prop}: {run.problem() or 'none written'}",
                    )
                )
                continue
            try:
                entries = parse_scheduler(run.files[SCHEDULER].decode("utf-8"))
                item = strategy_annotation(view, plan, entries, prop, f"storm.s{index}", source)
            except (StormOutputError, UnicodeDecodeError, ValueError) as exc:
                result.diagnostics.append(warning("GC-STORM-005", f"scheduler not usable: {exc}"))
                continue
            if item is not None:
                annotations.add(item)


def _version(run: tools.ToolRun) -> str | None:
    if run.location is None:
        return None
    found = tools.identity(run.tool, run.location).get("version")
    return str(found) if found is not None else None


def _read_artifact(text: str) -> tuple[View | None, Plan | None, list[str], bool]:
    """(view, plan, properties, is_jani) of a PRISM or JANI export (view None without a map)."""
    stripped = text.lstrip()
    if stripped.startswith("{"):
        document = json.loads(text)
        if not isinstance(document, dict) or "jani-version" not in document:
            raise ValueError("JSON that is not a JANI model")
        mapping = document.get(MAP_KEY)
        names = [str(p.get("name")) for p in document.get("properties") or []]
        if not isinstance(mapping, dict):
            return None, None, names, True
        view, plan = plan_from_map(mapping)
        return view, plan, names, True
    header = read_header(text)
    if header is None:
        return None, None, [], False
    view, plan = plan_from_header(header)
    return view, plan, [str(p) for p in header.get("properties") or []], False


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
) -> dict[str, Any] | None:
    """A ``strategy`` annotation from Storm's scheduler (state valuations and choice labels)."""
    original = view.original
    fvars = factor_vars(plan)
    out = []
    for entry in entries:
        if not isinstance(entry.state, dict):
            raise ValueError("scheduler states have no valuations (--buildstateval)")
        if plan.start and entry.state.get(START) == 0:
            continue
        values = tuple(entry.state[v.name] for v in fvars)
        digits = view.decode(values)
        actions = []
        for choice in entry.choices:
            labels = [label for label in choice.labels if label in view.action_names]
            if len(labels) != 1:
                raise ValueError(f"scheduler choice labels {choice.labels} name no action")
            action = original.actions()[view.action_names.index(labels[0])]
            actions.append(
                {"action": original.action_assignment(action), "probability": choice.probability}
            )
        if actions:
            out.append({"state": original.state_assignment(digits), "actions": actions})
    if not out:
        return None
    return {
        "id": annotation_id,
        "kind": "strategy",
        "source": source,
        "property": prop,
        "entries": out,
        "note": "Storm's optimal scheduler for the property",
    }
