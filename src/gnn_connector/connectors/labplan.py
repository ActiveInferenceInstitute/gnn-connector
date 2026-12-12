"""Policy plans for laboratory targets other than BPL, through the intent algebra (SPEC 24.1).

``bpl.protocol`` lowers a GNN model's policy (action indices) through its
``BPLBinding``: each action is a list of BPL calls. Other lab targets
(``autoprotocol.json``, ``labop.protocol``) reuse that binding: the calls of
the planned actions read as algebra steps (:func:`connectors.bpl.intents.from_bpl`),
quantities bound to ``unit_bindings`` get their units (and bounds are checked),
and the target's :class:`core.intents.Adapter` lowers the steps. A plan can also
be written directly as algebra steps (``steps``), with no binding at all.

Locations follow the binding convention ``container:well`` (``plate_1:A1``).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from gnn_connector.cir.graph import CIRGraph
from gnn_connector.connectors.bpl.binding import SECTION, BPLBinding, parse_binding
from gnn_connector.connectors.bpl.intents import from_bpl
from gnn_connector.core.diagnostics import Diagnostic, error
from gnn_connector.core.intents import IntentError, Plan, Step


class PlanError(ValueError):
    def __init__(self, diagnostic: Diagnostic) -> None:
        super().__init__(diagnostic.message)
        self.diagnostic = diagnostic


@dataclass
class PlanSource:
    plan: Plan
    binding: BPLBinding | None = None
    actions: list[int] | None = None
    declarations: dict[str, list[dict[str, Any]]] = field(default_factory=dict)


def split_location(location: Any) -> tuple[str, str | None]:
    """``plate_1:A1`` -> (``plate_1``, ``A1``); a bare name has no well."""
    text = str(location)
    container, sep, well = text.partition(":")
    return container, (well if sep and well else None)


def _resolve(value: Any, binding: BPLBinding, where: str) -> Any:
    """``{value, binding}`` -> ``{value, unit}`` from ``unit_bindings``, bounds checked."""
    if isinstance(value, list):
        return [_resolve(v, binding, where) for v in value]
    if not isinstance(value, Mapping) or value.get("binding") is None:
        return value
    bound = binding.unit_bindings.get(str(value["binding"]))
    if bound is None or bound.get("unit") is None:
        raise PlanError(error("GC-INTENT-003", f"{where}: no unit binding {value['binding']!r}"))
    number = value.get("value")
    bounds = bound.get("bounds")
    if (
        isinstance(number, (int, float))
        and isinstance(bounds, list)
        and len(bounds) == 2
        and not float(bounds[0]) <= float(number) <= float(bounds[1])
    ):
        raise PlanError(
            error(
                "GC-INTENT-003",
                f"{where}: {number} {bound['unit']} outside the bounds {bounds} of "
                f"unit binding {value['binding']}",
            )
        )
    return {"value": number, "unit": str(bound["unit"])}


def from_binding(cir: CIRGraph, actions: Any) -> PlanSource:
    """The algebra plan of ``actions`` (action indices) under the model's ``BPLBinding``."""
    text = (cir.metadata.get("sections") or {}).get(SECTION)
    if text is None:
        raise PlanError(error("GC-INTENT-004", f"the model has no {SECTION} section"))
    if not isinstance(actions, list) or not all(
        isinstance(a, int) and not isinstance(a, bool) for a in actions
    ):
        raise PlanError(error("GC-INTENT-001", "plan: a list of action indices"))
    binding = parse_binding(text)
    problems = [d for d in binding.diagnostics if d.severity.value == "error"]
    if problems:
        raise PlanError(problems[0])
    mapping = binding.action_steps()
    steps: list[Step] = []
    for number, action in enumerate(actions):
        calls = mapping.get(action)
        if calls is None:
            raise PlanError(
                error("GC-INTENT-001", f"plan[{number}]: action {action} has no intent mapping")
            )
        for call in calls:
            params = {
                key: _resolve(value, binding, f"plan[{number}] {call.get('intent')}.{key}")
                for key, value in dict(call.get("params") or {}).items()
            }
            steps.append(from_bpl({"intent": call.get("intent"), "params": params}))
    return PlanSource(Plan(steps), binding, list(actions), binding.declarations)


def from_steps(steps: Any) -> PlanSource:
    if not isinstance(steps, list):
        raise PlanError(error("GC-INTENT-001", "steps: a list of algebra steps"))
    try:
        return PlanSource(Plan.from_list(steps))
    except IntentError as exc:
        raise PlanError(exc.diagnostic) from exc


def plan_source(cir: CIRGraph, params: Mapping[str, Any]) -> PlanSource:
    """``steps`` (algebra) or ``plan`` (action indices under the model's binding)."""
    if params.get("steps") is not None:
        return from_steps(params["steps"])
    if params.get("plan") is not None:
        return from_binding(cir, params["plan"])
    raise PlanError(
        error("GC-INTENT-001", "needs a plan (action indices, with a BPLBinding) or steps")
    )
