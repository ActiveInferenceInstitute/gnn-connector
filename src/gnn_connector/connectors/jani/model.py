"""JANI models of exact CIR models.

JANI (``jani-version`` 1) structure used, as written by the Momba toolkit
(``momba/jani/dump_model.py``, 0.6.12) and the Quantitative Verification
Benchmark Set files (see ``docs/audits/jani.model.md``):
``type`` (``dtmc``/``mdp``), ``actions`` (``{"name"}``), global ``variables``
(``{"name", "type": {"base": "int", "kind": "bounded", "lower-bound",
"upper-bound"}, "initial-value"}``), optional ``restrict-initial``,
``automata`` (``locations``, ``initial-locations``, ``edges`` with
``location``, ``action``, ``guard: {"exp"}`` and ``destinations`` with
``probability: {"exp"}`` and ``assignments: [{"ref", "value"}]``), the
``system`` composition (``elements``, ``syncs`` with ``synchronise`` and
``result``) and ``properties`` (``filter`` over ``initial`` states of ``Pmax``
of ``U`` with optional ``step-bounds``). Expressions use the operators ``=``,
``∧``, ``∨`` and ``/`` (exact rational probabilities).

The model plan (variables, start state, action labels) is the one
``prism.export`` uses (:func:`connectors.prism.model.make_plan`), so both
exports of one CIR model describe the same transition system. JANI version 1
has no observations: ``A`` and ``C`` are not part of the model
(``LOSS-JANI-OBSERVATION``, ``LOSS-JANI-PREFERENCES``); the exact model,
including them, travels in the ``x-gnn-connector`` map.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

from gnn_connector.cir.lts import identifier
from gnn_connector.connectors.formal.exact import ExactModel, State
from gnn_connector.connectors.formal.views import View
from gnn_connector.connectors.prism.model import (
    START,
    Plan,
    PrismError,
    Var,
    factor_vars,
    make_plan,
    make_view,
)
from gnn_connector.core.loss import LossItem, LossSeverity

MAP_KEY = "x-gnn-connector"
MAP_SCHEMA = "gnn-connector/jani-map/v1"
JANI_VERSION = 1
MODEL_TYPES = ("auto", "dtmc", "mdp")
LOCATION = "l"

Json = Any


class JaniError(ValueError):
    """The model cannot be written (or read) as asked."""


@dataclass
class JaniExport:
    document: dict[str, Any]
    plan: Plan
    view: View
    properties: list[dict[str, Any]]
    loss: list[LossItem] = field(default_factory=list)


# ------------------------------------------------------------- expressions
def number(value: Fraction) -> Json:
    """An exact JANI number: an integer, or ``{"op": "/", ...}`` of two integers."""
    value = Fraction(value)
    if value.denominator == 1:
        return value.numerator
    return {"op": "/", "left": value.numerator, "right": value.denominator}


def eq(name: str, value: int) -> Json:
    return {"op": "=", "left": name, "right": value}


def conj(parts: Sequence[Json]) -> Json:
    if not parts:
        return True
    out = parts[0]
    for part in parts[1:]:
        out = {"op": "∧", "left": out, "right": part}
    return out


def disj(parts: Sequence[Json]) -> Json:
    if not parts:
        return False
    out = parts[0]
    for part in parts[1:]:
        out = {"op": "∨", "left": out, "right": part}
    return out


def bounded(size: int) -> Json:
    return {"base": "int", "kind": "bounded", "lower-bound": 0, "upper-bound": size - 1}


def states_expr(names: Sequence[str], tuples: Sequence[tuple[int, ...]], total: int) -> Json:
    chosen = sorted(set(tuples))
    if len(chosen) == total:
        return True
    return disj([conj([eq(n, v) for n, v in zip(names, t, strict=True)]) for t in chosen])


# ------------------------------------------------------------------- edges
def _edge(
    label: str, guard: Sequence[Json], branches: Sequence[tuple[Fraction, dict[str, int]]]
) -> Json:
    return {
        "location": LOCATION,
        "action": label,
        "guard": {"exp": conj(list(guard))},
        "destinations": [
            {
                "location": LOCATION,
                "probability": {"exp": number(p)},
                "assignments": [{"ref": n, "value": v} for n, v in update.items()],
            }
            for p, update in branches
        ],
    }


def _automaton(name: str, edges: list[Json]) -> Json:
    return {
        "name": name,
        "locations": [{"name": LOCATION}],
        "initial-locations": [LOCATION],
        "edges": edges,
    }


def automata(view: View, plan: Plan) -> list[Json]:
    """One automaton per factor (factored) or one enumerating the joint model (flat)."""
    model = view.model
    fvars = factor_vars(plan)
    live = [eq(START, 1)] if plan.start else []
    out: list[Json] = []
    if plan.layout == "factored":
        for i, (f, var) in enumerate(zip(model.factors, fvars, strict=True)):
            edges = []
            if plan.start and f.d is not None:
                update = {START: 1} if i == 0 else {}
                branches = [(p, {var.name: v, **update}) for v, p in enumerate(f.d) if p != 0]
                edges.append(_edge(START, [eq(START, 0)], branches))
            for index, action in enumerate(model.actions()):
                digit = model.action_digit(f, action)
                for value in range(f.size):
                    column = f.column(value, digit)
                    branches = [(p, {var.name: nxt}) for nxt, p in enumerate(column) if p != 0]
                    edges.append(
                        _edge(view.action_names[index], [*live, eq(var.name, value)], branches)
                    )
            out.append(_automaton(f"m_{var.name}", edges))
        return out
    edges = []
    if plan.start:
        branches = [
            (p, {START: 1, **{v.name: d for v, d in zip(fvars, s, strict=True)}})
            for s, p in sorted((model.initial() or {}).items())
        ]
        edges.append(_edge(START, [eq(START, 0)], branches))
    for state in model.states():
        guard = [*live, *(eq(v.name, d) for v, d in zip(fvars, state, strict=True))]
        for index, action in enumerate(model.actions()):
            branches = [
                (p, {v.name: d for v, d in zip(fvars, nxt, strict=True)})
                for nxt, p in sorted(model.transition(state, action).items())
            ]
            edges.append(_edge(view.action_names[index], guard, branches))
    out.append(_automaton("model", edges))
    return out


def system(names: Sequence[str], labels: Sequence[str]) -> Json:
    """Every automaton takes part in every action (the product of the factors)."""
    return {
        "elements": [{"automaton": name} for name in names],
        "syncs": [{"synchronise": [label] * len(names), "result": label} for label in labels],
    }


def _initial_values(model: ExactModel, plan: Plan) -> State | None:
    if plan.init == "values":
        return model.initial_state()
    if plan.init == "start":
        return tuple(0 for _ in model.factors)
    return None


def variables(view: View, plan: Plan) -> list[Json]:
    init = _initial_values(view.model, plan)
    out = []
    fvars = factor_vars(plan)
    for var in plan.variables:
        item: dict[str, Any] = {"name": var.name, "type": bounded(var.size)}
        if var.kind == "start":
            item["initial-value"] = 0
        elif init is not None:
            item["initial-value"] = init[fvars.index(var)]
        out.append(item)
    return out


def restrict_initial(view: View, plan: Plan) -> Json | None:
    if plan.init != "endinit":
        return None
    parts = []
    for f, var in zip(view.model.factors, factor_vars(plan), strict=True):
        if f.d is not None:
            support = [(i,) for i, p in enumerate(f.d) if p != 0]
            parts.append(states_expr([var.name], support, f.size))
    return {"exp": conj(parts)}


# ------------------------------------------------------------- properties
def properties(view: View, plan: Plan) -> list[dict[str, Any]]:
    """Reachability of each modality's preferred observation (as for ``prism.export``)."""
    model = view.model
    fvars = factor_vars(plan)
    position = {f.name: i for i, f in enumerate(model.factors)}
    bound = plan.horizon + (1 if plan.start else 0) if plan.horizon else None
    out = []
    for m in model.modalities:
        best = m.preferred
        if best is None:
            continue
        names = [fvars[position[d]].name for d in m.depends_on]
        total = 1
        for d in m.depends_on:
            total *= model.factors[position[d]].size
        tuples = [
            tuple(model.digits(m, s)) for s in model.states() if best in model.most_likely(m, s)
        ]
        goal = states_expr(names, tuples, total)
        if plan.start:
            goal = conj([eq(START, 1), goal])
        base = identifier(m.name)
        reach: dict[str, Any] = {"op": "U", "left": True, "right": goal}
        out.append(_property(f"pref_{base}", reach, f"eventually {m.name} = {best} most likely"))
        if bound is not None:
            bounded_reach = {**reach, "step-bounds": {"upper": bound}}
            text = f"within {plan.horizon} steps, {m.name} = {best} most likely"
            out.append(_property(f"pref_{base}_bounded", bounded_reach, text))
    return out


def _property(name: str, path: Json, about: str) -> dict[str, Any]:
    return {
        "name": name,
        "expression": {
            "op": "filter",
            "fun": "max",
            "states": {"op": "initial"},
            "values": {"op": "Pmax", "exp": path},
        },
        "comment": f"maximal probability: {about}",
    }


# ------------------------------------------------------------------ export
def build(
    model: ExactModel,
    *,
    model_type: str = "auto",
    layout: str = "factored",
    max_states: int = 4096,
    describe: dict[str, Any] | None = None,
) -> JaniExport:
    if model_type not in MODEL_TYPES:
        raise JaniError(f"model_type must be one of {', '.join(MODEL_TYPES)} (JANI 1 has no pomdp)")
    try:
        view = make_view(model, layout, max_states)
        plan, prism_loss = make_plan(view, model_type)
    except (PrismError, ValueError) as exc:
        raise JaniError(str(exc)) from exc
    loss = [
        LossItem(
            "LOSS-JANI-INITIAL-SUPPORT",
            LossSeverity.WARN,
            "a factor has no prior D: restrict-initial lists every state of the support",
        )
        for item in prism_loss
        if item.code == "LOSS-PRISM-INITIAL-SUPPORT"
    ]
    autos = automata(view, plan)
    labels = ([START] if plan.start else []) + view.action_names
    items = properties(view, plan)
    document: dict[str, Any] = {
        "jani-version": JANI_VERSION,
        "name": model.name,
        "metadata": {"description": f"{model.name}: exported by GNN-Connector jani.model"},
        "type": plan.model_type,
        "features": [],
        "actions": [{"name": label} for label in labels],
        "variables": variables(view, plan),
        "properties": items,
        "automata": autos,
        "system": system([a["name"] for a in autos], labels),
    }
    initial = restrict_initial(view, plan)
    if initial is not None:
        document["restrict-initial"] = initial
    document[MAP_KEY] = {
        "schema": MAP_SCHEMA,
        **(describe or {}),
        "graph_id": model.graph_id,
        "model_type": plan.model_type,
        "layout": plan.layout,
        "start": START if plan.start else None,
        "init": plan.init,
        "variables": [
            {"name": v.name, "kind": v.kind, "ref": v.ref, "size": v.size} for v in plan.variables
        ],
        "actions": {
            name: list(view.original.actions()[i]) for i, name in enumerate(view.action_names)
        },
        "horizon": plan.horizon,
        "model": model.to_dict(),
    }
    if layout == "flat":
        loss.extend(view.model.loss)
    return JaniExport(document, plan, view, items, loss)


def plan_from_map(data: dict[str, Any]) -> tuple[View, Plan]:
    """The view and plan a map describes (ValueError when it does not fit)."""
    if data.get("schema") != MAP_SCHEMA:
        raise ValueError("not a gnn-connector JANI map")
    model = ExactModel.from_dict(data["model"])
    layout = str(data.get("layout") or "factored")
    view = make_view(model, layout, max(model.n_states, 1))
    plan = Plan(
        str(data["model_type"]),
        layout,
        [
            Var(str(v["name"]), int(v["size"]), str(v["kind"]), v.get("ref"))
            for v in data.get("variables") or []
        ],
        bool(data.get("start")),
        str(data.get("init") or "values"),
        {m.name: "labels" for m in model.modalities},
        data.get("horizon"),
    )
    if plan.model_type not in ("dtmc", "mdp"):
        raise ValueError(f"unsupported model type {plan.model_type!r}")
    if list(data.get("actions") or {}) != view.action_names:
        raise ValueError("the map's action labels do not match its model")
    return view, plan
