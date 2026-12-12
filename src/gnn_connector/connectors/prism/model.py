"""The PRISM model, properties and header map of an exact CIR model.

Syntax used (verified against the PRISM 4.11 manual shipped in the pinned
release and against PRISM 4.11 itself; see ``docs/audits/prism.export.md``):
model type keywords ``dtmc``/``mdp``/``pomdp``; ``module ... endmodule`` with
bounded integer variables ``x : [0..n] init k;``; guarded commands
``[a] g -> p1:(x'=v)&(y'=w) + ...;`` synchronizing on shared labels;
``init ... endinit``; ``label "l" = e;``; ``rewards "r" g : v; endrewards``;
``observables x, y endobservables`` and ``observable "o" = e;``; properties
``P=?``/``Pmax=?`` with ``F`` and ``F<=k``, ``R{"r"}=?``/``R{"r"}max=? [ C<=k ]``
and ``filter(printall, ...)``.

Layouts
    ``factored`` (default): one PRISM variable per hidden-state factor. A DTMC
    or MDP is one module per factor, the modules synchronizing on every joint
    action label, which is the product ``prod_f B_f`` the factor service
    defines. ``flat``: one variable ``state`` over the joint index of
    :func:`cir.factor.flatten` (``LOSS-FACTOR-FLATTENED``).

Model types
    ``dtmc`` (no actions), ``mdp`` (one label per joint action), ``pomdp``.
    In a DTMC or MDP the observation model is not part of the dynamics:
    ``A`` becomes labels (``obs_<m>_<k>``: the observation is possible) and the
    preference reward (``LOSS-PRISM-OBSERVATIONS``). A POMDP keeps ``A``: a
    modality whose observations are a function of the state becomes an
    ``observable`` expression; any other modality is an observation variable
    sampled jointly with the next state (``LOSS-PRISM-OBS-AUGMENTED``), one
    module enumerating the joint transitions.

Initial states
    Point-mass priors become ``init`` values. A distributed ``D`` (or, in a
    POMDP, a random first observation) adds a start state: variable ``start``
    and a ``[start]`` command drawing the first state, so properties count one
    extra step (``LOSS-PRISM-START-STATE``). Without ``D`` for some factor,
    ``init ... endinit`` lists the support (``LOSS-PRISM-INITIAL-SUPPORT``).

Preferences
    ``C`` becomes the reward structure ``"preference"``: in each state the
    expected ``C_m - min C_m`` under ``A_m``, summed over modalities. PRISM
    refuses negative rewards for these properties; log-preferences are defined
    up to an additive constant per modality, and the offsets are recorded
    (``LOSS-PRISM-PREFERENCE-SHIFTED``).

The header map (``// gnn-connector-map: {json}``) carries the exact model and
the layout, so ``validate_target`` can recompute the transition matrix PRISM
must build and map PRISM states back to CIR node ids.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

from gnn_connector.cir.lts import identifier
from gnn_connector.connectors.formal import views
from gnn_connector.connectors.formal.exact import (
    ExactError,
    ExactModality,
    ExactModel,
    State,
)
from gnn_connector.connectors.formal.views import LAYOUTS, View
from gnn_connector.core.loss import LossItem, LossSeverity
from gnn_connector.core.rational import rational_string

MAP_PREFIX = "// gnn-connector-map: "
MAP_SCHEMA = "gnn-connector/prism-map/v1"
MODEL_TYPES = ("auto", "dtmc", "mdp", "pomdp")
DEFAULT_MAX_BRANCHES = 200_000
START = "start"
# Reserved words of the PRISM 4.11 grammar (model and property languages).
KEYWORDS = frozenset(
    {
        "A",
        "bool",
        "clock",
        "const",
        "ctdmc",
        "ctmc",
        "C",
        "double",
        "dtmc",
        "E",
        "endinit",
        "endinvariant",
        "endmodule",
        "endobservables",
        "endplayer",
        "endrewards",
        "endsystem",
        "false",
        "formula",
        "filter",
        "func",
        "F",
        "global",
        "G",
        "init",
        "invariant",
        "I",
        "int",
        "label",
        "max",
        "mdp",
        "min",
        "module",
        "nondeterministic",
        "observable",
        "observables",
        "of",
        "Pmax",
        "Pmin",
        "P",
        "pomdp",
        "popta",
        "probabilistic",
        "prob",
        "pta",
        "rate",
        "rewards",
        "Rmax",
        "Rmin",
        "R",
        "S",
        "stochastic",
        "system",
        "true",
        "U",
        "W",
        "X",
    }
)

Expected = dict[tuple[tuple[int, ...], str | None], dict[tuple[int, ...], Fraction]]


class PrismError(ValueError):
    """The model cannot be written as asked (an unsupported combination)."""


@dataclass(frozen=True)
class Var:
    name: str
    size: int
    kind: str  # start | factor | state | observation
    ref: str | None = None  # factor or modality name


@dataclass
class Plan:
    model_type: str
    layout: str
    variables: list[Var]
    start: bool
    init: str  # values | start | endinit
    observations: dict[str, str]  # modality -> augmented | observable | labels
    horizon: int | None


@dataclass
class PrismExport:
    text: str
    props: str
    properties: list[dict[str, Any]]
    plan: Plan
    view: View
    header: dict[str, Any]
    loss: list[LossItem] = field(default_factory=list)
    size: dict[str, int] = field(default_factory=dict)  # reachable states and choices


# ---------------------------------------------------------------- naming
def prism_identifier(text: str, taken: set[str]) -> str:
    """An identifier-safe, non-reserved, unused PRISM name for ``text``."""
    base = identifier(text)
    if base in KEYWORDS or (base.startswith("_") and base[1:] in KEYWORDS):
        base = "v_" + base.lstrip("_")
    name, index = base, 1
    while name in taken or name in KEYWORDS:
        index += 1
        name = f"{base}_{index}"
    taken.add(name)
    return name


def number(value: Fraction) -> str:
    """A PRISM numeric literal for an exact rational (``19/20``, ``1``)."""
    return rational_string(Fraction(value))


def make_view(model: ExactModel, layout: str, max_states: int) -> View:
    """The view PRISM sees, with PRISM-safe action labels."""
    return views.make_view(model, layout, max_states, prism_identifier)


# ----------------------------------------------------------------- plan
def make_plan(view: View, model_type: str) -> tuple[Plan, list[LossItem]]:
    model = view.model
    loss: list[LossItem] = []
    if model_type == "auto":
        model_type = "mdp" if model.controlled else "dtmc"
    if model_type == "dtmc" and model.controlled:
        raise PrismError("a model with actions cannot be a dtmc; use mdp or pomdp")
    if model_type == "pomdp":
        if not model.modalities:
            raise PrismError("a pomdp needs at least one observation modality (A)")
        if model.initial() is None:
            raise PrismError("a pomdp needs a prior D for every factor")
    taken: set[str] = set()
    variables: list[Var] = []
    observations: dict[str, str] = {}
    for m in model.modalities:
        if model_type != "pomdp":
            observations[m.name] = "labels"
        elif all(len(_row_support(model, m, s)) == 1 for s in model.states()):
            observations[m.name] = "observable"
        else:
            observations[m.name] = "augmented"
    initial = model.initial()
    start = False
    init = "values"
    if initial is None:
        init = "endinit"
        loss.append(
            LossItem(
                "LOSS-PRISM-INITIAL-SUPPORT",
                LossSeverity.WARN,
                "a factor has no prior D: every state of the support is initial "
                "(init ... endinit); PRISM reports values per initial state",
            )
        )
    elif len(initial) > 1 or any(
        kind == "augmented" and any(len(_row_support(model, m, s)) > 1 for s in initial)
        for m, kind in ((m, observations[m.name]) for m in model.modalities)
    ):
        start = True
        init = "start"
    if start:
        taken.add(START)
        variables.append(Var(START, 2, "start"))
    for f in model.factors:
        kind = "state" if view.layout == "flat" else "factor"
        variables.append(Var(prism_identifier(f.name, taken), f.size, kind, f.name))
    for m in model.modalities:
        if observations[m.name] == "augmented":
            variables.append(Var(prism_identifier(m.name, taken), m.size, "observation", m.name))
    horizon = model.horizon
    return Plan(model_type, view.layout, variables, start, init, observations, horizon), loss


def _row_support(model: ExactModel, m: ExactModality, state: State) -> list[int]:
    digits = model.digits(m, state)
    return [k for k in range(m.size) if m.likelihood(k, digits) != 0]


def factor_vars(plan: Plan) -> list[Var]:
    return [v for v in plan.variables if v.kind in ("factor", "state")]


def obs_vars(plan: Plan) -> list[Var]:
    return [v for v in plan.variables if v.kind == "observation"]


# ------------------------------------------------------------ semantics
def augmented(model: ExactModel, plan: Plan, state: State) -> dict[tuple[int, ...], Fraction]:
    """The distribution of the augmented observation variables in ``state``."""
    out: dict[tuple[int, ...], Fraction] = {(): Fraction(1)}
    for m in model.modalities:
        if plan.observations.get(m.name) != "augmented":
            continue
        digits = model.digits(m, state)
        row = [(k, m.likelihood(k, digits)) for k in range(m.size)]
        out = {(*key, k): p * q for key, p in out.items() for k, q in row if q != 0}
    return out


def expected(
    view: View, plan: Plan, max_branches: int = DEFAULT_MAX_BRANCHES
) -> tuple[list[tuple[int, ...]], Expected]:
    """Initial PRISM states and every reachable row PRISM must build, exactly.

    A PRISM state is the tuple of ``plan.variables`` values. DTMC rows have no
    action label (key ``None``).
    """
    model = view.model
    dtmc = plan.model_type == "dtmc"
    n_obs = len(obs_vars(plan))

    def key(prefix: Sequence[int], state: State, obs: Sequence[int]) -> tuple[int, ...]:
        return (*prefix, *state, *obs)

    live = (1,) if plan.start else ()
    rows: Expected = {}
    initial: list[tuple[int, ...]] = []
    frontier: list[tuple[State, tuple[int, ...]]] = []
    if plan.start:
        start = key((0,), tuple(0 for _ in model.factors), (0,) * n_obs)
        initial.append(start)
        first: dict[tuple[int, ...], Fraction] = {}
        for state, p in (model.initial() or {}).items():
            for obs, q in augmented(model, plan, state).items():
                first[key(live, state, obs)] = p * q
        rows[(start, None if dtmc else START)] = first
        frontier = [(s[1 : 1 + len(model.factors)], s[1 + len(model.factors) :]) for s in first]
    else:
        prior = model.initial()
        states = list(prior) if prior is not None else _support_states(model)
        for state in sorted(states):
            for obs in augmented(model, plan, state):  # one point mass when not augmented
                initial.append(key(live, state, obs))
                frontier.append((state, obs))
    seen = {(s, o) for s, o in frontier}
    count = 0
    while frontier:
        state, obs = frontier.pop()
        source = key(live, state, obs)
        for index, action in enumerate(model.actions()):
            label = None if dtmc else view.action_names[index]
            row: dict[tuple[int, ...], Fraction] = {}
            for nxt, p in model.transition(state, action).items():
                for new_obs, q in augmented(model, plan, nxt).items():
                    row[key(live, nxt, new_obs)] = p * q
                    if (nxt, new_obs) not in seen:
                        seen.add((nxt, new_obs))
                        frontier.append((nxt, new_obs))
            count += len(row)
            if count > max_branches:
                raise ExactError(
                    f"more than {max_branches} transitions",
                    "unsupported",
                    [_branch_loss(max_branches)],
                )
            rows[(source, label)] = row
    return sorted(initial), rows


def _support_states(model: ExactModel) -> list[State]:
    supports = [
        [i for i, p in enumerate(f.d) if p != 0] if f.d is not None else list(range(f.size))
        for f in model.factors
    ]
    out: list[State] = [()]
    for values in supports:
        out = [(*prefix, v) for prefix in out for v in values]
    return out


def _branch_loss(cap: int) -> LossItem:
    return LossItem(
        "LOSS-PRISM-SIZE-CAP",
        LossSeverity.ERROR,
        f"the PRISM model would have more than {cap} transitions (max_branches)",
    )


# -------------------------------------------------------------- printing
def _guard(parts: Iterable[str]) -> str:
    text = " & ".join(parts)
    return text or "true"


def _update(assignments: Sequence[tuple[str, int]]) -> str:
    return "&".join(f"({name}'={value})" for name, value in assignments) or "true"


def _distribution(branches: Sequence[tuple[Fraction, Sequence[tuple[str, int]]]]) -> str:
    return " + ".join(f"{number(p)}:{_update(update)}" for p, update in branches)


def _states_expr(names: Sequence[str], tuples: Iterable[tuple[int, ...]], total: int) -> str:
    """A disjunction of conjunctions over ``names`` (``true``/``false`` at the extremes)."""
    chosen = sorted(set(tuples))
    if not chosen:
        return "false"
    if len(chosen) == total:
        return "true"
    terms = [" & ".join(f"{n}={v}" for n, v in zip(names, t, strict=True)) for t in chosen]
    return " | ".join(f"({t})" if len(names) > 1 else t for t in terms)


def render(view: View, plan: Plan, max_branches: int) -> tuple[str, list[str]]:
    """The model text (without header) and its label names."""
    model = view.model
    fvars = factor_vars(plan)
    ovars = obs_vars(plan)
    live = [f"{START}=1"] if plan.start else []
    lines = [plan.model_type, ""]
    if plan.model_type == "pomdp":
        visible = ([START] if plan.start else []) + [v.name for v in ovars]
        if visible:
            lines += [f"observables {', '.join(visible)} endobservables", ""]
        for m in model.modalities:
            if plan.observations[m.name] == "observable":
                lines.append(
                    f'observable "{_obs_name(m, plan)}" = {_function_expr(model, m, fvars)};'
                )
        if any(kind == "observable" for kind in plan.observations.values()):
            lines.append("")
    if plan.init == "endinit":
        parts = []
        for f, var in zip(model.factors, fvars, strict=True):
            if f.d is not None:
                support = [(i,) for i, p in enumerate(f.d) if p != 0]
                parts.append(f"({_states_expr([var.name], support, f.size)})")
        lines += [f"init {_guard(parts)} endinit", ""]
    single = plan.model_type == "pomdp" or plan.layout == "flat"
    if single:
        lines += _single_module(view, plan, max_branches)
    else:
        lines += _factor_modules(view, plan)
    label_names, label_lines = _labels(view, plan)
    lines += label_lines
    lines += _rewards(model, plan, fvars, live)
    return "\n".join(lines).rstrip() + "\n", label_names


def _decl(var: Var, init: int | None) -> str:
    suffix = f" init {init}" if init is not None else ""
    return f"  {var.name} : [0..{var.size - 1}]{suffix};"


def _init_values(model: ExactModel, plan: Plan) -> State | None:
    if plan.init == "values":
        return model.initial_state()
    if plan.init == "start":
        return tuple(0 for _ in model.factors)
    return None


def _factor_modules(view: View, plan: Plan) -> list[str]:
    model = view.model
    fvars = factor_vars(plan)
    init = _init_values(model, plan)
    live = [f"{START}=1"] if plan.start else []
    lines: list[str] = []
    if plan.start:
        lines += [
            "module init_phase",
            f"  {START} : [0..1] init 0;",
            f"  [{START}] {START}=0 -> ({START}'=1);",
            "endmodule",
            "",
        ]
    taken: set[str] = {v.name for v in plan.variables}
    for i, (f, var) in enumerate(zip(model.factors, fvars, strict=True)):
        lines.append(f"module {prism_identifier('m_' + var.name, taken)}")
        lines.append(_decl(var, init[i] if init is not None else None))
        if plan.start and f.d is not None:
            dist = [(p, [(var.name, v)]) for v, p in enumerate(f.d) if p != 0]
            lines.append(f"  [{START}] {START}=0 -> {_distribution(dist)};")
        for index, action in enumerate(model.actions()):
            label = view.action_names[index]
            digit = model.action_digit(f, action)
            for value in range(f.size):
                column = f.column(value, digit)
                dist = [(p, [(var.name, nxt)]) for nxt, p in enumerate(column) if p != 0]
                guard = _guard([*live, f"{var.name}={value}"])
                lines.append(f"  [{label}] {guard} -> {_distribution(dist)};")
        lines += ["endmodule", ""]
    return lines


def _single_module(view: View, plan: Plan, max_branches: int) -> list[str]:
    model = view.model
    fvars = factor_vars(plan)
    ovars = obs_vars(plan)
    init = _init_values(model, plan)
    live = [f"{START}=1"] if plan.start else []
    lines = ["module model"]
    if plan.start:
        lines.append(f"  {START} : [0..1] init 0;")
    for i, var in enumerate(fvars):
        lines.append(_decl(var, init[i] if init is not None else None))
    obs_init: tuple[int, ...] | None = None
    if ovars:
        obs_init = (0,) * len(ovars)
        if not plan.start and init is not None:
            obs_init = next(iter(augmented(model, plan, init)))
    for j, var in enumerate(ovars):
        lines.append(_decl(var, obs_init[j] if obs_init is not None else None))

    def update(state: State, obs: tuple[int, ...]) -> list[tuple[str, int]]:
        pairs = [(v.name, d) for v, d in zip(fvars, state, strict=True)]
        return pairs + [(v.name, d) for v, d in zip(ovars, obs, strict=True)]

    count = 0
    if plan.start:
        branches = [
            (p * q, [(START, 1), *update(s, o)])
            for s, p in sorted((model.initial() or {}).items())
            for o, q in sorted(augmented(model, plan, s).items())
        ]
        lines.append(f"  [{START}] {START}=0 -> {_distribution(branches)};")
    for state in model.states():
        guard = _guard([*live, *(f"{v.name}={d}" for v, d in zip(fvars, state, strict=True))])
        for index, action in enumerate(model.actions()):
            branches = [
                (p * q, update(nxt, o))
                for nxt, p in sorted(model.transition(state, action).items())
                for o, q in sorted(augmented(model, plan, nxt).items())
            ]
            count += len(branches)
            if count > max_branches:
                raise ExactError(
                    f"more than {max_branches} transitions",
                    "unsupported",
                    [_branch_loss(max_branches)],
                )
            lines.append(f"  [{view.action_names[index]}] {guard} -> {_distribution(branches)};")
    lines += ["endmodule", ""]
    return lines


def _obs_name(m: ExactModality, plan: Plan) -> str:
    return identifier(m.name)


def _function_expr(model: ExactModel, m: ExactModality, fvars: Sequence[Var]) -> str:
    """The (deterministic) observation of ``m`` as a nested conditional over its factors."""
    position = {f.name: i for i, f in enumerate(model.factors)}
    names = [fvars[position[dep]].name for dep in m.depends_on]
    cases: dict[tuple[int, ...], int] = {}
    for state in model.states():
        digits = tuple(model.digits(m, state))
        cases[digits] = next(k for k in range(m.size) if m.likelihood(k, list(digits)) != 0)
    items = sorted(cases.items())
    text = str(items[-1][1])
    for digits, value in reversed(items[:-1]):
        cond = " & ".join(f"{n}={d}" for n, d in zip(names, digits, strict=True))
        text = f"({cond} ? {value} : {text})"
    return text


def _labels(view: View, plan: Plan) -> tuple[list[str], list[str]]:
    model = view.model
    fvars = factor_vars(plan)
    position = {f.name: i for i, f in enumerate(model.factors)}
    live = [f"{START}=1"] if plan.start else []
    names: list[str] = []
    lines: list[str] = []

    def emit(name: str, expr: str) -> None:
        names.append(name)
        body = expr if not live or expr == "false" else _guard([*live, f"({expr})"])
        lines.append(f'label "{name}" = {body};')

    for m in model.modalities:
        base = identifier(m.name)
        kind = plan.observations[m.name]
        dep_vars = [fvars[position[d]].name for d in m.depends_on]
        dep_total = 1
        for d in m.depends_on:
            dep_total *= model.factors[position[d]].size
        var = next((v.name for v in obs_vars(plan) if v.ref == m.name), None)
        for k in range(m.size):
            if kind == "augmented" and var is not None:
                expr = f"{var}={k}"
            else:
                tuples = {
                    tuple(model.digits(m, s))
                    for s in model.states()
                    if m.likelihood(k, model.digits(m, s)) != 0
                }
                expr = _states_expr(dep_vars, tuples, dep_total)
            emit(f"obs_{base}_{k}", expr)
        best = m.preferred
        if best is None:
            continue
        if kind == "augmented" and var is not None:
            expr = f"{var}={best}"
        else:
            tuples = {
                tuple(model.digits(m, s)) for s in model.states() if best in model.most_likely(m, s)
            }
            expr = _states_expr(dep_vars, tuples, dep_total)
        emit(f"pref_{base}", expr)
    if lines:
        lines.append("")
    return names, lines


def _rewards(model: ExactModel, plan: Plan, fvars: Sequence[Var], live: list[str]) -> list[str]:
    if not any(m.c is not None for m in model.modalities):
        return []
    lines = ['rewards "preference"']
    for state in model.states():
        value = model.expected_preference(state)
        if value != 0:
            guard = _guard([*live, *(f"{v.name}={d}" for v, d in zip(fvars, state, strict=True))])
            lines.append(f"  {guard} : {number(value)};")
    lines += ["endrewards", ""]
    return lines


# ------------------------------------------------------------ properties
def properties(view: View, plan: Plan) -> list[dict[str, Any]]:
    """Reachability and reward queries per preferred observation (preference order)."""
    model = view.model
    out: list[dict[str, Any]] = []
    opt = {"dtmc": "", "mdp": "max", "pomdp": "max"}[plan.model_type]
    bound = plan.horizon + (1 if plan.start else 0) if plan.horizon else None
    for m in model.modalities:
        if m.preferred is None:
            continue
        goal = f"pref_{identifier(m.name)}"
        what = f"observing the preferred value {m.preferred} of {m.name}"
        out.append(
            {
                "text": f'P{opt}=? [ F "{goal}" ]',
                "goal": goal,
                "kind": "reachability",
                "about": f"probability of eventually {what} as its most likely outcome",
            }
        )
        if bound is not None and plan.model_type != "pomdp":
            out.append(
                {
                    "text": f'P{opt}=? [ F<={bound} "{goal}" ]',
                    "goal": goal,
                    "kind": "bounded-reachability",
                    "about": f"the same within the horizon ({plan.horizon} steps)",
                }
            )
    # PRISM 4.11 checks only unbounded reachability (P, R [ F ]) on POMDPs.
    rewards = any(m.c is not None for m in model.modalities)
    if bound is not None and rewards and plan.model_type != "pomdp":
        out.append(
            {
                "text": f'R{{"preference"}}{opt}=? [ C<={bound} ]',
                "goal": None,
                "kind": "cumulative-reward",
                "about": f"expected cumulative shifted preference over {plan.horizon} steps",
            }
        )
    return out


def props_text(items: Sequence[dict[str, Any]], header: Sequence[str]) -> str:
    lines = [*header, ""]
    for item in items:
        lines += [f"// {item['about']}", f"{item['text']};", ""]
    return "\n".join(lines).rstrip() + "\n"


# ---------------------------------------------------------------- export
def build(
    model: ExactModel,
    *,
    model_type: str = "auto",
    layout: str = "factored",
    max_states: int = 4096,
    max_branches: int = DEFAULT_MAX_BRANCHES,
    describe: Callable[[], dict[str, Any]] | None = None,
) -> PrismExport:
    """The PRISM model and properties of ``model`` (PrismError / ExactError when it cannot)."""
    if model_type not in MODEL_TYPES:
        raise PrismError(f"model_type must be one of {', '.join(MODEL_TYPES)}")
    if layout not in LAYOUTS:
        raise PrismError(f"layout must be one of {', '.join(LAYOUTS)}")
    view = make_view(model, layout, max_states)
    plan, loss = make_plan(view, model_type)
    body, _ = render(view, plan, max_branches)
    _, rows = expected(view, plan, max_branches)  # the size PRISM will build, capped
    items = properties(view, plan)
    header = {
        "schema": MAP_SCHEMA,
        **(describe() if describe else {}),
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
        "observations": plan.observations,
        "horizon": plan.horizon,
        "properties": [i["text"] for i in items],
        "initial_belief": model.initial_belief() if plan.start else None,
        "model": model.to_dict(),
    }
    comment = [
        f"// {model.name}: exported by GNN-Connector prism.export",
        f"// CIR graph {model.graph_id}",
        f"// {plan.model_type}, {plan.layout} layout; probabilities are exact rationals "
        f"({model.rational.policy.value} policy)",
    ]
    text = "\n".join([*comment, MAP_PREFIX + json.dumps(header, sort_keys=True), "", body])
    props = props_text(items, [f"// Properties of {model.name} (GNN-Connector prism.export)"])
    loss += list(view.model.loss) if layout == "flat" else []
    size = {"states": len({src for src, _ in rows}), "choices": len(rows)}
    return PrismExport(text, props, items, plan, view, header, loss, size)


def read_header(text: str) -> dict[str, Any] | None:
    """The header map of an exported model (None when absent or unreadable)."""
    for line in text.splitlines()[:20]:
        if line.startswith(MAP_PREFIX):
            try:
                data = json.loads(line[len(MAP_PREFIX) :])
            except ValueError:
                return None
            return data if isinstance(data, dict) and data.get("schema") == MAP_SCHEMA else None
    return None


def plan_from_header(header: dict[str, Any]) -> tuple[View, Plan]:
    """Rebuild the view and plan a header describes (ValueError when it does not fit)."""
    model = ExactModel.from_dict(header["model"])
    layout = str(header.get("layout") or "factored")
    if layout not in LAYOUTS:
        raise ValueError(f"unknown layout {layout!r}")
    view = make_view(model, layout, max(model.n_states, 1))
    variables = [
        Var(str(v["name"]), int(v["size"]), str(v["kind"]), v.get("ref"))
        for v in header.get("variables") or []
    ]
    plan = Plan(
        str(header["model_type"]),
        layout,
        variables,
        bool(header.get("start")),
        str(header.get("init") or "values"),
        {str(k): str(v) for k, v in (header.get("observations") or {}).items()},
        header.get("horizon"),
    )
    actions = header.get("actions") or {}
    if actions and list(actions) != view.action_names:
        raise ValueError("the header's action labels do not match its model")
    return view, plan
