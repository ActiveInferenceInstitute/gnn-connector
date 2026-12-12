"""A discrete GNN model as one RDDL document (domain, non-fluents, instance).

Every hidden-state factor is an enum type and a state fluent; every control
group an enum action fluent; every modality an enum observation fluent (a
POMDP). ``B``, ``A`` are ``switch`` statements over the current (``B``) or
next (``A``) state with a ``Discrete`` in each case, listing every value as
pyRDDLGym 2.7 requires; the state's default is the most probable value of
``D`` (RDDL's initial state is deterministic). ``C`` becomes the reward
``R(s) = sum_m E_{A_m(s)}[C_m]``; a fully observed model (every modality an
identity over one factor) is written as an MDP with ``R(s) = sum_m C_m(s)``,
which the importer reads back as ``C``.

Names follow pyRDDLGym's lexer (identifiers ``[A-Za-z]([A-Za-z0-9_-]*
[A-Za-z0-9])?``, enum values ``@...``); enum values are unique across types
(pyRDDLGym rejects a value two types share), so unlabeled values are
``@<type>_<i>``. Numbers are decimals without an exponent (the lexer has none).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from gnn_connector.cir.factor import FactoredModel, Modality
from gnn_connector.connectors.checkers import Mangler
from gnn_connector.connectors.rddl.syntax import AGGREGATIONS, RESERVED
from gnn_connector.core.loss import LossItem, LossSeverity

INDENT = "    "
GENERATED = frozenset({"model", "nf", "inst"})


@dataclass
class Written:
    text: str
    loss: list[LossItem] = field(default_factory=list)
    identifiers: dict[str, dict[str, Any]] = field(default_factory=dict)
    values: dict[str, dict[str, Any]] = field(default_factory=dict)
    observed: bool = False  # written as an MDP


def decimal(value: Any) -> str:
    """A number as RDDL writes it: ``[0-9]*.[0-9]+`` (with ``-`` for negatives)."""
    number = float(value)
    if number == 0:
        return "0.0"
    text = format(Decimal(repr(number)), "f")
    return text if "." in text else text + ".0"


def identity_over_one(model: FactoredModel, m: Modality) -> bool:
    if len(m.depends_on) != 1:
        return False
    size = next(f.size for f in model.factors if f.name == m.depends_on[0])
    return m.size == size and all(
        float(m.a[i][j]) == (1.0 if i == j else 0.0) for i in range(size) for j in range(size)
    )


def fully_observed(model: FactoredModel) -> bool:
    """Every modality an identity over one factor, and every factor observed so."""
    if not model.modalities or not all(identity_over_one(model, m) for m in model.modalities):
        return False
    return {m.depends_on[0] for m in model.modalities} == {f.name for f in model.factors}


def mode(values: Sequence[Any] | None) -> int:
    if values is None:
        return 0
    numbers = [float(v) for v in values]
    return numbers.index(max(numbers))


def render(
    model: FactoredModel,
    *,
    name: str,
    horizon: int,
    blocks: Sequence[str | None] = (None, None),
    discount: float,
    header: Sequence[str],
) -> Written:
    names = Mangler([*RESERVED, *AGGREGATIONS, *GENERATED])
    values = Mangler([*RESERVED, *AGGREGATIONS])
    loss: list[LossItem] = []
    domain = names.name("domain", name or "model", prefix="")
    observed = fully_observed(model)

    factor_ids, factor_types, factor_values = [], [], []
    for f in model.factors:
        factor_ids.append(names.name("fluent", f.name, role="state"))
        typ, members = _members(names, values, f.name, f.size, f.labels)
        factor_types.append(typ)
        factor_values.append(members)
    control_ids, control_types, control_values = [], [], []
    for g in model.controls:
        control_ids.append(names.name("fluent", g.name, role="action"))
        typ, members = _members(names, values, g.name, g.size, g.labels)
        control_types.append(typ)
        control_values.append(members)
    modal = [] if observed else list(model.modalities)
    obs_ids, obs_types, obs_values = [], [], []
    for m in modal:
        obs_ids.append(names.name("fluent", m.name, role="observ"))
        typ, members = _members(names, values, m.name, m.size, m.labels)
        obs_types.append(typ)
        obs_values.append(members)
    position = {f.name: i for i, f in enumerate(model.factors)}
    group = {g.name: i for i, g in enumerate(model.controls)}

    out = [f"// {line}" for line in header]
    out.append(f"domain {domain} {{")
    out.append(f"{INDENT}types {{")
    for typ, members in zip(
        [*factor_types, *control_types, *obs_types],
        [*factor_values, *control_values, *obs_values],
        strict=True,
    ):
        out.append(f"{INDENT * 2}{typ} : {{{', '.join('@' + v for v in members)}}};")
    out.append(f"{INDENT}}};")
    out.append(f"{INDENT}pvariables {{")
    for i, f in enumerate(model.factors):
        default = factor_values[i][mode(f.d)]
        out.append(
            f"{INDENT * 2}{factor_ids[i]} : {{ state-fluent, {factor_types[i]}, "
            f"default = @{default} }};"
        )
    for k, ident in enumerate(control_ids):
        out.append(
            f"{INDENT * 2}{ident} : {{ action-fluent, {control_types[k]}, "
            f"default = @{control_values[k][0]} }};"
        )
    for k, ident in enumerate(obs_ids):
        out.append(f"{INDENT * 2}{ident} : {{ observ-fluent, {obs_types[k]} }};")
    out.append(f"{INDENT}}};")
    out.append(f"{INDENT}cpfs {{")
    for i, f in enumerate(model.factors):
        driver = group.get(f.control) if f.control is not None else None

        def column(prev: int, action: int, i: int = i) -> str:
            probs = [model.factors[i].b[nxt][prev][action] for nxt in range(model.factors[i].size)]
            return _discrete(factor_types[i], factor_values[i], probs)

        if driver is None:
            body = _switch(
                factor_ids[i], factor_values[i], [column(prev, 0) for prev in range(f.size)], 2
            )
        else:
            body = _switch(
                factor_ids[i],
                factor_values[i],
                [
                    _switch(
                        control_ids[driver],
                        control_values[driver],
                        [column(prev, a) for a in range(f.n_actions)],
                        3,
                    )
                    for prev in range(f.size)
                ],
                2,
            )
        out.append(f"{INDENT * 2}{factor_ids[i]}' = {body};")
    for k, m in enumerate(modal):
        deps = [position[d] for d in m.depends_on]

        def leaf(digits: Sequence[int], k: int = k, m: Modality = m) -> str:
            probs = []
            for value in range(m.size):
                cell = m.a[value]
                for d in digits:
                    cell = cell[d]
                probs.append(cell)
            return _discrete(obs_types[k], obs_values[k], probs)

        body = _nested(
            [f"{factor_ids[d]}'" for d in deps],
            [factor_values[d] for d in deps],
            [model.factors[d].size for d in deps],
            leaf,
            2,
        )
        out.append(f"{INDENT * 2}{obs_ids[k]} = {body};")
    out.append(f"{INDENT}}};")
    terms = _reward_terms(model, observed, factor_ids, factor_values, position)
    out.append(f"{INDENT}reward = {' + '.join(terms) if terms else '0.0'};")
    out.append("}")
    out.append("")
    nf = names.name("block", blocks[0] or f"{domain}_nf", prefix="")
    inst = names.name("block", blocks[1] or f"{domain}_inst", prefix="")
    out.append(f"non-fluents {nf} {{")
    out.append(f"{INDENT}domain = {domain};")
    out.append("}")
    out.append("")
    out.append(f"instance {inst} {{")
    out.append(f"{INDENT}domain = {domain};")
    out.append(f"{INDENT}non-fluents = {nf};")
    out.append(f"{INDENT}max-nondef-actions = pos-inf;")
    out.append(f"{INDENT}horizon = {horizon};")
    out.append(f"{INDENT}discount = {decimal(discount)};")
    out.append("}")
    # loss
    spread = [f.name for f in model.factors if f.d is not None and max(map(float, f.d)) < 1.0]
    if spread:
        loss.append(
            LossItem(
                "LOSS-RDDL-INITIAL-BELIEF",
                LossSeverity.WARN,
                "RDDL's initial state is deterministic: the most probable value of D is the "
                f"default of {', '.join(spread)}",
                scope=",".join(spread),
                recoverable_via="sidecar",
            )
        )
    missing = [f.name for f in model.factors if f.d is None]
    if missing:
        loss.append(
            LossItem(
                "LOSS-RDDL-NO-PRIOR",
                LossSeverity.WARN,
                f"no D for {', '.join(missing)}: the first value is the initial state",
                scope=",".join(missing),
            )
        )
    if any(m.c is not None for m in model.modalities):
        loss.append(
            LossItem(
                "LOSS-RDDL-PREFERENCE-REWARD",
                LossSeverity.INFO,
                "C becomes the reward "
                + (
                    "R(s) = sum_m C_m(s) (fully observed)"
                    if observed
                    else "R(s) = sum_m E_A_m[C_m]"
                )
                + "; planners maximize expected reward, not expected free energy",
                recoverable_via="sidecar" if not observed else None,
            )
        )
    return Written(
        "\n".join(out) + "\n",
        loss,
        names.table(),
        values.table(),
        observed,
    )


def _members(
    names: Mangler, values: Mangler, owner: str, size: int, labels: Sequence[str] | None
) -> tuple[str, list[str]]:
    """The enum type of a factor, control group or modality, and its values (unique)."""
    typ = names.name("type", f"{owner}_t")
    space = f"value:{typ}"
    if labels is None:
        return typ, [values.name(space, f"{owner}_{i}", index=i) for i in range(size)]
    return typ, [values.name(space, str(label), index=i) for i, label in enumerate(labels)]


def _discrete(typ: str, members: Sequence[str], probs: Sequence[Any]) -> str:
    cases = ", ".join(f"@{v} : {decimal(p)}" for v, p in zip(members, probs, strict=True))
    return f"Discrete({typ}, {cases})"


def _switch(subject: str, members: Sequence[str], bodies: Sequence[str], depth: int) -> str:
    pad = INDENT * (depth + 1)
    cases = f",\n{pad}".join(f"case @{v} : {b}" for v, b in zip(members, bodies, strict=True))
    return f"switch ({subject}) {{\n{pad}{cases}\n{INDENT * depth}}}"


def _nested(
    subjects: Sequence[str],
    members: Sequence[Sequence[str]],
    sizes: Sequence[int],
    leaf: Any,
    depth: int,
    prefix: tuple[int, ...] = (),
) -> str:
    level = len(prefix)
    if level == len(subjects):
        return str(leaf(prefix))
    return _switch(
        subjects[level],
        members[level],
        [
            _nested(subjects, members, sizes, leaf, depth + 1, (*prefix, d))
            for d in range(sizes[level])
        ],
        depth,
    )


def _reward_terms(
    model: FactoredModel,
    observed: bool,
    factor_ids: Sequence[str],
    factor_values: Sequence[Sequence[str]],
    position: dict[str, int],
) -> list[str]:
    terms = []
    for m in model.modalities:
        if m.c is None:
            continue
        deps = [position[d] for d in m.depends_on]
        sizes = [model.factors[d].size for d in deps]

        def expected(digits: Sequence[int], m: Modality = m, c: Any = m.c) -> str:
            total = 0.0
            for value in range(m.size):
                cell = m.a[value]
                for d in digits:
                    cell = cell[d]
                total += float(cell) * float(c[value])
            return _signed(total)

        if observed:
            terms.append(
                "["
                + _switch(
                    factor_ids[deps[0]],
                    factor_values[deps[0]],
                    [_signed(float(m.c[v])) for v in range(m.size)],
                    2,
                )
                + "]"
            )
            continue
        terms.append(
            "["
            + _nested(
                [factor_ids[d] for d in deps],
                [factor_values[d] for d in deps],
                sizes,
                expected,
                2,
            )
            + "]"
        )
    return terms


def _signed(value: float) -> str:
    return decimal(value) if value >= 0 else f"-{decimal(-value)}"
