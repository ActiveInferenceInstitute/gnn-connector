"""Flat and factored discrete models, with explicit loss.

Some targets are flat (Cassandra ``.pomdp``, single-variable PRISM modules,
UAI), others factored (POMDPX, RDDL, SPM ``MDP.A{g}``/``B{f}``). This service
converts both ways and owns the mixed-radix index arithmetic exporters and
trace import share.

Conventions
    Joint indices are mixed-radix, row-major: the first factor is the most
    significant digit (numpy C order); :func:`ravel` and :func:`unravel`.
    Factors are the categorical hidden-state factors with a ``B`` tensor, in
    CIR variable order. A factor whose ``B`` has more than one action is
    controlled by a *control group*: the action variable wired into that ``B``
    (factors wired to the same variable share its action index), or the ``B``
    itself when nothing is wired. Modalities are the ``A`` tensors with their
    observation variable; ``A``'s trailing axes are the factors it is wired to,
    or all factors, in factor order.

Flatten (:func:`flatten`)
    ``B[s', s, a] = prod_f B_f[s'_f, s_f, a_g(f)]``, ``D[s] = prod_f D_f[s_f]``,
    one joint observation ``A[o, s] = prod_m A_m[o_m, s]`` and additive
    log-preferences ``C[o] = sum_m C_m[o_m]``. The state count is capped
    (refused above it with ``LOSS-FACTOR-STATE-CAP``); the result carries the
    factorization (sizes, labels, control groups, modality dependencies, ``C``
    offsets) and reports ``LOSS-FACTOR-FLATTENED`` (``info``, recoverable via
    ``metadata.factorization``).

Factor (:func:`factor`)
    Marginals recover each factor's tensors from a flat model; the product is
    then rebuilt and compared with the flat tensors, exactly for ``Fraction``
    values and within GC-FID-011 tolerances for floats. A flat model that is
    not exactly a product is refused. Without a recorded factorization,
    :func:`detect_factorization` tries every ordered factorization of the
    state count (finest first) with one shared control group and one modality.

Tensors are nested lists of numbers; ``int``, ``float`` and ``Fraction`` all
work, so exact pipelines (``core.rational``) stay exact. Marginals assume
column-stochastic ``B`` and ``A``.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

from gnn_connector.cir.builders import DiscreteModelSpec, build_discrete_model
from gnn_connector.cir.graph import CIRGraph, Edge, EdgeKind, Node, NodeKind, Origin, Role
from gnn_connector.cir.views import SelectionError, categorical_factors, select_factor
from gnn_connector.core.fidelity import DEFAULT_ATOL, DEFAULT_RTOL, close, nested_shape
from gnn_connector.core.loss import LossItem, LossSeverity

DEFAULT_MAX_STATES = 512
DEFAULT_MAX_OBSERVATIONS = 4096
FLATTENED = "LOSS-FACTOR-FLATTENED"
STATE_CAP = "LOSS-FACTOR-STATE-CAP"
PARTIAL = "LOSS-FACTOR-PARTIAL"
ORDER = "row-major: the first factor is the most significant digit"


class FactorError(ValueError):
    """The model cannot be flattened or factored as asked; ``loss`` says why when set."""

    def __init__(self, message: str, loss: LossItem | None = None) -> None:
        super().__init__(message)
        self.loss = loss


# ------------------------------------------------------------ mixed radix
def ravel(digits: Sequence[int], radices: Sequence[int]) -> int:
    """Joint index of ``digits`` (first digit most significant)."""
    if len(digits) != len(radices):
        raise ValueError(f"{len(digits)} digits for {len(radices)} radices")
    index = 0
    for digit, radix in zip(digits, radices, strict=True):
        if not 0 <= digit < radix:
            raise ValueError(f"digit {digit} out of range for radix {radix}")
        index = index * radix + digit
    return index


def unravel(index: int, radices: Sequence[int]) -> tuple[int, ...]:
    """Digits of joint ``index`` (inverse of :func:`ravel`)."""
    total = math.prod(radices)
    if not 0 <= index < total:
        raise ValueError(f"index {index} out of range for radices {list(radices)}")
    digits = []
    for radix in reversed(radices):
        index, digit = divmod(index, radix)
        digits.append(digit)
    return tuple(reversed(digits))


def joint(radices: Sequence[int]) -> Iterator[tuple[int, ...]]:
    """Every digit tuple in joint-index order."""
    return itertools.product(*(range(r) for r in radices))


def joint_label(parts: Sequence[str]) -> str:
    return "|".join(parts)


# --------------------------------------------------------------- structure
@dataclass(frozen=True)
class Factor:
    name: str
    size: int
    b: Any  # [n, n, k]
    b_name: str = "B"
    d: Any | None = None  # [n]
    d_name: str | None = None
    control: str | None = None  # control group name; None when k == 1
    labels: tuple[str, ...] | None = None

    @property
    def n_actions(self) -> int:
        return len(self.b[0][0])


@dataclass(frozen=True)
class ControlGroup:
    name: str
    size: int
    labels: tuple[str, ...] | None = None


@dataclass(frozen=True)
class Modality:
    name: str
    size: int
    a: Any  # [m, *sizes of depends_on]
    depends_on: tuple[str, ...]
    a_name: str = "A"
    c: Any | None = None  # [m]
    c_name: str | None = None
    labels: tuple[str, ...] | None = None


@dataclass(frozen=True)
class FactoredModel:
    factors: tuple[Factor, ...]
    controls: tuple[ControlGroup, ...] = ()
    modalities: tuple[Modality, ...] = ()
    notes: tuple[str, ...] = ()  # what gathering could not carry

    @property
    def state_radices(self) -> tuple[int, ...]:
        return tuple(f.size for f in self.factors)

    @property
    def action_radices(self) -> tuple[int, ...]:
        return tuple(g.size for g in self.controls)

    @property
    def n_states(self) -> int:
        return math.prod(self.state_radices)

    @property
    def n_actions(self) -> int:
        return math.prod(self.action_radices)

    def factor(self, name: str) -> Factor:
        return next(f for f in self.factors if f.name == name)

    def action_digit(self, factor: Factor, action: Sequence[int]) -> int:
        """The factor's own action index within a joint action (digits per control group)."""
        if factor.control is None:
            return 0
        return action[[g.name for g in self.controls].index(factor.control)]

    def state_labels(self) -> list[str]:
        return [
            joint_label([_label(f.labels, d) for f, d in zip(self.factors, digits, strict=True)])
            for digits in joint(self.state_radices)
        ]

    def action_labels(self) -> list[str]:
        if not self.controls:
            return ["noop"]
        return [
            joint_label([_label(g.labels, d) for g, d in zip(self.controls, digits, strict=True)])
            for digits in joint(self.action_radices)
        ]

    def factorization(self) -> dict[str, Any]:
        """The record :func:`factor` restores a flattened model from."""
        return {
            "order": ORDER,
            "states": [
                {
                    "name": f.name,
                    "size": f.size,
                    "labels": list(f.labels) if f.labels else None,
                    "b": f.b_name,
                    "d": f.d_name,
                    "control": f.control,
                }
                for f in self.factors
            ],
            "controls": [
                {"name": g.name, "size": g.size, "labels": list(g.labels) if g.labels else None}
                for g in self.controls
            ],
            "observations": [
                {
                    "name": m.name,
                    "size": m.size,
                    "labels": list(m.labels) if m.labels else None,
                    "a": m.a_name,
                    "depends_on": list(m.depends_on),
                    "c": m.c_name,
                    "c_offset": _plain(m.c[0]) if m.c is not None else None,
                }
                for m in self.modalities
            ],
        }


def _label(labels: Sequence[str] | None, index: int) -> str:
    return str(labels[index]) if labels else str(index)


def _plain(value: Any) -> Any:
    return float(value) if isinstance(value, Fraction) else value


def _labels(node: Node | None, size: int) -> tuple[str, ...] | None:
    labels = ((node.get("domain") or {}).get("labels") if node is not None else None) or []
    return tuple(str(x) for x in labels) if len(labels) == size else None


def _squeeze(values: Any) -> Any:
    while isinstance(values, list) and len(values) == 1 and isinstance(values[0], list):
        values = values[0]
    return values


def _linked(graph: CIRGraph, node_id: str, role: Role) -> list[Node]:
    ids = {e.target for e in graph.edges if e.source == node_id} | {
        e.source for e in graph.edges if e.target == node_id
    }
    return [n for n in graph.variables(role) if n.id in ids]


def _suffix(name: str) -> str:
    return name.split("_", 1)[1] if "_" in name else ""


def factored_model(graph: CIRGraph) -> FactoredModel:
    """The discrete factored structure of ``graph`` (FactorError when there is none)."""
    notes: list[str] = []
    factors: list[Factor] = []
    used: set[str] = set()
    groups: dict[str, ControlGroup] = {}
    for state in categorical_factors(graph):
        name = str(state.get("name"))
        try:
            _, b_node, d_node = select_factor(graph, name)
        except SelectionError:
            notes.append(f"factor {name}: no B tensor")
            continue
        if b_node.id in used:
            raise FactorError(f"factors share the B tensor {b_node.get('name')}")
        used.add(b_node.id)
        size = int(state.get("domain")["size"])
        b = b_node.get("values")
        if len(nested_shape(b)) == 2:
            b = [[[x] for x in row] for row in b]
        k = len(b[0][0])
        control = None
        if k > 1:
            actions = _linked(graph, b_node.id, Role.ACTION)
            control = str(actions[0].get("name")) if actions else str(b_node.get("name"))
            known = groups.get(control)
            if known is not None and known.size != k:
                raise FactorError(
                    f"control group {control} drives B tensors with {known.size} and {k} actions"
                )
            groups[control] = ControlGroup(control, k, _labels(actions[0] if actions else None, k))
        d = _squeeze(d_node.get("values")) if d_node is not None else None
        if d is not None and (not isinstance(d, list) or nested_shape(d) != [size]):
            notes.append(f"factor {name}: D is not a vector of {size}")
            d = None
        d_name = str(d_node.get("name")) if d is not None and d_node is not None else None
        factors.append(
            Factor(name, size, b, str(b_node.get("name")), d, d_name, control, _labels(state, size))
        )
    if not factors:
        raise FactorError("no categorical hidden-state factor with a B tensor")
    modalities = []
    for node in graph.distributions():
        modality = _modality(graph, node, factors, notes)
        if modality is not None:
            modalities.append(modality)
    controls = tuple(sorted(groups.values(), key=lambda g: g.name))
    return FactoredModel(tuple(factors), controls, tuple(modalities), tuple(notes))


def _modality(
    graph: CIRGraph, a_node: Node, factors: list[Factor], notes: list[str]
) -> Modality | None:
    if a_node.get("family") != "A" or not isinstance(a_node.get("values"), list):
        return None
    a_name = str(a_node.get("name"))
    values = a_node.get("values")
    shape = nested_shape(values)
    observed = _linked(graph, a_node.id, Role.OBSERVATION) or [
        o
        for o in graph.variables(Role.OBSERVATION)
        if _suffix(str(o.get("name"))) == _suffix(a_name)
    ]
    sizes = {f.name: f.size for f in factors}
    wired_names = {str(v.get("name")) for v in _linked(graph, a_node.id, Role.HIDDEN_STATE)}
    candidates = [[f.name for f in factors if f.name in wired_names], [f.name for f in factors]]
    candidates += [[f.name] for f in factors if len(shape) == 2 and f.size == shape[1]]
    depends = next((c for c in candidates if c and [sizes[n] for n in c] == shape[1:]), None)
    if depends is None:
        notes.append(f"modality {a_name}: A's axes {shape[1:]} do not match its factors")
        return None
    c_node = next(
        (
            c
            for c in graph.distributions()
            if c.get("family") == "C" and str(c.get("name")) == "C" + a_name[1:]
        ),
        None,
    )
    c = _squeeze(c_node.get("values")) if c_node is not None else None
    if c is not None and (not isinstance(c, list) or nested_shape(c) != [shape[0]]):
        notes.append(f"modality {a_name}: C is not a vector of {shape[0]}")
        c = None
    return Modality(
        str(observed[0].get("name")) if observed else a_name,
        shape[0],
        values,
        tuple(depends),
        a_name,
        c,
        str(c_node.get("name")) if c is not None and c_node is not None else None,
        _labels(observed[0] if observed else None, shape[0]),
    )


def _at(tensor: Any, index: Sequence[int]) -> Any:
    for i in index:
        tensor = tensor[i]
    return tensor


def _same(x: Any, y: Any, rtol: float, atol: float) -> bool:
    if isinstance(x, (int, Fraction)) and isinstance(y, (int, Fraction)):
        return bool(x == y)
    return close(float(x), float(y), rtol, atol)


def _all_same(x: Any, y: Any, rtol: float, atol: float) -> bool:
    if isinstance(x, list) or isinstance(y, list):
        return (
            isinstance(x, list)
            and isinstance(y, list)
            and len(x) == len(y)
            and all(_all_same(a, b, rtol, atol) for a, b in zip(x, y, strict=True))
        )
    return _same(x, y, rtol, atol)


def _floats(values: Any) -> Any:
    if isinstance(values, list):
        return [_floats(v) for v in values]
    return float(values) if isinstance(values, Fraction) else values


def _number_text(value: Any) -> Any:
    """JSON form of a number: exact rationals as ``"p/q"`` strings."""
    if isinstance(value, Fraction):
        return str(value)
    return value


def _number(value: Any) -> Any:
    return Fraction(value) if isinstance(value, str) else value


# ----------------------------------------------------------------- flatten
@dataclass(frozen=True)
class FlatModel:
    """One hidden factor, one action and one observation, with the factorization it came from."""

    b: Any  # [N, N, K]
    d: Any | None  # [N]
    a: Any | None  # [O, N]
    c: Any | None  # [O]
    states: tuple[str, ...]
    actions: tuple[str, ...]
    observations: tuple[str, ...] | None
    factorization: dict[str, Any] = field(default_factory=dict)
    loss: tuple[LossItem, ...] = ()

    @property
    def n_states(self) -> int:
        return len(self.b)

    def to_cir(self, origin: Origin | None = None) -> CIRGraph:
        """A single-factor GNN-shaped CIR (floats) carrying ``metadata.factorization``."""
        spec = DiscreteModelSpec(
            states=list(self.states),
            b=_floats(self.b),
            actions=list(self.actions),
            d=_floats(self.d),
            observations=list(self.observations) if self.observations is not None else None,
            a=_floats(self.a),
            c=_floats(self.c),
        )
        record = _floats_in_record(self.factorization)
        graph = build_discrete_model(
            spec, origin or Origin("cir.factor"), metadata={"factorization": record}
        )
        for item in self.loss:
            graph.add_loss(item)
        return graph


def _floats_in_record(record: Mapping[str, Any]) -> dict[str, Any]:
    out = dict(record)
    out["observations"] = [
        {**o, "c_offset": _floats(_number(o.get("c_offset")))}
        for o in record.get("observations", [])
    ]
    return out


def flatten(
    model: FactoredModel | CIRGraph,
    *,
    max_states: int = DEFAULT_MAX_STATES,
    max_observations: int = DEFAULT_MAX_OBSERVATIONS,
) -> FlatModel:
    """The flat (Kronecker) form of a factored model; refuses above ``max_states``."""
    if isinstance(model, CIRGraph):
        model = factored_model(model)
    n = model.n_states
    if n > max_states:
        message = (
            f"flattening {' x '.join(map(str, model.state_radices))} = {n} states exceeds "
            f"the cap of {max_states}"
        )
        raise FactorError(message, LossItem(STATE_CAP, LossSeverity.ERROR, message))
    notes = list(model.notes)
    states = list(joint(model.state_radices))
    actions = list(joint(model.action_radices))
    b = [
        [
            [
                math.prod(
                    f.b[nxt[i]][prev[i]][model.action_digit(f, act)]
                    for i, f in enumerate(model.factors)
                )
                for act in actions
            ]
            for prev in states
        ]
        for nxt in states
    ]
    d = None
    priors: list[Any] = [f.d for f in model.factors]
    if all(p is not None for p in priors):
        d = [math.prod(p[s[i]] for i, p in enumerate(priors)) for s in states]
    else:
        notes.append("D: not every factor has a prior; the flat model has none")
    a = c = observations = None
    if model.modalities:
        radices = [m.size for m in model.modalities]
        if math.prod(radices) > max_observations:
            notes.append(f"A: {math.prod(radices)} joint observations exceed {max_observations}")
        else:
            position = {f.name: i for i, f in enumerate(model.factors)}
            outcomes = list(joint(radices))
            a = [
                [
                    math.prod(
                        _at(m.a, (o[j], *(s[position[x]] for x in m.depends_on)))
                        for j, m in enumerate(model.modalities)
                    )
                    for s in states
                ]
                for o in outcomes
            ]
            observations = tuple(
                joint_label([_label(m.labels, x) for m, x in zip(model.modalities, o, strict=True)])
                for o in outcomes
            )
            prefs: list[Any] = [m.c for m in model.modalities]
            if all(p is not None for p in prefs):
                c = [sum(p[o[j]] for j, p in enumerate(prefs)) for o in outcomes]
            elif any(m.c is not None for m in model.modalities):
                notes.append("C: not every modality has preferences; the flat model has none")
    record = model.factorization()
    for entry, m in zip(record["observations"], model.modalities, strict=True):
        entry["c_offset"] = _number_text(m.c[0]) if m.c is not None else None
    summary = " x ".join(f"{f.name}[{f.size}]" for f in model.factors)
    loss = [
        LossItem(
            FLATTENED,
            LossSeverity.INFO,
            f"{len(model.factors)} state factor(s) {summary} flattened to {n} states, "
            f"{len(model.controls)} control group(s) to {max(1, model.n_actions)} actions, "
            f"{len(model.modalities)} modality(ies) to one observation",
            recoverable_via="metadata.factorization",
        )
    ]
    if notes:
        loss.append(LossItem(PARTIAL, LossSeverity.WARN, "; ".join(notes)))
    return FlatModel(
        b,
        d,
        a,
        c,
        tuple(model.state_labels()),
        tuple(model.action_labels()),
        observations,
        record,
        tuple(loss),
    )


# ------------------------------------------------------------------ factor
def factor(
    flat: FlatModel,
    factorization: Mapping[str, Any] | None = None,
    *,
    rtol: float = DEFAULT_RTOL,
    atol: float = DEFAULT_ATOL,
) -> FactoredModel:
    """Recover the factored model; refuses unless the product reproduces ``flat``."""
    record = factorization if factorization is not None else flat.factorization
    if not record:
        record = detect_factorization(flat, rtol=rtol, atol=atol)
    states = list(record.get("states") or [])
    controls = [
        ControlGroup(g["name"], int(g["size"]), _tuple(g.get("labels")))
        for g in record.get("controls") or []
    ]
    radices = [int(s["size"]) for s in states]
    action_radices = [g.size for g in controls]
    n, k = len(flat.b), len(flat.b[0][0]) if flat.b else 0
    if math.prod(radices) != n or max(1, math.prod(action_radices)) != k:
        raise FactorError(
            f"factorization {radices} x actions {action_radices} does not fit B of {n} states "
            f"and {k} actions"
        )
    digits = list(joint(radices))
    group_names = [g.name for g in controls]
    factors = []
    for i, entry in enumerate(states):
        size = radices[i]
        group = entry.get("control")
        g = group_names.index(group) if group is not None else None
        width = action_radices[g] if g is not None else 1

        def joint_action(u: int, g: int | None = g) -> int:
            if g is None:
                return 0
            return ravel([u if j == g else 0 for j in range(len(controls))], action_radices)

        def reference(x: int, i: int = i) -> int:
            return ravel([x if j == i else 0 for j in range(len(radices))], radices)

        b = [
            [
                [
                    sum(
                        (
                            flat.b[t][reference(prev)][joint_action(u)]
                            for t, dt in enumerate(digits)
                            if dt[i] == nxt
                        ),
                        Fraction(0) if _exact(flat.b) else 0.0,
                    )
                    for u in range(width)
                ]
                for prev in range(size)
            ]
            for nxt in range(size)
        ]
        d = None
        if flat.d is not None:
            d = [
                sum((flat.d[t] for t, dt in enumerate(digits) if dt[i] == x), _zero(flat.d))
                for x in range(size)
            ]
        factors.append(
            Factor(
                str(entry["name"]),
                size,
                b,
                str(entry.get("b") or f"B_{entry['name']}"),
                d,
                entry.get("d") if d is not None else None,
                group,
                _tuple(entry.get("labels")),
            )
        )
    modalities = _factor_observations(flat, record, factors, radices)
    model = FactoredModel(tuple(factors), tuple(controls), tuple(modalities))
    rebuilt = flatten(model, max_states=max(n, 1), max_observations=max(len(flat.a or []), 1))
    for part in ("b", "d", "a", "c"):
        mine, theirs = getattr(rebuilt, part), getattr(flat, part)
        if theirs is not None and (mine is None or not _all_same(mine, theirs, rtol, atol)):
            raise FactorError(f"{part.upper()} is not exactly the product of the factorization")
    return model


def _tuple(labels: Any) -> tuple[str, ...] | None:
    return tuple(str(x) for x in labels) if labels else None


def _exact(values: Any) -> bool:
    return all(isinstance(v, (int, Fraction)) for v in _leaves(values))


def _leaves(values: Any) -> Iterator[Any]:
    if isinstance(values, list):
        for item in values:
            yield from _leaves(item)
    else:
        yield values


def _zero(values: Any) -> Any:
    return Fraction(0) if _exact(values) else 0.0


def _factor_observations(
    flat: FlatModel, record: Mapping[str, Any], factors: list[Factor], radices: list[int]
) -> list[Modality]:
    entries = list(record.get("observations") or [])
    if flat.a is None or not entries:
        return []
    sizes = [int(o["size"]) for o in entries]
    if math.prod(sizes) != len(flat.a):
        raise FactorError(f"observation sizes {sizes} do not fit A with {len(flat.a)} rows")
    outcomes = list(joint(sizes))
    table: Any = flat.a
    position = {f.name: i for i, f in enumerate(factors)}
    zero = _zero(flat.a)
    offsets = [_number(o.get("c_offset")) for o in entries]
    if flat.c is not None and any(x is None for x in offsets):
        offsets = [flat.c[0], *([zero] * (len(entries) - 1))]
    out = []
    for m, entry in enumerate(entries):
        depends = [str(x) for x in entry.get("depends_on") or [f.name for f in factors]]

        def state(dep_digits: Sequence[int], depends: list[str] = depends) -> int:
            full = [0] * len(radices)
            for name, x in zip(depends, dep_digits, strict=True):
                full[position[name]] = x
            return ravel(full, radices)

        dep_radices = [radices[position[x]] for x in depends]

        def build(
            o_m: int, m: int = m, state: Any = state, dep_radices: list[int] = dep_radices
        ) -> Any:
            cells = [
                sum((table[t][state(dd)] for t, ot in enumerate(outcomes) if ot[m] == o_m), zero)
                for dd in joint(dep_radices)
            ]
            return _reshape(cells, dep_radices)

        a = [build(x) for x in range(sizes[m])]
        c = None
        if flat.c is not None:
            rest = sum((offsets[j] for j in range(len(entries)) if j != m), zero)
            c = [
                flat.c[ravel([x if j == m else 0 for j in range(len(sizes))], sizes)] - rest
                for x in range(sizes[m])
            ]
        out.append(
            Modality(
                str(entry["name"]),
                sizes[m],
                a,
                tuple(depends),
                str(entry.get("a") or f"A_{entry['name']}"),
                c,
                entry.get("c") if c is not None else None,
                _tuple(entry.get("labels")),
            )
        )
    return out


def _reshape(flat: list[Any], shape: Sequence[int]) -> Any:
    if not shape:
        return flat[0]
    if len(shape) == 1:
        return list(flat)
    step = math.prod(shape[1:])
    return [_reshape(flat[i * step : (i + 1) * step], shape[1:]) for i in range(shape[0])]


def ordered_factorizations(n: int) -> list[tuple[int, ...]]:
    """Every ordered way to write ``n`` as a product of integers >= 2, finest first."""
    if n == 1:
        return [(1,)]

    def split(rest: int) -> Iterator[tuple[int, ...]]:
        yield (rest,)
        for first in range(2, rest):
            if rest % first == 0:
                for tail in split(rest // first):
                    yield (first, *tail)

    return sorted(set(split(n)), key=lambda t: (-len(t), t))


def detect_factorization(
    flat: FlatModel, *, rtol: float = DEFAULT_RTOL, atol: float = DEFAULT_ATOL
) -> dict[str, Any]:
    """The finest exact product structure of ``flat``'s states (one shared control group,
    one observation modality); the trivial one-factor record always fits."""
    n, k = len(flat.b), len(flat.b[0][0])
    for sizes in ordered_factorizations(n):
        names = [f"s{i}" for i in range(len(sizes))]
        record = {
            "order": ORDER,
            "states": [
                {
                    "name": x,
                    "size": size,
                    "labels": None,
                    "b": f"B_{x}",
                    "d": None,
                    "control": "u" if k > 1 else None,
                }
                for x, size in zip(names, sizes, strict=True)
            ],
            "controls": [{"name": "u", "size": k, "labels": None}] if k > 1 else [],
            "observations": [
                {
                    "name": "o",
                    "size": len(flat.a),
                    "labels": None,
                    "a": "A",
                    "depends_on": names,
                    "c": "C" if flat.c is not None else None,
                    "c_offset": None,
                }
            ]
            if flat.a is not None
            else [],
        }
        try:
            factor(flat, record, rtol=rtol, atol=atol)
        except FactorError:
            continue
        return record
    raise FactorError("no factorization reproduces the flat model")  # pragma: no cover


def flat_model(graph: CIRGraph) -> FlatModel:
    """The flat tensors of a single-factor CIR (for example :meth:`FlatModel.to_cir`)."""
    view_state, b_node, d_node = select_factor(graph)
    b = b_node.get("values")
    if len(nested_shape(b)) == 2:
        b = [[[x] for x in row] for row in b]
    a_node = next((x for x in graph.distributions() if x.get("family") == "A"), None)
    c_node = next((x for x in graph.distributions() if x.get("family") == "C"), None)
    a = (
        a_node.get("values")
        if a_node is not None and isinstance(a_node.get("values"), list)
        else None
    )
    c = (
        _squeeze(c_node.get("values"))
        if c_node is not None and isinstance(c_node.get("values"), list)
        else None
    )
    d = (
        _squeeze(d_node.get("values"))
        if d_node is not None and isinstance(d_node.get("values"), list)
        else None
    )
    n = len(b)
    states = _labels(view_state, n) or tuple(str(i) for i in range(n))
    return FlatModel(
        b,
        d,
        a,
        c,
        states,
        tuple(str(i) for i in range(len(b[0][0]))),
        tuple(str(i) for i in range(len(a))) if a is not None else None,
        dict(graph.metadata.get("factorization") or {}),
    )


def factor_graph(
    graph: CIRGraph, *, rtol: float = DEFAULT_RTOL, atol: float = DEFAULT_ATOL
) -> FactoredModel:
    """:func:`factor` of a flattened CIR, using its recorded factorization when present."""
    return factor(flat_model(graph), rtol=rtol, atol=atol)


# --------------------------------------------------------------- to CIR
def factored_cir(
    model: FactoredModel,
    origin: Origin,
    *,
    metadata: Mapping[str, Any] | None = None,
    descriptions: Mapping[str, str] | None = None,
) -> CIRGraph:
    """A GNN-shaped CIR whose :func:`factored_model` is ``model`` (tensors as floats).

    Names are the model's own: each factor ``f`` with ``B``/``D`` named by the
    factor (``f.b_name``, ``f.d_name``), each control group an action variable
    wired into the ``B`` of every factor it drives, each modality an
    observation variable with its ``A`` (wired to the factors it depends on)
    and ``C``. Importers choose names that pair by GNN's suffix convention
    (:mod:`cir.naming`); this builder does not rename.
    """
    graph = CIRGraph()
    order = itertools.count()
    notes = dict(descriptions or {})

    def variable(name: str, role: Role, size: int, labels: Sequence[str] | None) -> str:
        domain: dict[str, Any] = {"type": "categorical", "size": size}
        if labels is not None:
            domain["labels"] = list(labels)
        attrs: dict[str, Any] = {
            "name": name,
            "role": role.value,
            "dtype": "float" if role is Role.HIDDEN_STATE else "integer",
            "domain": domain,
            "order": next(order),
        }
        if role is not Role.ACTION:
            attrs["dimensions"] = [size, 1]
        if name in notes:
            attrs["description"] = notes[name]
        graph.add_node(Node(f"v:{name}", NodeKind.VARIABLE, origin, attrs))
        return f"v:{name}"

    def tensor(name: str, family: str, norm: str, values: Any, shape: list[int]) -> str:
        attrs: dict[str, Any] = {
            "name": name,
            "family": family,
            "normalization": norm,
            "shape": shape,
            "values": _floats(values),
            "order": next(order),
        }
        if family == "B":
            attrs["orientation"] = ["next_state", "previous_state", "action"]
        if name in notes:
            attrs["description"] = notes[name]
        graph.add_node(Node(f"d:{name}", NodeKind.DISTRIBUTION, origin, attrs))
        return f"d:{name}"

    wiring: list[tuple[str, str, str]] = []
    for f in model.factors:
        var = variable(f.name, Role.HIDDEN_STATE, f.size, f.labels)
        b = tensor(f.b_name, "B", "column", f.b, [f.size, f.size, f.n_actions])
        if f.d is not None:
            d = tensor(f.d_name or "D", "D", "sum", f.d, [f.size])
            wiring.append((d, var, ">"))
        wiring.append((var, b, "-"))
    for g in model.controls:
        action = variable(g.name, Role.ACTION, g.size, g.labels)
        wiring += [(action, f"d:{f.b_name}", ">") for f in model.factors if f.control == g.name]
    sizes = {f.name: f.size for f in model.factors}
    for m in model.modalities:
        var = variable(m.name, Role.OBSERVATION, m.size, m.labels)
        a = tensor(m.a_name, "A", "column", m.a, [m.size, *(sizes[n] for n in m.depends_on)])
        wiring += [(f"v:{n}", a, "-") for n in m.depends_on]
        wiring.append((a, var, "-"))
        if m.c is not None:
            wiring.append((tensor(m.c_name or "C", "C", "none", m.c, [m.size]), var, ">"))
    for position, (tail, head, op) in enumerate(wiring):
        graph.add_edge(
            Edge(
                tail,
                head,
                EdgeKind.DEPENDS_ON,
                origin,
                {
                    "gnn_op": op,
                    "directed": op == ">",
                    "connection": position,
                    "group_sources": [tail.split(":", 1)[1]],
                    "group_targets": [head.split(":", 1)[1]],
                    "position": 0,
                },
            )
        )
    graph.metadata.update(
        {
            "gnn_section": "ActInfPOMDP",
            "model_kind": "discrete",
            "model_parameters": {"num_hidden_states": model.n_states},
            **(metadata or {}),
        }
    )
    return graph
