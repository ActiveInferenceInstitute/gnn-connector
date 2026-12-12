"""Exact discrete models: what every formal exporter prints.

PRISM, JANI, SMT-LIB, Lean, Coq and Storm need the same object: a model's
categorical hidden-state factors with ``B`` and ``D``, its control groups, and
its observation modalities with ``A`` and ``C``, all as exact rationals under
one declared renormalization policy, with the CIR node ids that let tool
results come back as annotations.

Nothing here re-derives structure or numbers:

* the factored structure is :func:`cir.factor.factored_model` (factors, control
  groups, modality dependencies; joint indices are its mixed-radix order);
* the numbers are :func:`core.rational.rationalize_graph` (literal, integer or
  bounded-denominator rationals; ``exact``, ``last-entry`` or ``proportional``),
  whose ``LOSS-RATIONAL-*`` items every exporter reports;
* the flat form is :func:`cir.factor.flatten` over the exact tensors, so a flat
  export is the Kronecker product the factor service defines.

Joint states and actions are digit tuples (first factor most significant).
"""

from __future__ import annotations

import math
import re
from collections import deque
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

from gnn_connector.cir.factor import (
    ControlGroup,
    Factor,
    FactoredModel,
    FactorError,
    FlatModel,
    Modality,
    factored_model,
    flatten,
    joint,
    joint_label,
)
from gnn_connector.cir.graph import CIRGraph
from gnn_connector.cir.lts import identifier
from gnn_connector.core.loss import LossItem, LossSeverity
from gnn_connector.core.rational import (
    DEFAULT_MAX_DENOMINATOR,
    Policy,
    Rationalized,
    RationalTensor,
    rational_string,
    rationalize_graph,
)

PARTIAL = "LOSS-FACTOR-PARTIAL"
_RATIONAL = re.compile(r"^-?\d{1,40}(?:/\d{1,40})?$")  # what to_dict writes
DEFAULT_MAX_STATES = 4096
State = tuple[int, ...]
Action = tuple[int, ...]


class ExactError(ValueError):
    """No exact model: ``outcome`` is ``unsupported`` (not discrete) or ``failed`` (refused)."""

    def __init__(self, message: str, outcome: str = "unsupported", loss: Sequence[LossItem] = ()):
        super().__init__(message)
        self.outcome = outcome
        self.loss = list(loss)


@dataclass(frozen=True)
class ExactFactor:
    name: str
    node: str
    size: int
    labels: tuple[str, ...] | None
    b: Any  # [n][n][k] Fraction: B[next][previous][own action]
    b_name: str
    b_node: str
    d: tuple[Fraction, ...] | None
    d_name: str | None
    d_node: str | None
    control: str | None

    @property
    def n_actions(self) -> int:
        return len(self.b[0][0])

    def column(self, previous: int, action: int) -> list[Fraction]:
        return [self.b[nxt][previous][action] for nxt in range(self.size)]


@dataclass(frozen=True)
class ExactControl:
    name: str
    node: str
    size: int
    labels: tuple[str, ...] | None


@dataclass(frozen=True)
class ExactModality:
    name: str
    node: str | None
    size: int
    labels: tuple[str, ...] | None
    a: Any  # [m][state digits of depends_on...] Fraction
    a_name: str
    a_node: str
    depends_on: tuple[str, ...]
    c: tuple[Fraction, ...] | None
    c_name: str | None
    c_node: str | None

    def likelihood(self, value: int, digits: Sequence[int]) -> Fraction:
        cell = self.a[value]
        for digit in digits:
            cell = cell[digit]
        return Fraction(cell)

    @property
    def preferred(self) -> int | None:
        """The most preferred observation value (lowest index among ties)."""
        if self.c is None:
            return None
        best = max(self.c)
        return self.c.index(best)

    @property
    def offset(self) -> Fraction:
        """``min C``: subtracting it makes every preference non-negative (shift-invariant)."""
        return min(self.c) if self.c is not None else Fraction(0)


@dataclass
class ExactModel:
    """The exact factored model of a CIR graph, with what it took to get there."""

    graph_id: str
    name: str
    factors: tuple[ExactFactor, ...]
    controls: tuple[ExactControl, ...]
    modalities: tuple[ExactModality, ...]
    horizon: int | None
    rational: Rationalized
    structure: FactoredModel  # the same model with Fraction tensors, for cir.factor
    loss: list[LossItem] = field(default_factory=list)

    # ------------------------------------------------------------- sizes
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
        return math.prod(self.action_radices) if self.controls else 1

    @property
    def controlled(self) -> bool:
        return bool(self.controls)

    def states(self) -> list[State]:
        return list(joint(self.state_radices))

    def actions(self) -> list[Action]:
        return list(joint(self.action_radices)) if self.controls else [()]

    def action_digit(self, factor: ExactFactor, action: Action) -> int:
        if factor.control is None:
            return 0
        return action[[g.name for g in self.controls].index(factor.control)]

    # ------------------------------------------------------------ labels
    def action_name(self, action: Action) -> str:
        """An identifier for a joint action (``noop`` for uncontrolled models)."""
        if not self.controls:
            return "noop"
        return "__".join(
            identifier(f"{g.name}_{g.labels[d] if g.labels else d}")
            for g, d in zip(self.controls, action, strict=True)
        )

    def state_label(self, state: State) -> str:
        return joint_label(
            [f.labels[d] if f.labels else str(d) for f, d in zip(self.factors, state, strict=True)]
        )

    def state_assignment(self, state: State) -> list[dict[str, Any]]:
        return [{"node": f.node, "value": d} for f, d in zip(self.factors, state, strict=True)]

    def action_assignment(self, action: Action) -> list[dict[str, Any]]:
        return [{"node": g.node, "value": d} for g, d in zip(self.controls, action, strict=True)]

    def initial_belief(self) -> list[dict[str, Any]] | None:
        """Per-factor priors (their product is the initial distribution); None without D."""
        if any(f.d is None for f in self.factors):
            return None
        return [
            {"node": f.node, "probabilities": [float(p) for p in f.d or ()]} for f in self.factors
        ]

    # --------------------------------------------------------- semantics
    def transition(self, state: State, action: Action) -> dict[State, Fraction]:
        """``prod_f B_f[s'_f, s_f, a_g(f)]`` over the positive successors."""
        options: list[list[tuple[int, Fraction]]] = []
        for f, value in zip(self.factors, state, strict=True):
            column = f.column(value, self.action_digit(f, action))
            options.append([(i, p) for i, p in enumerate(column) if p != 0])
        out: dict[State, Fraction] = {}
        for combo in _product(options):
            out[tuple(i for i, _ in combo)] = math.prod((p for _, p in combo), start=Fraction(1))
        return out

    def initial(self) -> dict[State, Fraction] | None:
        """The product of the factors' ``D`` (None when a factor has none)."""
        if any(f.d is None for f in self.factors):
            return None
        options = [[(i, p) for i, p in enumerate(f.d or ()) if p != 0] for f in self.factors]
        return {
            tuple(i for i, _ in combo): math.prod((p for _, p in combo), start=Fraction(1))
            for combo in _product(options)
        }

    def initial_state(self) -> State | None:
        """The single initial state when every ``D`` is a point mass."""
        found = self.initial()
        return next(iter(found)) if found is not None and len(found) == 1 else None

    def digits(self, modality: ExactModality, state: State) -> list[int]:
        position = {f.name: i for i, f in enumerate(self.factors)}
        return [state[position[name]] for name in modality.depends_on]

    def observation(self, state: State) -> dict[tuple[int, ...], Fraction]:
        """The joint observation distribution in ``state`` (positive entries)."""
        options = []
        for m in self.modalities:
            digits = self.digits(m, state)
            row = [(k, m.likelihood(k, digits)) for k in range(m.size)]
            options.append([(k, p) for k, p in row if p != 0])
        return {
            tuple(k for k, _ in combo): math.prod((p for _, p in combo), start=Fraction(1))
            for combo in _product(options)
        }

    def deterministic_observations(self) -> bool:
        """Every ``A`` column is a point mass: observations are functions of the state."""
        return all(
            sum(1 for k in range(m.size) if m.likelihood(k, self.digits(m, s)) != 0) == 1
            for m in self.modalities
            for s in self.states()
        )

    def expected_preference(self, state: State) -> Fraction:
        """``sum_m E_{A_m}[C_m - min C_m]``: non-negative, exact."""
        total = Fraction(0)
        for m in self.modalities:
            if m.c is None:
                continue
            digits = self.digits(m, state)
            total += sum(
                (m.likelihood(k, digits) * (m.c[k] - m.offset) for k in range(m.size)),
                start=Fraction(0),
            )
        return total

    def most_likely(self, modality: ExactModality, state: State) -> set[int]:
        digits = self.digits(modality, state)
        row = [modality.likelihood(k, digits) for k in range(modality.size)]
        best = max(row)
        return {k for k, p in enumerate(row) if p == best}

    def reachable(self, max_states: int = DEFAULT_MAX_STATES) -> list[State]:
        """States reachable from the support of ``D`` (all states without ``D``), sorted."""
        start = self.initial()
        seen = set(start) if start is not None else set(self.states())
        queue = deque(sorted(seen))
        while queue:
            state = queue.popleft()
            for action in self.actions():
                for nxt in self.transition(state, action):
                    if nxt not in seen:
                        seen.add(nxt)
                        if len(seen) > max_states:
                            raise ExactError(
                                f"more than {max_states} reachable states",
                                "unsupported",
                                [_cap_loss(max_states)],
                            )
                        queue.append(nxt)
        return sorted(seen)

    def flat(self, max_states: int = DEFAULT_MAX_STATES) -> FlatModel:
        """The flat (Kronecker) model of :func:`cir.factor.flatten`, exact."""
        try:
            return flatten(self.structure, max_states=max_states)
        except FactorError as exc:
            raise ExactError(
                str(exc), "unsupported", [exc.loss] if exc.loss is not None else []
            ) from exc

    def tensors(self) -> dict[str, RationalTensor]:
        """Every exact tensor the model uses, by CIR name."""
        names = [f.b_name for f in self.factors] + [f.d_name for f in self.factors if f.d_name]
        names += [m.a_name for m in self.modalities] + [
            m.c_name for m in self.modalities if m.c_name
        ]
        return {n: self.rational.tensors[n] for n in names}

    def to_dict(self) -> dict[str, Any]:
        """Everything :meth:`from_dict` needs to rebuild the semantics (rational strings)."""

        def text(values: Any) -> Any:
            if isinstance(values, (list, tuple)):
                return [text(v) for v in values]
            return rational_string(Fraction(values))

        return {
            "graph_id": self.graph_id,
            "name": self.name,
            "horizon": self.horizon,
            "policy": self.rational.policy.value,
            "factors": [
                {
                    "name": f.name,
                    "node": f.node,
                    "size": f.size,
                    "labels": list(f.labels) if f.labels else None,
                    "b": text(f.b),
                    "b_name": f.b_name,
                    "b_node": f.b_node,
                    "d": text(f.d) if f.d is not None else None,
                    "d_name": f.d_name,
                    "d_node": f.d_node,
                    "control": f.control,
                }
                for f in self.factors
            ],
            "controls": [
                {
                    "name": g.name,
                    "node": g.node,
                    "size": g.size,
                    "labels": list(g.labels) if g.labels else None,
                }
                for g in self.controls
            ],
            "modalities": [
                {
                    "name": m.name,
                    "node": m.node,
                    "size": m.size,
                    "labels": list(m.labels) if m.labels else None,
                    "a": text(m.a),
                    "a_name": m.a_name,
                    "a_node": m.a_node,
                    "depends_on": list(m.depends_on),
                    "c": text(m.c) if m.c is not None else None,
                    "c_name": m.c_name,
                    "c_node": m.c_node,
                }
                for m in self.modalities
            ],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], max_states: int = DEFAULT_MAX_STATES) -> ExactModel:
        """Rebuild a model written by :meth:`to_dict` (ValueError when it does not fit).

        The record may come from an untrusted artifact: sizes are capped and every
        tensor must have the shape its factors declare.
        """

        def exact(values: Any) -> Any:
            if isinstance(values, list):
                return [exact(v) for v in values]
            if not isinstance(values, str) or not _RATIONAL.match(values):
                raise ValueError(f"not a rational string: {str(values)[:40]!r}")
            return Fraction(values)

        def labels(raw: Any) -> tuple[str, ...] | None:
            return tuple(str(x) for x in raw) if raw else None

        try:
            factors = tuple(
                ExactFactor(
                    str(f["name"]),
                    str(f["node"]),
                    int(f["size"]),
                    labels(f.get("labels")),
                    exact(f["b"]),
                    str(f["b_name"]),
                    str(f["b_node"]),
                    tuple(exact(f["d"])) if f.get("d") is not None else None,
                    f.get("d_name"),
                    f.get("d_node"),
                    f.get("control"),
                )
                for f in data["factors"]
            )
            controls = tuple(
                ExactControl(
                    str(g["name"]), str(g["node"]), int(g["size"]), labels(g.get("labels"))
                )
                for g in data.get("controls") or []
            )
            modalities = tuple(
                ExactModality(
                    str(m["name"]),
                    m.get("node"),
                    int(m["size"]),
                    labels(m.get("labels")),
                    exact(m["a"]),
                    str(m["a_name"]),
                    str(m["a_node"]),
                    tuple(str(x) for x in m["depends_on"]),
                    tuple(exact(m["c"])) if m.get("c") is not None else None,
                    m.get("c_name"),
                    m.get("c_node"),
                )
                for m in data.get("modalities") or []
            )
            structure = FactoredModel(
                tuple(
                    Factor(
                        f.name,
                        f.size,
                        f.b,
                        f.b_name,
                        list(f.d) if f.d else None,
                        f.d_name,
                        f.control,
                        f.labels,
                    )
                    for f in factors
                ),
                tuple(ControlGroup(g.name, g.size, g.labels) for g in controls),
                tuple(
                    Modality(
                        m.name,
                        m.size,
                        m.a,
                        m.depends_on,
                        m.a_name,
                        list(m.c) if m.c else None,
                        m.c_name,
                        m.labels,
                    )
                    for m in modalities
                ),
            )
            policy = Policy(str(data.get("policy") or "exact"))
        except (KeyError, TypeError, ValueError, ZeroDivisionError) as exc:
            raise ValueError(f"not an exact model record: {exc}") from exc
        _check_record(factors, controls, modalities, max_states)
        horizon = data.get("horizon")
        return cls(
            str(data.get("graph_id") or ""),
            str(data.get("name") or "model"),
            factors,
            controls,
            modalities,
            int(horizon) if isinstance(horizon, int) else None,
            Rationalized(policy, DEFAULT_MAX_DENOMINATOR),
            structure,
        )

    def summary(self) -> dict[str, Any]:
        return {
            "factors": [{"name": f.name, "node": f.node, "size": f.size} for f in self.factors],
            "controls": [{"name": g.name, "node": g.node, "size": g.size} for g in self.controls],
            "modalities": [
                {"name": m.name, "node": m.node, "size": m.size, "depends_on": list(m.depends_on)}
                for m in self.modalities
            ],
            "states": self.n_states,
            "actions": self.n_actions,
            "policy": self.rational.policy.value,
        }


def _shape_ok(values: Any, shape: Sequence[int]) -> bool:
    if not shape:
        return isinstance(values, Fraction)
    return (
        isinstance(values, list)
        and len(values) == shape[0]
        and all(_shape_ok(v, shape[1:]) for v in values)
    )


def _check_record(
    factors: Sequence[ExactFactor],
    controls: Sequence[ExactControl],
    modalities: Sequence[ExactModality],
    max_states: int,
) -> None:
    """Shapes and sizes of a rebuilt model (ValueError on the first problem)."""
    if not factors:
        raise ValueError("no factors")
    sizes = {f.name: f.size for f in factors}
    groups = {g.name: g.size for g in controls}
    if any(s < 1 for s in [*sizes.values(), *groups.values()]):
        raise ValueError("sizes must be positive")
    if math.prod(sizes.values()) > max_states or math.prod(groups.values()) > max_states:
        raise ValueError(f"more than {max_states} joint states or actions")
    for f in factors:
        k = groups.get(f.control, 0) if f.control is not None else 1
        if k < 1 or not _shape_ok(f.b, (f.size, f.size, k)):
            raise ValueError(f"B of factor {f.name} is not {f.size} x {f.size} x {k}")
        if f.d is not None and (
            len(f.d) != f.size or not all(isinstance(x, Fraction) for x in f.d)
        ):
            raise ValueError(f"D of factor {f.name} is not a vector of {f.size}")
    for m in modalities:
        if any(dep not in sizes for dep in m.depends_on):
            raise ValueError(f"modality {m.name} depends on an unknown factor")
        if m.size < 1 or not _shape_ok(m.a, (m.size, *(sizes[d] for d in m.depends_on))):
            raise ValueError(f"A of modality {m.name} does not fit its factors")
        if m.c is not None and len(m.c) != m.size:
            raise ValueError(f"C of modality {m.name} is not a vector of {m.size}")


def _product(options: Sequence[Sequence[Any]]) -> Iterator[tuple[Any, ...]]:
    out: list[tuple[Any, ...]] = [()]
    for values in options:
        out = [(*prefix, v) for prefix in out for v in values]
    return iter(out)


def _cap_loss(cap: int) -> LossItem:
    return LossItem(
        "LOSS-EXACT-STATE-CAP",
        LossSeverity.ERROR,
        f"the model has more than {cap} (reachable) states; raise max_states or reduce it",
    )


def _squeeze(values: Any) -> Any:
    while isinstance(values, list) and len(values) == 1 and isinstance(values[0], list):
        values = values[0]
    return values


def _node_ids(graph: CIRGraph) -> dict[str, str]:
    """Name -> node id: variables first, then distributions (as cir.annotations.References)."""
    out: dict[str, str] = {}
    for node in graph.distributions():
        out[str(node.get("name"))] = node.id
    for node in graph.nodes.values():
        if node.kind.value == "Variable":
            out[str(node.get("name"))] = node.id
    return out


def horizon_of(graph: CIRGraph) -> int | None:
    """The policy horizon: ``num_timesteps`` (ModelParameters) or ``ModelTimeHorizon``."""
    params = graph.metadata.get("model_parameters") or {}
    value = params.get("num_timesteps") if isinstance(params, Mapping) else None
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value
    section = (graph.metadata.get("sections") or {}).get("Time")
    if isinstance(section, str):
        for line in section.splitlines():
            key, _, text = line.partition("=")
            if key.strip() == "ModelTimeHorizon" and text.strip().isdigit():
                return int(text.strip())
    return None


def exact_model(
    graph: CIRGraph,
    *,
    policy: Policy | str = Policy.EXACT,
    max_denominator: int = DEFAULT_MAX_DENOMINATOR,
    max_states: int = DEFAULT_MAX_STATES,
) -> ExactModel:
    """The exact factored model of ``graph``; :class:`ExactError` when there is none."""
    try:
        model = factored_model(graph)
    except FactorError as exc:
        raise ExactError(f"not a discrete factored model: {exc}") from exc
    if model.n_states > max_states:
        message = (
            f"{' x '.join(map(str, model.state_radices))} = {model.n_states} joint states "
            f"exceed max_states={max_states}"
        )
        raise ExactError(message, "unsupported", [_cap_loss(max_states)])
    rational = rationalize_graph(graph, policy=policy, max_denominator=max_denominator)
    loss = list(rational.loss)
    used = {f.b_name for f in model.factors} | {f.d_name for f in model.factors if f.d_name}
    used |= {m.a_name for m in model.modalities} | {m.c_name for m in model.modalities if m.c_name}
    refused = sorted(set(rational.refused) & used)
    if refused:
        reasons = "; ".join(rational.refused[name] for name in refused)
        raise ExactError(
            f"tensors not exact under policy {rational.policy.value}: {reasons}", "failed", loss
        )
    ids = _node_ids(graph)

    def values(name: str) -> Any:
        return rational.tensors[name].values

    factors: list[ExactFactor] = []
    exact_factors: list[Factor] = []
    for f in model.factors:
        b = values(f.b_name)
        if len(rational.tensors[f.b_name].shape) == 2:
            b = [[[x] for x in row] for row in b]
        d = tuple(_squeeze(values(f.d_name))) if f.d is not None and f.d_name else None
        factors.append(
            ExactFactor(
                f.name,
                ids[f.name],
                f.size,
                f.labels,
                b,
                f.b_name,
                ids[f.b_name],
                d,
                f.d_name if d is not None else None,
                ids[f.d_name] if d is not None and f.d_name else None,
                f.control,
            )
        )
        exact_factors.append(
            Factor(
                f.name,
                f.size,
                b,
                f.b_name,
                list(d) if d else None,
                f.d_name if d else None,
                f.control,
                f.labels,
            )
        )
    controls = tuple(ExactControl(g.name, ids[g.name], g.size, g.labels) for g in model.controls)
    modalities: list[ExactModality] = []
    exact_modalities: list[Modality] = []
    for m in model.modalities:
        a = values(m.a_name)
        c = tuple(_squeeze(values(m.c_name))) if m.c is not None and m.c_name else None
        modalities.append(
            ExactModality(
                m.name,
                ids.get(m.name) if m.name != m.a_name else None,
                m.size,
                m.labels,
                a,
                m.a_name,
                ids[m.a_name],
                m.depends_on,
                c,
                m.c_name if c is not None else None,
                ids[m.c_name] if c is not None and m.c_name else None,
            )
        )
        exact_modalities.append(
            Modality(
                m.name,
                m.size,
                a,
                m.depends_on,
                m.a_name,
                list(c) if c else None,
                m.c_name if c else None,
                m.labels,
            )
        )
    if model.notes:
        loss.append(LossItem(PARTIAL, LossSeverity.WARN, "; ".join(model.notes)))
    structure = FactoredModel(
        tuple(exact_factors),
        tuple(ControlGroup(g.name, g.size, g.labels) for g in model.controls),
        tuple(exact_modalities),
        model.notes,
    )
    return ExactModel(
        graph.graph_id,
        str(graph.metadata.get("model_name") or "model"),
        tuple(factors),
        controls,
        tuple(modalities),
        horizon_of(graph),
        rational,
        structure,
        loss,
    )


def rational_text(value: Fraction) -> str:
    return rational_string(value)


def common_denominator(values: Sequence[Fraction]) -> int:
    """The least common denominator of ``values`` (1 for an empty list)."""
    out = 1
    for value in values:
        out = math.lcm(out, Fraction(value).denominator)
    return out
