"""Qualitative support abstraction: a finite labeled transition system (LTS).

Model checkers without probabilities (TLA+/TLC, nuXmv, SPIN, mCRL2, Alloy,
UPPAAL) need the same object: the LTS that a model's transition support
induces. This service builds it once; exporters only print syntax.

* **States**: joint values of the categorical hidden-state factors (the
  factored structure of :mod:`cir.factor`), numbered canonically: by joint
  index (row-major, first factor most significant), or by rank among the
  reachable states when ``reachable_only``.
* **Initial states**: the product of each factor's ``D`` support (every value
  of a factor without ``D``).
* **Transitions**: ``(s, a, s')`` when every factor ``f`` has
  ``B_f[s'_f, s_f, a_g(f)] > 0``; the label is the joint action over the
  control groups (one label, ``noop``, for uncontrolled models).
* **Atomic propositions** per state: ``obs_<o>_<k>`` when observation ``k`` of
  modality ``o`` is possible (``A_o[k, s] > 0``); ``pref_<o>`` / ``avoid_<o>``
  when a possible observation has positive / negative preference ``C_o``;
  ``terminal`` for the model's terminal states (single-factor models).

Probabilities are dropped by design. The abstraction is sound for qualitative
reachability and safety (a state is reachable in the LTS iff it has positive
probability of being reached), not for quantitative claims; every exporter
that uses it reports :func:`probabilities_loss` (``LOSS-LTS-PROBABILITIES``,
``warn``). Above the state cap the service refuses with an ``error``
``LOSS-LTS-STATE-CAP``; :class:`SupportModel` gives successors on the fly
without materializing the product.
"""

from __future__ import annotations

import re
from collections import deque
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

from gnn_connector.cir.factor import Factor, FactoredModel, factored_model, joint, ravel
from gnn_connector.cir.graph import CIRGraph
from gnn_connector.cir.views import TransitionView
from gnn_connector.core.loss import LossItem, LossSeverity

LTS_VERSION = "0.1"
DEFAULT_MAX_STATES = 100_000
PROBABILITIES = "LOSS-LTS-PROBABILITIES"
STATE_CAP = "LOSS-LTS-STATE-CAP"
PARTIAL = "LOSS-LTS-PARTIAL"
_UNSAFE = re.compile(r"[^A-Za-z0-9_]")

State = tuple[int, ...]
Action = tuple[int, ...]


class LTSError(ValueError):
    """No LTS: no categorical factor, or more states than the cap (``loss`` says which)."""

    def __init__(self, message: str, loss: LossItem | None = None) -> None:
        super().__init__(message)
        self.loss = loss


def probabilities_loss(scope: str | None = None) -> LossItem:
    """The loss item every exporter built on the LTS reports."""
    return LossItem(
        PROBABILITIES,
        LossSeverity.WARN,
        "transition, observation and prior probabilities are dropped: the LTS keeps their "
        "support, which is sound for qualitative reachability and safety, not for "
        "quantitative claims",
        scope=scope,
    )


def identifier(text: str) -> str:
    """``text`` as an identifier fragment (letters, digits, ``_``)."""
    out = _UNSAFE.sub("_", text) or "_"
    return out if not out[0].isdigit() else "_" + out


@dataclass(frozen=True)
class Proposition:
    name: str  # identifier-safe
    kind: str  # observation | preferred | aversive | terminal
    modality: str | None = None
    value: int | None = None
    label: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "modality": self.modality,
            "value": self.value,
            "label": self.label,
        }


def _positive(value: Any) -> bool:
    return float(value) > 0.0


class SupportModel:
    """The factored support of a model, with successors computed on the fly."""

    def __init__(self, model: FactoredModel, terminal: Iterable[int] = ()) -> None:
        self.model = model
        self.radices = model.state_radices
        self.action_radices = model.action_radices
        self.actions: list[Action] = list(joint(self.action_radices))
        self.terminal = frozenset(terminal) if len(model.factors) == 1 else frozenset()
        self._next: list[dict[tuple[int, int], tuple[int, ...]]] = [
            self._support_table(f) for f in model.factors
        ]
        self.propositions = self._vocabulary()

    @staticmethod
    def _support_table(factor: Factor) -> dict[tuple[int, int], tuple[int, ...]]:
        """(previous, own action) -> next values with ``B > 0``."""
        return {
            (prev, a): tuple(nxt for nxt in range(factor.size) if _positive(factor.b[nxt][prev][a]))
            for prev in range(factor.size)
            for a in range(factor.n_actions)
        }

    @property
    def n_states(self) -> int:
        out = 1
        for radix in self.radices:
            out *= radix
        return out

    def initial(self) -> list[State]:
        supports = [
            [x for x in range(f.size) if _positive(f.d[x])] if f.d is not None else range(f.size)
            for f in self.model.factors
        ]
        return sorted(joint_product(supports))

    def successors(self, state: State) -> list[tuple[Action, State]]:
        """``(joint action, next state)`` pairs with positive probability, sorted."""
        out: list[tuple[Action, State]] = []
        for action in self.actions:
            options = [
                self._next[i][(state[i], self.model.action_digit(f, action))]
                for i, f in enumerate(self.model.factors)
            ]
            out.extend((action, nxt) for nxt in joint_product(options))
        return sorted(out)

    def _vocabulary(self) -> tuple[Proposition, ...]:
        props: list[Proposition] = []
        for m in self.model.modalities:
            base = identifier(m.name)
            for k in range(m.size):
                label = m.labels[k] if m.labels else None
                props.append(Proposition(f"obs_{base}_{k}", "observation", m.name, k, label))
            if m.c is not None:
                props.append(Proposition(f"pref_{base}", "preferred", m.name))
                props.append(Proposition(f"avoid_{base}", "aversive", m.name))
        if self.terminal:
            props.append(Proposition("terminal", "terminal"))
        return tuple(props)

    def holds(self, state: State) -> tuple[str, ...]:
        """Names of the propositions true in ``state``."""
        position = {f.name: i for i, f in enumerate(self.model.factors)}
        names: list[str] = []
        for m in self.model.modalities:
            base = identifier(m.name)
            digits = [state[position[x]] for x in m.depends_on]
            possible = []
            for k in range(m.size):
                cell = m.a[k]
                for d in digits:
                    cell = cell[d]
                if _positive(cell):
                    possible.append(k)
                    names.append(f"obs_{base}_{k}")
            if m.c is not None:
                if any(float(m.c[k]) > 0 for k in possible):
                    names.append(f"pref_{base}")
                if any(float(m.c[k]) < 0 for k in possible):
                    names.append(f"avoid_{base}")
        if self.terminal and ravel(state, self.radices) in self.terminal:
            names.append("terminal")
        order = {p.name: i for i, p in enumerate(self.propositions)}
        return tuple(sorted(names, key=order.__getitem__))

    def explore(self, *, max_states: int = DEFAULT_MAX_STATES, reachable_only: bool = False) -> LTS:
        """Materialize the LTS (all states, or those reachable from the initial ones)."""
        if reachable_only:
            seen: set[State] = set(self.initial())
            if len(seen) > max_states:
                raise _cap(f"{len(seen)} initial states", max_states)
            queue = deque(sorted(seen))
            while queue:
                for _, nxt in self.successors(queue.popleft()):
                    if nxt not in seen:
                        seen.add(nxt)
                        if len(seen) > max_states:
                            raise _cap(f"more than {max_states} reachable states", max_states)
                        queue.append(nxt)
            states = sorted(seen)
        else:
            if self.n_states > max_states:
                raise _cap(
                    f"{' x '.join(map(str, self.radices))} = {self.n_states} states", max_states
                )
            states = list(joint(self.radices))
        number = {s: i for i, s in enumerate(states)}
        transitions = sorted(
            (number[s], ravel(a, self.action_radices) if self.action_radices else 0, number[t])
            for s in states
            for a, t in self.successors(s)
            if t in number
        )
        names = {p.name: i for i, p in enumerate(self.propositions)}
        loss = [probabilities_loss()]
        if self.model.notes:
            loss.append(LossItem(PARTIAL, LossSeverity.WARN, "; ".join(self.model.notes)))
        return LTS(
            factors=tuple(f.name for f in self.model.factors),
            radices=self.radices,
            states=tuple(states),
            state_labels=tuple(self._state_label(s) for s in states),
            initial=tuple(number[s] for s in self.initial() if s in number),
            controls=tuple(g.name for g in self.model.controls),
            action_radices=self.action_radices,
            action_labels=tuple(self.model.action_labels()),
            transitions=tuple(transitions),
            propositions=self.propositions,
            labelling=tuple(tuple(names[n] for n in self.holds(s)) for s in states),
            reachable_only=reachable_only,
            loss=tuple(loss),
        )

    def _state_label(self, state: State) -> str:
        return "|".join(
            f.labels[x] if f.labels else str(x)
            for f, x in zip(self.model.factors, state, strict=True)
        )


def joint_product(options: Sequence[Iterable[int]]) -> list[State]:
    out: list[State] = [()]
    for values in options:
        out = [(*prefix, v) for prefix in out for v in values]
    return out


def _cap(what: str, cap: int) -> LTSError:
    message = f"the LTS would have {what}, above the cap of {cap}"
    return LTSError(message, LossItem(STATE_CAP, LossSeverity.ERROR, message))


@dataclass(frozen=True)
class LTS:
    factors: tuple[str, ...]
    radices: tuple[int, ...]
    states: tuple[State, ...]  # canonical order; the position is the state number
    state_labels: tuple[str, ...]
    initial: tuple[int, ...]
    controls: tuple[str, ...]
    action_radices: tuple[int, ...]
    action_labels: tuple[str, ...]  # by joint action index
    transitions: tuple[tuple[int, int, int], ...]  # (source, action, target), sorted
    propositions: tuple[Proposition, ...]
    labelling: tuple[tuple[int, ...], ...]  # per state: indices into propositions
    reachable_only: bool = False
    loss: tuple[LossItem, ...] = field(default_factory=tuple)

    @property
    def n_states(self) -> int:
        return len(self.states)

    def number(self, state: State) -> int:
        return self.states.index(tuple(state))

    def successors(self, source: int) -> list[tuple[int, int]]:
        """``(action, target)`` pairs of ``source``."""
        return [(a, t) for s, a, t in self.transitions if s == source]

    def holds(self, state: int) -> list[str]:
        return [self.propositions[i].name for i in self.labelling[state]]

    def reachable(self) -> set[int]:
        out = set(self.initial)
        frontier = list(self.initial)
        edges: dict[int, list[int]] = {}
        for s, _, t in self.transitions:
            edges.setdefault(s, []).append(t)
        while frontier:
            for t in edges.get(frontier.pop(), []):
                if t not in out:
                    out.add(t)
                    frontier.append(t)
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "lts_version": LTS_VERSION,
            "factors": [
                {"name": n, "size": r} for n, r in zip(self.factors, self.radices, strict=True)
            ],
            "controls": [
                {"name": n, "size": r}
                for n, r in zip(self.controls, self.action_radices, strict=True)
            ],
            "states": [
                {"id": i, "values": list(s), "label": label, "holds": self.holds(i)}
                for i, (s, label) in enumerate(zip(self.states, self.state_labels, strict=True))
            ],
            "initial": list(self.initial),
            "actions": [{"id": i, "label": label} for i, label in enumerate(self.action_labels)],
            "transitions": [list(t) for t in self.transitions],
            "propositions": [p.to_dict() for p in self.propositions],
            "reachable_only": self.reachable_only,
            "loss": [i.to_dict() for i in self.loss],
        }


def support_model(graph: CIRGraph, factors: Sequence[str] | None = None) -> SupportModel:
    """The on-the-fly support of ``graph`` (optionally restricted to some factors)."""
    model = factored_model(graph)
    if factors is not None:
        model = restrict(model, factors)
    return SupportModel(model, graph.metadata.get("terminal_states") or ())


def restrict(model: FactoredModel, factors: Sequence[str]) -> FactoredModel:
    """The sub-model over ``factors``: their control groups and the modalities they determine."""
    known = {f.name for f in model.factors}
    missing = [name for name in factors if name not in known]
    if missing:
        raise LTSError(f"unknown factor(s) {', '.join(missing)}")
    kept = tuple(f for f in model.factors if f.name in set(factors))
    names = {f.name for f in kept}
    groups = {f.control for f in kept}
    dropped = [m.name for m in model.modalities if not set(m.depends_on) <= names]
    notes = [*model.notes, *(f"modality {m}: depends on a dropped factor" for m in dropped)]
    return FactoredModel(
        kept,
        tuple(g for g in model.controls if g.name in groups),
        tuple(m for m in model.modalities if set(m.depends_on) <= names),
        tuple(notes),
    )


def build_lts(
    graph: CIRGraph,
    *,
    factors: Sequence[str] | None = None,
    max_states: int = DEFAULT_MAX_STATES,
    reachable_only: bool = False,
) -> LTS:
    """The LTS of ``graph``'s transition support (LTSError without categorical factors)."""
    try:
        support = support_model(graph, factors)
    except ValueError as exc:
        if isinstance(exc, LTSError):
            raise
        raise LTSError(str(exc)) from exc
    return support.explore(max_states=max_states, reachable_only=reachable_only)


def lts_from_view(view: TransitionView) -> LTS:
    """The LTS of one factor's :class:`TransitionView` (no propositions: a view has no ``A``)."""
    n, k = view.n_states, view.n_actions
    initial = view.initial if view.initial is not None else tuple(range(n))
    terminal = set(view.terminal)
    props = (Proposition("terminal", "terminal"),) if terminal else ()
    return LTS(
        factors=(view.factor,),
        radices=(n,),
        states=tuple((i,) for i in range(n)),
        state_labels=view.state_labels or tuple(str(i) for i in range(n)),
        initial=tuple(initial),
        controls=("u",) if k > 1 else (),
        action_radices=(k,) if k > 1 else (),
        action_labels=(view.action_labels or tuple(str(a) for a in range(k)))
        if k > 1
        else ("noop",),
        transitions=tuple(sorted((j, a if k > 1 else 0, i) for j, i, a in view.transitions)),
        propositions=props,
        labelling=tuple((0,) if i in terminal else () for i in range(n)),
        loss=(probabilities_loss(),),
    )
