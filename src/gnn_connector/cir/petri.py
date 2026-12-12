"""Labeled Petri nets as a CIR service: reachability with silent closure (SPEC 22.3, 23.4).

A :class:`PetriNet` is places, an initial marking and *steps*. A step consumes
tokens from places (a place listed twice needs two tokens: arc weights) and
produces one of its ``branches`` (an exclusive choice inside one step, as at a
BPMN exclusive gateway). A step is *observable* when it has a label and
*silent* otherwise. Connectors build nets from their own notation (BPMN
workflow nets in :mod:`connectors.bpmn.semantics`, PNML P/T nets in
:mod:`connectors.pnml`); this module turns any of them into a discrete model:

* a *time step* is one observable step preceded by any number of silent steps;
* hidden states are (marking after the step, its label) pairs of the labeled
  reachability graph, plus one absorbing end state;
* ``B`` is the probability of the next state under a uniform scheduler over
  enabled steps; with ``controllable`` the action picks the branch of a
  choice step (``route_i``; an out-of-range route is uniform);
* a marking is final when every token sits on a final place (by default, when
  no tokens remain); a non-final marking that enables nothing is a deadlock,
  reported and read as completion;
* more than ``max_tokens`` on a place, or ``max_states`` states, raises
  :class:`PetriError` (connectors report ``unsupported``).

Exact for safe, sound nets; interleavings of concurrent steps are exact.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass, field
from functools import cache

from gnn_connector.cir.builders import DiscreteModelSpec
from gnn_connector.core.loss import LossItem, LossSeverity

END_LABEL = "(end)"
MAX_STATES = 512
MAX_TOKENS = 3
Marking = tuple[int, ...]
State = tuple[Marking, str]  # (marking after the step, step label)


class PetriError(ValueError):
    """The net cannot be turned into a finite model (unbounded, too large)."""


@dataclass(frozen=True)
class Terms:
    """How a notation names its places, its nets and its loss codes."""

    place: str = "place"
    system: str = "net"
    loss_prefix: str = "LOSS-PETRI"


@dataclass(frozen=True)
class Step:
    """One enabled move: consume ``consume`` places, then produce one of ``branches``."""

    node: str
    consume: tuple[int, ...]
    branches: tuple[tuple[int, ...], ...]
    label: str | None  # observable label, or None when silent
    choice: bool  # a choice among branches the agent may control


@dataclass
class PetriNet:
    places: list[str]
    initial: Marking
    steps: list[Step]
    loss: list[LossItem] = field(default_factory=list)
    final_places: frozenset[int] | None = None  # None: final when no tokens remain
    terms: Terms = field(default_factory=Terms)

    def enabled(self, marking: Marking) -> list[Step]:
        return [s for s in self.steps if all(marking[p] >= s.consume.count(p) for p in s.consume)]

    def is_final(self, marking: Marking) -> bool:
        if self.final_places is None:
            return not any(marking)
        return all(c == 0 for p, c in enumerate(marking) if p not in self.final_places)


def fire(marking: Marking, consume: Iterable[int], produce: Iterable[int]) -> Marking:
    out = list(marking)
    for p in consume:
        out[p] -= 1
    for p in produce:
        out[p] += 1
    return tuple(out)


@dataclass
class Reachability:
    states: list[State]
    actions: list[str]
    b: list[list[list[float]]]
    d: list[float]
    loss: list[LossItem]


def reachability(
    net: PetriNet,
    *,
    controllable: bool,
    max_states: int = MAX_STATES,
    max_tokens: int = MAX_TOKENS,
) -> Reachability:
    """Labeled reachability graph with silent closure; exact for safe, sound nets."""
    terms = net.terms
    loss = list(net.loss)
    branching = max([1, *(len(s.branches) for s in net.steps if s.choice)])
    k = branching if controllable else 1
    end_state: State = ((), END_LABEL)
    silent_cycles = 0

    @cache
    def closure(
        marking: Marking, action: int, stack: frozenset[Marking]
    ) -> tuple[tuple[State, float], ...]:
        nonlocal silent_cycles
        if max(marking, default=0) > max_tokens:
            raise PetriError(
                f"more than {max_tokens} tokens on a {terms.place}: unbounded {terms.system}"
            )
        if net.is_final(marking):
            return ((end_state, 1.0),)
        enabled = net.enabled(marking)
        if not enabled:
            loss.append(
                LossItem(
                    f"{terms.loss_prefix}-DEADLOCK",
                    LossSeverity.WARN,
                    "a reachable marking enables nothing; read as completion",
                )
            )
            return ((end_state, 1.0),)
        out: dict[State, float] = {}
        weight = 1.0 / len(enabled)
        for step in enabled:
            options = step.branches
            if step.choice and controllable and action < len(options):
                options = (options[action],)
            for produce in options:
                share = weight / len(options)
                nxt = fire(marking, step.consume, produce)
                if step.label is not None:
                    key = (nxt, step.label)
                    out[key] = out.get(key, 0.0) + share
                    continue
                if nxt in stack:
                    silent_cycles += 1
                    continue
                for state, p in closure(nxt, action, stack | {nxt}):
                    out[state] = out.get(state, 0.0) + share * p
        total = sum(out.values())
        if total <= 0:
            return ((end_state, 1.0),)
        return tuple(sorted(((s, p / total) for s, p in out.items()), key=lambda x: _key(x[0])))

    start = closure(net.initial, 0, frozenset({net.initial}))
    if controllable:  # the first step may also involve a choice: average over actions
        merged: dict[State, float] = {}
        for a in range(k):
            for state, p in closure(net.initial, a, frozenset({net.initial})):
                merged[state] = merged.get(state, 0.0) + p / k
        start = tuple(sorted(merged.items(), key=lambda x: _key(x[0])))
    states: list[State] = []
    index: dict[State, int] = {}
    queue: deque[State] = deque()

    def visit(state: State) -> int:
        if state not in index:
            if len(states) >= max_states:
                raise PetriError(f"more than {max_states} reachable states")
            index[state] = len(states)
            states.append(state)
            queue.append(state)
        return index[state]

    for state, _ in start:
        visit(state)
    rows: dict[tuple[int, int], tuple[tuple[State, float], ...]] = {}
    while queue:
        state = queue.popleft()
        for a in range(k):
            successors = (
                ((end_state, 1.0),)
                if state == end_state
                else closure(state[0], a, frozenset({state[0]}))
            )
            rows[(index[state], a)] = successors
            for nxt, _ in successors:
                visit(nxt)
    n = len(states)
    b = [[[0.0] * k for _ in range(n)] for _ in range(n)]
    for (j, a), successors in rows.items():
        for nxt, p in successors:
            b[index[nxt]][j][a] += p
    d = [0.0] * n
    for state, p in start:
        d[index[state]] += p
    if silent_cycles:
        loss.append(
            LossItem(
                f"{terms.loss_prefix}-SILENT-CYCLE",
                LossSeverity.WARN,
                f"{silent_cycles} silent loop path(s) cut (no activity inside)",
            )
        )
    if any(len(s.consume) > 1 for s in net.steps):
        loss.append(
            LossItem(
                f"{terms.loss_prefix}-INTERLEAVING",
                LossSeverity.INFO,
                "parallel branches are interleaved one activity per time step",
            )
        )
    return Reachability(states, [f"route_{a}" for a in range(k)], b, d, loss)


def _key(state: State) -> tuple[str, Marking]:
    return (state[1], state[0])


def state_label(net: PetriNet, state: State) -> str:
    marking, label = state
    if label == END_LABEL:
        return END_LABEL
    tokens = ",".join(net.places[p] for p, c in enumerate(marking) for _ in range(c))
    return f"{label} @ [{tokens}]"


def model_spec(
    net: PetriNet,
    reach: Reachability,
    *,
    controllable: bool,
    observation_noise: float = 0.0,
    completion_preference: float = 0.0,
    factor: str = "marking",
    action: str = "route",
    observation: str = "activity",
    descriptions: dict[str, str] | None = None,
) -> DiscreteModelSpec:
    """A fully specified single-factor model (A, B, C, D) from a reachability graph.

    Observations are the step labels plus :data:`END_LABEL`; ``A`` reads the last
    label (with optional noise); ``C`` prefers completion by ``completion_preference``.
    """
    labels = [*sorted({s[1] for s in reach.states if s[1] != END_LABEL}), END_LABEL]
    m, n = len(labels), len(reach.states)
    a = [[0.0] * n for _ in range(m)]
    for j, state in enumerate(reach.states):
        hit = labels.index(state[1])
        for o in range(m):
            if m == 1:
                a[o][j] = 1.0
            elif o == hit:
                a[o][j] = 1.0 - observation_noise
            else:
                a[o][j] = observation_noise / (m - 1)
    c = [completion_preference if lbl == END_LABEL else 0.0 for lbl in labels]
    return DiscreteModelSpec(
        states=[state_label(net, s) for s in reach.states],
        b=reach.b,
        actions=reach.actions,
        d=reach.d,
        observations=labels,
        a=a,
        c=c,
        factor=factor,
        action=action,
        observation=observation,
        controllable=controllable,
        descriptions=dict(descriptions or {}),
    )
