"""SMT-LIB 2.6 problems for a CIR model: one ``check-sat`` per problem.

Syntax used (SMT-LIB 2.6 standard, checked with z3 5.4.1 and cvc5 1.4.2 in
strict parsing mode; see ``docs/audits/smtlib.check.md``): ``set-info``,
``set-logic`` (``QF_LRA``, ``QF_LIA``), ``declare-const``, ``define-fun``,
``assert``, ``check-sat``, ``exit``; ``and``/``or`` always with at least two
arguments (cvc5 refuses fewer), ``not``, ``=``, ``<``, ``+``, rational
constants ``(/ p q)``.

Problems
    ``stochastic``: every entry of every normalized tensor is a ``Real``
    constant fixed to its exact rational; one Boolean flag per column is true
    when the column does not sum to 1 or has a negative entry; the problem
    asserts that some flag holds. ``unsat`` is the certificate; a model names
    the offending columns and their entries.

    ``reachability``: a bounded unrolling of the model's support LTS
    (:mod:`cir.lts`) for ``horizon`` steps: ``sat`` when a state whose most
    likely observation is the preferred one is reachable; the model is a
    witness run.

    ``mask``: the same unrolling restricted to admissible (state, action)
    pairs; ``sat`` when a reachable state has no admissible action (a
    counterexample run), ``unsat`` certifies that the mask never strands the
    agent within the horizon.

Each problem starts with a ``; gnn-connector-map: {json}`` comment line that
maps symbols back to CIR nodes, so a solver model becomes a tensor entry or a
``trace`` annotation without the CIR at hand.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

from gnn_connector.cir.factor import FactoredModel, joint, unravel
from gnn_connector.cir.graph import CIRGraph
from gnn_connector.cir.lts import LTS, identifier
from gnn_connector.core.loss import LossItem, LossSeverity
from gnn_connector.core.rational import (
    DEFAULT_MAX_DENOMINATOR,
    RationalError,
    RationalTensor,
    rational_tensor,
    renormalize,
)

MAP_PREFIX = "; gnn-connector-map: "
MAP_SCHEMA = "gnn-connector/smtlib-map/v1"
HEADER = "(set-info :smt-lib-version 2.6)"
DEFAULT_HORIZON = 10
MAX_TRANSITIONS = 20_000
MAX_HORIZON = 200


@dataclass
class Problem:
    name: str  # file stem
    kind: str  # stochastic | reachability | mask
    text: str
    map: dict[str, Any]
    loss: list[LossItem] = field(default_factory=list)


# ------------------------------------------------------------------- terms
def real(value: Fraction) -> str:
    value = Fraction(value)
    if value < 0:
        return f"(- {real(-value)})"
    if value.denominator == 1:
        return f"{value.numerator}.0"
    return f"(/ {value.numerator}.0 {value.denominator}.0)"


def conj(parts: Sequence[str]) -> str:
    """``and`` with at least two arguments (``true``, or the term itself, otherwise)."""
    if not parts:
        return "true"
    return parts[0] if len(parts) == 1 else f"(and {' '.join(parts)})"


def disj(parts: Sequence[str]) -> str:
    if not parts:
        return "false"
    return parts[0] if len(parts) == 1 else f"(or {' '.join(parts)})"


def _header(
    kind: str, graph_id: str, mapping: dict[str, Any], comments: Iterable[str]
) -> list[str]:
    data = {"schema": MAP_SCHEMA, "kind": kind, "graph_id": graph_id, **mapping}
    return [
        *(f"; {c}" for c in comments),
        MAP_PREFIX + json.dumps(data, sort_keys=True, ensure_ascii=False),
        HEADER,
    ]


def read_map(text: str) -> dict[str, Any] | None:
    for line in text.splitlines()[:20]:
        if line.startswith(MAP_PREFIX):
            try:
                data = json.loads(line[len(MAP_PREFIX) :])
            except ValueError:
                return None
            return data if isinstance(data, dict) and data.get("schema") == MAP_SCHEMA else None
    return None


# --------------------------------------------------------------- tensors
def model_tensors(
    graph: CIRGraph, policy: str = "none", max_denominator: int = DEFAULT_MAX_DENOMINATOR
) -> tuple[list[tuple[str, RationalTensor]], list[LossItem]]:
    """(node id, exact tensor) for every normalized distribution, as written (``none``) or
    renormalized; nothing is refused here: refusing is the solver's job."""
    out: list[tuple[str, RationalTensor]] = []
    loss: list[LossItem] = []
    for node in graph.distributions():
        values = node.get("values")
        normalization = str(node.get("normalization") or "none")
        if not isinstance(values, list) or normalization not in ("column", "sum"):
            continue
        name = str(node.get("name") or node.id)
        try:
            tensor = rational_tensor(
                values, name=name, normalization=normalization, max_denominator=max_denominator
            )
            if policy != "none":
                changed = renormalize(tensor, policy)
                tensor = changed.tensor
                item = changed.loss()
                if item is not None:
                    loss.append(item)
        except RationalError as exc:
            loss.append(LossItem("LOSS-SMT-TENSOR", LossSeverity.WARN, str(exc), scope=node.id))
            continue
        out.append((node.id, tensor))
    return out, loss


def stochastic(graph_id: str, tensors: Sequence[tuple[str, RationalTensor]]) -> Problem:
    """Some column of some tensor is not a probability distribution (``unsat`` = certificate)."""
    lines: list[str] = []
    flags: dict[str, Any] = {}
    entries: dict[str, Any] = {}
    taken: set[str] = set()
    for node, tensor in tensors:
        base = _unique(identifier(tensor.name or node), taken)
        flat = tensor.flat()
        names = []
        for index, value in enumerate(flat):
            digits = unravel(index, tensor.shape) if tensor.shape else ()
            symbol = f"{base}_{'_'.join(map(str, digits))}" if digits else base
            names.append(symbol)
            entries[symbol] = {"tensor": tensor.name, "node": node, "index": list(digits)}
            lines += [f"(declare-const {symbol} Real)", f"(assert (= {symbol} {real(value)}))"]
        for key, indices in tensor.columns():
            flag = f"bad_{base}" + ("_" + "_".join(map(str, key)) if key else "")
            members = [names[i] for i in indices]
            total = members[0] if len(members) == 1 else f"(+ {' '.join(members)})"
            wrong = disj([f"(not (= {total} 1.0))", *(f"(< {m} 0.0)" for m in members)])
            flags[flag] = {
                "tensor": tensor.name,
                "node": node,
                "column": list(key),
                "entries": members,
            }
            lines += [f"(declare-const {flag} Bool)", f"(assert (= {flag} {wrong}))"]
    if not flags:
        lines.append("(assert false)")  # nothing to check: trivially certified
    else:
        lines.append(f"(assert {disj(list(flags))})")
    comments = [
        "Well-formedness certificate: unsat means every column of every normalized tensor",
        "is a probability distribution (exact rationals; columns as in CIR normalization).",
    ]
    text = "\n".join(
        [
            *_header("stochastic", graph_id, {"flags": flags, "entries": entries}, comments),
            "(set-logic QF_LRA)",
            *lines,
            "(check-sat)",
            "(exit)",
        ]
    )
    return Problem("stochastic", "stochastic", text + "\n", {"flags": flags, "entries": entries})


def _unique(name: str, taken: set[str]) -> str:
    out, i = name, 1
    while out in taken:
        i += 1
        out = f"{name}_{i}"
    taken.add(out)
    return out


# ------------------------------------------------------------------- LTS
def lts_map(lts: LTS, refs: dict[str, str]) -> dict[str, Any]:
    """What a trace annotation needs: factor and control nodes, the states' digits."""
    return {
        "factors": [
            {"name": n, "node": refs.get(n), "size": r}
            for n, r in zip(lts.factors, lts.radices, strict=True)
        ],
        "controls": [
            {"name": n, "node": refs.get(n), "size": r}
            for n, r in zip(lts.controls, lts.action_radices, strict=True)
        ],
        "states": [list(s) for s in lts.states],
        "actions": len(lts.action_labels),
    }


def _relation(lts: LTS) -> list[str]:
    if len(lts.transitions) > MAX_TRANSITIONS:
        raise ValueError(f"the support LTS has more than {MAX_TRANSITIONS} transitions")
    init = disj([f"(= s {s})" for s in lts.initial])
    trans = disj([f"(and (= s {s}) (= a {a}) (= t {t}))" for s, a, t in lts.transitions])
    return [
        f"(define-fun init ((s Int)) Bool {init})",
        f"(define-fun trans ((s Int) (a Int) (t Int)) Bool {trans})",
    ]


def _unrolling(horizon: int, step: str) -> list[str]:
    lines = [f"(declare-const s_{t} Int)" for t in range(horizon + 1)]
    lines += [f"(declare-const a_{t} Int)" for t in range(horizon)]
    lines += [f"(declare-const step_{t} Bool)" for t in range(horizon)]
    lines.append("(assert (init s_0))")
    lines += [f"(assert (= step_{t} {step.format(t=t, u=t + 1)}))" for t in range(horizon)]
    return lines


def _prefixes(horizon: int, target: str) -> str:
    """Some prefix of valid steps ends in a state where ``target`` holds."""
    cases = [
        conj([*(f"step_{u}" for u in range(t)), f"({target} s_{t})"]) for t in range(horizon + 1)
    ]
    return disj(cases)


def reachability(
    graph_id: str,
    lts: LTS,
    goal: Sequence[int],
    horizon: int,
    refs: dict[str, str],
    *,
    name: str,
    about: str,
) -> Problem:
    horizon = _check_horizon(horizon)
    mapping = {
        **lts_map(lts, refs),
        "horizon": horizon,
        "goal": sorted(goal),
        "property": about,
        "verdict": "witness",
    }
    target = disj([f"(= s {s})" for s in sorted(goal)])
    text = "\n".join(
        [
            *_header(
                "reachability",
                graph_id,
                mapping,
                [f"Bounded reachability ({horizon} steps) on the support LTS: {about}."],
            ),
            "(set-logic QF_LIA)",
            *_relation(lts),
            f"(define-fun goal ((s Int)) Bool {target})",
            *_unrolling(horizon, "(trans s_{t} a_{t} s_{u})"),
            f"(assert {_prefixes(horizon, 'goal')})",
            "(check-sat)",
            "(exit)",
        ]
    )
    return Problem(name, "reachability", text + "\n", mapping)


def mask(
    graph_id: str,
    lts: LTS,
    forbidden: set[tuple[int, int]],
    horizon: int,
    refs: dict[str, str],
) -> Problem:
    """A reachable state without admissible actions (``unsat`` = the mask is feasible)."""
    horizon = _check_horizon(horizon)
    actions = len(lts.action_labels)
    allowed = [
        f"(and (= s {s}) (= a {a}))"
        for s in range(lts.n_states)
        for a in range(actions)
        if (s, a) not in forbidden
    ]
    dead = [
        f"(= s {s})"
        for s in range(lts.n_states)
        if all((s, a) in forbidden for a in range(actions))
    ]
    about = f"every state reached within {horizon} steps keeps an admissible action"
    mapping = {
        **lts_map(lts, refs),
        "horizon": horizon,
        "forbidden": sorted([list(p) for p in forbidden]),
        "property": about,
        "verdict": "counterexample",
    }
    text = "\n".join(
        [
            *_header("mask", graph_id, mapping, [f"Feasibility mask: {about} (unsat)."]),
            "(set-logic QF_LIA)",
            *_relation(lts),
            f"(define-fun admissible ((s Int) (a Int)) Bool {disj(allowed)})",
            f"(define-fun dead ((s Int)) Bool {disj(dead)})",
            *_unrolling(horizon, "(and (admissible s_{t} a_{t}) (trans s_{t} a_{t} s_{u}))"),
            f"(assert {_prefixes(horizon, 'dead')})",
            "(check-sat)",
            "(exit)",
        ]
    )
    return Problem("mask", "mask", text + "\n", mapping)


def _check_horizon(horizon: int) -> int:
    if not 0 <= horizon <= MAX_HORIZON:
        raise ValueError(f"horizon must be between 0 and {MAX_HORIZON}")
    return horizon


# ------------------------------------------------------------------ goals
def preferred_goals(model: FactoredModel, lts: LTS) -> list[tuple[str, int, list[int]]]:
    """Per modality with C: (name, preferred value, LTS states where it is most likely)."""
    position = {f.name: i for i, f in enumerate(model.factors)}
    out = []
    for m in model.modalities:
        if m.c is None:
            continue
        prefs = [float(x) for x in m.c]
        best = prefs.index(max(prefs))
        states = []
        for number, state in enumerate(lts.states):
            cell_row = []
            for k in range(m.size):
                cell = m.a[k]
                for dep in m.depends_on:
                    cell = cell[state[position[dep]]]
                cell_row.append(float(cell))
            top = max(cell_row)
            if cell_row[best] == top:
                states.append(number)
        out.append((m.name, best, states))
    return out


def forbidden_pairs(lts: LTS, raw: Any) -> set[tuple[int, int]]:
    """``[{"state": [digits], "action": [digits]}]`` as (LTS state, joint action) pairs."""
    out: set[tuple[int, int]] = set()
    if not raw:
        return out
    if not isinstance(raw, list):
        raise ValueError("mask must be a list of {state, action} pairs")
    actions: list[tuple[int, ...]] = list(joint(lts.action_radices)) if lts.action_radices else [()]
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError("mask entries are objects with state and action digits")
        state = tuple(int(x) for x in item.get("state") or [])
        action = tuple(int(x) for x in item.get("action") or [])
        if state not in lts.states or action not in actions:
            raise ValueError(f"mask entry {item} does not name a state and action of the model")
        out.add((lts.states.index(state), actions.index(action)))
    return out
