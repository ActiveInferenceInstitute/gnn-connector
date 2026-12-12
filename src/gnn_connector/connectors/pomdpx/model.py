"""GNN-CIR <-> POMDPX, factor by factor (no flattening).

Export (:func:`document_from_cir`): every categorical hidden-state factor with
a ``B`` is a ``StateVar`` (``<name>_0`` / ``<name>_1``); every control group an
``ActionVar`` (an uncontrolled model gets one ``noop`` action, since POMDPX
needs an action variable); every modality an ``ObsVar``. ``D_f``, ``B_f`` and
``A_m`` become CondProbs written as full tables (``-`` for every variable, so
no value name has to be resolved); ``C_m`` a reward ``Func`` over ``o_m``. A
single-factor model imported from a ``.POMDP`` file brings back its
action-dependent ``O`` and its rewards (``metadata.pomdp``); a model imported
from POMDPX brings back the tables GNN could not hold (``metadata.pomdpx``).

Import (:func:`cir_from_document`) reads TBL parameters densely and builds a
factored GNN-shaped CIR. Transitions that couple state variables, and
observations of previous states, have no GNN form and are ``unsupported``.
"""

from __future__ import annotations

import itertools
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from gnn_connector.cir.factor import FactoredModel, factored_model, ravel
from gnn_connector.cir.graph import CIRGraph, Edge, EdgeKind, Node, NodeKind, Origin, Role
from gnn_connector.cir.validate import UNSPECIFIED
from gnn_connector.connectors.pomdp import model as flat
from gnn_connector.connectors.pomdp.cassandra import number
from gnn_connector.connectors.pomdpx.document import (
    PomdpxDocument,
    Table,
    Var,
    dense,
)
from gnn_connector.core.loss import LossItem, LossSeverity

METADATA_KEY = "pomdpx"
CANONICAL_B = ["next_state", "previous_state", "action"]
_UNSAFE = re.compile(r"[^A-Za-z0-9_\-]")


class ModelError(ValueError):
    """No POMDPX reading of the CIR, or no GNN reading of the document (unsupported)."""


@dataclass
class Exported:
    document: PomdpxDocument
    loss: list[LossItem]
    represented: set[str]


def token(name: str, prefix: str) -> str:
    """An XML token that SARSOP's tokenizer keeps whole."""
    text = _UNSAFE.sub("_", str(name))
    if not text or not text[0].isalpha() or not text.isascii():
        text = f"{prefix}{text}"
    return text


def _values(labels: Sequence[str] | None, prefix: str) -> list[str] | None:
    if labels is None or list(labels) == [str(i) for i in range(len(labels))]:
        return None
    out: list[str] = []
    for label in labels:
        name, k = token(label, prefix), 1
        while name in out:
            name, k = f"{token(label, prefix)}_{k}", k + 1
        out.append(name)
    return out


def _unique(name: str, used: set[str]) -> str:
    candidate, k = name, 1
    while candidate in used:
        candidate, k = f"{name}_{k}", k + 1
    used.add(candidate)
    return candidate


def _floats(values: Any) -> Any:
    if isinstance(values, list):
        return [_floats(v) for v in values]
    return float(values)


def _numbers(values: Sequence[Any]) -> list[str]:
    return [number(float(x)) for x in values]


def _at(tensor: Any, index: Sequence[int]) -> Any:
    for i in index:
        tensor = tensor[i]
    return tensor


# -------------------------------------------------------------------- export
def document_from_cir(graph: CIRGraph, *, discount: float | None = None) -> Exported:
    try:
        model = factored_model(flat.specified(graph))
    except ValueError as exc:
        raise ModelError(str(exc)) from exc
    loss: list[LossItem] = list(_notes(model))
    raw = graph.metadata.get(METADATA_KEY)
    recorded: dict[str, Any] = raw if isinstance(raw, dict) else {}
    value, source = _discount(graph, recorded, discount)
    loss.append(
        LossItem(
            "LOSS-POMDP-DISCOUNT",
            LossSeverity.INFO,
            f"discount {value} from {source}: GNN models have no discount factor",
        )
    )
    used: set[str] = set()
    observed = set(recorded.get("fully_observed") or [])
    states: list[Var] = []
    for f in model.factors:
        base = _unique(token(f.name, "s"), used)
        used.update({f"{base}_0", f"{base}_1"})
        states.append(
            Var(
                "state",
                f"{base}_0",
                f"{base}_1",
                _values(f.labels, "s"),
                f.size,
                fully_observed=not model.modalities or base in observed,
            )
        )
    actions = [
        Var("action", _unique(token(g.name, "a"), used), values=_values(g.labels, "a"), size=g.size)
        for g in model.controls
    ]
    if not actions:
        actions = [Var("action", _unique("action", used), values=["noop"], size=1)]
    observations = [
        Var(
            "observation",
            _unique(token(m.name, "o"), used),
            values=_values(m.labels, "o"),
            size=m.size,
        )
        for m in model.modalities
    ]
    group = {g.name: a for g, a in zip(model.controls, actions, strict=False)}
    by_factor = {f.name: s for f, s in zip(model.factors, states, strict=True)}
    tables: list[Table] = []
    for f, s in zip(model.factors, states, strict=True):
        if f.d is not None:
            tables.append(Table("InitialStateBelief", [s.name], [], [(["-"], _numbers(f.d))]))
        else:
            tables.append(Table("InitialStateBelief", [s.name], [], [(["-"], ["uniform"])]))
            loss.append(
                LossItem(
                    "LOSS-POMDPX-START",
                    LossSeverity.WARN,
                    f"{f.name} has no D; SARSOP needs an initial belief, written uniform",
                    scope=f.name,
                )
            )
    for f, s in zip(model.factors, states, strict=True):
        b = _floats(f.b)
        driver = group.get(f.control) if f.control else None
        if driver is not None:
            cells = [
                b[e][p][a] for a in range(driver.size) for p in range(f.size) for e in range(f.size)
            ]
            parents = [driver.name, s.name]
        else:
            cells = [b[e][p][0] for p in range(f.size) for e in range(f.size)]
            parents = [s.name]
        tables.append(
            Table(
                "StateTransitionFunction",
                [str(s.curr)],
                parents,
                [(["-"] * (len(parents) + 1), _numbers(cells))],
            )
        )
    rewards: list[Var] = []
    for m, o in zip(model.modalities, observations, strict=True):
        deps = [by_factor[name] for name in m.depends_on]
        radices = [d.size for d in deps]
        a = _floats(m.a)
        cells = [
            _at(a, (k, *digits))
            for digits in itertools.product(*map(range, radices))
            for k in range(m.size)
        ]
        tables.append(
            Table(
                "ObsFunction",
                [o.name],
                [str(d.curr) for d in deps],
                [(["-"] * (len(deps) + 1), _numbers(cells))],
            )
        )
        if m.c is not None:
            reward = Var("reward", _unique(f"reward_{o.name}", used))
            rewards.append(reward)
            tables.append(
                Table("RewardFunction", [reward.name], [o.name], [(["-"], _numbers(_floats(m.c)))])
            )
    if rewards:
        loss.append(
            LossItem(
                "LOSS-POMDP-PREFERENCE-REWARD",
                LossSeverity.INFO,
                "C (log-preferences over observations) written as rewards R(o); solvers "
                "maximize expected discounted reward, not expected free energy",
                scope="C",
            )
        )
    doc = PomdpxDocument([*states, *actions, *observations, *rewards], tables, value)
    _cassandra_extras(graph, model, doc, loss, used)
    _recorded_tables(recorded, doc, loss)
    if not doc.of_kind("reward"):
        reward = Var("reward", _unique("reward", used))
        doc.variables.append(reward)
        first = doc.of_kind("action")[0]
        doc.tables.append(
            Table("RewardFunction", [reward.name], [first.name], [(["-"], ["0.0"] * first.size)])
        )
    represented = _represented(graph, model)
    return Exported(doc, loss, represented)


def _notes(model: FactoredModel) -> list[LossItem]:
    if not model.notes:
        return []
    return [LossItem("LOSS-FACTOR-PARTIAL", LossSeverity.WARN, "; ".join(model.notes))]


def _discount(
    graph: CIRGraph, recorded: dict[str, Any], override: float | None
) -> tuple[float, str]:
    if override is not None:
        return float(override), "the discount option"
    for key, data in ((METADATA_KEY, recorded), ("pomdp", graph.metadata.get("pomdp"))):
        value = (data or {}).get("discount") if isinstance(data, dict) else None
        if isinstance(value, (int, float)) and not isinstance(value, bool) and value < 1:
            return float(value), f"metadata.{key}.discount (an earlier import)"
    return flat.DEFAULT_DISCOUNT, "the default"


def _cassandra_extras(
    graph: CIRGraph, model: FactoredModel, doc: PomdpxDocument, loss: list[LossItem], used: set[str]
) -> None:
    """Action-dependent O and rewards a ``.POMDP`` import kept (single-factor models only)."""
    recorded = graph.metadata.get("pomdp")
    if not isinstance(recorded, dict) or len(model.factors) != 1 or len(model.controls) > 1:
        return
    if len(model.modalities) > 1:
        return
    try:
        cdoc = flat.document_from_cir(graph).document
    except flat.ModelError:  # pragma: no cover - factored_model already succeeded
        return
    state, action = doc.of_kind("state")[0], doc.of_kind("action")[0]
    tables = cdoc.observation_probs
    obs = doc.of_kind("observation")
    if (
        tables is not None
        and obs
        and any(t != tables[0] for t in tables)
        and action.size == cdoc.n_actions
    ):
        cells = [
            tables[a][e][o]
            for a in range(cdoc.n_actions)
            for e in range(cdoc.n_states)
            for o in range(cdoc.n_observations)
        ]
        doc.tables = [t for t in doc.tables if t.section != "ObsFunction"]
        doc.tables.append(
            Table(
                "ObsFunction",
                [obs[0].name],
                [action.name, str(state.curr)],
                [(["-", "-", "-"], _numbers(cells))],
            )
        )
    statements = recorded.get("rewards")
    if not statements or not cdoc.rewards or any(m.c is not None for m in model.modalities):
        return
    sign = -1.0 if cdoc.values == "cost" else 1.0
    reward = Var("reward", _unique("reward", used))
    parents = [action.name, state.name, str(state.curr), *([obs[0].name] if obs else [])]
    names = [
        action.value_names(),
        state.value_names(),
        state.value_names(),
        *([obs[0].value_names()] if obs else []),
    ]
    picks = [[r.action, r.start, r.end, *([r.observation] if obs else [])] for r in cdoc.rewards]
    # Only the positions some statement names (Tiger's rewards depend on action and state).
    positions = [j for j in range(len(parents)) if any(p[j] is not None for p in picks)] or [0]
    entries = []
    for r, pick in zip(cdoc.rewards, picks, strict=True):
        instance = ["*" if (value := pick[j]) is None else names[j][value] for j in positions]
        entries.append((instance, [number(sign * r.value)]))
    parents = [parents[j] for j in positions]
    doc.variables.append(reward)
    doc.tables.append(Table("RewardFunction", [reward.name], parents, entries))


def _recorded_tables(recorded: dict[str, Any], doc: PomdpxDocument, loss: list[LossItem]) -> None:
    """Tables a POMDPX import kept (rewards, action-dependent observations), if they still fit."""
    raw = recorded.get("tables") or []
    dropped = 0
    for data in raw:
        try:
            table = Table.from_dict(data)
            if table.section == "RewardFunction":
                reward = Var("reward", table.var[0])
                if doc.lookup(reward.name) is None:
                    doc.variables.append(reward)
            elif table.section == "ObsFunction":
                doc.tables = [
                    t for t in doc.tables if not (t.section == "ObsFunction" and t.var == table.var)
                ]
            dense(doc, table, probabilities=table.section != "RewardFunction")
        except (KeyError, TypeError, ValueError, IndexError):
            dropped += 1
            continue
        doc.tables.append(table)
    if dropped:
        loss.append(
            LossItem(
                "LOSS-POMDPX-TABLE",
                LossSeverity.WARN,
                f"{dropped} table(s) recorded by an earlier import no longer fit the model",
                scope="metadata.pomdpx.tables",
            )
        )


def _represented(graph: CIRGraph, model: FactoredModel) -> set[str]:
    names = {f.name for f in model.factors} | {g.name for g in model.controls}
    names |= {m.name for m in model.modalities}
    names |= {f.b_name for f in model.factors} | {f.d_name for f in model.factors if f.d_name}
    names |= {m.a_name for m in model.modalities} | {m.c_name for m in model.modalities if m.c_name}
    return {
        n.id
        for n in graph.nodes.values()
        if n.kind in (NodeKind.VARIABLE, NodeKind.DISTRIBUTION) and str(n.get("name")) in names
    }


# -------------------------------------------------------------------- import
@dataclass
class _Factor:
    var: Var
    name: str
    b: list[list[list[float]]]
    d: list[float] | None
    control: Var | None


@dataclass
class _Modality:
    var: Var
    name: str
    deps: list[_Factor]
    a: Any
    c: list[float] | None = None


@dataclass
class Built:
    graph: CIRGraph
    loss: list[LossItem] = field(default_factory=list)


def _base(var: Var) -> str:
    if var.name.endswith("_0") and var.curr == f"{var.name[:-2]}_1":
        return var.name[:-2]
    return var.name


def _labels(var: Var) -> list[str] | None:
    return list(var.values) if var.values is not None else None


def cir_from_document(
    doc: PomdpxDocument, origin: Origin, *, model_name: str, observation_action: int = 0
) -> Built:
    loss = [
        LossItem(
            "LOSS-POMDP-DISCOUNT",
            LossSeverity.INFO,
            f"discount {doc.discount}: GNN models have no discount factor",
            recoverable_via="metadata.pomdpx.discount",
        )
    ]
    record: dict[str, Any] = {"discount": doc.discount}
    states = doc.of_kind("state")
    if not states:
        raise ModelError("the document declares no state variable")
    curr = {str(s.curr): s for s in states}
    prev = {s.name: s for s in states}
    actions = {a.name: a for a in doc.of_kind("action")}
    for table in doc.tables:
        if table.section != "RewardFunction" and len(table.var) != 1:
            raise ModelError(f"{table.section}: a CondProb over several variables has no GNN form")
    factors: list[_Factor] = []
    for s in states:
        transition = [
            t for t in doc.tables if t.section == "StateTransitionFunction" and t.var == [s.curr]
        ]
        if not transition:
            raise ModelError(f"no StateTransitionFunction for {s.curr}")
        table = transition[-1]
        others = [p for p in table.parents if p in curr or (p in prev and p != s.name)]
        drivers = [actions[p] for p in table.parents if p in actions]
        if others:
            raise ModelError(f"{s.curr} depends on other state variables ({', '.join(others)})")
        if len(drivers) > 1:
            raise ModelError(f"{s.curr} depends on several action variables")
        axes, cells = dense(doc, table, probabilities=True)
        driver = drivers[0] if drivers else None
        k = driver.size if driver else 1
        sizes = [v.size for v in axes]
        b = [[[0.0] * k for _ in range(s.size)] for _ in range(s.size)]
        order = [*table.parents, *table.var]
        for a, p, e in itertools.product(range(k), range(s.size), range(s.size)):
            pick = {s.name: p, str(s.curr): e, **({driver.name: a} if driver else {})}
            b[e][p][a] = cells[ravel([pick[name] for name in order], sizes)]
        belief = [t for t in doc.tables if t.section == "InitialStateBelief" and t.var == [s.name]]
        d = None
        if belief:
            if belief[-1].parents:
                raise ModelError(f"the initial belief of {s.name} is conditional (MOMDP)")
            d = dense(doc, belief[-1], probabilities=True)[1]
        factors.append(_Factor(s, _base(s), b, d, driver))
    by_curr = {str(f.var.curr): f for f in factors}
    modalities: list[_Modality] = []
    kept: list[dict[str, Any]] = []
    for o in doc.of_kind("observation"):
        found = [t for t in doc.tables if t.section == "ObsFunction" and t.var == [o.name]]
        if not found:
            raise ModelError(f"no ObsFunction for {o.name}")
        table = found[-1]
        bad = [p for p in table.parents if p not in by_curr and p not in actions]
        if bad:
            raise ModelError(
                f"{o.name} depends on {', '.join(bad)} (only current states and actions "
                "have a GNN form)"
            )
        axes, cells = dense(doc, table, probabilities=True)
        sizes = [v.size for v in axes]
        deps = [f for f in factors if str(f.var.curr) in table.parents]  # factor order
        drivers = [v for v in axes if v.kind == "action"]
        if drivers:
            kept.append(table.to_dict())
            loss.append(
                LossItem(
                    "LOSS-POMDPX-ACTION-OBSERVATION",
                    LossSeverity.WARN,
                    f"{o.name} depends on {', '.join(v.name for v in drivers)}; A is its table "
                    f"under action value {observation_action} (GNN's A does not depend on "
                    "the action)",
                    scope=o.name,
                    recoverable_via="metadata.pomdpx.tables",
                )
            )
        a = _nested(o.size, [f.var.size for f in deps])
        for k_ in range(o.size):
            for digits in itertools.product(*(range(f.var.size) for f in deps)):
                where = {str(f.var.curr): x for f, x in zip(deps, digits, strict=True)}
                index = []
                for v in axes:
                    if v is o:
                        index.append(k_)
                    elif v.kind == "action":
                        index.append(min(observation_action, v.size - 1))
                    else:
                        index.append(where[str(v.curr)])
                _put(a, (k_, *digits), cells[ravel(index, sizes)])
        modalities.append(_Modality(o, o.name, deps, a))
    by_obs = {m.var.name: m for m in modalities}
    for table in (t for t in doc.tables if t.section == "RewardFunction"):
        axes, cells = dense(doc, table, probabilities=False)
        target = _observation_only(axes, cells)
        if target is not None and target[0] in by_obs:
            m = by_obs[target[0]]
            m.c = [x + y for x, y in zip(m.c or [0.0] * m.var.size, target[1], strict=True)]
        elif any(cells):
            kept.append(table.to_dict())
            loss.append(
                LossItem(
                    "LOSS-POMDPX-REWARD",
                    LossSeverity.WARN,
                    f"reward {table.var[0]} depends on {', '.join(table.parents) or 'nothing'}; "
                    "GNN preferences C are over observations only",
                    scope=table.var[0],
                    recoverable_via="metadata.pomdpx.tables",
                )
            )
    unused = [v for v in actions.values() if all(f.control is not v for f in factors)]
    for v in unused:
        if v.size > 1:
            loss.append(
                LossItem(
                    "LOSS-POMDPX-UNUSED-ACTION",
                    LossSeverity.WARN,
                    f"action variable {v.name} drives no state variable and is dropped",
                    scope=v.name,
                )
            )
    if kept:
        record["tables"] = kept
    observed = [_base(s) for s in states if s.fully_observed]
    if observed and modalities:
        record["fully_observed"] = observed
        loss.append(
            LossItem(
                "LOSS-POMDPX-FULLY-OBSERVED",
                LossSeverity.INFO,
                f"{', '.join(observed)} are fully observed (MOMDP); GNN has no such flag",
                recoverable_via="metadata.pomdpx.fully_observed",
            )
        )
    graph = build_factored(
        factors, modalities, origin, {"model_name": model_name, METADATA_KEY: record}
    )
    states_now = [str(n.get("name")) for n in graph.variables(Role.HIDDEN_STATE)]
    renamed = [
        f"{f.name} -> {now}" for f, now in zip(factors, states_now, strict=True) if f.name != now
    ]
    if renamed:
        loss.append(
            LossItem(
                "LOSS-POMDPX-NAME",
                LossSeverity.INFO,
                "renamed so that each factor's B and D follow GNN's suffix convention: "
                + ", ".join(renamed),
            )
        )
    return Built(graph, loss)


def _nested(rows: int, sizes: list[int]) -> Any:
    if not sizes:
        return [0.0] * rows

    def build(level: int) -> Any:
        if level == len(sizes) - 1:
            return [0.0] * sizes[level]
        return [build(level + 1) for _ in range(sizes[level])]

    return [build(0) for _ in range(rows)]


def _put(tensor: Any, index: Sequence[int], value: float) -> None:
    for i in index[:-1]:
        tensor = tensor[i]
    tensor[index[-1]] = value


def _observation_only(axes: list[Var], cells: list[float]) -> tuple[str, list[float]] | None:
    """(observation name, values) when the function varies along one observation axis only."""
    sizes = [v.size for v in axes]
    candidates = [i for i, v in enumerate(axes) if v.kind == "observation"]
    for keep in candidates:
        values = []
        for x in range(sizes[keep]):
            seen = {
                cells[ravel(list(digits), sizes)]
                for digits in itertools.product(
                    *(range(s) if i != keep else (x,) for i, s in enumerate(sizes))
                )
            }
            if len(seen) != 1:
                break
            values.append(seen.pop())
        else:
            return axes[keep].name, values
    return None


# ------------------------------------------------------------- the builder
def _suffix(name: str) -> str:
    return name.split("_", 1)[1] if "_" in name else ""


def build_factored(
    factors: list[_Factor], modalities: list[_Modality], origin: Origin, metadata: dict[str, Any]
) -> CIRGraph:
    """A factored GNN-shaped CIR whose names :func:`cir.factor.factored_model` resolves."""
    graph = CIRGraph()
    order = itertools.count()
    used: set[str] = set()

    def pick(name: str, prefix: str, taken_suffixes: set[str]) -> str:
        candidate = name
        if _suffix(candidate) in taken_suffixes or candidate in used:
            candidate = f"{prefix}_{name}"
        base, k = candidate, 1
        while _suffix(candidate) in taken_suffixes or candidate in used:
            candidate, k = f"{base}{k}", k + 1
        used.add(candidate)
        taken_suffixes.add(_suffix(candidate))
        return candidate

    def tensor_name(family: str, var: str) -> str:
        suffix = _suffix(var)
        return f"{family}_{suffix}" if suffix else family

    def variable(name: str, role: Role, size: int, labels: list[str] | None, dtype: str) -> str:
        domain: dict[str, Any] = {"type": "categorical", "size": size}
        if labels is not None:
            domain["labels"] = labels
        attrs: dict[str, Any] = {
            "name": name,
            "role": role.value,
            "dtype": dtype,
            "domain": domain,
            "order": next(order),
        }
        if role is not Role.ACTION:
            attrs["dimensions"] = [size, 1]
        graph.add_node(Node(f"v:{name}", NodeKind.VARIABLE, origin, attrs))
        return f"v:{name}"

    def distribution(name: str, family: str, norm: str, values: Any, shape: list[int]) -> str:
        attrs = {
            "name": name,
            "family": family,
            "normalization": norm,
            "shape": shape,
            "values": UNSPECIFIED if values is None else values,
            "order": next(order),
        }
        if family == "B":
            attrs["orientation"] = CANONICAL_B
        graph.add_node(Node(f"d:{name}", NodeKind.DISTRIBUTION, origin, attrs))
        return f"d:{name}"

    wiring: list[tuple[str, str, str]] = []
    state_suffixes: set[str] = set()
    names: dict[int, str] = {}
    for i, f in enumerate(factors):
        names[i] = pick(f.name, "s", state_suffixes)
    controls: dict[str, str] = {}
    for f in factors:
        if f.control is not None and f.control.name not in controls:
            controls[f.control.name] = _unique(f.control.name, used)
    for i, f in enumerate(factors):
        n, k = f.var.size, len(f.b[0][0])
        var = variable(names[i], Role.HIDDEN_STATE, n, _labels(f.var), "float")
        b = distribution(tensor_name("B", names[i]), "B", "column", f.b, [n, n, k])
        if f.d is not None:
            d = distribution(tensor_name("D", names[i]), "D", "sum", f.d, [n])
            wiring.append((d, var, ">"))
        wiring.append((var, b, "-"))
    drivers = {f.control.name: f.control for f in factors if f.control is not None}
    for original, name in controls.items():
        driver = drivers[original]
        variable(name, Role.ACTION, driver.size, _labels(driver), "integer")
    for i, f in enumerate(factors):
        if f.control is not None:
            wiring.append((f"v:{controls[f.control.name]}", f"d:{tensor_name('B', names[i])}", ">"))
    obs_suffixes: set[str] = set()
    index = {id(f): i for i, f in enumerate(factors)}
    for m in modalities:
        name = pick(m.name, "o", obs_suffixes)
        var = variable(name, Role.OBSERVATION, m.var.size, _labels(m.var), "integer")
        shape = [m.var.size, *(f.var.size for f in m.deps)]
        a = distribution(tensor_name("A", name), "A", "column", m.a, shape)
        for f in m.deps:
            wiring.append((f"v:{names[index[id(f)]]}", a, "-"))
        wiring.append((a, var, "-"))
        if m.c is not None:
            c = distribution(tensor_name("C", name), "C", "none", m.c, [m.var.size])
            wiring.append((c, var, ">"))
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
            "model_parameters": {"num_hidden_states": math.prod(f.var.size for f in factors)},
            **metadata,
        }
    )
    return graph
