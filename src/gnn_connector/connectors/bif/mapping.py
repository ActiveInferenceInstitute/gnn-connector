"""Bayesian networks <-> GNN-CIR.

**Dynamic models (a GNN POMDP with ``B``)** are written as a two-slice network
(2TBN) with the connector's slice convention: every hidden factor ``s`` is a
pair ``s_t0``, ``s_t1``; every observation ``o`` is ``o_t0`` and ``o_t1`` (with
the same CPT); every action variable (control group) ``u`` is ``u_t0``.

=========================  =========================================
CPT                        GNN-CIR
=========================  =========================================
``s_t0``                   ``D`` (uniform when the model has none)
``u_t0``                   ``E`` for a single control group, else uniform
``s_t1 | s_t0, u_t0``      ``B[next, previous, action]``
``o_t0 | s_t0, ...``       ``A[o, factors...]`` (and ``o_t1 | s_t1, ...``)
=========================  =========================================

BIF has no time and no decisions: the slices are named, and the action is a
root chance variable. ``C`` (preferences), auxiliary variables and GNN
metadata are loss. Reading a network back, twins ``X_t0``/``X_t1`` where
``X_t0`` is a parent of ``X_t1`` are factors; a root of slice 0 that is a
parent of a factor's next state is a control variable; any other twin whose
parents are factors of its own slice is an observation. Variables of a third
slice (``_t2``...) are reported (``LOSS-BIF-UNROLLED``) and not read.

**Static networks** (no twins) map variable by variable: a hidden root's CPT
is its prior ``D_<x>``; an observed variable whose parents are all hidden has
a likelihood ``A_<x>[x, parents...]``; any other CPT is kept as a generic
conditional ``P_<x>`` (family ``other``, column-normalized), with its parent
order recorded. Observed variables are the ones named in the option
``observations``, else the ones named ``o``/``o_*``.

:func:`network_of` is the network a CIR denotes; ``bif.bayesnet``'s L2
projection is that network's variables and CPTs, so the round trip compares
exactly what was written.
"""

from __future__ import annotations

import itertools
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from gnn_connector.cir.factor import FactorError, factored_model
from gnn_connector.cir.graph import CIRGraph, Edge, EdgeKind, Node, NodeKind, Origin, Role
from gnn_connector.cir.naming import owner_names, tensor_name
from gnn_connector.connectors.bif.network import Cpt, Network, NetworkError, Variable
from gnn_connector.core.fidelity import nested_shape
from gnn_connector.core.loss import LossItem, LossSeverity

SLICES = ("_t0", "_t1")
_LATER = re.compile(r"^(?P<base>.+)_t(?P<slice>[2-9]|[1-9]\d+)$")


class MappingError(ValueError):
    """The network has a structure GNN-CIR cannot hold (``unsupported``)."""


@dataclass
class Written:
    network: Network
    loss: list[LossItem] = field(default_factory=list)


def _lose(
    out: list[LossItem], code: str, severity: LossSeverity, detail: str, scope: str = ""
) -> None:
    out.append(LossItem(code, severity, detail, scope=scope or None))


def _flat(values: Any) -> list[float]:
    if isinstance(values, list):
        return [x for v in values for x in _flat(v)]
    return [float(values)]


def _at(values: Any, index: Sequence[int]) -> Any:
    for i in index:
        values = values[i]
    return values


def _states(labels: Sequence[str] | None, size: int, prefix: str) -> list[str]:
    if labels and len(labels) == size and len(set(labels)) == size:
        return [str(x) for x in labels]
    return [f"{prefix}{i}" for i in range(size)]


def _network_name(graph: CIRGraph) -> str:
    raw = str(graph.metadata.get("bif_network") or graph.metadata.get("model_name") or "gnn_model")
    return re.sub(r"\W+", "_", raw, flags=re.ASCII).strip("_") or "gnn_model"


def _bif_name(node: Node) -> str:
    return str(node.get("bif_name") or node.get("name"))


# ---------------------------------------------------------------- export
def network_of(graph: CIRGraph) -> Written:
    """The Bayesian network ``graph`` denotes (raises MappingError when there is none)."""
    if any((n.get("domain") or {}).get("type") == "continuous" for n in graph.variables()):
        raise MappingError("BIF networks are discrete: the model has continuous variables")
    has_b = any(n.get("family") == "B" for n in graph.distributions())
    if has_b:
        try:
            return _dynamic(graph)
        except FactorError as exc:
            raise MappingError(str(exc)) from None
    return _static(graph)


def _uniform(n: int) -> list[float]:
    return [1.0 / n] * n


def _dynamic(graph: CIRGraph) -> Written:
    model = factored_model(graph)
    loss: list[LossItem] = []
    nodes = {str(n.get("name")): n for n in graph.variables()}
    variables: list[Variable] = []
    cpts: dict[str, Cpt] = {}
    states: dict[str, list[str]] = {}

    def name(cir_name: str) -> str:
        node = nodes.get(cir_name)
        return _bif_name(node) if node is not None else cir_name

    for f in model.factors:
        states[f.name] = _states(f.labels, f.size, "s")
    for g in model.controls:
        states[g.name] = _states(g.labels, g.size, "a")
    for m in model.modalities:
        states[m.name] = _states(m.labels, m.size, "o")
    # slice 0: factors, actions, observations; slice 1: factors, observations
    for f in model.factors:
        variables.append(Variable(name(f.name) + SLICES[0], states[f.name]))
        if f.d is not None:
            cpts[name(f.name) + SLICES[0]] = Cpt(name(f.name) + SLICES[0], [], _flat(f.d))
        else:
            cpts[name(f.name) + SLICES[0]] = Cpt(name(f.name) + SLICES[0], [], _uniform(f.size))
            _lose(loss, "LOSS-BIF-UNIFORM-PRIOR", LossSeverity.WARN, f"{f.name} has no D", f.name)
    e_nodes = [n for n in graph.distributions() if n.get("family") == "E"]
    for g in model.controls:
        var = name(g.name) + SLICES[0]
        variables.append(Variable(var, states[g.name]))
        e = _flat(e_nodes[0].get("values")) if len(e_nodes) == 1 else []
        if len(model.controls) == 1 and len(e) == g.size:
            cpts[var] = Cpt(var, [], e)
        else:
            cpts[var] = Cpt(var, [], _uniform(g.size))
            _lose(
                loss,
                "LOSS-BIF-ACTION",
                LossSeverity.INFO,
                f"{g.name} is a decision; BIF has none, so it is a root chance variable with "
                "a uniform prior",
                g.name,
            )
    for m in model.modalities:
        variables.append(Variable(name(m.name) + SLICES[0], states[m.name]))
    for f in model.factors:
        variables.append(Variable(name(f.name) + SLICES[1], states[f.name]))
    for m in model.modalities:
        variables.append(Variable(name(m.name) + SLICES[1], states[m.name]))
    dists = {str(n.get("name")): n for n in graph.distributions()}
    for f in model.factors:
        parents = [name(f.name) + SLICES[0]]
        actions = 1
        if f.control is not None:
            parents.append(name(f.control) + SLICES[0])
            actions = len(f.b[0][0])
        written = _recorded(dists[f.b_name], parents)
        tensor: Any = [
            [[f.b[i][j][a] for a in range(actions)] for j in range(f.size)] for i in range(f.size)
        ]
        if f.control is None:  # B[next, previous, 1]: the action axis is not a parent
            tensor = [[row[0] for row in plane] for plane in tensor]
        cards = {parents[0]: f.size, **({parents[1]: actions} if len(parents) > 1 else {})}
        table = _table(tensor, [written.index(p) for p in parents], [cards[p] for p in written])
        cpts[name(f.name) + SLICES[1]] = Cpt(name(f.name) + SLICES[1], written, table)
    sizes = {f.name: f.size for f in model.factors}
    for m in model.modalities:
        deps = list(m.depends_on)
        order = _recorded(dists[m.a_name], [name(d) + SLICES[0] for d in deps])
        for suffix in SLICES:
            var = name(m.name) + suffix
            natural = [name(d) + suffix for d in deps]
            written = [p[: -len(SLICES[0])] + suffix for p in order]
            cards = {name(d) + suffix: sizes[d] for d in deps}
            table = _table(m.a, [written.index(p) for p in natural], [cards[p] for p in written])
            cpts[var] = Cpt(var, written, table)
    used = {f.b_name for f in model.factors} | {f.d_name for f in model.factors if f.d_name}
    used |= {m.a_name for m in model.modalities}
    if (
        len(model.controls) == 1
        and e_nodes
        and len(_flat(e_nodes[0].get("values"))) == (model.controls[0].size)
    ):
        used.add(str(e_nodes[0].get("name")))
    _common_loss(graph, loss, used, model.notes)
    network = Network(_network_name(graph), variables, cpts)
    network.check()
    return Written(network, loss)


def _recorded(node: Node, natural: list[str]) -> list[str]:
    """The parent order an imported CPT had (``bif_parents``), if it permutes ``natural``."""
    recorded = node.get("bif_parents")
    if isinstance(recorded, list) and sorted(recorded) == sorted(natural):
        return [str(p) for p in recorded]
    return natural


def _table(tensor: Any, axis_of: Sequence[int], cards: Sequence[int]) -> list[float]:
    """Flat CPT of ``tensor[child, ...]``: configurations row-major over ``cards``, child fastest.

    ``axis_of[k]`` is the position, among the written parents, of the tensor's axis ``k + 1``.
    """
    n = len(tensor)
    out = []
    for config in itertools.product(*(range(c) for c in cards)):
        index = [config[axis_of[k]] for k in range(len(axis_of))]
        out += [float(_at(tensor, [x, *index])) for x in range(n)]
    return out


def _common_loss(
    graph: CIRGraph, loss: list[LossItem], used: set[str], notes: Sequence[str]
) -> None:
    for note in notes:
        _lose(loss, "LOSS-BIF-PARTIAL", LossSeverity.WARN, note)
    prefs = sorted(str(n.get("name")) for n in graph.distributions() if n.get("family") == "C")
    if prefs:
        _lose(
            loss,
            "LOSS-BIF-PREFERENCES",
            LossSeverity.WARN,
            "preferences are not probabilities; BIF has no utilities: " + ", ".join(prefs),
            ",".join(prefs),
        )
    other = sorted(
        str(n.get("name"))
        for n in graph.distributions()
        if str(n.get("name")) not in used and n.get("family") != "C"
    )
    if other:
        _lose(
            loss,
            "LOSS-BIF-DISTRIBUTION",
            LossSeverity.WARN,
            "distributions with no CPT: " + ", ".join(other),
            ",".join(other),
        )
    aux = sorted(str(v.get("name")) for v in graph.variables(Role.AUXILIARY))
    if aux:
        _lose(
            loss,
            "LOSS-BIF-AUXILIARY",
            LossSeverity.INFO,
            "auxiliary variables (policy, expected free energy, time): " + ", ".join(aux),
            ",".join(aux),
        )
    meta = [k for k in ("annotation",) if graph.metadata.get(k)]
    meta += sorted(graph.metadata.get("sections") or {})
    described = sum(1 for n in graph.nodes.values() if n.get("description") or n.get("ontology"))
    if meta or described:
        _lose(
            loss,
            "LOSS-BIF-METADATA",
            LossSeverity.INFO,
            f"model metadata and sections {meta}; {described} descriptions or ontology annotations",
        )


def _static(graph: CIRGraph) -> Written:
    loss: list[LossItem] = []
    variables: list[Variable] = []
    cpts: dict[str, Cpt] = {}
    used: set[str] = set()
    names = {n.id: _bif_name(n) for n in graph.variables()}
    sizes: dict[str, int] = {}
    for node in graph.variables():
        domain = node.get("domain") or {}
        if node.get("role") not in (Role.HIDDEN_STATE.value, Role.OBSERVATION.value):
            continue
        size = domain.get("size")
        if not isinstance(size, int) or size < 1:
            continue
        sizes[node.id] = size
        variables.append(Variable(names[node.id], _states(domain.get("labels"), size, "s")))
    for node in graph.variables():
        if node.id not in sizes:
            continue
        child = names[node.id]
        cpt = _cpt_of(graph, node, sizes, names)
        if cpt is None:
            cpts[child] = Cpt(child, [], _uniform(sizes[node.id]))
            _lose(loss, "LOSS-BIF-UNIFORM-PRIOR", LossSeverity.WARN, f"{child} has no CPT", child)
        else:
            cpts[child] = cpt[0]
            used.add(cpt[1])
    if not variables:
        raise MappingError("no categorical variable with a size: nothing to write as a network")
    _common_loss(graph, loss, used, ())
    network = Network(_network_name(graph), variables, cpts)
    try:
        network.check()
    except NetworkError as exc:
        raise MappingError(str(exc)) from None
    return Written(network, loss)


def _cpt_of(
    graph: CIRGraph, node: Node, sizes: dict[str, int], names: dict[str, str]
) -> tuple[Cpt, str] | None:
    """The distribution that is ``node``'s CPT: by ``bif_child``, else D/A wiring."""
    linked = [
        d
        for d in graph.distributions()
        if d.get("bif_child") == node.get("name")
        or (
            d.get("bif_child") is None
            and any(
                {e.source, e.target} == {d.id, node.id}
                for e in graph.edges
                if e.kind is EdgeKind.DEPENDS_ON
            )
            and d.get("family") in ("D", "A")
            and (d.get("family") == "D") == (node.get("role") == Role.HIDDEN_STATE.value)
        )
    ]
    if not linked:
        return None
    dist = linked[0]
    values = dist.get("values")
    if not isinstance(values, list):
        return None
    if dist.get("family") == "D":
        return Cpt(names[node.id], [], _flat(values)), str(dist.get("name"))
    parent_names = dist.get("parents")
    if parent_names is None:  # a GNN A: wired hidden factors, in variable order
        wired = {e.source for e in graph.edges if e.target == dist.id} | {
            e.target for e in graph.edges if e.source == dist.id
        }
        parents = [
            v.id
            for v in graph.variables(Role.HIDDEN_STATE)
            if v.id in wired and v.id in sizes and v.id != node.id
        ]
    else:
        by_name = {str(v.get("name")): v.id for v in graph.variables()}
        parents = [by_name[p] for p in parent_names if p in by_name]
    shape = nested_shape(values)
    if shape != [sizes[node.id], *(sizes[p] for p in parents)]:
        return None
    table = [
        float(_at(values, [x, *config]))
        for config in itertools.product(*(range(sizes[p]) for p in parents))
        for x in range(sizes[node.id])
    ]
    return Cpt(names[node.id], [names[p] for p in parents], table), str(dist.get("name"))


# ---------------------------------------------------------------- import
def _identifier(name: str) -> str:
    clean = re.sub(r"\W+", "_", name, flags=re.ASCII).strip("_")
    if not clean or clean[0].isdigit():
        clean = "x_" + clean
    return clean


def to_cir(
    network: Network,
    origin: Origin,
    *,
    observations: Sequence[str] | None = None,
    slices: tuple[str, str] = SLICES,
    model_name: str | None = None,
) -> tuple[CIRGraph, list[LossItem]]:
    loss: list[LossItem] = []
    later = sorted(v.name for v in network.variables if _LATER.match(v.name))
    if later:
        _lose(
            loss,
            "LOSS-BIF-UNROLLED",
            LossSeverity.WARN,
            "variables of slices after the second are not read: " + ", ".join(later),
            ",".join(later),
        )
    names = {v.name for v in network.variables}
    twins = [  # in declaration order: the CIR keeps the network's factor order
        v.name[: -len(slices[0])]
        for v in network.variables
        if v.name.endswith(slices[0]) and v.name[: -len(slices[0])] + slices[1] in names
    ]
    if twins:
        graph = _dynamic_cir(network, origin, twins, slices, set(later), loss)
    else:
        graph = _static_cir(network, origin, observations, loss)
    graph.metadata.setdefault("bif_network", network.name)
    if network.properties:
        graph.metadata["bif_properties"] = list(network.properties)
    graph.metadata["model_name"] = model_name or (
        network.name if network.name not in ("unknown", "UNTITLED") else "Bayesian network"
    )
    graph.metadata.setdefault(
        "annotation", f"Imported by gnn-connector bif.bayesnet from {network.name}."
    )
    graph.metadata.setdefault("gnn_section", "ActInfPOMDP")
    return graph, loss


class _Builder:
    def __init__(self, origin: Origin) -> None:
        self.graph = CIRGraph()
        self.origin = origin
        self.order = 0
        self.connection = 0

    def node(self, node_id: str, kind: NodeKind, attrs: dict[str, Any]) -> None:
        self.graph.add_node(Node(node_id, kind, self.origin, {**attrs, "order": self.order}))
        self.order += 1

    def variable(self, name: str, role: Role, var: Variable, **extra: Any) -> None:
        attrs: dict[str, Any] = {
            "name": name,
            "role": role.value,
            "dtype": "float" if role is Role.HIDDEN_STATE else "integer",
            "dimensions": [len(var.states), 1] if role is not Role.ACTION else [1],
            "domain": {"type": "categorical", "size": len(var.states), "labels": list(var.states)},
            **extra,
        }
        if var.properties:
            attrs["description"] = "; ".join(var.properties)
        self.node(f"v:{name}", NodeKind.VARIABLE, attrs)

    def dist(self, name: str, family: str, norm: str, values: Any, **extra: Any) -> None:
        shape = nested_shape(values)
        attrs: dict[str, Any] = {
            "name": name,
            "family": family,
            "normalization": norm,
            "dtype": "float",
            "dimensions": shape,
            "shape": shape,
            "values": values,
            **extra,
        }
        if family == "B":
            attrs["orientation"] = ["next_state", "previous_state", "action"]
        self.node(f"d:{name}", NodeKind.DISTRIBUTION, attrs)

    def wire(self, tail: str, head: str, op: str) -> None:
        self.graph.add_edge(
            Edge(
                tail,
                head,
                EdgeKind.DEPENDS_ON,
                self.origin,
                {
                    "gnn_op": op,
                    "directed": op == ">",
                    "connection": self.connection,
                    "group_sources": [self.graph.nodes[tail].get("name")],
                    "group_targets": [self.graph.nodes[head].get("name")],
                    "position": 0,
                },
            )
        )
        self.connection += 1


def _conditional(network: Network, child: str, axes: Sequence[str]) -> Any:
    """``P(child | parents)`` as a tensor ``[child, *axes]`` (``axes``: the parents, reordered)."""
    cpt = network.cpts[child]
    cards = network.cards(cpt.parents)
    n = len(network.variable(child).states)
    position = [cpt.parents.index(a) for a in axes]
    out_shape = [n, *(cards[p] for p in position)]

    def value(index: Sequence[int]) -> float:
        config = [0] * len(cards)
        for axis, p in enumerate(position):
            config[p] = index[1 + axis]
        flat = 0
        for digit, card in zip(config, cards, strict=True):
            flat = flat * card + digit
        return cpt.table[flat * n + index[0]]

    return _build(out_shape, [], value)


def _build(shape: Sequence[int], prefix: list[int], value: Any) -> Any:
    if len(prefix) == len(shape):
        return value(prefix)
    return [_build(shape, [*prefix, i], value) for i in range(shape[len(prefix)])]


def _dynamic_cir(
    network: Network,
    origin: Origin,
    twins: list[str],
    slices: tuple[str, str],
    later: set[str],
    loss: list[LossItem],
) -> CIRGraph:
    t0, t1 = slices
    parents = {c: cpt.parents for c, cpt in network.cpts.items()}
    factors = [x for x in twins if x + t0 in parents[x + t1]]
    observed = [x for x in twins if x not in factors]
    controls: list[str] = []
    for x in factors:
        extra = [p for p in parents[x + t1] if p != x + t0]
        if len(extra) > 1 or any(p.endswith(t1) or p[: -len(t0)] in factors for p in extra):
            raise MappingError(
                f"{x}{t1} depends on {extra}: GNN's B holds one factor's own previous state "
                "and one action"
            )
        if parents[x + t0]:
            raise MappingError(f"{x}{t0} has parents {parents[x + t0]}: priors must be roots")
        for p in extra:
            if parents[p]:
                raise MappingError(f"the control variable {p} has parents")
            if p not in controls:
                controls.append(p)
    for x in observed:
        for suffix in slices:
            bad = [
                p
                for p in parents[x + suffix]
                if p[: -len(suffix)] not in factors or not p.endswith(suffix)
            ]
            if bad or not parents[x + suffix]:
                raise MappingError(
                    f"{x}{suffix} is neither a factor nor an observation of its slice's factors"
                )
    handled = {x + s for x in twins for s in slices} | set(controls) | later
    rest = sorted(v.name for v in network.variables if v.name not in handled)
    if rest:
        raise MappingError(f"variables outside the two-slice structure: {', '.join(rest)}")
    factor_names = owner_names(factors, "s")
    obs_names = owner_names(observed, "o")
    control_names = owner_names([c[: -len(t0)] if c.endswith(t0) else c for c in controls], "u")
    rename = dict(zip(factors, factor_names, strict=True)) | dict(
        zip(observed, obs_names, strict=True)
    )
    build = _Builder(origin)
    for x in factors:
        cpt_rows = network.rows(x + t0)
        name = rename[x]
        build.dist(tensor_name("D", name), "D", "sum", cpt_rows[0])
        axes = [x + t0] + [p for p in parents[x + t1] if p != x + t0]
        b = _conditional(network, x + t1, axes)
        if len(axes) == 1:
            b = [[[v] for v in row] for row in b]
        order_b: dict[str, Any] = (
            {} if parents[x + t1] == axes else {"bif_parents": list(parents[x + t1])}
        )
        build.dist(tensor_name("B", name), "B", "column", b, **order_b)
    order = {x + t0: i for i, x in enumerate(factors)}
    for x in observed:
        axes = sorted(parents[x + t0], key=lambda p: order[p])
        a = _conditional(network, x + t0, axes)
        same = [p[: -len(t0)] + t1 for p in axes]
        if _conditional(network, x + t1, same) != a:
            _lose(
                loss,
                "LOSS-BIF-SLICE",
                LossSeverity.WARN,
                f"{x}{t1}'s CPT differs from {x}{t0}'s; GNN's A is one table: slice 0 is kept",
                x + t1,
            )
        order_a: dict[str, Any] = (
            {} if parents[x + t0] == axes else {"bif_parents": list(parents[x + t0])}
        )
        build.dist(tensor_name("A", rename[x]), "A", "column", a, **order_a)
    e_node = None
    if len(controls) == 1:
        prior = network.rows(controls[0])[0]
        if any(abs(p - prior[0]) > 1e-12 for p in prior):
            e_node = "E"
            build.dist("E", "E", "sum", list(prior))
    elif any(
        any(abs(p - network.rows(c)[0][0]) > 1e-12 for p in network.rows(c)[0]) for c in controls
    ):
        _lose(loss, "LOSS-BIF-ACTION", LossSeverity.WARN, "non-uniform priors of several controls")
    for x in factors:
        build.variable(
            rename[x], Role.HIDDEN_STATE, network.variable(x + t0), **_alias(rename[x], x)
        )
    for x in observed:
        build.variable(
            rename[x], Role.OBSERVATION, network.variable(x + t0), **_alias(rename[x], x)
        )
    for c, cname in zip(controls, control_names, strict=True):
        base = c[: -len(t0)] if c.endswith(t0) else c
        build.variable(cname, Role.ACTION, network.variable(c), **_alias(cname, base))
    for x in factors:
        build.wire(f"d:{tensor_name('D', rename[x])}", f"v:{rename[x]}", ">")
    for x in observed:
        a_id = f"d:{tensor_name('A', rename[x])}"
        for p in sorted(parents[x + t0], key=lambda p: order[p]):
            build.wire(f"v:{rename[p[: -len(t0)]]}", a_id, "-")
        build.wire(a_id, f"v:{rename[x]}", "-")
    for x in factors:
        b_id = f"d:{tensor_name('B', rename[x])}"
        build.wire(f"v:{rename[x]}", b_id, "-")
        for p in parents[x + t1]:
            if p in controls:
                build.wire(f"v:{control_names[controls.index(p)]}", b_id, ">")
    if e_node is not None:
        build.wire("d:E", f"v:{control_names[0]}", ">")
    graph = build.graph
    graph.metadata = {
        "model_kind": "discrete",
        "model_kinds": ["factored"] if len(factors) > 1 or len(observed) > 1 else ["flat"],
        "bif_slices": list(slices),
    }
    return graph


def _alias(name: str, bif: str) -> dict[str, Any]:
    return {} if name == bif else {"bif_name": bif}


def _static_cir(
    network: Network, origin: Origin, observations: Sequence[str] | None, loss: list[LossItem]
) -> CIRGraph:
    declared = set(observations or [])
    unknown = declared - {v.name for v in network.variables}
    if unknown:
        raise MappingError(f"observations names unknown variables: {', '.join(sorted(unknown))}")
    observed = {
        v.name
        for v in network.variables
        if v.name in declared or (not declared and (v.name == "o" or v.name.startswith("o_")))
    }
    rename = {}
    taken: set[str] = set()
    for v in network.variables:
        name = _identifier(v.name)
        while name in taken:
            name += "_"
        taken.add(name)
        rename[v.name] = name
    build = _Builder(origin)
    generic = []
    for v in network.variables:
        cpt = network.cpts[v.name]
        child = rename[v.name]
        hidden_parents = all(p not in observed for p in cpt.parents)
        if not cpt.parents and v.name not in observed:
            build.dist(f"D_{child}", "D", "sum", list(network.rows(v.name)[0]), bif_child=child)
        elif cpt.parents and v.name in observed and hidden_parents:
            table = _conditional(network, v.name, cpt.parents)
            build.dist(
                f"A_{child}",
                "A",
                "column",
                table,
                bif_child=child,
                parents=[rename[p] for p in cpt.parents],
            )
        else:
            table = _conditional(network, v.name, cpt.parents)
            build.dist(
                f"P_{child}",
                "other",
                "column",
                table,
                bif_child=child,
                parents=[rename[p] for p in cpt.parents],
            )
            generic.append(child)
    for v in network.variables:
        role = Role.OBSERVATION if v.name in observed else Role.HIDDEN_STATE
        build.variable(rename[v.name], role, v, **_alias(rename[v.name], v.name))
    for v in network.variables:
        child = rename[v.name]
        cpt = network.cpts[v.name]
        dist = next(
            f"d:{p}_{child}" for p in ("D", "A", "P") if f"d:{p}_{child}" in build.graph.nodes
        )
        for p in cpt.parents:
            build.wire(f"v:{rename[p]}", dist, "-" if dist.startswith("d:A_") else ">")
        build.wire(dist, f"v:{child}", "-" if dist.startswith("d:A_") else ">")
    if generic:
        _lose(
            loss,
            "LOSS-BIF-NOT-POMDP",
            LossSeverity.INFO,
            "conditional CPTs with no A/B/D role in GNN are kept as generic parameters: "
            + ", ".join(f"P_{c}" for c in generic),
            ",".join(generic),
        )
    graph = build.graph
    graph.metadata = {
        "model_kind": "discrete",
        "model_kinds": ["flat"],
        "completion_required": ["B: a static network has no transitions"],
        "sections": {"Time": "Static"},
    }
    return graph
