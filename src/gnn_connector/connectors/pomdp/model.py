"""GNN-CIR <-> a flat (PO)MDP (:class:`~.cassandra.PomdpDocument`).

Export (:func:`document_from_cir`)
    The factored structure (:func:`cir.factor.factored_model`) is flattened by
    :func:`cir.factor.flatten` when there is more than one state factor,
    control group or observation modality (``LOSS-FACTOR-FLATTENED``).
    ``T[a][s][s'] = B[s', s, a]``, ``O[a][s'][o] = A[o, s']`` for every action
    (GNN's likelihood does not depend on the action), ``start = D``. ``C`` is
    written as observation rewards ``R: * : * : * : o C[o]``. A model without
    ``A`` is written as an MDP (no ``observations``). The discount comes from
    the ``discount`` option, a discount recorded by an earlier import, or 0.95.

Import (:func:`cir_from_document`)
    ``B[s', s, a] = T[a][s][s']``, ``A[o, s'] = O[a*][s'][o]`` for the
    ``observation_action`` ``a*`` (default the first action), ``D = start``.
    Rewards that depend only on the observation become ``C`` (negated for
    ``values: cost``). What GNN cannot hold (the discount, action-dependent
    ``O``, other rewards) is kept in ``metadata.pomdp`` so a re-export writes
    the same document, and reported as loss.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Real
from typing import Any

from gnn_connector.cir.builders import DiscreteModelSpec, build_discrete_model
from gnn_connector.cir.factor import FLATTENED, FactoredModel, FlatModel, factored_model, flatten
from gnn_connector.cir.graph import CIRGraph, EdgeKind, NodeKind, Origin
from gnn_connector.cir.validate import PROBABILITY_ATOL, UNSPECIFIED
from gnn_connector.cir.views import select_factor
from gnn_connector.connectors.pomdp.cassandra import (
    MAX_CELLS,
    PomdpDocument,
    Reward,
    names_or_none,
)
from gnn_connector.core.fidelity import tensors_close
from gnn_connector.core.loss import LossItem, LossSeverity

DEFAULT_DISCOUNT = 0.95
METADATA_KEY = "pomdp"
NOOP = "noop"


class ModelError(ValueError):
    """The CIR has no flat discrete POMDP reading (unsupported, not a failure)."""


@dataclass
class Exported:
    document: PomdpDocument
    loss: list[LossItem]
    represented: set[str]  # CIR node ids the document carries
    factored: bool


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


def specified(graph: CIRGraph) -> CIRGraph:
    """``graph`` without tensors whose values are unspecified (they carry nothing to write)."""
    empty = {
        n.id
        for n in graph.nodes.values()
        if n.kind is NodeKind.DISTRIBUTION and not isinstance(n.get("values"), list)
    }
    if not empty:
        return graph
    out = graph.copy()
    for node_id in empty:
        del out.nodes[node_id]
    out.edges = [e for e in out.edges if e.source not in empty and e.target not in empty]
    return out


def flat_of(graph: CIRGraph, max_states: int) -> tuple[FactoredModel, FlatModel, bool]:
    """The factored model, its flat form and whether flattening changed the structure."""
    try:
        model = factored_model(specified(graph))
        # The factor reader pairs B and D by suffix. Check the original wiring
        # independently, before an unpaired D can vanish from both L2 projections.
        starts = {
            d.id
            for d in graph.distributions()
            if d.get("family") == "D" and d.get("values") not in (None, UNSPECIFIED)
        }
        for factor in model.factors:
            state, _, prior = select_factor(graph, factor.name)
            inputs = {e.source for e in graph.in_edges(state.id, EdgeKind.DEPENDS_ON)}
            inputs.update(
                e.target
                for e in graph.out_edges(state.id, EdgeKind.DEPENDS_ON)
                if not e.get("directed")
            )
            wired = inputs & starts
            if wired and (prior is None or wired != {prior.id}):
                raise ModelError(
                    f"start for {factor.name}: wired priors {sorted(wired)} do not match "
                    f"the D paired with {factor.b_name}"
                )
            if factor.d is not None:
                _check_start(factor.d, factor.size)
            elif prior is not None and prior.get("values") not in (None, UNSPECIFIED):
                raise ModelError(
                    f"start for {factor.name} must contain {factor.size} probabilities"
                )
        flat = flatten(model, max_states=max_states)
        if flat.d is None and any(factor.d is not None for factor in model.factors):
            raise ModelError("cannot preserve a partial start: supply a prior for every factor")
    except ValueError as exc:  # FactorError, or tensors of the wrong shape
        raise ModelError(str(exc)) from exc
    factored = len(model.factors) > 1 or len(model.controls) > 1 or len(model.modalities) > 1
    return model, flat, factored


def _check_start(values: list[Any], size: int) -> None:
    """Require the CIR normalization tolerance so a written start can be reimported."""
    if (
        len(values) != size
        # Real defines < and <=. Require the upper bound explicitly to reject NaN.
        or any(
            isinstance(v, bool) or not isinstance(v, Real) or v < 0 or not v <= 1 for v in values
        )
        or abs(math.fsum(values) - 1.0) > PROBABILITY_ATOL
    ):
        raise ModelError(f"start must be a probability distribution over {size} states")


def _floats(values: Any) -> Any:
    if isinstance(values, list):
        return [_floats(v) for v in values]
    return float(values)


def _discount(graph: CIRGraph, override: float | None) -> tuple[float, str]:
    if override is not None:
        return float(override), "the discount option"
    recorded = (graph.metadata.get(METADATA_KEY) or {}).get("discount")
    if isinstance(recorded, (int, float)) and not isinstance(recorded, bool):
        return float(recorded), "metadata.pomdp.discount (an earlier import)"
    return DEFAULT_DISCOUNT, "the default"


def _recorded(graph: CIRGraph) -> dict[str, Any]:
    data = graph.metadata.get(METADATA_KEY)
    return data if isinstance(data, dict) else {}


def _valid_reward(r: Reward, k: int, n: int, m: int) -> bool:
    return (
        (r.action is None or 0 <= r.action < k)
        and (r.start is None or 0 <= r.start < n)
        and (r.end is None or 0 <= r.end < n)
        and (r.observation is None or 0 <= r.observation < max(m, 1))
    )


def document_from_cir(
    graph: CIRGraph,
    *,
    discount: float | None = None,
    max_states: int = 512,
) -> Exported:
    """The flat (PO)MDP of ``graph`` and what writing it loses."""
    model, flat, factored = flat_of(graph, max_states)
    loss = [i for i in flat.loss if factored or i.code != FLATTENED]
    n = flat.n_states
    k = len(flat.b[0][0])
    b = _floats(flat.b)
    transitions = [[[b[e][s][a] for e in range(n)] for s in range(n)] for a in range(k)]
    recorded = _recorded(graph)
    value, source = _discount(graph, discount)
    loss.append(
        LossItem(
            "LOSS-POMDP-DISCOUNT",
            LossSeverity.INFO,
            f"discount {value} from {source}: GNN models have no discount factor",
        )
    )
    doc = PomdpDocument(
        n_states=n,
        n_actions=k,
        n_observations=0,
        transitions=transitions,
        observation_probs=None,
        discount=value,
        values="reward",
        states=names_or_none(flat.states, "s"),
        actions=names_or_none(flat.actions, "a"),
    )
    if flat.d is not None:
        _check_start(flat.d, n)
        doc.start = _floats(flat.d)
    if flat.a is not None and flat.observations is not None:
        a = _floats(flat.a)
        m = len(a)
        doc.n_observations = m
        doc.observations = names_or_none(flat.observations, "o")
        table = [[a[o][e] for o in range(m)] for e in range(n)]
        doc.observation_probs = [table for _ in range(k)]
        by_action = recorded.get("observation_by_action")
        chosen = recorded.get("observation_action", 0)
        if (
            not factored
            and isinstance(by_action, list)
            and isinstance(chosen, int)
            and 0 <= chosen < k
            and len(by_action) == k
            and all(_shape(t) == [n, m] for t in by_action)
            and tensors_close(by_action[chosen], table)
        ):
            doc.observation_probs = [_floats(t) for t in by_action]
    if flat.c is not None and doc.observation_probs is not None:
        c = _floats(flat.c)
        doc.rewards = [Reward(None, None, None, o, c[o]) for o in range(len(c)) if c[o] != 0.0]
        loss.append(
            LossItem(
                "LOSS-POMDP-PREFERENCE-REWARD",
                LossSeverity.INFO,
                "C (log-preferences over observations) written as rewards R(o); solvers "
                "maximize expected discounted reward, not expected free energy",
                scope="C",
            )
        )
    statements = recorded.get("rewards")
    if isinstance(statements, list) and statements:
        try:
            extra = [Reward.from_dict(r) for r in statements]
        except (KeyError, TypeError, ValueError):
            extra = []
        valid = [r for r in extra if _valid_reward(r, k, n, doc.n_observations)]
        if doc.rewards or len(valid) != len(statements) or factored:
            loss.append(
                LossItem(
                    "LOSS-POMDP-REWARD",
                    LossSeverity.WARN,
                    f"{len(statements)} reward statement(s) recorded by an earlier import no "
                    "longer fit the model (or conflict with C) and are not written",
                    scope="metadata.pomdp.rewards",
                )
            )
        else:
            doc.rewards = valid
            if recorded.get("values") == "cost":
                doc.values = "cost"
    return Exported(doc, loss, _represented(graph, model), factored)


def _shape(table: Any) -> list[int]:
    if not isinstance(table, list) or not table or not isinstance(table[0], list):
        return []
    return [len(table), len(table[0])]


# --------------------------------------------------------------------- import
def observation_rewards(doc: PomdpDocument) -> list[float] | None:
    """``C[o]`` when every reward depends on the observation only; None otherwise."""
    if doc.is_mdp or not doc.rewards:
        return None
    n, k, m = doc.n_states, doc.n_actions, doc.n_observations
    if k * n * n * m > MAX_CELLS:
        return None
    sign = -1.0 if doc.values == "cost" else 1.0
    out: list[float] = []
    for o in range(m):
        cells = set()
        for a, s, e in itertools.product(range(k), range(n), range(n)):
            value = 0.0
            for r in doc.rewards:
                if r.matches(a, s, e, o):
                    value = r.value
            cells.add(value)
            if len(cells) > 1:
                return None
        out.append(sign * cells.pop())
    return out


def _index_labels(names: Sequence[str] | None, count: int) -> list[str]:
    return list(names) if names else [str(i) for i in range(count)]


def cir_from_document(
    doc: PomdpDocument,
    origin: Origin,
    *,
    model_name: str,
    observation_action: int = 0,
) -> tuple[CIRGraph, list[LossItem]]:
    """A single-factor GNN-shaped CIR for ``doc`` and what GNN cannot hold."""
    n, k, m = doc.n_states, doc.n_actions, doc.n_observations
    loss: list[LossItem] = []
    record: dict[str, Any] = {"discount": doc.discount, "values": doc.values}
    loss.append(
        LossItem(
            "LOSS-POMDP-DISCOUNT",
            LossSeverity.INFO,
            f"discount {doc.discount}: GNN models have no discount factor",
            recoverable_via="metadata.pomdp.discount",
        )
    )
    b = [[[doc.transitions[a][s][e] for a in range(k)] for s in range(n)] for e in range(n)]
    a_tensor = None
    if doc.observation_probs is not None:
        tables = doc.observation_probs
        chosen = tables[observation_action]
        a_tensor = [[chosen[e][o] for e in range(n)] for o in range(m)]
        if any(table != chosen for table in tables):
            record["observation_by_action"] = tables
            record["observation_action"] = observation_action
            label = _index_labels(doc.actions, k)[observation_action]
            loss.append(
                LossItem(
                    "LOSS-POMDP-ACTION-OBSERVATION",
                    LossSeverity.WARN,
                    f"O depends on the action; A is O under action {label!r} "
                    "(GNN's A does not depend on the action)",
                    scope="A",
                    recoverable_via="metadata.pomdp.observation_by_action",
                )
            )
    c = observation_rewards(doc)
    if doc.rewards and c is None:
        record["rewards"] = [r.to_dict() for r in doc.rewards]
        loss.append(
            LossItem(
                "LOSS-POMDP-REWARD",
                LossSeverity.WARN,
                f"{len(doc.rewards)} reward statement(s) depend on actions or states; GNN "
                "preferences C are over observations only, so the model has no C",
                scope="C",
                recoverable_via="metadata.pomdp.rewards",
            )
        )
    elif c is not None:
        loss.append(
            LossItem(
                "LOSS-POMDP-PREFERENCE-REWARD",
                LossSeverity.INFO,
                "observation rewards R(o) read as log-preferences C",
                scope="C",
            )
        )
    actions = _index_labels(doc.actions, k)
    controllable = not (k == 1 and actions[0] in (NOOP, "0"))
    spec = DiscreteModelSpec(
        states=_index_labels(doc.states, n),
        b=b,
        actions=actions,
        d=list(doc.start) if doc.start is not None else None,
        observations=_index_labels(doc.observations, m) if a_tensor is not None else None,
        a=a_tensor,
        c=c,
        controllable=controllable,
    )
    metadata: dict[str, Any] = {"model_name": model_name, METADATA_KEY: record}
    if doc.start is None:
        metadata["assumptions"] = {
            "start": "the file states no start; pomdp-solve and SARSOP assume a uniform belief"
        }
    graph = build_discrete_model(spec, origin, metadata=metadata)
    for node_id, names in (("v:s", doc.states), ("v:u", doc.actions), ("v:o", doc.observations)):
        node = graph.nodes.get(node_id)
        if node is not None and not names:
            node.attrs["domain"] = {k_: v for k_, v in node.get("domain").items() if k_ != "labels"}
    return graph, loss
