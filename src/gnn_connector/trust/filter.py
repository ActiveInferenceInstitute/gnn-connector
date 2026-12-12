"""Exact forward filtering for single-factor categorical models (SPEC 10, GC-OBS-013).

The observation and trust engine needs a predictive distribution to compute
surprise. For a single hidden factor with likelihood ``A[o, s]``, transitions
``B[s', s, a]`` and prior ``D[s]`` the forward filter is exact:

    predicted_t = D                     (t = 0)
                = B[:, :, a] @ q_{t-1}  (t > 0)
    p(o_t)      = A~[o_t, :] @ predicted_t
    q_t         ∝ A~[o_t, :] * predicted_t

where ``A~`` is ``A`` tempered by the observation's trust tier (SPEC 10.3).
Surprise ``-ln p(o_t)`` above the profile threshold raises a review flag. The
filter state is plain data so a :class:`~gnn_connector.runtime.sessions.SessionRecord`
can carry it between ingest batches (GC-IFC-002).

This is trust-engine bookkeeping over a model the caller supplies, not a GNN
backend run: nothing here claims a model "ran" (SPEC 9.4).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from gnn_connector.cir.graph import CIRGraph, NodeKind, Role
from gnn_connector.cir.views import SelectionError, select_factor
from gnn_connector.core.fidelity import nested_shape
from gnn_connector.core.hashing import content_hash
from gnn_connector.trust.precision import temper_likelihood


class FilterError(ValueError):
    pass


@dataclass(frozen=True)
class SingleFactorModel:
    a: list[list[float]]  # [observation][state]
    b: list[list[list[float]]]  # [next][previous][action]
    d: list[float]
    observation_labels: list[str]
    state_labels: list[str]
    observation_factor: str
    model_hash: str

    @classmethod
    def from_cir(cls, graph: CIRGraph, factor: str | None = None) -> SingleFactorModel:
        try:
            state, b_node, d_node = select_factor(graph, factor)
        except SelectionError as exc:
            raise FilterError(str(exc)) from exc
        n = int(state.get("domain")["size"])
        observations = graph.variables(Role.OBSERVATION)
        a_nodes = [
            node
            for node in graph.nodes_of(NodeKind.DISTRIBUTION)
            if node.get("family") == "A"
            and isinstance(node.get("values"), list)
            and len(nested_shape(node.get("values"))) == 2
            and nested_shape(node.get("values"))[1] == n
        ]
        if len(a_nodes) != 1 or len(observations) < 1:
            raise FilterError("needs exactly one 2-D likelihood over the selected factor")
        a = a_nodes[0].get("values")
        m = len(a)
        modality = next(
            (o for o in observations if (o.get("domain") or {}).get("size") == m), observations[0]
        )
        if d_node is None or not isinstance(d_node.get("values"), list):
            raise FilterError("needs a specified prior D")
        b = b_node.get("values")
        if len(nested_shape(b)) == 2:
            b = [[[x] for x in row] for row in b]
        labels = (modality.get("domain") or {}).get("labels") or [str(i) for i in range(m)]
        states = (state.get("domain") or {}).get("labels") or [str(i) for i in range(n)]
        return cls(
            a=[[float(x) for x in row] for row in a],
            b=[[[float(x) for x in cell] for cell in row] for row in b],
            d=[float(x) for x in d_node.get("values")],
            observation_labels=[str(x) for x in labels],
            state_labels=[str(x) for x in states],
            observation_factor=str(modality.get("name")),
            model_hash=content_hash({"a": a, "b": b, "d": d_node.get("values")}),
        )

    @property
    def n_states(self) -> int:
        return len(self.d)

    @property
    def n_actions(self) -> int:
        return len(self.b[0][0])


@dataclass
class FilterState:
    t: int = 0
    belief: list[float] | None = None
    log_evidence: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {"t": self.t, "belief": self.belief, "log_evidence": self.log_evidence}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FilterState:
        return cls(int(data.get("t", 0)), data.get("belief"), float(data.get("log_evidence", 0.0)))


@dataclass(frozen=True)
class StepResult:
    predictive: float
    surprise_nats: float
    review_flag: bool
    posterior: list[float] = field(repr=False)
    map_state: str


class CategoricalFilter:
    def __init__(
        self, model: SingleFactorModel, threshold_nats: float, state: FilterState | None = None
    ) -> None:
        self.model = model
        self.threshold = threshold_nats
        self.state = state or FilterState()

    def predicted(self, action: int | None = None) -> list[float]:
        """Prior predictive over states; ``action=None`` mixes actions uniformly."""
        if self.state.belief is None:
            return list(self.model.d)
        n, k = self.model.n_states, self.model.n_actions
        q = self.state.belief
        actions = range(k) if action is None else (action,)
        return [
            sum(self.model.b[i][j][a] * q[j] for j in range(n) for a in actions) / len(actions)
            for i in range(n)
        ]

    def step(self, observation: int, *, z: float = 1.0, action: int | None = None) -> StepResult:
        if not 0 <= observation < len(self.model.a):
            raise FilterError(f"observation index {observation} outside the model")
        if action is not None and not 0 <= action < self.model.n_actions:
            raise FilterError(f"action index {action} outside the model")
        a = self.model.a if z >= 1.0 else temper_likelihood(self.model.a, z)
        prior = self.predicted(action)
        joint = [a[observation][s] * prior[s] for s in range(self.model.n_states)]
        p = sum(joint)
        surprise = -math.log(p) if p > 0 else math.inf
        posterior = [x / p for x in joint] if p > 0 else prior  # impossible event: keep prior
        self.state = FilterState(
            self.state.t + 1,
            posterior,
            self.state.log_evidence + (math.log(p) if p > 0 else -1e9),
        )
        best = max(range(len(posterior)), key=posterior.__getitem__)
        return StepResult(
            p, surprise, surprise > self.threshold, posterior, self.model.state_labels[best]
        )
