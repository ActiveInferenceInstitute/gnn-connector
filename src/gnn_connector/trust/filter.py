"""Exact forward filtering for single-factor categorical models (SPEC 10, GC-OBS-013).

The observation and trust engine needs a predictive distribution to compute
surprise. For a single hidden factor with likelihood ``A[o, s]``, transitions
``B[s', s, a]`` and prior ``D[s]`` the forward filter is exact:

    predicted_t = D                     (t = 0)
                = B[:, :, a] @ q_{t-1}  (t > 0)
    p(o_t)      = A~[o_t, :] @ predicted_t
    q_t         ∝ A~[o_t, :] * predicted_t

where ``A~`` is ``A`` tempered by the observation's trust tier (SPEC 10.3).
Surprise ``-ln p(o_t)`` above the profile threshold raises a review flag. An
observation with zero predictive probability keeps the prior, is flagged with
infinite surprise, and increments ``FilterState.impossible``; it contributes no
fabricated finite log-evidence. The filter state is plain data so a
:class:`~gnn_connector.runtime.sessions.SessionRecord` can carry it between
ingest batches (GC-IFC-002).

This is trust-engine bookkeeping over a model the caller supplies, not a GNN
backend run: nothing here claims a model "ran" (SPEC 9.4).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from gnn_connector.cir.graph import CIRGraph, NodeKind, Role
from gnn_connector.cir.views import SelectionError, select_factor
from gnn_connector.core.fidelity import nested_shape
from gnn_connector.core.hashing import content_hash
from gnn_connector.trust.precision import temper_likelihood


class FilterError(ValueError):
    pass


def _number(value: Any, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise FilterError(f"{what}: {value!r} is not a number")
    number = float(value)
    if not math.isfinite(number):
        raise FilterError(f"{what}: {value!r} is not finite")
    return number


def _shape(values: Any, what: str) -> list[int]:
    try:
        return nested_shape(values)
    except ValueError as exc:
        raise FilterError(f"{what}: {exc}") from None


def _labels(raw: Any, size: int) -> list[str]:
    if isinstance(raw, (list, tuple)) and len(raw) == size:
        return [str(x) for x in raw]
    return [str(i) for i in range(size)]


def _domain(node: Any) -> Mapping[str, Any]:
    domain = node.get("domain")
    return domain if isinstance(domain, Mapping) else {}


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
        except (SelectionError, ValueError, TypeError, KeyError, AttributeError) as exc:
            raise FilterError(str(exc)) from exc
        domain = _domain(state)
        size = domain.get("size")
        if isinstance(size, bool) or not isinstance(size, int) or size < 1:
            raise FilterError(f"selected factor has an invalid state size {size!r}")
        n = size
        observations = graph.variables(Role.OBSERVATION)
        if not observations:
            raise FilterError("needs exactly one 2-D likelihood over the selected factor")
        a_nodes: list[tuple[Any, list[int]]] = []
        for node in graph.nodes_of(NodeKind.DISTRIBUTION):
            if node.get("family") != "A" or not isinstance(node.get("values"), list):
                continue
            shape = _shape(node.get("values"), f"likelihood {node.get('name', node.id)}")
            if len(shape) == 2 and shape[1] == n:
                a_nodes.append((node, shape))
        if len(a_nodes) != 1:
            raise FilterError("needs exactly one 2-D likelihood over the selected factor")
        a_node, a_shape = a_nodes[0]
        m = a_shape[0]
        if m < 1:
            raise FilterError("likelihood has no observations")
        a_values = a_node.get("values")
        modality = next((o for o in observations if _domain(o).get("size") == m), None)
        if modality is None:
            raise FilterError(f"needs an observation variable with size {m} for the likelihood")
        if d_node is None or not isinstance(d_node.get("values"), list):
            raise FilterError("needs a specified prior D")
        d_values = d_node.get("values")
        d_shape = _shape(d_values, "prior D")
        if d_shape != [n]:
            raise FilterError(f"prior D has shape {d_shape}, expected [{n}]")
        if not isinstance(b_node.get("values"), list):
            raise FilterError("needs a specified transition tensor B")
        b_values = b_node.get("values")
        b_shape = _shape(b_values, "transition B")
        if len(b_shape) == 2:
            if b_shape != [n, n]:
                raise FilterError(f"transition B has shape {b_shape}, expected [{n}, {n}]")
            b_nested = [[[x] for x in row] for row in b_values]
        elif len(b_shape) == 3:
            if b_shape[0] != n or b_shape[1] != n or b_shape[2] < 1:
                raise FilterError(f"transition B has shape {b_shape}, expected [{n}, {n}, actions]")
            b_nested = b_values
        else:
            raise FilterError(
                f"transition B has shape {b_shape}, expected [{n}, {n}] or [{n}, {n}, actions]"
            )
        a = [[_number(x, "likelihood A") for x in row] for row in a_values]
        b = [[[_number(x, "transition B") for x in cell] for cell in row] for row in b_nested]
        d = [_number(x, "prior D") for x in d_values]
        labels = _labels(_domain(modality).get("labels"), m)
        states = _labels(domain.get("labels"), n)
        return cls(
            a=a,
            b=b,
            d=d,
            observation_labels=labels,
            state_labels=states,
            observation_factor=str(modality.get("name") or modality.id),
            model_hash=content_hash({"a": a_values, "b": b_nested, "d": d_values}),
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
    # Observations with zero predictive probability: kept out of log_evidence
    # rather than fabricating a finite contribution.
    impossible: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "t": self.t,
            "belief": self.belief,
            "log_evidence": self.log_evidence,
            "impossible": self.impossible,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FilterState:
        return cls(
            int(data.get("t", 0)),
            data.get("belief"),
            float(data.get("log_evidence", 0.0)),
            int(data.get("impossible", 0)),
        )


@dataclass(frozen=True)
class StepResult:
    predictive: float
    surprise_nats: float
    review_flag: bool
    posterior: list[float] = field(repr=False)
    map_state: str
    impossible: bool = False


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
        if isinstance(observation, bool) or not isinstance(observation, int):
            raise FilterError(f"observation index {observation!r} is not an integer")
        if not 0 <= observation < len(self.model.a):
            raise FilterError(f"observation index {observation} outside the model")
        if action is not None:
            if isinstance(action, bool) or not isinstance(action, int):
                raise FilterError(f"action index {action!r} is not an integer")
            if not 0 <= action < self.model.n_actions:
                raise FilterError(f"action index {action} outside the model")
        if isinstance(z, bool) or not isinstance(z, (int, float)):
            raise FilterError(f"tempering weight must be in (0, 1], got {z!r}")
        if not 0.0 < float(z) <= 1.0:
            raise FilterError(f"tempering weight must be in (0, 1], got {z}")
        a = self.model.a if z == 1.0 else temper_likelihood(self.model.a, z)
        prior = self.predicted(action)
        joint = [a[observation][s] * prior[s] for s in range(self.model.n_states)]
        p = sum(joint)
        impossible = p <= 0
        if impossible:
            surprise = math.inf
            posterior = prior  # impossible event: keep the prior and flag it
            log_evidence = self.state.log_evidence
        else:
            surprise = -math.log(p)
            posterior = [x / p for x in joint]
            log_evidence = self.state.log_evidence + math.log(p)
        self.state = FilterState(
            self.state.t + 1,
            posterior,
            log_evidence,
            self.state.impossible + (1 if impossible else 0),
        )
        best = max(range(len(posterior)), key=posterior.__getitem__)
        return StepResult(
            p,
            surprise,
            surprise > self.threshold,
            posterior,
            self.model.state_labels[best],
            impossible,
        )
