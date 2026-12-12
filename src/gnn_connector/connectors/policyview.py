"""Deterministic plans and observation-conditioned policies of a CIR model, for exporters.

``behaviortree.xml`` and ``langgraph.export`` turn a model's plan or policy
into control flow. Both need the same reading:

* a **plan**: ``params.plan`` (action indices or labels), else a ``plan``
  annotation (:mod:`gnn_connector.cir.annotations`; ``annotation`` names one);
* a **policy**: ``params.policy`` (rules ``{"when": {factor: value}, "action":
  a}``), else a ``strategy`` annotation whose entries are keyed by factor
  values. A strategy's distribution over actions becomes its most probable
  action (ties to the lowest index), and the dropped mass is reported.

Action labels come from the model's control group (the ``B`` action axis an
action variable drives, as :mod:`cir.factor` reads it): the variable's domain
labels when they fit, else ``action_labels``, else ``<name>_<i>``. Factor
values in rules are labels of the factor's domain (or indices).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from gnn_connector.cir.annotations import annotations_of
from gnn_connector.cir.factor import FactorError, factored_model
from gnn_connector.cir.graph import CIRGraph, Node, NodeKind
from gnn_connector.core.loss import LossItem, LossSeverity

MAX_STEPS = 10_000
MAX_RULES = 10_000


class PolicyError(ValueError):
    """The declared plan or policy does not fit the model."""


class NoPolicy(PolicyError):
    """Neither a plan nor a policy was given or annotated."""


@dataclass(frozen=True)
class Rule:
    conditions: tuple[tuple[str, str], ...]  # (factor name, value label)
    action: str
    probability: float = 1.0


@dataclass
class Policy:
    kind: str  # plan or policy
    source: str  # params or annotation:<id>
    actions: list[str]  # the action space, in index order
    action_factor: str
    steps: list[str] = field(default_factory=list)  # plan
    rules: list[Rule] = field(default_factory=list)  # policy
    factors: dict[str, list[str]] = field(default_factory=dict)  # condition factor -> labels
    loss: list[LossItem] = field(default_factory=list)


def _labels(node: Node, size: int) -> list[str]:
    labels = (node.get("domain") or {}).get("labels")
    if isinstance(labels, list) and len(labels) == size:
        return [str(x) for x in labels]
    return [str(i) for i in range(size)]


def action_space(cir: CIRGraph, params: Mapping[str, Any]) -> tuple[str, list[str]]:
    """(action factor name, labels) of the model's (first) control group."""
    try:
        controls = factored_model(cir).controls
    except FactorError:
        controls = ()
    if not controls:
        raise NoPolicy("the model has no action factor (no control group drives a B tensor)")
    group = controls[0]
    given = params.get("action_labels")
    if given is not None:
        if (
            not isinstance(given, list)
            or len(given) != group.size
            or len({str(x) for x in given}) != group.size
        ):
            raise PolicyError(f"action_labels must be {group.size} distinct labels")
        return group.name, [str(x) for x in given]
    if group.labels and len(group.labels) == group.size:
        return group.name, [str(x) for x in group.labels]
    for node in cir.variables():
        if node.get("name") == group.name and node.get("role") == "action":
            labels = (node.get("domain") or {}).get("labels")
            if isinstance(labels, list) and len(labels) == group.size:
                return group.name, [str(x) for x in labels]
    return group.name, [f"{group.name}_{i}" for i in range(group.size)]


def _action(value: Any, actions: Sequence[str], where: str) -> str:
    if isinstance(value, int) and not isinstance(value, bool) and 0 <= value < len(actions):
        return actions[value]
    if isinstance(value, str) and value in actions:
        return value
    raise PolicyError(f"{where}: {value!r} is not an action index or label of the model")


def _factors(cir: CIRGraph) -> dict[str, tuple[Node, list[str]]]:
    out = {}
    for node in cir.variables():
        domain = node.get("domain") or {}
        if domain.get("type") == "categorical" and isinstance(domain.get("size"), int):
            out[str(node.get("name"))] = (node, _labels(node, int(domain["size"])))
    return out


def policy_of(cir: CIRGraph, params: Mapping[str, Any]) -> Policy:
    """The plan or policy to export (raises :class:`NoPolicy` or :class:`PolicyError`)."""
    name, actions = action_space(cir, params)
    chosen = params.get("annotation")
    if params.get("plan") is not None:
        plan = params["plan"]
        if not isinstance(plan, list) or not plan or len(plan) > MAX_STEPS:
            raise PolicyError(f"plan is a list of 1 to {MAX_STEPS} actions")
        steps = [_action(a, actions, f"plan step {i}") for i, a in enumerate(plan)]
        return Policy("plan", "params", actions, name, steps=steps)
    if params.get("policy") is not None:
        return _rules(cir, params["policy"], actions, name)
    annotations = annotations_of(cir)
    items = annotations.sorted() if annotations is not None else []
    if chosen is not None:
        items = [a for a in items if a.get("id") == chosen]
        if not items:
            raise PolicyError(f"no annotation {chosen!r} on the model")
    for item in items:
        if item.get("kind") == "plan":
            return _annotated_plan(cir, item, actions, name)
        if item.get("kind") == "strategy":
            return _strategy(cir, item, actions, name)
    raise NoPolicy("no plan or policy: give params.plan or params.policy, or annotate the model")


def _rules(cir: CIRGraph, raw: Any, actions: list[str], name: str) -> Policy:
    if not isinstance(raw, list) or not raw or len(raw) > MAX_RULES:
        raise PolicyError(f"policy is a list of 1 to {MAX_RULES} rules")
    factors = _factors(cir)
    policy = Policy("policy", "params", actions, name)
    for index, rule in enumerate(raw):
        if not isinstance(rule, dict) or not isinstance(rule.get("when"), dict) or not rule["when"]:
            raise PolicyError(f"policy rule {index} needs a non-empty 'when' mapping")
        conditions = []
        for factor, value in rule["when"].items():
            if factor not in factors:
                raise PolicyError(f"policy rule {index}: {factor!r} is not a categorical factor")
            labels = factors[factor][1]
            conditions.append((str(factor), _value(value, labels, f"rule {index} {factor}")))
            policy.factors[str(factor)] = labels
        action = _action(rule.get("action"), actions, f"policy rule {index}")
        policy.rules.append(Rule(tuple(conditions), action))
    return policy


def _value(value: Any, labels: list[str], where: str) -> str:
    if isinstance(value, int) and not isinstance(value, bool) and 0 <= value < len(labels):
        return labels[value]
    if isinstance(value, str) and value in labels:
        return value
    raise PolicyError(f"{where}: {value!r} is not a value of the factor")


def _ref_label(cir: CIRGraph, ref: Mapping[str, Any]) -> tuple[str, str, list[str]]:
    node = cir.nodes.get(str(ref.get("node")))
    if node is None:
        raise PolicyError(f"annotation references unknown node {ref.get('node')!r}")
    name = str(node.get("name"))
    value = int(ref["value"])
    if node.kind is NodeKind.VARIABLE and (node.get("domain") or {}).get("type") == "categorical":
        size = (node.get("domain") or {}).get("size")
        labels = _labels(node, int(size)) if isinstance(size, int) else []
        if node.get("role") != "action" and 0 <= value < len(labels):
            return name, labels[value], labels
    return name, str(value), []


def _action_of(
    cir: CIRGraph, assignment: Sequence[Mapping[str, Any]], actions: list[str], name: str
) -> str:
    if len(assignment) != 1:
        raise PolicyError("joint actions over several control groups are not supported")
    node = cir.nodes.get(str(assignment[0].get("node")))
    drives = node is not None and (
        (node.kind is NodeKind.VARIABLE and str(node.get("name")) == name)
        or (node.kind is NodeKind.DISTRIBUTION and node.get("family") == "B")
    )
    if not drives:
        raise PolicyError(f"the annotation's action is not the control group {name!r}")
    return _action(int(assignment[0]["value"]), actions, "annotated action")


def _annotated_plan(
    cir: CIRGraph, item: Mapping[str, Any], actions: list[str], name: str
) -> Policy:
    steps = sorted(item.get("steps") or [], key=lambda s: int(s.get("index", 0)))
    if not steps or len(steps) > MAX_STEPS:
        raise PolicyError(f"plan annotation {item.get('id')!r} has no steps or too many")
    policy = Policy(
        "plan",
        f"annotation:{item.get('id')}",
        actions,
        name,
        steps=[_action_of(cir, s["action"], actions, name) for s in steps],
    )
    if item.get("preconditions_met") is False:
        policy.loss.append(
            LossItem(
                "LOSS-POLICY-PRECONDITIONS",
                LossSeverity.WARN,
                "the planner reports unmet preconditions; the plan is exported as given",
            )
        )
    return policy


def _strategy(cir: CIRGraph, item: Mapping[str, Any], actions: list[str], name: str) -> Policy:
    policy = Policy("policy", f"annotation:{item.get('id')}", actions, name)
    entries = item.get("entries") or []
    beliefs = 0
    dropped = 0.0
    for entry in entries[:MAX_RULES]:
        if "state" not in entry:
            beliefs += 1
            continue
        conditions = []
        for ref in entry["state"]:
            factor, label, labels = _ref_label(cir, ref)
            conditions.append((factor, label))
            if labels:
                policy.factors[factor] = labels
        choices = [
            (float(c["probability"]), _action_of(cir, c["action"], actions, name))
            for c in entry.get("actions") or []
        ]
        if not choices:
            continue
        best = max(p for p, _ in choices)
        action = min((actions.index(a) for p, a in choices if p == best))
        dropped = max(dropped, 1.0 - best)
        policy.rules.append(Rule(tuple(conditions), actions[action], best))
    if beliefs:
        policy.loss.append(
            LossItem(
                "LOSS-POLICY-BELIEF-ENTRIES",
                LossSeverity.WARN,
                f"{beliefs} strategy entry(ies) keyed by beliefs are not exported",
            )
        )
    if dropped > 1e-12:
        policy.loss.append(
            LossItem(
                "LOSS-POLICY-PROBABILITIES",
                LossSeverity.WARN,
                f"the most probable action is kept per entry; up to {dropped:.6g} of an entry's "
                "probability mass is dropped",
            )
        )
    if not policy.rules:
        raise PolicyError(f"strategy annotation {item.get('id')!r} has no state-keyed entries")
    return policy


def common_loss(cir: CIRGraph, policy: Policy, prefix: str) -> list[LossItem]:
    """What every policy export drops: the generative model, and beliefs as point values."""
    out = [
        LossItem(
            f"{prefix}-MODEL",
            LossSeverity.INFO,
            "the generative model (A, B, C, D) and belief updating are not exported; only the "
            f"{policy.kind}",
        )
    ]
    hidden = [f for f in policy.factors if _role(cir, f) == "hidden_state"]
    if hidden:
        out.append(
            LossItem(
                f"{prefix}-POINT-STATE",
                LossSeverity.WARN,
                "conditions on hidden-state factors assume a point estimate of the state "
                f"({', '.join(sorted(hidden))}) supplied at run time",
            )
        )
    if policy.kind == "plan":
        out.append(
            LossItem(
                f"{prefix}-OPEN-LOOP",
                LossSeverity.INFO,
                "a plan runs open loop: observations do not change it",
            )
        )
    return out


def _role(cir: CIRGraph, factor: str) -> str | None:
    for node in cir.variables():
        if node.get("name") == factor:
            return str(node.get("role"))
    return None
