"""CIR annotations: traces, strategies, values and plans returned by tools.

Verification and planning tools return artifacts that matter to an
active-inference model: counterexample traces (TLC, nuXmv, SPIN, mCRL2),
schedulers or strategies (PRISM, Storm), alpha-vector policies (SARSOP,
pomdp-solve) and plans (PDDL planners). They come back into CIR in one typed
form (``spec/cir-annotations.schema.json``):

* ``trace``: ordered steps (index, state, optional action and observation),
  a verdict and an optional lasso ``loop_start``;
* ``strategy``: state or belief -> distribution over actions;
* ``value``: state or belief -> number (or alpha vectors), with the property it
  answers;
* ``plan``: an action sequence whose preconditions the tool reports met.

Every factor value is a reference ``{"node": <CIR node id>, "value": <index>}``
to a categorical variable (or to a ``B`` tensor for an action axis no action
variable drives), so annotations stay valid as long as the model's node ids
do, through every export that keeps them.

An :class:`AnnotationSet` is bound to the model part's ``graph_id`` and is not
part of the hashed content: attaching it (``CIRGraph.annotations``) never
changes ``graph_id``. Its canonical serialization is canonical JSON with
annotations sorted by id; ``AnnotationSet.hash`` identifies it.

:func:`compare_strategy` reports how far a tool's strategy is from a GNN
policy over the same actions (total variation per state) as data, not as a
verdict. :func:`trace_from_lts` maps an LTS path (``cir.lts``) back to a
``trace`` annotation.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from gnn_connector.cir.factor import FactorError, factored_model, unravel
from gnn_connector.cir.graph import CIRGraph, Node, NodeKind
from gnn_connector.cir.lts import LTS
from gnn_connector.core.diagnostics import Diagnostic, error, has_errors, warning
from gnn_connector.core.hashing import canonical_json, content_hash
from gnn_connector.core.schemas import schema_errors

ANNOTATIONS_VERSION = "0.1"
SCHEMA = "cir-annotations"
KINDS = ("trace", "strategy", "value", "plan", "controller")
PROBABILITY_TOLERANCE = 1e-9

Assignment = list[dict[str, Any]]


@dataclass
class AnnotationSet:
    """Annotations about one model, bound to its ``graph_id``."""

    graph_id: str
    annotations: list[dict[str, Any]] = field(default_factory=list)

    def add(self, annotation: Mapping[str, Any]) -> None:
        """Add or replace (by ``id``) one annotation."""
        item = copy.deepcopy(dict(annotation))
        self.annotations = [a for a in self.annotations if a.get("id") != item.get("id")]
        self.annotations.append(item)

    def get(self, annotation_id: str) -> dict[str, Any] | None:
        return next((a for a in self.annotations if a.get("id") == annotation_id), None)

    def of_kind(self, kind: str) -> list[dict[str, Any]]:
        return [a for a in self.sorted() if a.get("kind") == kind]

    def sorted(self) -> list[dict[str, Any]]:
        return sorted(self.annotations, key=lambda a: str(a.get("id")))

    def to_dict(self) -> dict[str, Any]:
        return {
            "annotations_version": ANNOTATIONS_VERSION,
            "graph_id": self.graph_id,
            "annotations": copy.deepcopy(self.sorted()),
        }

    def canonical(self) -> bytes:
        return canonical_json(self.to_dict())

    @property
    def hash(self) -> str:
        return content_hash(self.to_dict())

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AnnotationSet:
        return cls(str(data.get("graph_id")), copy.deepcopy(list(data.get("annotations") or [])))

    @classmethod
    def for_graph(cls, graph: CIRGraph) -> AnnotationSet:
        return cls(graph.graph_id)


# ---------------------------------------------------------------- references
class References:
    """What a ``{"node", "value"}`` reference may name in one graph, and its cardinality."""

    def __init__(self, graph: CIRGraph) -> None:
        self.graph = graph
        self.groups: dict[str, int] = {}
        try:
            model = factored_model(graph)
        except FactorError:
            model = None
        if model is not None:
            self.groups = {g.name: g.size for g in model.controls}

    def cardinality(self, node_id: str) -> int | None:
        """How many values the node has; None when it cannot be referenced."""
        node: Node | None = self.graph.nodes.get(node_id)
        if node is None:
            return None
        name = str(node.get("name"))
        if node.kind is NodeKind.DISTRIBUTION:
            return self.groups.get(name) if node.get("family") == "B" else None
        if node.kind is not NodeKind.VARIABLE:
            return None
        if node.get("role") == "action" and name in self.groups:
            return self.groups[name]
        domain = node.get("domain") or {}
        size = domain.get("size")
        return int(size) if domain.get("type") == "categorical" and isinstance(size, int) else None

    def node_id(self, name: str) -> str | None:
        """The node a factor or control-group name refers to (variable first, then B)."""
        for node in self.graph.nodes.values():
            if node.kind is NodeKind.VARIABLE and node.get("name") == name:
                return node.id
        for node in self.graph.nodes.values():
            if node.kind is NodeKind.DISTRIBUTION and node.get("name") == name:
                return node.id
        return None


def state_key(assignment: Sequence[Mapping[str, Any]]) -> str:
    """A canonical key for an assignment: ``node=value`` pairs sorted by node, joined by ``,``."""
    return ",".join(
        f"{r['node']}={r['value']}" for r in sorted(assignment, key=lambda r: r["node"])
    )


# ---------------------------------------------------------------- validation
def validate_annotations(
    graph: CIRGraph, annotations: AnnotationSet | Mapping[str, Any]
) -> list[Diagnostic]:
    """Schema, binding and reference checks (GC-ANN-001..008)."""
    data = annotations.to_dict() if isinstance(annotations, AnnotationSet) else dict(annotations)
    out = [error("GC-ANN-001", f"annotation schema: {e}") for e in schema_errors(SCHEMA, data)]
    if out:
        return out
    if data["graph_id"] != graph.graph_id:
        out.append(
            error(
                "GC-ANN-002",
                f"annotations are bound to {data['graph_id']}, not this model ({graph.graph_id})",
            )
        )
    refs = References(graph)
    seen: set[str] = set()
    for item in data["annotations"]:
        where = f"annotation {item['id']}"
        if item["id"] in seen:
            out.append(error("GC-ANN-007", f"{where}: duplicate id"))
        seen.add(item["id"])
        for path, assignment in _assignments(item):
            out.extend(_check_assignment(refs, f"{where} {path}", assignment))
        for path, belief in _beliefs(item):
            out.extend(_check_belief(refs, f"{where} {path}", belief))
        out.extend(_check_kind(refs, where, item))
    return out


def _assignments(item: Mapping[str, Any]) -> list[tuple[str, Assignment]]:
    found: list[tuple[str, Assignment]] = []
    if "initial" in item:
        found.append(("initial", item["initial"]))
    if "default" in item:
        found.append(("default", item["default"]))
    for i, step in enumerate(item.get("steps") or []):
        for key in ("state", "action", "observation"):
            if key in step:
                found.append((f"step {i} {key}", step[key]))
    for i, entry in enumerate(item.get("entries") or []):
        if "state" in entry:
            found.append((f"entry {i} state", entry["state"]))
        for j, choice in enumerate(entry.get("actions") or []):
            found.append((f"entry {i} action {j}", choice["action"]))
        if "action" in entry:
            found.append((f"entry {i} action", entry["action"]))
        for j, step_obs in enumerate(entry.get("history") or []):
            found.append((f"entry {i} history {j}", step_obs))
    for i, alpha in enumerate(item.get("alpha_vectors") or []):
        if "action" in alpha:
            found.append((f"alpha vector {i} action", alpha["action"]))
    return found


def _beliefs(item: Mapping[str, Any]) -> list[tuple[str, list[dict[str, Any]]]]:
    return [
        (f"entry {i} belief", entry["belief"])
        for i, entry in enumerate(item.get("entries") or [])
        if "belief" in entry
    ]


def _check_assignment(refs: References, where: str, assignment: Assignment) -> list[Diagnostic]:
    out = []
    nodes = [r["node"] for r in assignment]
    if len(set(nodes)) != len(nodes):
        out.append(error("GC-ANN-008", f"{where}: a node appears twice"))
    for ref in assignment:
        size = refs.cardinality(ref["node"])
        if size is None:
            out.append(
                error("GC-ANN-003", f"{where}: {ref['node']!r} is not a categorical factor node")
            )
        elif ref["value"] >= size:
            out.append(
                error("GC-ANN-004", f"{where}: {ref['node']} has {size} values, not {ref['value']}")
            )
    return out


def _check_belief(refs: References, where: str, belief: list[dict[str, Any]]) -> list[Diagnostic]:
    out = []
    for part in belief:
        size = refs.cardinality(part["node"])
        probabilities = part["probabilities"]
        if size is None:
            out.append(
                error("GC-ANN-003", f"{where}: {part['node']!r} is not a categorical factor node")
            )
        elif len(probabilities) != size:
            out.append(
                error(
                    "GC-ANN-004", f"{where}: {len(probabilities)} probabilities for {size} values"
                )
            )
        if abs(sum(probabilities) - 1.0) > PROBABILITY_TOLERANCE:
            out.append(error("GC-ANN-005", f"{where}: probabilities sum to {sum(probabilities)}"))
    return out


def _check_kind(refs: References, where: str, item: Mapping[str, Any]) -> list[Diagnostic]:
    out = []
    steps = item.get("steps") or []
    if [s["index"] for s in steps] != list(range(len(steps))):
        out.append(error("GC-ANN-006", f"{where}: step indices are not 0..{len(steps) - 1}"))
    loop = item.get("loop_start")
    if loop is not None and loop >= len(steps):
        out.append(error("GC-ANN-006", f"{where}: loop_start {loop} is past the last step"))
    for i, entry in enumerate(item.get("entries") or []):
        if item["kind"] == "strategy":
            total = sum(choice["probability"] for choice in entry["actions"])
            if abs(total - 1.0) > PROBABILITY_TOLERANCE:
                out.append(
                    error("GC-ANN-005", f"{where} entry {i}: action probabilities sum to {total}")
                )
            keys = [state_key(choice["action"]) for choice in entry["actions"]]
            if len(set(keys)) != len(keys):
                out.append(error("GC-ANN-008", f"{where} entry {i}: an action appears twice"))
    for i, alpha in enumerate(item.get("alpha_vectors") or []):
        size = refs.cardinality(alpha["node"])
        if size is None:
            out.append(
                error("GC-ANN-003", f"{where} alpha vector {i}: {alpha['node']!r} is not a factor")
            )
        elif len(alpha["vector"]) != size:
            out.append(
                error(
                    "GC-ANN-004",
                    f"{where} alpha vector {i}: {len(alpha['vector'])} entries for {size} values",
                )
            )
    if item["kind"] == "plan" and not item["preconditions_met"]:
        out.append(warning("GC-ANN-009", f"{where}: the tool reports unmet preconditions"))
    if item["kind"] == "controller":
        window = int(item["window"])
        deterministic = bool(item.get("deterministic", True))
        for field_name in ("observations", "actions"):
            for ref in item.get(field_name) or []:
                if refs.cardinality(ref["node"]) is None:
                    out.append(
                        error(
                            "GC-ANN-010",
                            f"{where} {field_name}: {ref['node']!r} is not a factor node",
                        )
                    )
        seen_histories: set[str] = set()
        for i, entry in enumerate(item.get("entries") or []):
            hist = entry.get("history") or []
            if len(hist) > window:
                out.append(
                    error(
                        "GC-ANN-011",
                        f"{where} entry {i}: history length {len(hist)} exceeds window {window}",
                    )
                )
            hkey = ";".join(state_key(step) for step in hist)
            if deterministic and hkey in seen_histories:
                out.append(
                    error(
                        "GC-ANN-012",
                        f"{where} entry {i}: duplicate history {hkey!r} in deterministic "
                        "controller",
                    )
                )
            seen_histories.add(hkey)
    return out


def controller_from_strategy(
    graph: CIRGraph,
    strategy: Mapping[str, Any],
    *,
    annotation_id: str,
    observations: Sequence[str],
    actions: Sequence[str],
    default: Assignment,
    source: Mapping[str, Any] | None = None,
    note: str = "",
) -> dict[str, Any]:
    """Convert a memoryless state strategy (1-to-1 observation proxy) into a window-1 controller."""
    if strategy.get("kind") != "strategy":
        raise ValueError("controller_from_strategy needs a strategy annotation")
    entries: list[dict[str, Any]] = []
    for entry in strategy.get("entries") or []:
        if "state" not in entry or not entry.get("actions"):
            continue
        best = max(entry["actions"], key=lambda c: float(c["probability"]))
        hist_obs = [
            {"node": obs_node, "value": int(st["value"])}
            for obs_node, st in zip(observations, entry["state"], strict=False)
        ]
        if hist_obs:
            entries.append({"history": [hist_obs], "action": copy.deepcopy(best["action"])})
    return {
        "id": annotation_id,
        "kind": "controller",
        "source": dict(source or strategy.get("source") or {"tool": "gnn-connector"}),
        "window": 1,
        "observations": [{"node": n} for n in observations],
        "actions": [{"node": n} for n in actions],
        "default": copy.deepcopy(default),
        "entries": entries,
        "deterministic": True,
        **({"note": note} if note else {}),
    }


# ------------------------------------------------------------------ attaching
def attach(graph: CIRGraph, annotations: AnnotationSet) -> list[Diagnostic]:
    """Validate and attach ``annotations`` to ``graph`` (``graph_id`` is unchanged)."""
    diagnostics = validate_annotations(graph, annotations)
    if not has_errors(diagnostics):
        graph.annotations = annotations.to_dict()
    return diagnostics


def annotations_of(graph: CIRGraph) -> AnnotationSet | None:
    return AnnotationSet.from_dict(graph.annotations) if graph.annotations else None


# --------------------------------------------------------------- conversions
def trace_from_lts(
    graph: CIRGraph,
    lts: LTS,
    path: Sequence[tuple[int, int | None]],
    *,
    annotation_id: str,
    source: Mapping[str, Any],
    verdict: str | None = None,
    prop: str | None = None,
    loop_start: int | None = None,
) -> dict[str, Any]:
    """A ``trace`` annotation from an LTS path of ``(state number, action taken or None)``."""
    refs = References(graph)
    factor_ids = [refs.node_id(name) for name in lts.factors]
    control_ids = [refs.node_id(name) for name in lts.controls]
    if None in factor_ids or None in control_ids:
        raise ValueError("the LTS names factors or controls this graph does not have")
    steps = []
    for index, (state, action) in enumerate(path):
        step: dict[str, Any] = {
            "index": index,
            "state": [
                {"node": node, "value": value}
                for node, value in zip(factor_ids, lts.states[state], strict=True)
            ],
        }
        if action is not None and lts.controls:
            digits = unravel(action, lts.action_radices)
            step["action"] = [
                {"node": node, "value": value}
                for node, value in zip(control_ids, digits, strict=True)
            ]
        steps.append(step)
    out: dict[str, Any] = {
        "id": annotation_id,
        "kind": "trace",
        "source": dict(source),
        "steps": steps,
    }
    if verdict is not None:
        out["verdict"] = verdict
    if prop is not None:
        out["property"] = prop
    if loop_start is not None:
        out["loop_start"] = loop_start
    return out


def compare_strategy(
    strategy: Mapping[str, Any],
    policy: Sequence[float] | Mapping[str, Sequence[float]],
    *,
    actions: Sequence[Sequence[Mapping[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Total variation per state between a strategy and a GNN policy over the same actions.

    ``policy`` is one distribution over ``actions`` (a prior, the same in every
    state) or a mapping from :func:`state_key` to a distribution (a posterior
    per state). ``actions`` fixes the order of the policy's entries; by default
    it is every action the strategy names, sorted by :func:`state_key`. The
    result is data (per-state distances, their maximum and mean, states the
    policy does not cover, belief entries skipped), not a verdict.
    """
    if strategy.get("kind") != "strategy":
        raise ValueError("compare_strategy needs a strategy annotation")
    entries = list(strategy.get("entries") or [])
    if actions is None:
        keys = sorted({state_key(c["action"]) for e in entries for c in e["actions"]})
    else:
        keys = [state_key(a) for a in actions]
    per_state: list[dict[str, Any]] = []
    distances: dict[str, float] = {}
    missing = []
    skipped = 0
    for entry in entries:
        if "state" not in entry:
            skipped += 1
            continue
        key = state_key(entry["state"])
        mine = [0.0] * len(keys)
        for choice in entry["actions"]:
            action = state_key(choice["action"])
            if action not in keys:
                raise ValueError(f"strategy action {action} is not among the policy's actions")
            mine[keys.index(action)] += float(choice["probability"])
        theirs = policy.get(key) if isinstance(policy, Mapping) else policy
        if theirs is None:
            missing.append(key)
            continue
        if len(theirs) != len(keys):
            raise ValueError(f"the policy has {len(theirs)} entries for {len(keys)} actions")
        distance = 0.5 * sum(abs(p - float(q)) for p, q in zip(mine, theirs, strict=True))
        per_state.append({"state": key, "total_variation": distance, "strategy": mine})
        distances[key] = distance
    per_state.sort(key=lambda row: str(row["state"]))
    values = list(distances.values())
    return {
        "strategy": strategy.get("id"),
        "actions": keys,
        "per_state": per_state,
        "compared": len(per_state),
        "max_total_variation": max(values) if values else None,
        "mean_total_variation": sum(values) / len(values) if values else None,
        "missing_in_policy": sorted(missing),
        "skipped_belief_entries": skipped,
    }
