"""SARSOP (``pomdpsol``) in a lease, and its policy as CIR annotations.

``pomdpsol`` is the pinned ``sarsop`` tool (:mod:`gnn_connector.runtime.tools`,
``.github/sarsop-pin.json``). It reads ``.pomdpx`` files with its POMDPX
parser. Its default (bison) Cassandra reader crashes (SIGSEGV) in the pinned
SARSOP_jll build on every ``.pomdp`` file, upstream's ``Tiger.pomdp``
included, so ``.pomdp`` documents are solved through the restricted subset its
``--fast`` reader accepts (:func:`fast_text`): counts, one ``T``/``O`` entry
per line and expected rewards ``R(a, s)``, which is the reward SARSOP itself
keeps.

The policy (``<Policy><AlphaVector><Vector action= obsValue=>``) is a
lower bound on the expected discounted reward. It becomes a ``value``
annotation (alpha vectors over the single hidden factor, or the value of
every joint state for factored models) and a ``strategy`` annotation (the
maximizing action at every point belief and at the start belief).
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any
from xml.etree.ElementTree import ParseError

from defusedxml import DefusedXmlException
from defusedxml.ElementTree import fromstring

from gnn_connector.cir.annotations import AnnotationSet, attach
from gnn_connector.cir.factor import joint, ravel
from gnn_connector.cir.graph import CIRGraph
from gnn_connector.connectors.pomdp.cassandra import MAX_CELLS, PomdpDocument, number
from gnn_connector.core.diagnostics import error, has_errors
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import Artifact, OperationResult
from gnn_connector.runtime import tools

TOOL = "sarsop"
POLICY_FILE = "out.policy"
PRECISION = "0.01"
TIMEOUT = "60"  # seconds; SARSOP writes its best policy when it stops (lease wall: 180 s)
MAX_POLICY_BYTES = 16 * 1024 * 1024
MAX_VECTORS = 100_000


class PolicyError(ValueError):
    pass


@dataclass(frozen=True)
class AlphaVector:
    action: int
    obs_value: int
    vector: tuple[float, ...]


@dataclass(frozen=True)
class Policy:
    vectors: tuple[AlphaVector, ...]
    length: int

    def best(self, belief: Sequence[float]) -> tuple[float, AlphaVector]:
        """The highest lower bound at ``belief`` and the vector that attains it."""
        scored = [
            (sum(p * v for p, v in zip(belief, a.vector, strict=True)), a) for a in self.vectors
        ]
        top = max(value for value, _ in scored)
        return top, next(a for value, a in scored if value == top)


def read_policy(data: bytes) -> Policy:
    """SARSOP's policy XML (DTDs and entities refused, size capped)."""
    if len(data) > MAX_POLICY_BYTES:
        raise PolicyError(f"policy file is {len(data)} bytes; cap is {MAX_POLICY_BYTES}")
    try:
        root = fromstring(data, forbid_dtd=True)
    except (ParseError, DefusedXmlException, ValueError) as exc:
        raise PolicyError(f"policy file is not readable XML: {exc}") from exc
    alpha = root.find("AlphaVector")
    if root.tag != "Policy" or alpha is None:
        raise PolicyError("policy file has no <Policy><AlphaVector>")
    length = int(alpha.get("vectorLength") or 0)
    vectors: list[AlphaVector] = []
    for element in alpha.findall("Vector"):
        if len(vectors) >= MAX_VECTORS:
            raise PolicyError(f"more than {MAX_VECTORS} alpha vectors")
        values = tuple(float(x) for x in (element.text or "").split())
        if len(values) != length:
            raise PolicyError(f"an alpha vector has {len(values)} entries, not {length}")
        vectors.append(
            AlphaVector(int(element.get("action") or 0), int(element.get("obsValue") or 0), values)
        )
    if not vectors:
        raise PolicyError("the policy has no alpha vectors")
    return Policy(tuple(vectors), length)


# ------------------------------------------------------------------ inputs
def expected_rewards(doc: PomdpDocument) -> list[list[float]]:
    """``R(a, s) = sum_s' T[a][s][s'] sum_o O[a][s'][o] R(a, s, s', o)`` (sign of ``values``)."""
    n, k, m = doc.n_states, doc.n_actions, max(doc.n_observations, 1)
    if k * n * n * m > MAX_CELLS:
        raise ValueError("the model is too large to expand its rewards")
    sign = -1.0 if doc.values == "cost" else 1.0
    out = [[0.0] * n for _ in range(k)]
    for a, s in itertools.product(range(k), range(n)):
        total = 0.0
        for e in range(n):
            p = doc.transitions[a][s][e]
            if p == 0.0:
                continue
            for o in range(m):
                q = doc.observation_probs[a][e][o] if doc.observation_probs is not None else 1.0
                if q == 0.0:
                    continue
                value = 0.0
                for r in doc.rewards:
                    if r.matches(a, s, e, o if doc.observation_probs is not None else None):
                        value = r.value
                total += p * q * value
        out[a][s] = sign * total
    return out


def fast_text(doc: PomdpDocument) -> str:
    """The document in the subset SARSOP's ``--fast`` Cassandra reader accepts."""
    if doc.observation_probs is None:
        raise ValueError("SARSOP solves POMDPs; an MDP file has no observations")
    n, k, m = doc.n_states, doc.n_actions, doc.n_observations
    lines = [
        f"discount: {number(doc.discount)}",
        "values: reward",
        f"states: {n}",
        f"actions: {k}",
        f"observations: {m}",
    ]
    start = doc.start if doc.start is not None else [1.0 / n] * n
    lines.append("start: " + " ".join(number(x) for x in start))
    for a, s, e in itertools.product(range(k), range(n), range(n)):
        if doc.transitions[a][s][e] != 0.0:
            lines.append(f"T: {a} : {s} : {e} {number(doc.transitions[a][s][e])}")
    for a, e, o in itertools.product(range(k), range(n), range(m)):
        if doc.observation_probs[a][e][o] != 0.0:
            lines.append(f"O: {a} : {e} : {o} {number(doc.observation_probs[a][e][o])}")
    for a, row in enumerate(expected_rewards(doc)):
        lines += [f"R: {a} : {s} : * : * {number(v)}" for s, v in enumerate(row) if v != 0.0]
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------- annotations
@dataclass(frozen=True)
class Layout:
    """How the solver's state and action indices map to CIR nodes."""

    factors: tuple[tuple[str, int], ...]  # (node id, size), joint row-major
    actions: tuple[tuple[str, int], ...]  # (node id, size), joint row-major; () uncontrolled
    start: tuple[tuple[float, ...], ...] | None  # per-factor start beliefs

    def state(self, index: int) -> list[dict[str, Any]]:
        radices = [size for _, size in self.factors]
        digits = list(joint(radices))[index]
        return [
            {"node": node, "value": d} for (node, _), d in zip(self.factors, digits, strict=True)
        ]

    def action(self, index: int) -> list[dict[str, Any]] | None:
        if not self.actions:
            return None
        digits = list(joint([size for _, size in self.actions]))[index]
        return [
            {"node": node, "value": d} for (node, _), d in zip(self.actions, digits, strict=True)
        ]

    def joint_start(self) -> list[float] | None:
        if self.start is None:
            return None
        radices = [size for _, size in self.factors]
        out = [0.0] * len(list(joint(radices)))
        for digits in joint(radices):
            p = 1.0
            for belief, d in zip(self.start, digits, strict=True):
                p *= belief[d]
            out[ravel(digits, radices)] = p
        return out


def policy_annotations(
    policy: Policy, layout: Layout, source: dict[str, Any], prop: str
) -> list[dict[str, Any]]:
    """``value`` and ``strategy`` annotations from a policy with one observed-state value."""
    n = policy.length
    out: list[dict[str, Any]] = []
    value: dict[str, Any] = {"id": "sarsop-lower-bound", "kind": "value", "source": source}
    value["property"] = prop
    if len(layout.factors) == 1:
        node = layout.factors[0][0]
        vectors = []
        for alpha in policy.vectors:
            item: dict[str, Any] = {"node": node, "vector": list(alpha.vector)}
            action = layout.action(alpha.action)
            if action is not None:
                item["action"] = action
            vectors.append(item)
        value["alpha_vectors"] = vectors
    else:
        point = [[1.0 if i == j else 0.0 for i in range(n)] for j in range(n)]
        value["entries"] = [
            {"state": layout.state(s), "value": policy.best(point[s])[0]} for s in range(n)
        ]
        value["note"] = "the lower bound at every joint state (alpha vectors are joint)"
    out.append(value)
    if layout.actions:
        entries: list[dict[str, Any]] = []
        for s in range(n):
            belief = [1.0 if i == s else 0.0 for i in range(n)]
            best = policy.best(belief)[1]
            entries.append(
                {
                    "state": layout.state(s),
                    "actions": [{"action": layout.action(best.action), "probability": 1.0}],
                }
            )
        start = layout.joint_start()
        if start is not None and layout.start is not None:
            best = policy.best(start)[1]
            entries.append(
                {
                    "belief": [
                        {"node": node, "probabilities": list(belief)}
                        for (node, _), belief in zip(layout.factors, layout.start, strict=True)
                    ],
                    "actions": [{"action": layout.action(best.action), "probability": 1.0}],
                }
            )
        out.append(
            {
                "id": "sarsop-policy",
                "kind": "strategy",
                "source": source,
                "property": "the action of the maximizing alpha vector",
                "entries": entries,
            }
        )
    return out


# --------------------------------------------------------------------- run
def solve(
    connector_id: str,
    artifact: Artifact,
    cir: CIRGraph,
    *,
    input_name: str,
    input_data: str,
    layout: Layout,
    fast: bool,
    discount: float,
    precision: str = PRECISION,
) -> OperationResult:
    """Run ``pomdpsol`` on ``input_data``; attach the policy to ``cir`` as annotations."""
    args = [input_name, *(["--fast"] if fast else []), "--precision", precision]
    args += ["--timeout", TIMEOUT]
    args += ["--output", POLICY_FILE]
    run = tools.run(
        TOOL, args, inputs={input_name: input_data.encode("utf-8")}, outputs=[POLICY_FILE]
    )
    result = OperationResult("validate_target", connector_id, Outcome.OK, inputs=[artifact.ref()])
    if run.location is not None:
        result.tools.append(tools.tool_record(TOOL, run.location))
    if run.outcome is Outcome.UNAVAILABLE:
        return OperationResult.unavailable(
            "validate_target", connector_id, run.problem() or "pomdpsol not found"
        )
    if run.outcome is not Outcome.OK:
        result.outcome = Outcome.FAILED
        result.reasons.append(f"pomdpsol did not finish: {run.problem()}")
        return result
    data = run.files.get(POLICY_FILE)
    if run.exit_code != 0 or data is None:
        result.outcome = Outcome.FAILED
        tail = (run.stderr.strip() or run.stdout.strip()).splitlines()[-1:] or ["no output"]
        result.reasons.append(f"pomdpsol rejected the model (exit {run.exit_code}): {tail[0]}")
        result.diagnostics.append(error("GC-POMDP-020", result.reasons[-1]))
        return result
    try:
        policy = read_policy(data)
        if policy.length != len(list(joint([size for _, size in layout.factors]))):
            raise PolicyError(f"alpha vectors of length {policy.length} do not fit the model")
    except (PolicyError, ValueError) as exc:
        result.outcome = Outcome.FAILED
        result.reasons.append(f"pomdpsol wrote an unreadable policy: {exc}")
        return result
    record = result.tools[0] if result.tools else {}
    source = {"tool": "pomdpsol", "version": record.get("version"), "connector": connector_id}
    source["artifact_hash"] = artifact.hash
    prop = (
        f"SARSOP lower bound on the expected discounted reward (discount {discount}, "
        f"target precision {precision}, timeout {TIMEOUT} s)"
    )
    found = AnnotationSet.for_graph(cir)
    for item in policy_annotations(policy, layout, source, prop):
        found.add(item)
    graph = cir.copy()
    problems = attach(graph, found)
    result.diagnostics.extend(problems)
    if has_errors(problems):
        result.outcome = Outcome.FAILED
        result.reasons.append("the policy does not fit the model's annotation references")
        return result
    start = layout.joint_start()
    first = policy.best(start) if start is not None else None
    result.cir = graph
    result.data["sarsop"] = {
        "alpha_vectors": len(policy.vectors),
        "precision": precision,
        "start_lower_bound": first[0] if first else None,
        "start_action": layout.action(first[1].action) if first else None,
    }
    return result.settle()
