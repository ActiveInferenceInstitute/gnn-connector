"""``gymnasium.env``: Gymnasium toy-text environments for closed-loop agents (W7, SPEC 23.9).

Gymnasium runs only in the pinned ``gymnasium`` tool environment, in leases
without network (``data/tools/gymnasium_env.py``); only allowlisted toy-text
environments and keyword arguments can be made, because an environment id can
name any module to import.

**Import** reads an environment declaration (JSON or YAML: ``env``,
``kwargs``, optional ``seed``) and describes the environment in a lease:

* a ``Discrete`` observation space is the observation modality ``o``; a
  ``Tuple`` of ``Discrete`` spaces one modality per component; a ``Discrete``
  action space the action factor ``u`` (FrozenLake's actions by name);
* when the environment exposes its transition table (FrozenLake,
  CliffWalking, Taxi), the observation is the state: the hidden factor ``s``
  has ``B`` from the table (probabilities summed over outcomes), ``D`` from the
  initial-state distribution and an identity ``A``; the reward of entering a
  state, when it depends on that state only, is ``C``: a preference proxy
  (SPEC 23.9), not a utility the agent maximizes.

**Step** (P6) drives one episode as a data-only session
``{"env", "kwargs", "seed", "actions"}``: each call replays the recorded
actions from ``reset(seed)`` and takes one more, so trajectories are
reproducible from the session alone. ``{"reset": true}`` returns the initial
observation. Targets other than ``simulation`` are refused: these
environments are simulators, nothing is actuated.
"""

from __future__ import annotations

import math
from typing import Any

from gnn_connector.cir.builders import DiscreteModelSpec, build_discrete_model
from gnn_connector.cir.graph import CIRGraph, Node, NodeKind, Origin, Role
from gnn_connector.cir.validate import validate
from gnn_connector.connectors.actioncatalog import CatalogError, load_document
from gnn_connector.connectors.base import Connector, Options, Source
from gnn_connector.connectors.toolscript import ScriptResult, run_script
from gnn_connector.core.diagnostics import error
from gnn_connector.core.hashing import canonical_json, content_hash
from gnn_connector.core.loss import LossItem, LossReport, LossSeverity
from gnn_connector.core.outcomes import Outcome
from gnn_connector.core.results import OperationResult

TOOL = "gymnasium"
SCRIPT = "gymnasium_env.py"
REQUEST = "request.json"
MAX_STEPS = 1_000
PROBABILITY_TOLERANCE = 1e-9
ENVIRONMENTS = (
    "FrozenLake-v1",
    "FrozenLake8x8-v1",
    "CliffWalking-v1",
    "CliffWalkingSlippery-v1",
    "Taxi-v4",
    "Blackjack-v1",
)
# gymnasium/envs/toy_text/frozen_lake.py: LEFT = 0, DOWN = 1, RIGHT = 2, UP = 3
ACTION_NAMES = {"FrozenLake-v1": ["left", "down", "right", "up"]}
ACTION_NAMES["FrozenLake8x8-v1"] = ACTION_NAMES["FrozenLake-v1"]


class EnvError(ValueError):
    pass


def declaration(data: Any) -> dict[str, Any]:
    """``{"env", "kwargs", "seed"?}`` checked against the allowlisted ids."""
    if not isinstance(data, dict) or data.get("env") not in ENVIRONMENTS:
        raise EnvError(f"env must be one of {', '.join(ENVIRONMENTS)}")
    kwargs = data.get("kwargs", {})
    if not isinstance(kwargs, dict):
        raise EnvError("kwargs must be an object")
    seed = data.get("seed", 0)
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise EnvError("seed must be a non-negative integer")
    return {"env": data["env"], "kwargs": dict(kwargs), "seed": seed}


def _result(operation: str, connector: str, run: ScriptResult) -> OperationResult | None:
    """The failure result of a script run, or None when it printed its document."""
    if run.ok:
        return None
    reason = run.reason or f"{TOOL} did not run"
    if run.outcome is Outcome.UNAVAILABLE:
        return OperationResult.unavailable(operation, connector, reason)
    if run.outcome is Outcome.REFUSED:
        return OperationResult.refused(operation, connector, [reason])
    result = OperationResult.failed(operation, connector, reason)
    result.tools = run.tool
    return result


def call(request: dict[str, Any]) -> ScriptResult:
    return run_script(TOOL, SCRIPT, [REQUEST], {REQUEST: canonical_json(request)})


class GymnasiumEnvConnector(Connector):
    """Implements the directions declared in ``gymnasium.env.yaml``."""

    # ------------------------------------------------------------ import
    def import_(self, src: Source, opts: Options | None = None) -> OperationResult:
        try:
            spec = declaration(load_document(src.data))
        except (CatalogError, EnvError) as exc:
            return OperationResult.failed(
                "import", self.id, str(exc), [error("GC-GYM-001", str(exc))]
            )
        run = call({"op": "describe", "env": spec["env"], "kwargs": spec["kwargs"]})
        failure = _result("import", self.id, run)
        if failure is not None:
            return failure
        payload = run.payload or {}
        loss = LossReport(self.id, "import", self.claimed_level("import"))
        try:
            graph = self._graph(spec, payload, Origin(self.id, src.hash), loss)
        except EnvError as exc:
            return OperationResult.unsupported("import", self.id, str(exc))
        result = OperationResult(
            "import",
            self.id,
            Outcome.OK,
            diagnostics=validate(graph),
            cir=graph,
            loss=loss,
            inputs=[src.ref()],
            tools=run.tool,
            data={
                "env": spec["env"],
                "observation_space": payload.get("observation_space"),
                "action_space": payload.get("action_space"),
                "lease": run.lease,
            },
        )
        return result.settle()

    def _graph(
        self, spec: dict[str, Any], info: dict[str, Any], origin: Origin, loss: LossReport
    ) -> CIRGraph:
        observation = info.get("observation_space") or {}
        action = info.get("action_space") or {}
        if action.get("type") != "Discrete":
            raise EnvError(f"action space {action.get('type')!r} is not Discrete")
        k = int(action["n"])
        actions = ACTION_NAMES.get(spec["env"]) or [str(int(action["start"]) + i) for i in range(k)]
        settings = ", ".join(f"{a}={b}" for a, b in sorted(spec["kwargs"].items()))
        meta = {
            "model_name": f"{spec['env']} ({settings or 'defaults'})",
            "gymnasium": {
                "env": spec["env"],
                "kwargs": spec["kwargs"],
                "max_episode_steps": info.get("max_episode_steps"),
                **({"map": info["map"]} if info.get("map") else {}),
            },
        }
        transitions = info.get("transitions")
        if observation.get("type") == "Discrete" and isinstance(transitions, list):
            return self._exact(observation, actions, transitions, info, meta, origin, loss)
        components = (
            [observation]
            if observation.get("type") == "Discrete"
            else observation.get("spaces")
            if observation.get("type") == "Tuple"
            else None
        )
        if not components or any(c.get("type") != "Discrete" for c in components):
            raise EnvError(f"observation space {observation.get('type')!r} is not Discrete")
        graph = CIRGraph(metadata={**meta, "model_kind": "discrete"})
        names = ["o"] if len(components) == 1 else [f"o_{i}" for i in range(len(components))]
        for order, (name, comp) in enumerate(zip(names, components, strict=True)):
            n = int(comp["n"])
            graph.add_node(
                Node(
                    f"v:{name}",
                    NodeKind.VARIABLE,
                    origin,
                    {
                        "name": name,
                        "role": Role.OBSERVATION.value,
                        "dimensions": [n, 1],
                        "dtype": "integer",
                        "domain": {
                            "type": "categorical",
                            "size": n,
                            "labels": [str(int(comp["start"]) + i) for i in range(n)],
                        },
                        "order": order,
                    },
                )
            )
        graph.add_node(
            Node(
                "v:u",
                NodeKind.VARIABLE,
                origin,
                {
                    "name": "u",
                    "role": Role.ACTION.value,
                    "dtype": "integer",
                    "domain": {"type": "categorical", "size": k, "labels": actions},
                    "order": len(names),
                },
            )
        )
        graph.metadata["completion_required"] = [
            "hidden states, A, B, C, D: the environment exposes no transition table"
        ]
        loss.add(
            LossItem(
                "LOSS-GYM-DYNAMICS",
                LossSeverity.WARN,
                "the environment's dynamics are code without a table; only its spaces are imported",
            )
        )
        return graph

    def _exact(
        self,
        observation: dict[str, Any],
        actions: list[str],
        table: list[Any],
        info: dict[str, Any],
        meta: dict[str, Any],
        origin: Origin,
        loss: LossReport,
    ) -> CIRGraph:
        n, k = int(observation["n"]), len(actions)
        if len(table) != n or any(len(row) != k for row in table):
            raise EnvError("the transition table does not match the spaces")
        b = [[[0.0] * k for _ in range(n)] for _ in range(n)]
        rewards: dict[int, set[float]] = {}
        terminal: set[int] = set()
        for row in table:
            for outcomes in row:
                terminal.update(int(nxt) for _, nxt, _, done in outcomes if done)
        for s, row in enumerate(table):
            for a, outcomes in enumerate(row):
                for prob, nxt, reward, _ in outcomes:
                    b[int(nxt)][s][a] += float(prob)
                    if s not in terminal:  # an episode never leaves a terminal state
                        rewards.setdefault(int(nxt), set()).add(float(reward))
                total = sum(b[i][s][a] for i in range(n))
                if not math.isclose(total, 1.0, abs_tol=PROBABILITY_TOLERANCE):
                    raise EnvError(
                        f"transition probabilities of state {s}, action {a} sum to {total}"
                    )
        labels = [str(int(observation["start"]) + i) for i in range(n)]
        initial = info.get("initial")
        d = [float(x) for x in initial] if isinstance(initial, list) and len(initial) == n else None
        consistent = all(len(v) == 1 for v in rewards.values())
        c = (
            [next(iter(rewards[i])) if i in rewards else 0.0 for i in range(n)]
            if consistent
            else None
        )
        spec = DiscreteModelSpec(
            states=labels,
            b=b,
            actions=actions,
            d=d,
            observations=labels,
            a=[[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)],
            c=c,
            descriptions={
                "B": "the environment's transition table (outcome probabilities summed)",
                "A": "toy-text observations are the state",
                "C": "reward on entering a state: a preference proxy, not a utility (SPEC 23.9)",
            },
        )
        graph = build_discrete_model(
            spec,
            origin,
            metadata={**meta, "terminal_states": sorted(terminal)},
        )
        loss.add(
            LossItem(
                "LOSS-GYM-REWARD-PROXY",
                LossSeverity.INFO,
                "rewards become preferences C (a proxy: active inference does not maximize reward)",
            )
        )
        if not consistent:
            loss.add(
                LossItem(
                    "LOSS-GYM-REWARD",
                    LossSeverity.WARN,
                    "rewards depend on more than the next state; C is left unspecified",
                )
            )
        if info.get("max_episode_steps"):
            loss.add(
                LossItem(
                    "LOSS-GYM-TIME-LIMIT",
                    LossSeverity.INFO,
                    f"the {info['max_episode_steps']}-step time limit is metadata, not a factor",
                )
            )
        return graph

    # ------------------------------------------------------------ step
    def step(self, session: dict[str, Any], inp: dict[str, Any]) -> OperationResult:
        target = str(inp.get("target", "simulation"))
        if target.split(":", 1)[0] != "simulation":
            return OperationResult.refused(
                "step", self.id, [f"{self.id} steps simulators only; target {target!r} refused"]
            )
        try:
            spec = declaration(session)
        except EnvError as exc:
            return OperationResult.failed("step", self.id, f"session: {exc}")
        history = session.get("actions") or []
        if not isinstance(history, list) or len(history) >= MAX_STEPS:
            return OperationResult.refused(
                "step", self.id, [f"a session holds at most {MAX_STEPS} actions (GC-PRF-001)"]
            )
        names = ACTION_NAMES.get(spec["env"])
        actions = list(history)
        if not inp.get("reset"):
            chosen = inp.get("action")
            if isinstance(chosen, str) and names and chosen in names:
                chosen = names.index(chosen)
            if not isinstance(chosen, int) or isinstance(chosen, bool):
                return OperationResult.failed("step", self.id, "action must be an index or name")
            actions.append(chosen)
        else:
            actions = []
        run = call(
            {
                "op": "rollout",
                "env": spec["env"],
                "kwargs": spec["kwargs"],
                "seed": spec["seed"],
                "actions": actions,
            }
        )
        failure = _result("step", self.id, run)
        if failure is not None:
            return failure
        payload = run.payload or {}
        steps = payload.get("steps") or []
        last = steps[-1] if steps else None
        trajectory = {"initial": payload.get("initial"), "steps": steps}
        new_session = {**spec, "actions": actions}
        data: dict[str, Any] = {
            "t": len(actions),
            "observation": last["observation"] if last else payload.get("initial"),
            "reward": last["reward"] if last else None,
            "terminated": bool(last and last["terminated"]),
            "truncated": bool(last and last["truncated"]),
            "session": new_session,
            "trajectory_hash": content_hash(trajectory),
            "seed": spec["seed"],
            "target": target,
            "lease": run.lease,
        }
        return OperationResult("step", self.id, Outcome.OK, tools=run.tool, data=data)
