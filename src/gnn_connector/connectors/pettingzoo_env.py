"""``pettingzoo.env``: PettingZoo multi-agent environments for closed-loop agents (W7, SPEC 23.9).

PettingZoo and the MPE2 environments run only in the pinned ``pettingzoo``
tool environment, in leases without network
(``data/tools/pettingzoo_env.py``); only allowlisted environments and keyword
arguments can be made, each id bound to one fixed module.

**Import** reads an environment declaration (JSON or YAML: ``env``,
``kwargs``, optional ``seed``) and describes the environment in a lease, as
a multi-agent schema in the convention of :mod:`gnn_connector.cir.agents`:

* every agent (``possible_agents``) is an ``Agent`` node; agents of a
  cooperative environment (the MPE2 speaker-listener and reference games,
  whose rewards are shared) are one team;
* an agent's ``Discrete`` action space is its own action factor
  ``u_<agent>`` (labels from the environment's documentation), which it
  ``controls``;
* an agent's ``Discrete`` observation space is its own categorical modality
  ``o_<agent>``, a ``Box`` of one axis a continuous modality of that dimension
  (finite bounds kept), which it ``observes``; moves are simultaneous (the parallel
  API);
* hidden states, transitions, likelihoods and preferences are code in these
  environments, so they are left for completion (``LOSS-PZ-DYNAMICS``), and
  rewards are only named as the preference proxy SPEC 23.9 allows.

**Step** (P6) drives one episode as a data-only session
``{"env", "kwargs", "seed", "actions"}`` whose ``actions`` are joint actions
(``{agent: action}``): each call replays them from ``reset(seed)`` and takes
one more, so trajectories are reproducible from the session alone.
``{"reset": true}`` returns the initial observations. Targets other than
``simulation`` are refused: these environments are simulators, nothing is
actuated.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from gnn_connector.cir.agents import assign_agents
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

TOOL = "pettingzoo"
SCRIPT = "pettingzoo_env.py"
REQUEST = "request.json"
MAX_STEPS = 1_000
ENVIRONMENTS = ("rps_v2", "simple_speaker_listener_v4", "simple_reference_v3")
# Environments whose agents share their reward (MPE2 documentation: "cooperative").
COOPERATIVE = frozenset({"simple_speaker_listener_v4", "simple_reference_v3"})
# pettingzoo/classic/rps/rps.py ``self._moves``: the code's order (index 3 is SPOCK), which its
# reward rule and renderer follow; the docstring table swaps 3 and 4 (docs/audits/pettingzoo.env.md)
_RPS = ["ROCK", "PAPER", "SCISSORS", "SPOCK", "LIZARD"]
_SAY = [f"say_{i}" for i in range(10)]
_MOVE = ["no_action", "move_left", "move_right", "move_down", "move_up"]


def action_names(env: str, agent: str) -> list[str]:
    """The action names each environment defines, in index order."""
    if env == "rps_v2":
        return list(_RPS)
    if env == "simple_speaker_listener_v4":
        return _SAY[:3] if agent.startswith("speaker") else list(_MOVE)
    # simple_reference_v3: [say_0..say_9] X [no_action, move_*], the product say-major
    return [f"{say}+{move}" for say in _SAY for move in _MOVE]


def action_labels(env: str, agent: str, n: int) -> list[str]:
    """Labels of an action space of size ``n``: the environment's names, else indices."""
    names = action_names(env, agent)
    if env == "rps_v2":  # rps names the values past LIZARD ACTION_6, ACTION_7, ...
        return [names[i] if i < len(names) else f"ACTION_{i + 1}" for i in range(n)]
    return names if len(names) == n else [str(i) for i in range(n)]


def observation_labels(env: str, n: int) -> list[str]:
    if env == "rps_v2":  # the opponent's last action; the last value means none yet
        return [*action_labels(env, "", n - 1), "None"]
    return [str(i) for i in range(n)]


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


def _finite(values: Any) -> list[float | None]:
    out: list[float | None] = []
    for value in values if isinstance(values, list) else []:
        number = float(value) if isinstance(value, (int, float)) else math.nan
        out.append(number if math.isfinite(number) else None)
    return out


class PettingZooEnvConnector(Connector):
    """Implements the directions declared in ``pettingzoo.env.yaml``."""

    # ------------------------------------------------------------ import
    def import_(self, src: Source, opts: Options | None = None) -> OperationResult:
        try:
            spec = declaration(load_document(src.data))
        except (CatalogError, EnvError) as exc:
            return OperationResult.failed(
                "import", self.id, str(exc), [error("GC-PZ-001", str(exc))]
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
                "agents": payload.get("agents"),
                "observation_spaces": payload.get("observation_spaces"),
                "action_spaces": payload.get("action_spaces"),
                "lease": run.lease,
            },
        )
        return result.settle()

    def _graph(
        self, spec: dict[str, Any], info: dict[str, Any], origin: Origin, loss: LossReport
    ) -> CIRGraph:
        env = spec["env"]
        agents = info.get("agents")
        observations = info.get("observation_spaces")
        actions = info.get("action_spaces")
        if (
            not isinstance(agents, list)
            or not agents
            or not isinstance(observations, Mapping)
            or not isinstance(actions, Mapping)
        ):
            raise EnvError("the environment described no agents and spaces")
        settings = ", ".join(f"{a}={b}" for a, b in sorted(spec["kwargs"].items()))
        graph = CIRGraph(
            metadata={
                "model_name": f"{env} ({settings or 'defaults'})",
                "model_kind": "discrete",
                "pettingzoo": {
                    "env": env,
                    "kwargs": spec["kwargs"],
                    "max_cycles": info.get("max_cycles"),
                    "cooperative": env in COOPERATIVE,
                },
            }
        )
        team = "team" if env in COOPERATIVE else None
        assignments: list[dict[str, Any]] = []
        continuous: list[str] = []
        order = 0
        for agent in (str(a) for a in agents):
            action = actions.get(agent) or {}
            if action.get("type") != "Discrete":
                raise EnvError(f"{agent}'s action space {action.get('type')!r} is not Discrete")
            k = int(action["n"])
            u = f"u_{agent}"
            graph.add_node(
                Node(
                    f"v:{u}",
                    NodeKind.VARIABLE,
                    origin,
                    {
                        "name": u,
                        "role": Role.ACTION.value,
                        "dtype": "integer",
                        "domain": {
                            "type": "categorical",
                            "size": k,
                            "labels": action_labels(env, agent, k),
                        },
                        "order": order,
                    },
                )
            )
            order += 1
            o = f"o_{agent}"
            graph.add_node(
                Node(
                    f"v:{o}",
                    NodeKind.VARIABLE,
                    origin,
                    self._observation(env, agent, o, observations.get(agent) or {}, order),
                )
            )
            if graph.node(f"v:{o}").get("domain")["type"] == "continuous":
                continuous.append(o)
            order += 1
            assignments.append(
                {
                    "name": agent,
                    "team": team,
                    "actions": [f"v:{u}"],
                    "observations": [f"v:{o}"],
                }
            )
        graph = assign_agents(graph, assignments, origin=origin, moves="simultaneous")
        if continuous:
            graph.metadata["model_kind"] = "hybrid"
        graph.metadata["completion_required"] = [
            "hidden states, A, B, C, D: the environment's dynamics and rewards are code"
        ]
        loss.add(
            LossItem(
                "LOSS-PZ-DYNAMICS",
                LossSeverity.WARN,
                "the environment's dynamics and rewards are code without a table; only its "
                "agents and spaces are imported",
            )
        )
        loss.add(
            LossItem(
                "LOSS-PZ-REWARD-PROXY",
                LossSeverity.INFO,
                "rewards are preference proxies (SPEC 23.9) and are not imported as C",
            )
        )
        if continuous:
            loss.add(
                LossItem(
                    "LOSS-PZ-CONTINUOUS-OBSERVATION",
                    LossSeverity.INFO,
                    "Box observations are continuous modalities; a discretization map is the "
                    "model author's (core.discretize)",
                    scope=",".join(continuous),
                )
            )
        if info.get("max_cycles") is not None:
            loss.add(
                LossItem(
                    "LOSS-PZ-TIME-LIMIT",
                    LossSeverity.INFO,
                    f"the {info['max_cycles']}-cycle limit is metadata, not a factor",
                )
            )
        return graph

    def _observation(
        self, env: str, agent: str, name: str, space: Mapping[str, Any], order: int
    ) -> dict[str, Any]:
        kind = space.get("type")
        if kind == "Discrete":
            n = int(space["n"])
            return {
                "name": name,
                "role": Role.OBSERVATION.value,
                "dimensions": [n, 1],
                "dtype": "integer",
                "domain": {
                    "type": "categorical",
                    "size": n,
                    "labels": observation_labels(env, n),
                },
                "order": order,
            }
        shape = space.get("shape")
        if kind == "Box" and isinstance(shape, list) and len(shape) == 1 and int(shape[0]) > 0:
            dim = int(shape[0])
            domain: dict[str, Any] = {"type": "continuous", "dim": dim}
            low, high = _finite(space.get("low")), _finite(space.get("high"))
            if len(low) == dim == len(high) and None not in low and None not in high:
                domain["low"], domain["high"] = low, high  # the MPE2 spaces are unbounded
            return {
                "name": name,
                "role": Role.OBSERVATION.value,
                "dimensions": [dim],
                "dtype": "float",
                "domain": domain,
                "order": order,
            }
        raise EnvError(f"{agent}'s observation space {kind!r} is not Discrete or a 1-D Box")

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
                "step", self.id, [f"a session holds at most {MAX_STEPS} joint actions (GC-PRF-001)"]
            )
        actions = list(history)
        if inp.get("reset"):
            actions = []
        else:
            joint = inp.get("actions")
            if not isinstance(joint, dict) or not joint:
                return OperationResult.failed(
                    "step", self.id, "actions must map every live agent to an action"
                )
            try:
                actions.append(self._joint(spec["env"], joint))
            except EnvError as exc:
                return OperationResult.failed("step", self.id, str(exc))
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
        terminations = last["terminations"] if last else {}
        truncations = last["truncations"] if last else {}
        data: dict[str, Any] = {
            "t": len(actions),
            "observations": last["observations"] if last else payload.get("initial"),
            "rewards": last["rewards"] if last else None,
            "terminations": terminations,
            "truncations": truncations,
            "done": bool(last)
            and all(terminations.get(a) or truncations.get(a) for a in terminations),
            "session": {**spec, "actions": actions},
            "trajectory_hash": content_hash(trajectory),
            "seed": spec["seed"],
            "target": target,
            "lease": run.lease,
        }
        return OperationResult("step", self.id, Outcome.OK, tools=run.tool, data=data)

    def _joint(self, env: str, joint: Mapping[str, Any]) -> dict[str, int]:
        """``{agent: index | name}`` -> ``{agent: index}`` (names as :func:`action_names`)."""
        out: dict[str, int] = {}
        for agent, chosen in sorted(joint.items()):
            if isinstance(chosen, str):
                names = action_names(env, str(agent))
                if chosen not in names:
                    raise EnvError(f"{agent}: {chosen!r} is not a documented action name")
                chosen = names.index(chosen)
            if not isinstance(chosen, int) or isinstance(chosen, bool) or chosen < 0:
                raise EnvError(f"the action of {agent} must be an index or a documented name")
            out[str(agent)] = chosen
        return out
