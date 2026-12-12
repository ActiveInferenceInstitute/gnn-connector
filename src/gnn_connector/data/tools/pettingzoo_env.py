"""Describe or roll out an allowlisted PettingZoo parallel environment, for ``pettingzoo.env``.

Runs ONLY in the pinned ``pettingzoo`` tool environment (``.tools/pettingzoo``),
in a lease without network; never imported by GNN-Connector.

    python -I pettingzoo_env.py request.json

``request.json``: ``{"op": "describe" | "rollout", "env": <id>, "kwargs": {...},
"seed": <int>, "actions": [{<agent>: <int>, ...}, ...]}``. Only the environment
ids and keyword arguments in ``ALLOWED`` are accepted, and each id maps to one
fixed module: nothing named in a request is imported. Discrete actions are
forced (``continuous_actions=False``) where an environment offers both.

``describe`` prints the agents (``possible_agents``) and, per agent, the
observation and action spaces, plus the cycle limit. ``rollout`` resets the
parallel environment with ``seed`` and steps through the joint actions,
printing every agent's observation, reward, termination and truncation per
step; a joint action must name exactly the agents still in the episode, and
actions after it ends are refused.
"""

from __future__ import annotations

import importlib
import json
import math
import sys
from typing import Any

EXIT_REFUSED = 3
EXIT_ERROR = 2
MAX_STEPS = 10_000
# id -> (module, allowlisted keyword arguments with their types, fixed keyword arguments)
ALLOWED: dict[str, tuple[str, dict[str, type], dict[str, Any]]] = {
    "rps_v2": ("pettingzoo.classic.rps_v2", {"num_actions": int, "max_cycles": int}, {}),
    "simple_speaker_listener_v4": (
        "mpe2.simple_speaker_listener_v4",
        {"max_cycles": int},
        {"continuous_actions": False},
    ),
    "simple_reference_v3": (
        "mpe2.simple_reference_v3",
        {"max_cycles": int, "local_ratio": float},
        {"continuous_actions": False},
    ),
}


class Refused(Exception):
    pass


class Invalid(Exception):
    pass


def plain(value: Any) -> Any:
    """JSON-safe copies of observations and rewards (numpy scalars and arrays)."""
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    return str(value)


def space(value: Any) -> dict[str, Any]:
    from gymnasium import spaces

    if isinstance(value, spaces.Discrete):
        return {"type": "Discrete", "n": int(value.n), "start": int(value.start)}
    if isinstance(value, spaces.Box):
        return {
            "type": "Box",
            "shape": list(value.shape),
            "low": plain(value.low),
            "high": plain(value.high),
            "dtype": str(value.dtype),
        }
    if isinstance(value, spaces.MultiDiscrete):
        return {"type": "MultiDiscrete", "nvec": plain(value.nvec)}
    return {"type": type(value).__name__}


def make(request: dict[str, Any]) -> Any:
    env_id = request.get("env")
    if env_id not in ALLOWED:
        raise Refused(f"environment {env_id!r} is not allowlisted")
    module_name, allowed, fixed = ALLOWED[env_id]
    kwargs = request.get("kwargs") or {}
    if not isinstance(kwargs, dict):
        raise Invalid("kwargs is not an object")
    checked: dict[str, Any] = {}
    for key, value in kwargs.items():
        kind = allowed.get(key)
        if kind is None:
            raise Refused(f"keyword {key!r} is not allowlisted for {env_id}")
        if kind is float and isinstance(value, int) and not isinstance(value, bool):
            value = float(value)
        if not isinstance(value, kind) or isinstance(value, bool):
            raise Invalid(f"keyword {key!r} must be {kind.__name__}")
        checked[key] = value
    module = importlib.import_module(module_name)
    try:
        return module.parallel_env(**checked, **fixed)
    except AssertionError as exc:  # the environments check their arguments with assert
        raise Invalid(f"{env_id} rejected its arguments: {exc}") from exc


def describe(request: dict[str, Any]) -> dict[str, Any]:
    env = make(request)
    agents = [str(a) for a in env.possible_agents]
    out = {
        "env": request["env"],
        "agents": agents,
        "observation_spaces": {a: space(env.observation_space(a)) for a in agents},
        "action_spaces": {a: space(env.action_space(a)) for a in agents},
        "max_cycles": plain(getattr(env.unwrapped, "max_cycles", None)),
    }
    env.close()
    return out


def rollout(request: dict[str, Any]) -> dict[str, Any]:
    actions = request.get("actions") or []
    if not isinstance(actions, list) or len(actions) > MAX_STEPS:
        raise Refused(f"actions is a list of at most {MAX_STEPS} joint actions")
    seed = request.get("seed")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise Invalid("a rollout needs an integer seed")
    env = make(request)
    observations, _ = env.reset(seed=seed)
    initial = {str(a): plain(o) for a, o in observations.items()}
    steps = []
    for index, joint in enumerate(actions):
        live = sorted(str(a) for a in env.agents)
        if not live:
            raise Invalid(f"joint action {index} after the episode ended")
        if not isinstance(joint, dict) or sorted(joint) != live:
            raise Invalid(f"joint action {index} must name exactly the agents {live}")
        chosen = {}
        for agent in env.agents:
            action = joint[str(agent)]
            if isinstance(action, bool) or not env.action_space(agent).contains(action):
                raise Invalid(f"joint action {index}: {action!r} is not in {agent}'s action space")
            chosen[agent] = action
        observations, rewards, terminations, truncations, _ = env.step(chosen)
        steps.append(
            {
                "actions": {str(a): plain(v) for a, v in chosen.items()},
                "observations": {str(a): plain(o) for a, o in observations.items()},
                "rewards": {str(a): plain(r) for a, r in rewards.items()},
                "terminations": {str(a): bool(t) for a, t in terminations.items()},
                "truncations": {str(a): bool(t) for a, t in truncations.items()},
            }
        )
    env.close()
    return {"env": request["env"], "seed": seed, "initial": initial, "steps": steps}


def main(argv: list[str]) -> int:
    try:
        with open(argv[1], encoding="utf-8") as handle:
            request = json.load(handle)
        if not isinstance(request, dict):
            raise Invalid("the request is not an object")
        op = request.get("op")
        if op == "describe":
            result = describe(request)
        elif op == "rollout":
            result = rollout(request)
        else:
            raise Invalid(f"unknown op {op!r}")
    except Refused as exc:
        print(json.dumps({"refused": str(exc)}))
        return EXIT_REFUSED
    except (Invalid, ValueError, KeyError, TypeError, IndexError) as exc:
        print(json.dumps({"error": f"{type(exc).__name__}: {exc}"[:500]}))
        return EXIT_ERROR
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
