"""Describe or roll out an allowlisted Gymnasium toy-text environment, for ``gymnasium.env``.

Runs ONLY in the pinned ``gymnasium`` tool environment (``.tools/gymnasium``),
in a lease without network; never imported by GNN-Connector.

    python -I gymnasium_env.py request.json

``request.json``: ``{"op": "describe" | "rollout", "env": <id>, "kwargs": {...},
"seed": <int>, "actions": [<int>, ...]}``. Only the environment ids and keyword
arguments in ``ALLOWED`` are accepted: ``gymnasium.make`` would otherwise import
any module named in an id (``module:Env``), which is code execution.

``describe`` prints the observation and action spaces, the episode limit and,
for environments with a transition table ``P`` and an initial-state
distribution, both (exact probabilities, rewards and terminations).
``rollout`` resets with ``seed`` and steps through ``actions``, printing every
observation, reward, termination and truncation; actions after the episode
ends are refused.
"""

from __future__ import annotations

import json
import math
import sys
from typing import Any

EXIT_REFUSED = 3
EXIT_ERROR = 2
MAX_STATES = 10_000
MAX_ACTIONS = 10_000
ALLOWED: dict[str, dict[str, type]] = {
    "FrozenLake-v1": {"is_slippery": bool, "map_name": str, "success_rate": float},
    "FrozenLake8x8-v1": {"is_slippery": bool, "success_rate": float},
    "CliffWalking-v1": {"is_slippery": bool},
    "CliffWalkingSlippery-v1": {},
    "Taxi-v4": {"is_rainy": bool, "fickle_passenger": bool},
    "Blackjack-v1": {"natural": bool, "sab": bool},
}


class Refused(Exception):
    pass


class Invalid(Exception):
    pass


def plain(value: Any) -> Any:
    """JSON-safe copies of observations and rewards (numpy scalars, tuples, arrays)."""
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
    if isinstance(value, spaces.MultiDiscrete):
        return {"type": "MultiDiscrete", "nvec": plain(value.nvec)}
    if isinstance(value, spaces.MultiBinary):
        return {"type": "MultiBinary", "n": plain(value.n)}
    if isinstance(value, spaces.Box):
        return {
            "type": "Box",
            "shape": list(value.shape),
            "low": plain(value.low),
            "high": plain(value.high),
            "dtype": str(value.dtype),
        }
    if isinstance(value, spaces.Tuple):
        return {"type": "Tuple", "spaces": [space(s) for s in value.spaces]}
    if isinstance(value, spaces.Dict):
        return {"type": "Dict", "spaces": {k: space(s) for k, s in value.spaces.items()}}
    return {"type": type(value).__name__}


def make(request: dict[str, Any]) -> Any:
    import gymnasium

    env_id = request.get("env")
    if env_id not in ALLOWED:
        raise Refused(f"environment {env_id!r} is not allowlisted")
    kwargs = request.get("kwargs") or {}
    if not isinstance(kwargs, dict):
        raise Invalid("kwargs is not an object")
    for key, value in kwargs.items():
        kind = ALLOWED[env_id].get(key)
        if kind is None:
            raise Refused(f"keyword {key!r} is not allowlisted for {env_id}")
        if kind is float and isinstance(value, int) and not isinstance(value, bool):
            value = float(value)
        if not isinstance(value, kind) or (kind is int and isinstance(value, bool)):
            raise Invalid(f"keyword {key!r} must be {kind.__name__}")
        kwargs[key] = value
    return gymnasium.make(env_id, **kwargs)


def describe(request: dict[str, Any]) -> dict[str, Any]:
    env = make(request)
    raw = env.unwrapped
    out: dict[str, Any] = {
        "env": request["env"],
        "observation_space": space(env.observation_space),
        "action_space": space(env.action_space),
        "max_episode_steps": env.spec.max_episode_steps if env.spec else None,
    }
    table = getattr(raw, "P", None)
    initial = getattr(raw, "initial_state_distrib", None)
    if isinstance(table, dict) and len(table) <= MAX_STATES:
        out["transitions"] = [
            [
                [[plain(p), plain(nxt), plain(r), plain(t)] for p, nxt, r, t in table[s][a]]
                for a in sorted(table[s])
            ]
            for s in sorted(table)
        ]
    if initial is not None:
        out["initial"] = plain(initial)
    desc = getattr(raw, "desc", None)
    if desc is not None:
        out["map"] = ["".join(c.decode() for c in row) for row in desc.tolist()]
    env.close()
    return out


def rollout(request: dict[str, Any]) -> dict[str, Any]:
    actions = request.get("actions") or []
    if not isinstance(actions, list) or len(actions) > MAX_ACTIONS:
        raise Refused(f"actions is a list of at most {MAX_ACTIONS} actions")
    seed = request.get("seed")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise Invalid("a rollout needs an integer seed")
    env = make(request)
    observation, _ = env.reset(seed=seed)
    steps = []
    done = False
    for index, action in enumerate(actions):
        if done:
            raise Invalid(f"action {index} after the episode ended")
        if not env.action_space.contains(action):
            raise Invalid(f"action {index} ({action!r}) is not in the action space")
        observation_n, reward, terminated, truncated, _ = env.step(action)
        steps.append(
            {
                "action": plain(action),
                "observation": plain(observation_n),
                "reward": plain(reward),
                "terminated": bool(terminated),
                "truncated": bool(truncated),
            }
        )
        done = bool(terminated or truncated)
    env.close()
    return {"env": request["env"], "seed": seed, "initial": plain(observation), "steps": steps}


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
