"""Enumerate exact RDDL transitions with pyRDDLGym, the reference for ``rddl.ippc``.

Runs ONLY in the pinned ``rddl`` tool environment (``.tools/rddl``), in a
lease; never imported by GNN-Connector.

    python -I rddl_enumerate.py request.json

The request names the RDDL file (domain, non-fluents and instance in one
document) and lists queries: a full state and a joint action, by pyRDDLGym's
grounded names (``moisture___z1``), with bools or enum values (no ``@``).

pyRDDLGym's simulator evaluates every CPF itself (its parser, its expression
semantics, its vectorized sampling); only the leaves that draw random numbers
are replaced: ``Bernoulli`` and ``Discrete`` return each possible outcome in
turn (depth-first over the sequence of draws), with the probability pyRDDLGym
computed for it. Summing the paths gives the exact distribution of the next
state (and, for a POMDP, the observation) for each query, as floats.

The package ``__init__`` imports the gymnasium environment, which this
environment does not install (pinned with ``no_deps``), so the package is
registered without running it. ply writes no parse tables.

Exit 0 with one JSON document; 2 with ``{"error": ...}`` when pyRDDLGym rejects
the model; 3 with ``{"refused": ...}`` above the path cap.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import types
from typing import Any

EXIT_ERROR = 2
EXIT_REFUSED = 3


def _package() -> None:
    spec = importlib.util.find_spec("pyRDDLGym")
    if spec is None or not spec.submodule_search_locations:
        raise SystemExit("pyRDDLGym is not installed")
    package = types.ModuleType("pyRDDLGym")
    package.__path__ = list(spec.submodule_search_locations)
    sys.modules["pyRDDLGym"] = package


class Tracker:
    """Replays a prefix of choices, then takes the first outcome of every new draw."""

    def __init__(self, prefix: list[int]) -> None:
        self.prefix = prefix
        self.made: list[tuple[int, int]] = []
        self.prob = 1.0

    def choose(self, options: list[tuple[Any, float]]) -> Any:
        depth = len(self.made)
        index = self.prefix[depth] if depth < len(self.prefix) else 0
        self.made.append((index, len(options)))
        value, p = options[index]
        self.prob *= p
        return value


def main(argv: list[str]) -> int:
    _package()
    from importlib import metadata

    import numpy as np
    from ply import yacc
    from pyRDDLGym.core.compiler.model import RDDLLiftedModel
    from pyRDDLGym.core.parser.parser import RDDLParser
    from pyRDDLGym.core.parser.reader import RDDLReader
    from pyRDDLGym.core.simulator import RDDLSimulator

    with open(argv[0], encoding="utf-8") as handle:
        request = json.load(handle)
    max_paths = int(request.get("max_paths", 200_000))
    try:
        reader = RDDLReader(request["model"])
        parser = RDDLParser(lexer=None, verbose=False)
        parser.build(write_tables=False, debug=False, errorlog=yacc.NullLogger())
        model = RDDLLiftedModel(parser.parse(reader.rddltxt))
        sim = RDDLSimulator(model, rng=np.random.default_rng(0), objects_as_strings=True)
    except Exception as exc:  # pyRDDLGym raises its own error types for every rejection
        print(json.dumps({"error": f"{type(exc).__name__}: {exc}"}))
        return EXIT_ERROR

    current: dict[str, Tracker] = {}

    def bernoulli(expr: Any, subs: Any) -> Any:
        (pr,) = expr.args
        p = np.asarray(sim._sample(pr, subs), dtype=float)
        flat = p.reshape(-1)
        out = np.empty(flat.shape, dtype=bool)
        for i, q in enumerate(flat):
            options = [(v, w) for v, w in ((True, float(q)), (False, 1.0 - float(q))) if w > 0]
            out[i] = current["t"].choose(options)
        return out.reshape(p.shape) if p.shape else np.bool_(out[0])

    def discrete(pdf: Any, unnorm: bool, expr: Any) -> Any:
        pdf = np.asarray(pdf, dtype=float)
        if unnorm:
            pdf = pdf / pdf.sum(axis=-1, keepdims=True)
        rows = pdf.reshape(-1, pdf.shape[-1])
        out = np.empty(rows.shape[0], dtype=np.int64)
        for i, row in enumerate(rows):
            out[i] = current["t"].choose([(k, float(w)) for k, w in enumerate(row) if w > 0])
        return out.reshape(pdf.shape[:-1])

    sim._sample_bernoulli = bernoulli
    sim._sample_discrete_helper = discrete

    def plain(value: Any) -> Any:
        value = value.item() if hasattr(value, "item") else value
        return str(value) if isinstance(value, str) else value

    def set_state(state: dict[str, Any]) -> None:
        for var in model.state_fluents:
            names = model.variable_groundings[var]
            ptype = model.variable_ranges[var]
            values = []
            for name in names:
                value = state[name]
                values.append(model.object_to_index[value] if ptype != "bool" else bool(value))
            current_value = sim.subs[var]
            if isinstance(current_value, np.ndarray) and current_value.shape:
                sim.subs[var] = np.asarray(values, dtype=current_value.dtype).reshape(
                    current_value.shape
                )
            else:
                sim.subs[var] = values[0]

    pomdp = bool(model.observ_fluents)
    sim.reset()
    initial = {k: plain(v) for k, v in sim.state.items()}
    paths = 0
    results = []
    try:
        for query in request["queries"]:
            actions = sim.prepare_actions_for_sim(dict(query["action"]))
            found: dict[str, float] = {}
            stack: list[list[int]] = [[]]
            while stack:
                prefix = stack.pop()
                tracker = current["t"] = Tracker(prefix)
                sim.reset()
                set_state(query["state"])
                obs, _, _ = sim.step(actions)
                outcome = {
                    "state": {k: plain(v) for k, v in sorted(sim.state.items())},
                    "obs": {k: plain(v) for k, v in sorted(obs.items())} if pomdp else {},
                }
                key = json.dumps(outcome, sort_keys=True)
                found[key] = found.get(key, 0.0) + tracker.prob
                for depth in range(len(prefix), len(tracker.made)):
                    _, count = tracker.made[depth]
                    for alternative in range(1, count):
                        stack.append([c for c, _ in tracker.made[:depth]] + [alternative])
                paths += 1
                if paths > max_paths:
                    print(json.dumps({"refused": f"more than {max_paths} sampling paths"}))
                    return EXIT_REFUSED
            results.append([{**json.loads(k), "p": p} for k, p in sorted(found.items())])
    except Exception as exc:  # a CPF pyRDDLGym cannot evaluate for this state
        print(json.dumps({"error": f"{type(exc).__name__}: {exc}"}))
        return EXIT_ERROR
    print(
        json.dumps(
            {
                "pyrddlgym": metadata.version("pyRDDLGym"),
                "pomdp": pomdp,
                "initial": initial,
                "horizon": model.horizon,
                "discount": model.discount,
                "max_nondef_actions": model.max_allowed_actions,
                "paths": paths,
                "results": results,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
