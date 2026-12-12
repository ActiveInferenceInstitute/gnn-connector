"""Read a network with pgmpy, the reference reader for ``bif.bayesnet`` and ``uai.pgm``.

Runs ONLY in the pinned ``pgmpy`` tool environment (``.tools/pgmpy``), in a
lease; never imported by GNN-Connector.

    python -I pgmpy_check.py bif FILE      pgmpy.readwrite.BIFReader
    python -I pgmpy_check.py xmlbif FILE   pgmpy.readwrite.XMLBIFReader
    python -I pgmpy_check.py uai FILE      pgmpy.readwrite.UAIReader

Prints one JSON document: the variables with their states, and for a Bayesian
network every CPD as its parents and a flat table (parent configurations
row-major with the first parent slowest, the child's states fastest), plus
``check_model`` (pgmpy's own consistency check). A Markov network (UAI
``MARKOV``) lists its factors (scope, cardinalities, row-major values).

pgmpy 1.1.2's UAI reader assigns a multi-parent table to the parents in the
order a graph set iterates, which changes from run to run (hash
randomization), so for UAI only the sorted parents, the child's states and the
sorted multiset of table values are printed: the output is reproducible and
still shows that pgmpy parsed every number.
"""

from __future__ import annotations

import json
import sys
from typing import Any

EXIT_ERROR = 2


def _number(x: Any) -> float:
    return float(x)


def bayesian(model: Any, canonical: bool = False) -> dict[str, Any]:
    """``canonical``: sorted parents and the sorted multiset of values (see the docstring)."""
    cpds = {}
    for cpd in model.get_cpds():
        child = str(cpd.variable)
        parents = [str(v) for v in cpd.variables[1:]]
        values = cpd.get_values()  # (child states, parent configurations)
        table = [_number(x) for x in values.T.ravel()]
        if canonical:
            parents, table = sorted(parents), sorted(table)
        states = cpd.state_names.get(cpd.variable) or list(range(values.shape[0]))
        cpds[child] = {"parents": parents, "states": [str(s) for s in states], "table": table}
    try:
        checked = bool(model.check_model())
        problem = None
    except Exception as exc:  # pgmpy raises on an inconsistent model
        checked, problem = False, f"{type(exc).__name__}: {exc}"
    return {
        "kind": "bayesian",
        "variables": sorted(str(n) for n in model.nodes()),
        "cpds": cpds,
        "check_model": checked,
        "problem": problem,
    }


def markov(model: Any) -> dict[str, Any]:
    factors = []
    for factor in model.get_factors():
        factors.append(
            {
                "scope": [str(v) for v in factor.scope()],
                "cardinality": [int(c) for c in factor.cardinality],
                "values": [_number(x) for x in factor.values.ravel()],
            }
        )
    return {
        "kind": "markov",
        "variables": sorted(str(n) for n in model.nodes()),
        "factors": factors,
    }


def main(argv: list[str]) -> int:
    if len(argv) != 2 or argv[0] not in ("bif", "xmlbif", "uai"):
        print("usage: pgmpy_check.py bif|xmlbif|uai FILE", file=sys.stderr)
        return 64
    from importlib import metadata

    from pgmpy.readwrite import BIFReader, UAIReader, XMLBIFReader

    kind, path = argv
    try:
        if kind == "bif":
            model = BIFReader(path=path).get_model()
        elif kind == "xmlbif":
            model = XMLBIFReader(path=path).get_model()
        else:
            model = UAIReader(path=path).get_model()
        if hasattr(model, "get_cpds"):
            payload = bayesian(model, canonical=kind == "uai")
        else:
            payload = markov(model)
    except Exception as exc:  # a file pgmpy cannot read: report it, no traceback
        print(json.dumps({"error": f"{type(exc).__name__}: {exc}"}))
        return EXIT_ERROR
    payload["reader"] = f"pgmpy {metadata.version('pgmpy')} {kind}"
    print(json.dumps(payload, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
