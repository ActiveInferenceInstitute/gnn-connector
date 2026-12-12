"""libCellML probe. Runs INSIDE the pinned ``cellml`` tool environment only.

Contract: the standard library plus ``libcellml`` from ``.tools/cellml``; never
imports ``gnn_connector``. Run as ``python -I child.py request.json`` in a
lease; prints one JSON document (``gnn-connector/cellml-tool/v1``):

* the issues of libCellML's strict ``Parser``, ``Validator`` and ``Analyser``;
* for an ODE model and a requested point, the Jacobian of the rates by central
  differences of the code libCellML's ``Generator`` writes for the model
  (Python profile). That code is generated from the model's MathML by
  libCellML and runs only here, inside the lease.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

SCHEMA = "gnn-connector/cellml-tool/v1"


def _issues(item: Any, libcellml: Any) -> list[dict[str, Any]]:
    levels = {
        libcellml.Issue.Level.ERROR: "error",
        libcellml.Issue.Level.WARNING: "warning",
        libcellml.Issue.Level.MESSAGE: "message",
    }
    out = []
    for index in range(item.issueCount()):
        issue = item.issue(index)
        out.append(
            {
                "level": levels.get(issue.level(), str(issue.level())),
                "reference": str(issue.referenceHeading()),
                "message": " ".join(str(issue.description()).split()),
            }
        )
    return out


def main(argv: list[str]) -> int:
    import libcellml

    request = json.loads(Path(argv[1]).read_text(encoding="utf-8"))
    text = Path(request["model"]).read_text(encoding="utf-8")
    out: dict[str, Any] = {"schema": SCHEMA, "libcellml": libcellml.versionString()}
    parser = libcellml.Parser(True)
    model = parser.parseModel(text)
    validator = libcellml.Validator()
    validator.validateModel(model)
    analyser = libcellml.Analyser()
    analyser.analyseModel(model)
    out["parser"] = _issues(parser, libcellml)
    out["validator"] = _issues(validator, libcellml)
    out["analyser"] = _issues(analyser, libcellml)
    analysed = analyser.analyserModel()
    out["type"] = str(analysed.typeAsString(analysed.type()))
    point = request.get("point")
    if point is None or out["type"] != "ode":
        print(json.dumps(out, sort_keys=True))
        return 0
    profile = libcellml.GeneratorProfile(libcellml.GeneratorProfile.Profile.PYTHON)
    code = libcellml.Generator().implementationCode(analysed, profile)
    module: dict[str, Any] = {}
    exec(compile(code, "libcellml-generated", "exec"), module)  # noqa: S102 - generated, leased
    names = [(info["component"], info["name"]) for info in module["STATE_INFO"]]
    classes = [{tuple(member) for member in group} for group in point["states"]]
    order = []
    for name in names:
        matches = [i for i, group in enumerate(classes) if name in group]
        if len(matches) != 1:
            out["error"] = f"libCellML state {name} matches {len(matches)} requested states"
            print(json.dumps(out, sort_keys=True))
            return 0
        order.append(matches[0])
    arrays = [
        module["create_states_array"](),
        module["create_states_array"](),
        module["create_constants_array"](),
        module["create_computed_constants_array"](),
        module["create_algebraic_variables_array"](),
    ]
    module["initialise_arrays"](*arrays)
    states, rates = arrays[0], arrays[1]
    for slot, index in enumerate(order):
        states[slot] = float(point["values"][index])
    voi = float(point.get("time", 0.0))
    module["compute_computed_constants"](voi, *arrays)

    def evaluate() -> list[float]:
        module["compute_rates"](voi, *arrays)
        ours = [0.0] * len(order)
        for slot, index in enumerate(order):
            ours[index] = float(rates[slot])
        return ours

    base = evaluate()
    columns = []
    for index in range(len(order)):
        slot = order.index(index)
        value = states[slot]
        step = 1e-6 * max(1.0, abs(value))
        states[slot] = value + step
        high = evaluate()
        states[slot] = value - step
        low = evaluate()
        states[slot] = value
        columns.append([(a - b) / (2 * step) for a, b in zip(high, low, strict=True)])
    out["voi"] = dict(module["VOI_INFO"])
    out["jacobian"] = {
        "method": "central differences of libCellML-generated rates (Python profile)",
        "matrix": [list(row) for row in zip(*columns, strict=True)],
        "rates": base,
        "states": [f"{c}.{n}" for c, n in names],
    }
    print(json.dumps(out, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
